"""Streaming SafeTensors / HuggingFace F16 & FP8 checkpoint reader and layer grouper."""
from __future__ import annotations

import json
import os
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

_LAYER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(model\.language_model\.layers)\.(\d+)\.(.+)$"),
    re.compile(r"^(model\.visual\.blocks)\.(\d+)\.(.+)$"),
    re.compile(r"^(model\.layers)\.(\d+)\.(.+)$"),
    re.compile(r"^(transformer\.h)\.(\d+)\.(.+)$"),
    re.compile(r"^(gpt_neox\.layers)\.(\d+)\.(.+)$"),
    re.compile(r"^(model\.decoder\.layers)\.(\d+)\.(.+)$"),
    re.compile(r"^(layers)\.(\d+)\.(.+)$"),
)

_EMBED_SUBSTRINGS = (
    "embed_tokens",
    "wte",
    "wpe",
    "embed_in",
    "tok_embeddings",
    "word_embeddings",
    "lm_head",
    "embed_out",
    "output.weight",
)


def parse_layer_key(name: str) -> tuple[str, int, str] | None:
    """Parse a transformer layer tensor key into (prefix, layer_idx, role_suffix).

    Supports standard LLMs (Llama, Qwen2/3, Mistral, GPT-2/Neo/NeoX, OPT) as well
    as multimodal/hybrid VLM prefixes (GLM-5.3-Flash, Qwen3.5).
    """
    for pat in _LAYER_PATTERNS:
        m = pat.match(name)
        if m:
            return m.group(1), int(m.group(2)), m.group(3)
    return None


def is_embedding_or_head(name: str) -> bool:
    """Return True if tensor name corresponds to a token embedding or LM output head."""
    lower = name.lower()
    return any(tok in lower for tok in _EMBED_SUBSTRINGS)


def detect_tied_weights(
    tensor_names: set[str],
    model_config: dict[str, Any],
) -> dict[str, str]:
    """Detect standard HuggingFace weight tying (e.g. lm_head -> embed_tokens)."""
    text_cfg = model_config.get("text_config", model_config)
    if not (model_config.get("tie_word_embeddings", False) or text_cfg.get("tie_word_embeddings", False)):
        return {}
    pairs = (
        ("lm_head.weight", "model.embed_tokens.weight"),
        ("lm_head.weight", "model.language_model.embed_tokens.weight"),
        ("lm_head.weight", "transformer.wte.weight"),
        ("embed_out.weight", "gpt_neox.embed_in.weight"),
        ("lm_head.weight", "model.decoder.embed_tokens.weight"),
    )
    tied: dict[str, str] = {}
    for alias, target in pairs:
        if alias not in tensor_names and target in tensor_names:
            tied[alias] = target
    return tied


def group_layer_tensors(
    tensor_shapes: dict[str, tuple[int, ...]],
    *,
    min_dim: int = 2,
) -> tuple[dict[str, list[tuple[int, str]]], list[str]]:
    """Partition tensor names into cross-layer trajectory groups and standalone tensors.

    Groups by (layer_role, tensor_shape) so hybrid architectures with alternating layer
    shapes (e.g. GLM-5.3-Flash / Qwen3.5 linear-attention vs full-attention layers) form
    clean trajectories over their matching physical layer indices.

    Returns:
        (trajectory_groups: group_name -> sorted [(layer_idx, tensor_name), ...],
         standalone_names: sorted list of remaining tensor names)
    """
    candidates: dict[tuple[str, tuple[int, ...]], list[tuple[int, str]]] = defaultdict(list)
    role_shapes: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    standalone: list[str] = []

    for name in sorted(tensor_shapes):
        shape = tensor_shapes[name]
        parsed = parse_layer_key(name)
        if parsed is None or len(shape) < min_dim:
            standalone.append(name)
            continue
        prefix, layer_idx, suffix = parsed
        role_name = f"{prefix}.*.{suffix}"
        role_shapes[role_name].add(shape)
        candidates[(role_name, shape)].append((layer_idx, name))

    groups: dict[str, list[tuple[int, str]]] = {}
    for (role_name, shape), items in sorted(candidates.items()):
        items.sort(key=lambda x: x[0])
        if len(items) >= 2:
            if len(role_shapes[role_name]) > 1:
                shape_tag = "x".join(str(d) for d in shape)
                group_name = f"{role_name}[{shape_tag}]"
            else:
                group_name = role_name
            groups[group_name] = items
        else:
            standalone.extend(name for _, name in items)

    standalone.sort()
    return groups, standalone


def _read_safetensors_header(path: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Return {tensor_name: (dtype, shape)} from a safetensors header without reading tensor data."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    return {
        name: (str(meta["dtype"]), tuple(int(d) for d in meta["shape"]))
        for name, meta in header.items()
        if name != "__metadata__"
    }


def _dequantize_fp8_blockwise(weight: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Dequantize blockwise FP8 (e.g. 128x128 scale_inv blocks used by GLM-5.3 / DeepSeek)."""
    w = weight.float()
    sc = scale_inv.float().to(w.device)
    if sc.ndim == 0 or sc.numel() == 1:
        return (w * sc.reshape(1)).to(torch.float16)
    if w.ndim == 2 and sc.ndim == 2:
        m, n = w.shape
        sm, sn = sc.shape
        bm = (m + sm - 1) // sm
        bn = (n + sn - 1) // sn
        sc_exp = sc.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)[:m, :n]
        return (w * sc_exp).to(torch.float16)
    return (w * sc).to(torch.float16)


class SafeTensorsModelSource:
    """Lazy, streaming reader over a HuggingFace SafeTensors model directory or file.

    Automatically handles single or sharded checkpoints and transparently dequantizes
    blockwise FP8 tensors (`F8_E4M3` + `*_scale_inv`) into FP16 on read.
    """

    def __init__(self, source_path: str | os.PathLike[str]) -> None:
        self.source_path = Path(source_path)
        self.model_dir: Path | None = None
        self.model_config: dict[str, Any] = {}
        self._tensor_to_file: dict[str, Path] = {}
        self._tensor_shapes: dict[str, tuple[int, ...]] = {}
        self._tensor_dtypes: dict[str, str] = {}
        self._fp8_scale_keys: dict[str, str] = {}
        self._aux_scale_keys: set[str] = set()

        if self.source_path.is_file():
            shard_paths = [self.source_path]
            parent_cfg = self.source_path.parent / "config.json"
            if parent_cfg.is_file():
                self.model_dir = self.source_path.parent
                self.model_config = json.loads(parent_cfg.read_text(encoding="utf-8"))
        elif self.source_path.is_dir():
            self.model_dir = self.source_path
            cfg_path = self.source_path / "config.json"
            if cfg_path.is_file():
                self.model_config = json.loads(cfg_path.read_text(encoding="utf-8"))
            index_path = self.source_path / "model.safetensors.index.json"
            if index_path.is_file():
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map = index_data["weight_map"]
                shard_names = sorted(set(weight_map.values()))
                shard_paths = [self.source_path / s for s in shard_names]
            else:
                shard_paths = sorted(self.source_path.glob("*.safetensors"))
        else:
            raise FileNotFoundError(f"SafeTensors source not found: {self.source_path}")

        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {self.source_path}")

        for shard in shard_paths:
            # The safetensors header already lists every tensor's dtype and shape; parsing it
            # directly is sub-second for 76k-tensor MoE checkpoints where a slice per key is not.
            for key, (dtype, shape) in _read_safetensors_header(shard).items():
                self._tensor_to_file[key] = shard
                self._tensor_shapes[key] = shape
                self._tensor_dtypes[key] = dtype

        # Pair FP8 tensors with their auxiliary *_scale_inv tensors
        for key, dt in self._tensor_dtypes.items():
            if "F8" in dt:
                scale_key = f"{key}_scale_inv"
                if scale_key in self._tensor_to_file:
                    self._fp8_scale_keys[key] = scale_key
                    self._aux_scale_keys.add(scale_key)

        # Precomputed views without the auxiliary scale tensors. These are exposed as
        # properties, and rebuilding a 38k-entry dict on every access made caller loops
        # that touched them per tensor take minutes on large MoE checkpoints.
        self._visible_names = sorted(k for k in self._tensor_to_file if k not in self._aux_scale_keys)
        self._visible_shapes = {k: self._tensor_shapes[k] for k in self._visible_names}
        self._visible_dtypes = {k: self._tensor_dtypes[k] for k in self._visible_names}
        self.tied_weights = detect_tied_weights(set(self._visible_names), self.model_config)

    @property
    def tensor_names(self) -> list[str]:
        return list(self._visible_names)

    @property
    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        return dict(self._visible_shapes)

    @property
    def tensor_dtypes(self) -> dict[str, str]:
        return dict(self._visible_dtypes)

    def get_tensor(self, name: str, device: torch.device | str = "cpu") -> torch.Tensor:
        """Load a single tensor lazily from its SafeTensors shard (dequantizing FP8 if needed)."""
        shard = self._tensor_to_file[name]
        with safe_open(str(shard), framework="pt", device=str(device)) as f:
            t = f.get_tensor(name)
        if name in self._fp8_scale_keys:
            skey = self._fp8_scale_keys[name]
            s_shard = self._tensor_to_file[skey]
            with safe_open(str(s_shard), framework="pt", device=str(device)) as sf:
                sc = sf.get_tensor(skey)
            return _dequantize_fp8_blockwise(t, sc)
        return t
