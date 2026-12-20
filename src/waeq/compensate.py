"""Error compensation for the page codecs: pick each weight's level against the layer's
input statistics instead of by nearest rounding.

Round-to-nearest treats every weight alike, but a linear layer's output error is
tr(dW H dW^T) with H the second moment of its inputs, so a mistake on an input channel the
layer rarely sees is cheap and one on a dominant channel is expensive. Two modes:

  gptq      column-wise error feedback (Frantar, Ashkboos, Hoefler, Alistarh 2022): quantize
            the weight columns one at a time and push each column's error onto the columns
            not yet quantized, in proportion to H^-1. The archive format is unchanged; only
            the level indices differ from nearest rounding.
  imatrix   importance-weighted Lloyd-Max: the per-page codebook is fitted with every weight
            weighted by its input channel's share of diag(H), so levels crowd where they
            matter. No column loop, so cheaper than gptq; it changes the curves, not only the
            indices.

Both need the page codec to see the real layer tensors (an identity trajectory) and to
quantize weights one by one (quantile-curve pages or entropy-coded levels; DCT pages mix 16
weights into a coefficient). With entropy-coded levels the grid and the mean of its cells are
fitted first, as the codec fits them, and gptq moves weights between the cells; the Huffman code
is then made from the cells it chose, so the rate moves by a little. Decoding needs none of
this: it reads the same curves, coordinates and cells as before.
"""
from __future__ import annotations

import math
import os
import random
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from waeq.codecs.base import (
    curve_record_bundle,
    config_curve_record_layout,
    pad_to_pages,
    record_curve_levels,
)
from waeq.codecs.entropy_levels import page_scales, target_code_bits, unit_values
from waeq.entropy import LevelGrid, fit_levels
from waeq.math_ops import (
    chebyshev_eval_clenshaw,
    fit_quantile_curve_pages,
    fit_spline_quantile_pages,
    normalize_coords,
    pchip_eval,
)
from waeq.types import CodecConfig

COMPENSATION_MODES = ("none", "gptq", "imatrix")
CURVE_PAGE_CODECS = ("spline_quantile", "quantile_curve")
COMPENSATED_PAGE_CODECS = (*CURVE_PAGE_CODECS, "entropy_levels")
DEFAULT_CALIBRATION_LABEL = "wikitext-103-valid"


def page_codec_of(config: CodecConfig) -> str:
    """Return the per-page codec that will encode matrix weights under `config`."""
    return config.hybrid_sub_codec if config.codec == "hybrid" else config.codec


def check_compensation_config(config: CodecConfig) -> None:
    """Raise ValueError unless `config` can encode with its `compensate` mode.

    Compensation chooses a level for a weight of one real layer tensor, so the page codec
    must see the layer tensors themselves: an identity spline trajectory (every layer kept)
    or a per-tensor codec, with quantile-curve pages or entropy-coded levels (DCT pages mix
    16 weights of different input channels into every coefficient, so there is no per-channel
    importance). `imatrix` weights the fitting of a page's curve, so it needs the first two;
    the levels of entropy-coded pages are one grid for the tensor, and they take `gptq`.
    """
    mode = config.compensate
    if mode not in COMPENSATION_MODES:
        raise ValueError(f"compensate must be one of {COMPENSATION_MODES}, got {mode!r}")
    if mode == "none":
        return
    if page_codec_of(config) not in COMPENSATED_PAGE_CODECS:
        raise ValueError(
            f"error compensation supports the {COMPENSATED_PAGE_CODECS} page codecs, "
            f"not {page_codec_of(config)!r}"
        )
    if mode == "imatrix" and page_codec_of(config) == "entropy_levels":
        raise ValueError("entropy_levels pages compensate with gptq only: imatrix weights the fitting of a page's curve")
    if config.codec == "hybrid" and not (
        config.trajectory_mode == "spline" and config.trajectory_ratio >= 1.0
    ):
        raise ValueError(
            "error compensation needs trajectory_mode='spline' with trajectory_ratio=1.0 "
            "(the basis tensors must be the layer tensors)"
        )


_ASSIGN_CHUNK = 1 << 20


class Quantizer:
    """The levels of one matrix's page codec, as `gptq_indices` asks for them.

    A weight lies in a page by its row-major index, and `page_ids`, `page_ids_for_column` and
    `page_ids_all` say which page. A subclass knows its codec's levels: `assign` gives the level
    nearest a value and `value` the level an index decodes to, both exactly as the codec stores
    and decodes them, so the error that is fed back is the error the archive will have.
    """

    rows: int
    cols: int
    page_size: int
    device: torch.device

    def page_ids(self, flat_index: torch.Tensor) -> torch.Tensor:
        """Page of each flat index (row * cols + column)."""
        return flat_index // self.page_size

    def page_ids_for_column(self, col: int) -> torch.Tensor:
        """Page of every row's weight in input channel `col`, shape (rows,)."""
        return (torch.arange(self.rows, device=self.device) * self.cols + col) // self.page_size

    def page_ids_all(self) -> torch.Tensor:
        """Page of every weight, shape (rows, cols)."""
        return self.page_ids(torch.arange(self.rows * self.cols, device=self.device)).reshape(self.rows, self.cols)


class PageQuantizer(Quantizer):
    """The per-page quantile curves of one matrix, fitted once, with level lookup on demand.

    The curves are exactly what the page codec would fit (`spline_quantile` or
    `quantile_curve`); compensation only decides which level each weight points at.
    """

    def __init__(self, weight: torch.Tensor, config: CodecConfig) -> None:
        if weight.ndim != 2:
            raise ValueError(f"PageQuantizer expects a 2D weight, got shape {tuple(weight.shape)}")
        if page_codec_of(config) not in CURVE_PAGE_CODECS:
            raise ValueError(f"PageQuantizer is for the {CURVE_PAGE_CODECS} page codecs, not {page_codec_of(config)!r}")
        w = weight.detach().float()
        self.device = w.device
        self.rows, self.cols = int(w.shape[0]), int(w.shape[1])
        pages, self.pad = pad_to_pages(w.reshape(-1), config.page_size)
        self.page_size = int(pages.shape[1])
        self.num_pages = int(pages.shape[0])
        self.bits = max(1, min(8, int(config.bits)))
        self.num_levels = 1 << self.bits
        u_grid = normalize_coords(self.num_levels, dtype=torch.float32)

        # The curves are stored as float16 knots or coefficients and evaluated at the level
        # coordinates, exactly as the decoder does, so these evaluations are the levels it yields.
        if page_codec_of(config) == "spline_quantile":
            x_knots, y_knots, _ = fit_spline_quantile_pages(
                pages, bits=self.bits, num_knots=config.num_knots, lloyd_iters=config.lloyd_iters
            )
            levels = pchip_eval(x_knots, y_knots.float(), u_grid)
            layout = config_curve_record_layout(config)
            if layout is not None and self.bits >= 3:
                # With a curve record configured, the encoder stores these knots as records
                # where recordable allows and assigns the weights against the knots the
                # records unpack to: the indices chosen here must point at those levels,
                # which are the ones the archive decodes to.
                bundle = curve_record_bundle(y_knots, layout)
                if bundle is not None:
                    _, _, unpacked = bundle
                    levels = record_curve_levels(x_knots, unpacked, self.bits)
        else:
            coeffs, _ = fit_quantile_curve_pages(
                pages, bits=self.bits, degree=config.degree, lloyd_iters=config.lloyd_iters
            )
            levels = chebyshev_eval_clenshaw(coeffs, u_grid)
        self.levels = levels.contiguous()  # (num_pages, num_levels) float32
        self.monotone = bool(torch.all(self.levels[:, 1:] >= self.levels[:, :-1]).item())

    def assign(self, values: torch.Tensor, page_ids: torch.Tensor) -> torch.Tensor:
        """Index of the nearest level of each value's page; `values` and `page_ids` share a shape.

        Works in chunks of at most `_ASSIGN_CHUNK` elements so a whole matrix never expands
        to (elements, levels).
        """
        v = values.reshape(-1).contiguous()
        pid = page_ids.reshape(-1)
        out = torch.empty(v.shape, dtype=torch.long, device=v.device)
        for start in range(0, v.numel(), _ASSIGN_CHUNK):
            stop = min(start + _ASSIGN_CHUNK, v.numel())
            lev = self.levels[pid[start:stop]]  # (chunk, num_levels)
            if self.monotone:
                mids = (0.5 * (lev[:, 1:] + lev[:, :-1])).contiguous()
                out[start:stop] = torch.searchsorted(mids, v[start:stop].unsqueeze(-1)).squeeze(-1)
            else:
                out[start:stop] = (lev - v[start:stop].unsqueeze(-1)).abs().argmin(dim=-1)
        return out.reshape(values.shape)

    def value(self, indices: torch.Tensor, page_ids: torch.Tensor) -> torch.Tensor:
        """Reconstruction level for each index."""
        return self.levels[page_ids].gather(-1, indices.unsqueeze(-1)).squeeze(-1)


class UniformQuantizer(Quantizer):
    """The entropy-coded levels of one matrix: a float16 scale a page and one uniform grid, as
    `entropy_levels` stores them.

    The grid is the one the codec fits for the tensor, from the same stored scales and the same
    values in units of them, so `assign` gives the cells the codec would store, and `value` the
    level the decoder gives a cell: its mean times the page's scale, one float32 multiply.
    """

    def __init__(self, weight: torch.Tensor, config: CodecConfig) -> None:
        if weight.ndim != 2:
            raise ValueError(f"UniformQuantizer expects a 2D weight, got shape {tuple(weight.shape)}")
        if page_codec_of(config) != "entropy_levels":
            raise ValueError(f"UniformQuantizer is for the entropy_levels page codec, not {page_codec_of(config)!r}")
        w = weight.detach().float()
        self.device = w.device
        self.rows, self.cols = int(w.shape[0]), int(w.shape[1])
        pages, self.pad = pad_to_pages(w.reshape(-1), config.page_size)
        self.page_size = int(pages.shape[1])
        self.num_pages = int(pages.shape[0])
        stored = np.zeros((self.num_pages, 1), dtype=np.float16)
        self.grid = LevelGrid(step=1.0, first=0, centroids=np.zeros(0, dtype=np.float32))
        if self.num_pages:
            stored = page_scales(pages.cpu().numpy())
            self.grid = fit_levels(unit_values(pages.cpu().numpy(), stored).reshape(-1), target_code_bits(config))
        self.scale = torch.from_numpy(stored.astype(np.float32).reshape(-1)).to(self.device)
        # What a weight is divided by to bring it into its page's units: the stored scale, or 1
        # for a page whose scale is 0, whose weights keep their own values as their units.
        self.divisor = torch.from_numpy(np.where(stored > 0, stored, 1).astype(np.float32).reshape(-1)).to(self.device)
        self.step, self.first = self.grid.step, self.grid.first
        self.centroids = torch.from_numpy(self.grid.centroids).to(self.device)  # (cells,) float32

    def assign(self, values: torch.Tensor, page_ids: torch.Tensor) -> torch.Tensor:
        """The cell of each value, counted from the lowest cell: floor(unit / step), held to the
        cells there are. `values` and `page_ids` share a shape.

        A value beyond the grid's ends, as the columns error feedback has moved can be, takes
        the cell at that end.
        """
        unit = values.reshape(-1) / self.divisor[page_ids.reshape(-1)]
        # held to a range an integer can hold before the conversion, not only to the cells after it
        cells = torch.floor((unit / self.step).clamp_(-1e12, 1e12)).to(torch.int64) - self.first
        return cells.clamp_(0, self.centroids.numel() - 1).reshape(values.shape)

    def value(self, indices: torch.Tensor, page_ids: torch.Tensor) -> torch.Tensor:
        """The level of each index for its weight's page: the cell's mean times the page's scale."""
        return (self.centroids[indices.reshape(-1)] * self.scale[page_ids.reshape(-1)]).reshape(indices.shape)


def make_quantizer(weight: torch.Tensor, config: CodecConfig) -> Quantizer:
    """The quantizer of the page codec that `config` encodes matrices with."""
    if page_codec_of(config) == "entropy_levels":
        return UniformQuantizer(weight, config)
    return PageQuantizer(weight, config)


@dataclass(frozen=True)
class GPTQResult:
    """Level indices chosen by error feedback, plus a few diagnostics."""

    indices: torch.Tensor  # (rows, cols) int64
    dead_columns: int
    damping: float
    output_error: float  # tr(dW H dW^T) of the compensated quantization error
    nearest_output_error: float  # the same for plain nearest rounding


def gptq_indices(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    quantizer: Quantizer,
    *,
    blocksize: int = 128,
    percdamp: float = 0.01,
    act_order: bool = False,
) -> GPTQResult:
    """Choose level indices for `weight` (rows, cols) by column-wise error feedback.

    Columns are quantized left to right (or by decreasing diag(H) with `act_order`); after a
    column is quantized its error, scaled by the Cholesky factor of H^-1, is subtracted from
    the columns still to come so that their rounding cancels it in the layer's output. The
    levels are the quantizer's, which are its codec's: `quantizer.value` of the indices
    returned is what an archive decodes to.
    """
    if weight.ndim != 2:
        raise ValueError("gptq_indices expects a 2D weight")
    w = weight.detach().float()
    rows, cols = w.shape
    H = hessian.detach().to(device=w.device, dtype=torch.float32).clone()
    if H.shape != (cols, cols):
        raise ValueError(f"hessian has shape {tuple(H.shape)}, expected ({cols}, {cols})")
    blocksize = max(1, int(blocksize))

    nearest = quantizer.assign(w, quantizer.page_ids_all())
    W = w.clone()
    dead = torch.diag(H) == 0
    n_dead = int(dead.sum().item())
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    perm = torch.argsort(torch.diag(H), descending=True) if act_order else torch.arange(cols, device=w.device)
    W = W[:, perm]
    H = H[perm][:, perm]
    damp = float(percdamp) * float(torch.mean(torch.diag(H)).item()) if percdamp > 0 else 0.0
    if damp > 0.0:
        H[torch.arange(cols), torch.arange(cols)] += damp
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)

    indices = torch.empty((rows, cols), dtype=torch.long, device=w.device)
    for start in range(0, cols, blocksize):
        stop = min(start + blocksize, cols)
        block = W[:, start:stop].clone()
        errs = torch.zeros_like(block)
        Hinv_block = Hinv[start:stop, start:stop]
        for i in range(stop - start):
            col = start + i
            page_ids = quantizer.page_ids_for_column(int(perm[col].item()))
            idx = quantizer.assign(block[:, i], page_ids)
            indices[:, perm[col]] = idx
            err = (block[:, i] - quantizer.value(idx, page_ids)) / Hinv_block[i, i]
            if i + 1 < stop - start:
                block[:, i + 1:] -= err.unsqueeze(1) @ Hinv_block[i, i + 1:].unsqueeze(0)
            errs[:, i] = err
        if stop < cols:
            W[:, stop:] -= errs @ Hinv[start:stop, stop:]

    page_ids = quantizer.page_ids_all()
    d_w = quantizer.value(indices, page_ids) - w
    d_near = quantizer.value(nearest, page_ids) - w
    return GPTQResult(
        indices=indices,
        dead_columns=n_dead,
        damping=damp,
        output_error=_output_error(d_w, hessian),
        nearest_output_error=_output_error(d_near, hessian),
    )


def _output_error(delta: torch.Tensor, hessian: torch.Tensor) -> float:
    """tr(dW H dW^T): the squared output error summed over rows, under input second moment H."""
    return float((delta @ hessian.to(delta.device).float()).mul(delta).sum().item())


def output_error(weight: torch.Tensor, recon: torch.Tensor, hessian: torch.Tensor) -> float:
    """Squared output error of replacing `weight` by `recon`, summed over output rows."""
    return _output_error(recon.detach().float() - weight.detach().float(), hessian)


# ---------------------------------------------------------------------------
# Calibration: input second moments of every linear layer
# ---------------------------------------------------------------------------

def linear_name_of_tensor(tensor_name: str) -> str:
    """`model.layers.3.mlp.up_proj.weight` -> `model.layers.3.mlp.up_proj`."""
    return re.sub(r"\.weight$", "", tensor_name)


def _layer_index(name: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def make_layer_filter(layers: set[int] | None) -> Callable[[str], bool]:
    """Return a predicate on module names that keeps the given decoder layer indices (all if None)."""
    if layers is None:
        return lambda _name: True
    return lambda name: _layer_index(name) in layers


def _run_calibration_batch(model: nn.Module, batch: torch.Tensor) -> None:
    """Run one token batch through the model; only the hooks matter, so the outputs are dropped.

    A causal LM is asked for neither its cache nor the full logits; a plain module that takes
    its input positionally (as in the tests) is called that way.
    """
    try:
        model(input_ids=batch, use_cache=False, logits_to_keep=1)
    except TypeError:  # no logits_to_keep argument, or not a causal LM
        try:
            model(input_ids=batch, use_cache=False)
        except TypeError:
            model(batch)


@torch.no_grad()
def collect_input_hessians(
    model: nn.Module,
    batches: list[torch.Tensor],
    *,
    layer_filter: Callable[[str], bool] | None = None,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, torch.Tensor]:
    """Return H = sum over calibration tokens of x x^T (in_features x in_features, float32)
    for every `nn.Linear` whose module name passes `layer_filter`.

    One forward pass per batch over the full-precision model; the hooks only accumulate.
    Only the last token's logits are computed (the hooks fire regardless), which keeps the
    vocabulary-sized output out of memory.
    """
    targets: dict[str, torch.Tensor] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(name: str):
        def hook(module: nn.Linear, args: tuple, kwargs: dict) -> None:
            x = args[0] if args else (kwargs.get("input", kwargs.get("hidden_states")))
            if x is None:
                return
            x = x.reshape(-1, module.in_features).float()
            targets[name].addmm_(x.transpose(0, 1), x)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and (layer_filter is None or layer_filter(name)):
            targets[name] = torch.zeros(module.in_features, module.in_features, dtype=torch.float32)
            hooks.append(module.register_forward_pre_hook(make_hook(name), with_kwargs=True))
    try:
        for i, batch in enumerate(batches):
            _run_calibration_batch(model, batch.to(next(model.parameters()).device))
            if progress_cb is not None:
                progress_cb("calibration", i + 1, len(batches))
    finally:
        for handle in hooks:
            handle.remove()
    return targets


def calibration_batches_from_texts(tokenizer, texts: list[str], *, count: int, length: int, seed: int = 0) -> list[torch.Tensor]:
    """Pick `count` whole blocks of `length` tokens at random from the concatenated texts.

    Blocks do not overlap, so no token is counted twice in the input statistics.
    """
    if count <= 0 or length <= 0:
        raise ValueError("calibration needs a positive sequence count and length")
    ids = tokenizer("\n\n".join(texts), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    num_blocks = ids.numel() // length
    if num_blocks < 1:
        raise ValueError(f"calibration text has {ids.numel()} tokens, need at least {length}")
    rng = random.Random(seed)
    blocks = sorted(rng.sample(range(num_blocks), min(count, num_blocks)))
    return [ids[b * length:(b + 1) * length].unsqueeze(0).clone() for b in blocks]


def default_calibration_text() -> str:
    """WikiText-103 validation split, joined; disjoint from the evaluation passages.

    Requires the `datasets` package and network access on first use.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "default calibration text needs the `datasets` package; pass calibration texts instead"
        ) from exc
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    return "\n\n".join(t for t in ds["text"] if t.strip())


class HessianStore:
    """Input second moments per linear layer, either in memory or cached on disk.

    Large models cannot hold every H at once (a 27648-wide layer needs 3 GB), so they are
    collected a few decoder layers per forward pass and written to `cache_dir`; encoding then
    loads each one when its turn comes and deletes the file afterwards. A directory that still
    holds statistics from an earlier encode (see `keep_hessians`) is picked up where it left
    off: only the missing layers are measured again.
    """

    def __init__(self, cache_dir: str | os.PathLike[str] | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.memory: dict[str, torch.Tensor] = {}
        self.on_disk: set[str] = set()

    def _path(self, name: str) -> Path:
        return self.cache_dir / f"{name.replace('.', '__')}.pt"

    def adopt_cached(self, names: Iterable[str]) -> int:
        """Register the layers whose statistics an earlier encode left in the cache directory."""
        if self.cache_dir is None:
            return 0
        found = {name for name in names if self._path(name).is_file()}
        self.on_disk |= found
        return len(found)

    def put(self, name: str, hessian: torch.Tensor) -> None:
        if self.cache_dir is None:
            self.memory[name] = hessian
            return
        torch.save(hessian, self._path(name))
        self.on_disk.add(name)

    def __contains__(self, name: str) -> bool:
        return name in self.memory or name in self.on_disk

    def get(self, name: str) -> torch.Tensor:
        if name in self.memory:
            return self.memory[name]
        return torch.load(self._path(name), weights_only=True)

    def drop(self, name: str) -> None:
        self.memory.pop(name, None)
        if name in self.on_disk:
            self._path(name).unlink(missing_ok=True)
            self.on_disk.discard(name)

    def clear(self) -> None:
        for name in list(self.memory) + list(self.on_disk):
            self.drop(name)


def chunk_layers(layer_indices: list[int], per_pass: int) -> list[list[int]]:
    """Split decoder layer indices into consecutive chunks for multi-pass collection."""
    if per_pass <= 0:
        return [layer_indices]
    ordered = sorted(layer_indices)
    return [ordered[i:i + per_pass] for i in range(0, len(ordered), per_pass)]


def collect_hessian_store(
    source_path: str | os.PathLike[str],
    batches: list[torch.Tensor],
    *,
    tensor_names: list[str],
    cache_dir: str | os.PathLike[str] | None = None,
    layers_per_pass: int = 0,
    dtype: torch.dtype = torch.float32,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> HessianStore:
    """Run the source model over the calibration batches and return H for every linear that
    has a weight among `tensor_names`. Tensors that are not a Linear's weight (embeddings)
    get no entry; statistics already in `cache_dir` are reused rather than measured again."""
    from transformers import AutoModelForCausalLM

    wanted = {linear_name_of_tensor(n) for n in tensor_names}
    store = HessianStore(cache_dir)
    have = store.adopt_cached(wanted)
    missing = wanted - store.on_disk
    if progress_cb is not None:
        progress_cb(f"hessians: {have} cached, measuring {len(missing)}", 0, len(missing))
    if missing:
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(str(source_path), dtype=dtype).eval()
        try:
            layer_ids = sorted({idx for idx in (_layer_index(n) for n in missing) if idx is not None})
            for chunk in chunk_layers(layer_ids, layers_per_pass):
                in_chunk = set(chunk)
                keep = {n for n in missing if _layer_index(n) in in_chunk} if layers_per_pass > 0 else missing
                partial = collect_input_hessians(model, batches, layer_filter=lambda n: n in keep, progress_cb=progress_cb)
                for name, hessian in partial.items():
                    store.put(name, hessian)
                del partial
                if progress_cb is not None:
                    progress_cb("hessians", len(store.memory) + len(store.on_disk), len(wanted))
        finally:
            del model
        if progress_cb is not None:
            progress_cb(f"hessians done in {time.perf_counter() - t0:.0f}s", 1, 1)
    return store


class Compensator:
    """Hands the encoder compensated level indices (or fitting weights) for each tensor.

    Each tensor is handled once, so a Hessian cached on disk is deleted right after use:
    a large model never holds more than one H at a time while it is being encoded.
    """

    def __init__(self, config: CodecConfig, store: HessianStore, *, drop_after_use: bool = True) -> None:
        check_compensation_config(config)
        self.config = config
        self.store = store
        self.drop_after_use = drop_after_use
        self.used: list[str] = []
        self.skipped: list[str] = []
        self.results: dict[str, GPTQResult] = {}

    def _hessian(self, tensor_name: str) -> torch.Tensor | None:
        """The layer's H, or None (recorded as skipped) when there is no calibration data for it."""
        name = linear_name_of_tensor(tensor_name)
        if name not in self.store:
            self.skipped.append(tensor_name)
            return None
        hessian = self.store.get(name)
        if self.drop_after_use and name in self.store.on_disk:
            self.store.drop(name)
        return hessian

    def column_weights(self, hessian: torch.Tensor) -> torch.Tensor:
        """Per-input-channel importance: diag(H) normalized to mean 1."""
        diag = torch.diagonal(hessian).clone().to(torch.float32)
        return diag / diag.mean().clamp_min(1e-20)

    def page_kwargs(self, tensor_name: str, weight: torch.Tensor, config: CodecConfig | None = None) -> dict:
        """Keyword arguments for the page codec of `weight` under the configured mode.

        `config` overrides the width for this tensor (mixed precision); the levels are then
        that width's.
        """
        if weight.ndim != 2:
            return {}
        hessian = self._hessian(tensor_name)
        if hessian is None:
            return {}
        if self.config.compensate == "imatrix":
            self.used.append(tensor_name)
            return {"column_weights": self.column_weights(hessian)}
        quantizer = make_quantizer(weight, config or self.config)
        result = gptq_indices(
            weight, hessian, quantizer,
            blocksize=self.config.gptq_blocksize, percdamp=self.config.gptq_damp, act_order=self.config.gptq_act_order,
        )
        self.results[tensor_name] = result
        self.used.append(tensor_name)
        kwargs: dict = {"indices": result.indices}
        if isinstance(quantizer, UniformQuantizer):
            kwargs["grid"] = quantizer.grid  # the levels the cells were chosen against are the ones the archive stores
        return kwargs

    def trajectory_kwargs(
        self,
        member_names: Sequence[str],
        tensors: Sequence[torch.Tensor],
        sub_configs: Sequence[CodecConfig] | None = None,
    ) -> Callable[[int], dict]:
        """`sub_kwargs(k)` for an identity trajectory: the page-codec arguments of layer k."""
        names, members, configs = tuple(member_names), tuple(tensors), tuple(sub_configs or ())
        return lambda k: self.page_kwargs(names[k], members[k], configs[k] if configs else None)

    def summary(self) -> dict[str, Any]:
        """What was compensated and how much output error it removed, for the archive manifest."""
        out: dict[str, Any] = {
            "mode": self.config.compensate,
            "compensated_tensors": len(self.used),
            "skipped_tensors": len(self.skipped),
        }
        if self.results:
            out.update(summarize(self.results))
            out["act_order"] = bool(self.config.gptq_act_order)
            out["blocksize"] = int(self.config.gptq_blocksize)
            out["damp"] = float(self.config.gptq_damp)
        return out


def summarize(results: dict[str, GPTQResult]) -> dict[str, float | int | None]:
    """Aggregate the output-error diagnostics over every compensated tensor.

    `output_error_vs_nearest` is tr(dW H dW^T) after compensation divided by the same for
    nearest rounding (below 1 is better); non-finite values become None for JSON manifests.
    """
    if not results:
        return {}
    out = sum(r.output_error for r in results.values())
    near = sum(r.nearest_output_error for r in results.values())
    ratio = out / near if near > 0 and math.isfinite(out) else float("nan")
    db = 10.0 * math.log10(near / out) if out > 0 and math.isfinite(ratio) else float("nan")
    return {
        "compensated_tensors": len(results),
        "dead_columns": int(sum(r.dead_columns for r in results.values())),
        "output_error_vs_nearest": ratio if math.isfinite(ratio) else None,
        "output_error_db": db if math.isfinite(db) else None,
    }
