"""Pure-Python GGUF v3 writer, reference-faithful GGML quantizers, and .waeq -> GGUF exporter.

Writes single-file GGUF v3 little-endian archives without external GGUF dependencies:
  - Vectorized quantizers matching ggml/src/ggml-quants.c for F32, F16, BF16, Q8_0,
    Q4_0, Q4_1, and IQ4_NL (including the 16-trial weighted least-squares scale search
    used by llama.cpp's quantize_iq4_nl).
  - Streaming tensor serialization: header, KV metadata, and tensor index are precomputed
    from tensor shapes and written up front, then tensors are decoded/quantized one
    trajectory or tensor at a time to keep peak memory bounded.
  - Note: single-file output only (split multi-shard GGUF output is not implemented).
"""
from __future__ import annotations

import os
import re
import struct
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from waeq.codecs import decode_tensor, decode_trajectory_all
from waeq.container import WaeqReader
from waeq.gguf import (
    GGML_QUANT_SIZES,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    KVALUES_IQ4NL,
    SPLIT_HALF_ROPE_ARCHS,
    GGMLType,
    GGUFValueType,
    GgufKV,
    GgufReader,
    LlamaFileType,
    align_up,
    gguf_to_hf_name,
    hf_to_gguf_name,
    permute_qk_rows,
    permuted_projection,
    tensor_nbytes,
)

WRITABLE_GGML_TYPES: dict[str, GGMLType] = {
    "F32": GGMLType.F32,
    "F16": GGMLType.F16,
    "BF16": GGMLType.BF16,
    "Q8_0": GGMLType.Q8_0,
    "Q4_0": GGMLType.Q4_0,
    "Q4_1": GGMLType.Q4_1,
    "IQ4_NL": GGMLType.IQ4_NL,
}

_GGML_TO_FILE_TYPE: dict[GGMLType, LlamaFileType] = {
    GGMLType.F32: LlamaFileType.ALL_F32,
    GGMLType.F16: LlamaFileType.MOSTLY_F16,
    GGMLType.BF16: LlamaFileType.MOSTLY_BF16,
    GGMLType.Q8_0: LlamaFileType.MOSTLY_Q8_0,
    GGMLType.Q4_0: LlamaFileType.MOSTLY_Q4_0,
    GGMLType.Q4_1: LlamaFileType.MOSTLY_Q4_1,
    GGMLType.IQ4_NL: LlamaFileType.MOSTLY_IQ4_NL,
}

_SCALAR_PACK_FMT: dict[GGUFValueType, str] = {
    GGUFValueType.UINT8: "<B",
    GGUFValueType.INT8: "<b",
    GGUFValueType.UINT16: "<H",
    GGUFValueType.INT16: "<h",
    GGUFValueType.UINT32: "<I",
    GGUFValueType.INT32: "<i",
    GGUFValueType.FLOAT32: "<f",
    GGUFValueType.BOOL: "<?",
    GGUFValueType.UINT64: "<Q",
    GGUFValueType.INT64: "<q",
    GGUFValueType.FLOAT64: "<d",
}

_SCALAR_ARRAY_DTYPE: dict[GGUFValueType, str] = {
    GGUFValueType.UINT8: "u1",
    GGUFValueType.INT8: "i1",
    GGUFValueType.UINT16: "<u2",
    GGUFValueType.INT16: "<i2",
    GGUFValueType.UINT32: "<u4",
    GGUFValueType.INT32: "<i4",
    GGUFValueType.FLOAT32: "<f4",
    GGUFValueType.BOOL: "?",
    GGUFValueType.UINT64: "<u8",
    GGUFValueType.INT64: "<i8",
    GGUFValueType.FLOAT64: "<f8",
}

_SPLIT_KV_KEYS = frozenset({"split.no", "split.count", "split.tensors.count"})

_IQ4NL_FVAL = KVALUES_IQ4NL.astype(np.float32)
_IQ4NL_MID = 0.5 * (_IQ4NL_FVAL[:-1] + _IQ4NL_FVAL[1:])
_IQ4NL_FVAL_T = torch.from_numpy(_IQ4NL_FVAL.copy())
_IQ4NL_MID_T = torch.from_numpy(_IQ4NL_MID.copy())
_GROUP_MAX_EPS = 1e-15


def parse_ggml_type(name: str) -> GGMLType:
    """Parse a writable GGML type name (case-insensitive) into GGMLType."""
    key = name.strip().upper()
    if key not in WRITABLE_GGML_TYPES:
        raise ValueError(
            f"Unsupported export GGML type {name!r}; supported: {', '.join(WRITABLE_GGML_TYPES)}"
        )
    return WRITABLE_GGML_TYPES[key]


def parse_type_per_rules(specs: Iterable[str]) -> list[tuple[re.Pattern[str], GGMLType]]:
    """Parse `--type-per REGEX=TYPE` CLI specifications into compiled (pattern, GGMLType) rules."""
    rules: list[tuple[re.Pattern[str], GGMLType]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --type-per rule {spec!r}; expected REGEX=TYPE")
        pattern_str, type_str = spec.rsplit("=", 1)
        rules.append((re.compile(pattern_str), parse_ggml_type(type_str)))
    return rules


# ---------------------------------------------------------------------------
# Reference-faithful vectorized GGML quantizers (float32 -> raw bytes)
# ---------------------------------------------------------------------------


def _to_f32_contiguous(tensor: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        return np.ascontiguousarray(tensor.detach().to(device="cpu", dtype=torch.float32).numpy())
    return np.ascontiguousarray(tensor, dtype=np.float32)


def _quantize_bf16(arr: np.ndarray) -> bytes:
    """IEEE-754 round-to-nearest-even float32 -> bfloat16."""
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    if np.any(is_nan):
        bf16 = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2"), bf16)
    return bf16.tobytes()


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize float32 array to GGML Q8_0 (matches quantize_row_q8_0_ref)."""
    blocks = arr.reshape(-1, 32)
    nb = blocks.shape[0]
    amax = np.max(np.abs(blocks), axis=1)
    d = amax / np.float32(127.0)
    inv_d = np.where(d != 0.0, np.float32(1.0) / np.where(d != 0.0, d, np.float32(1.0)), np.float32(0.0))

    scaled = blocks * inv_d[:, None]
    # Match C roundf (half away from zero)
    qs = np.clip(np.trunc(scaled + np.where(scaled >= 0.0, np.float32(0.5), np.float32(-0.5))), -127, 127).astype(
        np.int8
    )

    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, 0:2] = d.astype("<f2").view(np.uint8).reshape(nb, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def _quantize_q4_0(arr: np.ndarray) -> bytes:
    """Quantize float32 array to GGML Q4_0 (matches quantize_row_q4_0_ref)."""
    blocks = arr.reshape(-1, 32)
    nb = blocks.shape[0]
    abs_blocks = np.abs(blocks)
    idx_max = np.argmax(abs_blocks, axis=1)
    max_val = blocks[np.arange(nb), idx_max]

    d = max_val / np.float32(-8.0)
    inv_d = np.where(d != 0.0, np.float32(1.0) / np.where(d != 0.0, d, np.float32(1.0)), np.float32(0.0))

    scaled = blocks * inv_d[:, None] + np.float32(8.5)
    q = np.clip(np.trunc(scaled).astype(np.int32), 0, 15).astype(np.uint8)
    qs = q[:, 0:16] | (q[:, 16:32] << np.uint8(4))

    out = np.empty((nb, 18), dtype=np.uint8)
    out[:, 0:2] = d.astype("<f2").view(np.uint8).reshape(nb, 2)
    out[:, 2:18] = qs
    return out.tobytes()


def _quantize_q4_1(arr: np.ndarray) -> bytes:
    """Quantize float32 array to GGML Q4_1 (matches quantize_row_q4_1_ref)."""
    blocks = arr.reshape(-1, 32)
    nb = blocks.shape[0]
    vmin = np.min(blocks, axis=1)
    vmax = np.max(blocks, axis=1)

    d = (vmax - vmin) / np.float32(15.0)
    inv_d = np.where(d != 0.0, np.float32(1.0) / np.where(d != 0.0, d, np.float32(1.0)), np.float32(0.0))

    scaled = (blocks - vmin[:, None]) * inv_d[:, None] + np.float32(0.5)
    q = np.clip(np.floor(scaled).astype(np.int32), 0, 15).astype(np.uint8)
    qs = q[:, 0:16] | (q[:, 16:32] << np.uint8(4))

    out = np.empty((nb, 20), dtype=np.uint8)
    out[:, 0:2] = d.astype("<f2").view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = vmin.astype("<f2").view(np.uint8).reshape(nb, 2)
    out[:, 4:20] = qs
    return out.tobytes()


def _quantize_iq4_nl(arr: np.ndarray, *, ntry: int = 7, chunk_blocks: int = 65536) -> bytes:
    """Quantize float32 array to GGML IQ4_NL (matches llama.cpp quantize_iq4_nl).

    Uses the same x^2-weighted least-squares scale search over (2*ntry + 2) trial
    scales (covering both signs for the asymmetric kvalues_iq4nl codebook) as
    ggml/src/ggml-quants.c::quantize_row_iq4_nl_impl.
    """
    blocks_np = arr.reshape(-1, 32)
    nb = blocks_np.shape[0]
    out = np.empty((nb, 18), dtype=np.uint8)
    val0 = float(KVALUES_IQ4NL[0])  # -127.0
    trial_nums = [-val0] + [float(t - 1 - ntry) + val0 for t in range(1, 2 * ntry + 2)]

    with torch.no_grad():
        for start in range(0, nb, chunk_blocks):
            end = min(nb, start + chunk_blocks)
            xb = torch.from_numpy(blocks_np[start:end])  # (c, 32) float32
            c = xb.shape[0]
            abs_xb = xb.abs()
            amax, idx_max = abs_xb.max(dim=1)
            max_val = xb.gather(1, idx_max.unsqueeze(1)).squeeze(1)
            active = amax >= _GROUP_MAX_EPS
            safe_max = torch.where(active, max_val, torch.ones_like(max_val))

            weight = xb * xb
            wx = weight * xb

            best_d = torch.zeros(c, dtype=torch.float32)
            best_score = torch.full((c,), -1.0, dtype=torch.float32)

            for t_idx, num in enumerate(trial_nums):
                idt = torch.where(active, num / safe_max, torch.zeros_like(safe_max))
                l_idx = torch.bucketize(xb * idt.unsqueeze(1), _IQ4NL_MID_T, right=True)
                q = _IQ4NL_FVAL_T[l_idx]
                sqx = (wx * q).sum(dim=1)
                sq2 = (weight * q * q).sum(dim=1)
                valid = active & (sq2 > 0.0)
                if t_idx == 0:
                    d_t = torch.where(valid, sqx / torch.where(valid, sq2, torch.ones_like(sq2)), torch.zeros_like(sqx))
                    best_d = d_t
                    best_score = d_t * sqx
                else:
                    better = valid & ((sqx * sqx) > (best_score * sq2))
                    if better.any():
                        d_t = sqx / torch.where(valid, sq2, torch.ones_like(sq2))
                        best_d = torch.where(better, d_t, best_d)
                        best_score = torch.where(better, d_t * sqx, best_score)

            nonzero = active & (best_d != 0.0)
            inv_d = torch.where(nonzero, 1.0 / torch.where(nonzero, best_d, torch.ones_like(best_d)), torch.zeros_like(best_d))
            final_l = torch.bucketize(xb * inv_d.unsqueeze(1), _IQ4NL_MID_T, right=True).to(torch.uint8)
            final_l = torch.where(nonzero.unsqueeze(1), final_l, torch.zeros_like(final_l))
            qs = (final_l[:, 0:16] | (final_l[:, 16:32] << 4)).numpy()

            d_np = torch.where(nonzero, best_d, torch.zeros_like(best_d)).numpy().astype("<f2")
            out[start:end, 0:2] = d_np.view(np.uint8).reshape(c, 2)
            out[start:end, 2:18] = qs

    return out.tobytes()


def quantize_tensor(tensor: np.ndarray | torch.Tensor, ggml_type: GGMLType | str) -> bytes:
    """Quantize a numpy array or torch tensor to raw GGML bytes.

    Rejects shapes whose fastest dimension (shape[-1]) is not divisible by the
    requested quantization type's block size.
    """
    gtype = parse_ggml_type(ggml_type) if isinstance(ggml_type, str) else GGMLType(ggml_type)
    arr = _to_f32_contiguous(tensor)
    shape = tuple(int(d) for d in arr.shape)
    expected_bytes = tensor_nbytes(shape, gtype)
    if arr.size == 0:
        return b""

    if gtype == GGMLType.F32:
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    elif gtype == GGMLType.F16:
        raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
    elif gtype == GGMLType.BF16:
        raw = _quantize_bf16(arr)
    elif gtype == GGMLType.Q8_0:
        raw = _quantize_q8_0(arr)
    elif gtype == GGMLType.Q4_0:
        raw = _quantize_q4_0(arr)
    elif gtype == GGMLType.Q4_1:
        raw = _quantize_q4_1(arr)
    elif gtype == GGMLType.IQ4_NL:
        raw = _quantize_iq4_nl(arr)
    else:
        raise NotImplementedError(f"Quantization is not implemented for GGMLType.{gtype.name}")

    if len(raw) != expected_bytes:
        raise RuntimeError(
            f"Internal quantizer byte-count mismatch for {gtype.name} shape {shape}: "
            f"expected {expected_bytes}, produced {len(raw)}"
        )
    return raw


# ---------------------------------------------------------------------------
# GGUF v3 binary serializer
# ---------------------------------------------------------------------------


def _pack_string(text: str | bytes) -> bytes:
    raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_value(val: Any, vtype: GGUFValueType, array_type: GGUFValueType | None = None) -> bytes:
    if vtype == GGUFValueType.STRING:
        return _pack_string(val)
    fmt = _SCALAR_PACK_FMT.get(vtype)
    if fmt is not None:
        return struct.pack(fmt, val)
    if vtype == GGUFValueType.ARRAY:
        if array_type is None:
            if not val:
                raise ValueError("array_type must be specified for an empty GGUF array")
            array_type = _infer_value_type(val[0])
        header = struct.pack("<IQ", int(array_type), len(val))
        if not val:
            return header
        if array_type in _SCALAR_ARRAY_DTYPE:
            arr = np.asarray(val, dtype=_SCALAR_ARRAY_DTYPE[array_type])
            return header + arr.tobytes()
        if array_type == GGUFValueType.STRING:
            parts = [header]
            for item in val:
                parts.append(_pack_string(item))
            return b"".join(parts)
        parts = [header]
        for item in val:
            parts.append(_pack_kv_value(item, array_type))
        return b"".join(parts)
    raise ValueError(f"Unsupported GGUFValueType for packing: {vtype!r}")


def _infer_value_type(val: Any) -> GGUFValueType:
    if isinstance(val, bool):
        return GGUFValueType.BOOL
    if isinstance(val, int):
        if 0 <= val <= 0xFFFFFFFF:
            return GGUFValueType.UINT32
        if -0x80000000 <= val <= 0x7FFFFFFF:
            return GGUFValueType.INT32
        return GGUFValueType.INT64
    if isinstance(val, float):
        return GGUFValueType.FLOAT32
    if isinstance(val, (str, bytes)):
        return GGUFValueType.STRING
    if isinstance(val, (list, tuple)):
        return GGUFValueType.ARRAY
    raise ValueError(f"Cannot infer GGUFValueType for value of type {type(val).__name__}")


@dataclass(frozen=True)
class PlannedTensor:
    """Precomputed header entry for streaming GGUF tensor writes."""

    gguf_name: str
    torch_shape: tuple[int, ...]
    ggml_type: GGMLType
    n_bytes: int
    offset: int


class GgufWriter:
    """GGUF v3 little-endian writer supporting both buffered and streaming writes."""

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid alignment {alignment}: must be a positive power of two")
        self.alignment = int(alignment)
        self._kvs: dict[str, GgufKV] = {}
        self._buffered_tensors: list[tuple[str, tuple[int, ...], GGMLType, bytes]] = []

    def add_kv(
        self,
        key: str,
        value: Any,
        value_type: GGUFValueType | None = None,
        *,
        array_type: GGUFValueType | None = None,
    ) -> None:
        """Add or replace a typed KV metadata entry."""
        vtype = _infer_value_type(value) if value_type is None else GGUFValueType(value_type)
        atype = GGUFValueType(array_type) if array_type is not None else None
        if vtype == GGUFValueType.ARRAY and atype is None and len(value) > 0:
            atype = _infer_value_type(value[0])
        self._kvs[key] = GgufKV(key=key, value_type=vtype, value=value, array_type=atype)

    def remove_kv(self, key: str) -> None:
        self._kvs.pop(key, None)

    def copy_kv_from(
        self,
        reader: GgufReader,
        *,
        drop_keys: Iterable[str] = _SPLIT_KV_KEYS,
    ) -> None:
        """Copy all KV metadata entries from a reference GgufReader preserving exact GGUF types."""
        dropped = set(drop_keys)
        for key, kv in reader.kv_entries.items():
            if key in dropped:
                continue
            self._kvs[key] = kv
        if "general.alignment" in self._kvs:
            self.alignment = int(self._kvs["general.alignment"].value)

    def add_tensor(
        self,
        gguf_name: str,
        tensor: np.ndarray | torch.Tensor,
        ggml_type: GGMLType | str,
    ) -> None:
        """Quantize and buffer a tensor for writing via `write(path)`."""
        gtype = parse_ggml_type(ggml_type) if isinstance(ggml_type, str) else GGMLType(ggml_type)
        arr = _to_f32_contiguous(tensor)
        shape = tuple(int(d) for d in arr.shape)
        raw = quantize_tensor(arr, gtype)
        self._buffered_tensors.append((gguf_name, shape, gtype, raw))

    def _serialize_header_and_index(self, planned: list[PlannedTensor]) -> bytes:
        parts: list[bytes] = [
            GGUF_MAGIC,
            struct.pack("<IQQ", GGUF_VERSION, len(planned), len(self._kvs)),
        ]
        for key, kv in self._kvs.items():
            parts.append(_pack_string(key))
            parts.append(struct.pack("<I", int(kv.value_type)))
            parts.append(_pack_kv_value(kv.value, kv.value_type, kv.array_type))

        for pt in planned:
            gguf_dims = tuple(reversed(pt.torch_shape))
            parts.append(_pack_string(pt.gguf_name))
            parts.append(struct.pack("<I", len(gguf_dims)))
            if gguf_dims:
                parts.append(struct.pack(f"<{len(gguf_dims)}Q", *gguf_dims))
            parts.append(struct.pack("<IQ", int(pt.ggml_type), pt.offset))

        header_bytes = b"".join(parts)
        pad_len = align_up(len(header_bytes), self.alignment) - len(header_bytes)
        if pad_len:
            header_bytes += b"\x00" * pad_len
        return header_bytes

    def plan_tensors(
        self,
        specs: Iterable[tuple[str, tuple[int, ...], GGMLType]],
    ) -> list[PlannedTensor]:
        """Validate tensor shapes/types and compute aligned data-section offsets."""
        planned: list[PlannedTensor] = []
        seen: set[str] = set()
        offset = 0
        for gguf_name, torch_shape, gtype in specs:
            if gguf_name in seen:
                raise ValueError(f"Duplicate GGUF tensor name in export plan: {gguf_name!r}")
            seen.add(gguf_name)
            n_bytes = tensor_nbytes(torch_shape, gtype)
            planned.append(
                PlannedTensor(
                    gguf_name=gguf_name,
                    torch_shape=torch_shape,
                    ggml_type=gtype,
                    n_bytes=n_bytes,
                    offset=offset,
                )
            )
            offset += align_up(n_bytes, self.alignment)
        return planned

    def write(self, output_path: str | os.PathLike[str]) -> int:
        """Write buffered KV entries and tensors to output_path. Returns total file bytes."""
        planned = self.plan_tensors(
            (name, shape, gtype) for name, shape, gtype, _ in self._buffered_tensors
        )
        raw_iter = ((name, raw) for name, _, _, raw in self._buffered_tensors)
        return self.write_streaming(output_path, planned, raw_iter)

    def write_streaming(
        self,
        output_path: str | os.PathLike[str],
        planned: list[PlannedTensor],
        tensor_bytes_iter: Iterable[tuple[str, bytes]],
    ) -> int:
        """Write header + KV + tensor index, then stream pre-encoded tensor bytes to disk."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        header = self._serialize_header_and_index(planned)
        data_start = len(header)

        with out_path.open("wb") as f:
            f.write(header)
            written_count = 0
            for expected, (name, raw) in zip(planned, tensor_bytes_iter):
                if name != expected.gguf_name:
                    raise ValueError(
                        f"Streaming tensor order mismatch: expected {expected.gguf_name!r}, got {name!r}"
                    )
                if len(raw) != expected.n_bytes:
                    raise ValueError(
                        f"Tensor {name!r} byte length mismatch: expected {expected.n_bytes}, got {len(raw)}"
                    )
                cur_rel = f.tell() - data_start
                if cur_rel != expected.offset:
                    raise RuntimeError(
                        f"Internal offset mismatch for {name!r}: file at {cur_rel}, planned {expected.offset}"
                    )
                f.write(raw)
                pad_len = align_up(len(raw), self.alignment) - len(raw)
                if pad_len:
                    f.write(b"\x00" * pad_len)
                written_count += 1
            if written_count != len(planned):
                raise ValueError(
                    f"Streaming iterator yielded {written_count} tensors, expected {len(planned)}"
                )
            return f.tell()


def write_gguf_from_tensors(
    output_path: str | os.PathLike[str],
    tensors: Mapping[str, np.ndarray | torch.Tensor],
    kv_entries: Iterable[GgufKV],
    *,
    default_type: GGMLType | str = GGMLType.F16,
    type_overrides: Mapping[str, GGMLType | str] | None = None,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> int:
    """Convenience helper to write a GGUF v3 file from an in-memory tensor mapping."""
    writer = GgufWriter(alignment=alignment)
    for kv in kv_entries:
        writer.add_kv(kv.key, kv.value, kv.value_type, array_type=kv.array_type)
    default_gtype = parse_ggml_type(default_type) if isinstance(default_type, str) else GGMLType(default_type)
    overrides = type_overrides or {}
    for name, tensor in tensors.items():
        if name in overrides:
            t_type = overrides[name]
        elif len(tuple(tensor.shape)) <= 1:
            t_type = GGMLType.F32
        else:
            t_type = default_gtype
        writer.add_tensor(name, tensor, t_type)
    return writer.write(output_path)


# ---------------------------------------------------------------------------
# .waeq -> GGUF exporter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportReport:
    """Summary returned by export_waeq_to_gguf."""

    output_path: str
    tensor_count: int
    total_params: int
    file_bytes: int
    type_counts: dict[str, int]
    elapsed_sec: float


def _select_export_type(
    gguf_name: str,
    hf_name: str,
    shape: tuple[int, ...],
    default_type: GGMLType,
    type_per_rules: list[tuple[re.Pattern[str], GGMLType]],
) -> GGMLType:
    for pat, gtype in type_per_rules:
        if pat.search(gguf_name) or pat.search(hf_name):
            return gtype
    if len(shape) <= 1:
        return GGMLType.F32
    return default_type


def export_waeq_to_gguf(
    archive_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    like_path: str | os.PathLike[str],
    tensor_type: GGMLType | str = GGMLType.Q8_0,
    type_per: Iterable[str] = (),
    device: torch.device | str = "cpu",
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> ExportReport:
    """Decode every tensor in a .waeq archive and write a single-file GGUF v3 model.

    Non-tensor KV metadata (architecture, hyperparameters, tokenizer) is copied verbatim
    from `like_path` (a reference GGUF of the same architecture), updating `general.file_type`
    and `general.quantization_version` to match the exported tensor quantization.

    Single-file output only (multi-shard GGUF splitting is not implemented).
    """
    t0 = time.perf_counter()
    default_gtype = parse_ggml_type(tensor_type) if isinstance(tensor_type, str) else GGMLType(tensor_type)
    rules = parse_type_per_rules(type_per)

    with GgufReader(like_path) as ref_reader, WaeqReader(archive_path) as waeq_reader:
        arch = ref_reader.architecture
        writer = GgufWriter(alignment=ref_reader.alignment)
        writer.copy_kv_from(ref_reader)

        # Build a reference-guided HF -> GGUF name map so architecture-specific names
        # (e.g. post_attention_norm vs ffn_norm) match the reference GGUF exactly.
        ref_hf_to_gguf: dict[str, str] = {}
        for gname in ref_reader.tensors:
            mapped_hf = gguf_to_hf_name(gname, arch=arch)
            ref_hf_to_gguf.setdefault(mapped_hf, gname)

        def _resolve_gguf_name(hf_name: str) -> str:
            if hf_name in ref_reader.tensors:
                return hf_name
            if hf_name in ref_hf_to_gguf:
                return ref_hf_to_gguf[hf_name]
            return hf_to_gguf_name(hf_name, arch=arch)

        # Plan all tensors in archive entry order so each trajectory blob is decoded once.
        plan_specs: list[tuple[str, tuple[int, ...], GGMLType]] = []
        plan_meta: list[tuple[str, str, GGMLType]] = []  # (gguf_name, hf_name, gtype)
        emitted_hf: set[str] = set()

        for entry in waeq_reader.manifest.entries:
            if entry.kind == "trajectory":
                layer_shape = tuple(int(d) for d in entry.meta["layer_shape"])
                for member_hf in entry.member_names:
                    gname = _resolve_gguf_name(member_hf)
                    gtype = _select_export_type(gname, member_hf, layer_shape, default_gtype, rules)
                    plan_specs.append((gname, layer_shape, gtype))
                    plan_meta.append((gname, member_hf, gtype))
                    emitted_hf.add(member_hf)
            else:
                shape = tuple(int(d) for d in entry.shape)
                gname = _resolve_gguf_name(entry.name)
                gtype = _select_export_type(gname, entry.name, shape, default_gtype, rules)
                plan_specs.append((gname, shape, gtype))
                plan_meta.append((gname, entry.name, gtype))
                emitted_hf.add(entry.name)

        # If the reference GGUF explicitly stores a tensor that is tied in .waeq
        # (e.g. output.weight when lm_head.weight is tied to model.embed_tokens.weight),
        # materialize it from the tied target so the exported GGUF matches the reference.
        extra_tied: list[tuple[str, str, str, GGMLType]] = []  # (gname, alias_hf, target_hf, gtype)
        for alias_hf, target_hf in waeq_reader.manifest.tied_weights.items():
            if alias_hf in emitted_hf:
                continue
            alias_gname = _resolve_gguf_name(alias_hf)
            if alias_gname in ref_reader.tensors and target_hf in emitted_hf:
                target_entry, target_idx = waeq_reader.lookup_member(target_hf)
                t_shape = (
                    tuple(int(d) for d in target_entry.meta["layer_shape"])
                    if target_idx is not None
                    else tuple(int(d) for d in target_entry.shape)
                )
                gtype = _select_export_type(alias_gname, alias_hf, t_shape, default_gtype, rules)
                plan_specs.append((alias_gname, t_shape, gtype))
                plan_meta.append((alias_gname, alias_hf, gtype))
                extra_tied.append((alias_gname, alias_hf, target_hf, gtype))

        # Q and K of a split-half-RoPE architecture go out in llama.cpp's row layout.
        rope_heads: dict[str, int] = {}
        if arch in SPLIT_HALF_ROPE_ARCHS:
            for key, heads_key in (("head_count", "num_attention_heads"), ("head_count_kv", "num_key_value_heads")):
                if f"{arch}.attention.{key}" in ref_reader.metadata:
                    rope_heads[heads_key] = int(ref_reader.metadata[f"{arch}.attention.{key}"])

        def _to_gguf_layout(hf_name: str, tensor: torch.Tensor) -> torch.Tensor:
            which = permuted_projection(hf_name)
            if which is None or not rope_heads:
                return tensor
            return permute_qk_rows(tensor, rope_heads["num_key_value_heads" if which == "k" else "num_attention_heads"],
                                   to_gguf=True)

        planned = writer.plan_tensors(plan_specs)

        # Update file_type and quantization_version KV to reflect exported tensor types.
        file_type = _GGML_TO_FILE_TYPE.get(default_gtype, LlamaFileType.MOSTLY_Q8_0)
        writer.add_kv("general.file_type", int(file_type), GGUFValueType.UINT32)
        if any(pt.ggml_type not in (GGMLType.F32, GGMLType.F16, GGMLType.BF16) for pt in planned):
            writer.add_kv("general.quantization_version", 2, GGUFValueType.UINT32)

        total_tensors = len(planned)
        type_counts: dict[str, int] = {}
        total_params = 0
        for pt in planned:
            type_counts[pt.ggml_type.name] = type_counts.get(pt.ggml_type.name, 0) + 1
            n = 1
            for d in pt.torch_shape:
                n *= d
            total_params += n

        def _stream_quantized() -> Iterable[tuple[str, bytes]]:
            done = 0
            idx = 0
            for entry in waeq_reader.manifest.entries:
                blob = waeq_reader.read_blob(entry)
                if entry.kind == "trajectory":
                    recons = decode_trajectory_all(blob, device=device, dtype=torch.float32)
                    del blob
                    for recon in recons:
                        gname, hf_name, gtype = plan_meta[idx]
                        idx += 1
                        raw = quantize_tensor(_to_gguf_layout(hf_name, recon), gtype)
                        done += 1
                        if progress_cb is not None:
                            progress_cb(gname, done, total_tensors)
                        yield gname, raw
                    del recons
                else:
                    recon = decode_tensor(blob, device=device, dtype=torch.float32)
                    del blob
                    gname, hf_name, gtype = plan_meta[idx]
                    idx += 1
                    raw = quantize_tensor(_to_gguf_layout(hf_name, recon), gtype)
                    del recon
                    done += 1
                    if progress_cb is not None:
                        progress_cb(gname, done, total_tensors)
                    yield gname, raw

            for alias_gname, _, target_hf, gtype in extra_tied:
                target_entry, target_idx = waeq_reader.lookup_member(target_hf)
                blob = waeq_reader.read_blob(target_entry)
                if target_idx is not None:
                    recon = decode_trajectory_all(blob, device=device, dtype=torch.float32)[target_idx]
                else:
                    recon = decode_tensor(blob, device=device, dtype=torch.float32)
                del blob
                raw = quantize_tensor(recon, gtype)
                del recon
                idx += 1
                done += 1
                if progress_cb is not None:
                    progress_cb(alias_gname, done, total_tensors)
                yield alias_gname, raw

        file_bytes = writer.write_streaming(output_path, planned, _stream_quantized())

    return ExportReport(
        output_path=str(output_path),
        tensor_count=total_tensors,
        total_params=total_params,
        file_bytes=file_bytes,
        type_counts=dict(sorted(type_counts.items())),
        elapsed_sec=time.perf_counter() - t0,
    )
