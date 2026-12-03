"""Pure-Python GGUF v2/v3 reader, vectorized GGML dequantizers, and ModelSource adapter.

Implements the llama.cpp GGUF binary container format and GGML block layouts directly
without external GGUF dependencies:
  - Memory-mapped header, KV metadata (all 13 GGUF value types), and tensor index parsing.
  - Vectorized float32 dequantization for F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
    IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K (plus unquantized scalar types F64, I8..I64).
  - Bidirectional HuggingFace <-> GGUF tensor name mapping for llama-family architectures
    (including Qwen2/3, Mistral, Gemma, GLM-4/MoE, and documented 3D packed MoE tensors).
  - GgufModelSource implementing the same lazy reader interface as SafeTensorsModelSource.
"""
from __future__ import annotations

import mmap
import os
import re
import struct
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from waeq.safetensors_io import detect_tied_weights

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_SUPPORTED_VERSIONS = (2, 3)
GGUF_DEFAULT_ALIGNMENT = 32
GGML_MAX_DIMS = 4
QK_K = 256

# Non-linear 4-bit codebook from ggml/src/ggml-common.h (kvalues_iq4nl).
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int8,
)
_KVALUES_IQ4NL_F32 = KVALUES_IQ4NL.astype(np.float32)


class GGUFValueType(IntEnum):
    """GGUF metadata KV value types (from gguf-py/gguf/constants.py)."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    """GGML tensor element / quantization types (from ggml/include/ggml.h)."""

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q2_0 = 42
    F8_E4M3 = 43


class LlamaFileType(IntEnum):
    """GGUF general.file_type values (from llama.h / gguf constants.py)."""

    ALL_F32 = 0
    MOSTLY_F16 = 1
    MOSTLY_Q4_0 = 2
    MOSTLY_Q4_1 = 3
    MOSTLY_Q8_0 = 7
    MOSTLY_Q5_0 = 8
    MOSTLY_Q5_1 = 9
    MOSTLY_Q2_K = 10
    MOSTLY_Q3_K_S = 11
    MOSTLY_Q3_K_M = 12
    MOSTLY_Q3_K_L = 13
    MOSTLY_Q4_K_S = 14
    MOSTLY_Q4_K_M = 15
    MOSTLY_Q5_K_S = 16
    MOSTLY_Q5_K_M = 17
    MOSTLY_Q6_K = 18
    MOSTLY_IQ2_XXS = 19
    MOSTLY_IQ2_XS = 20
    MOSTLY_Q2_K_S = 21
    MOSTLY_IQ3_XS = 22
    MOSTLY_IQ3_XXS = 23
    MOSTLY_IQ1_S = 24
    MOSTLY_IQ4_NL = 25
    MOSTLY_IQ3_S = 26
    MOSTLY_IQ3_M = 27
    MOSTLY_IQ2_S = 28
    MOSTLY_IQ2_M = 29
    MOSTLY_IQ4_XS = 30
    MOSTLY_IQ1_M = 31
    MOSTLY_BF16 = 32


# (block_size_elements, block_size_bytes) per GGMLType.
GGML_QUANT_SIZES: dict[GGMLType, tuple[int, int]] = {
    GGMLType.F32: (1, 4),
    GGMLType.F16: (1, 2),
    GGMLType.Q4_0: (32, 2 + 16),
    GGMLType.Q4_1: (32, 2 + 2 + 16),
    GGMLType.Q5_0: (32, 2 + 4 + 16),
    GGMLType.Q5_1: (32, 2 + 2 + 4 + 16),
    GGMLType.Q8_0: (32, 2 + 32),
    GGMLType.Q8_1: (32, 2 + 2 + 32),
    GGMLType.Q2_K: (256, 2 + 2 + QK_K // 16 + QK_K // 4),
    GGMLType.Q3_K: (256, 2 + QK_K // 4 + QK_K // 8 + 12),
    GGMLType.Q4_K: (256, 2 + 2 + QK_K // 2 + 12),
    GGMLType.Q5_K: (256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),
    GGMLType.Q6_K: (256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16),
    GGMLType.Q8_K: (256, 4 + QK_K + QK_K // 8),
    GGMLType.IQ2_XXS: (256, 2 + QK_K // 4),
    GGMLType.IQ2_XS: (256, 2 + QK_K // 4 + QK_K // 32),
    GGMLType.IQ3_XXS: (256, 2 + QK_K // 4 + QK_K // 8),
    GGMLType.IQ1_S: (256, 2 + QK_K // 8 + QK_K // 16),
    GGMLType.IQ4_NL: (32, 2 + 16),
    GGMLType.IQ3_S: (256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4),
    GGMLType.IQ2_S: (256, 2 + QK_K // 4 + QK_K // 16),
    GGMLType.IQ4_XS: (256, 2 + 2 + QK_K // 2 + QK_K // 64),
    GGMLType.I8: (1, 1),
    GGMLType.I16: (1, 2),
    GGMLType.I32: (1, 4),
    GGMLType.I64: (1, 8),
    GGMLType.F64: (1, 8),
    GGMLType.IQ1_M: (256, QK_K // 8 + QK_K // 16 + QK_K // 32),
    GGMLType.BF16: (1, 2),
    GGMLType.TQ1_0: (256, 2 + 4 * 13),
    GGMLType.TQ2_0: (256, 2 + 64),
    GGMLType.MXFP4: (32, 1 + 16),
    GGMLType.NVFP4: (64, 4 + 32),
    GGMLType.Q1_0: (128, 2 + 16),
    GGMLType.Q2_0: (64, 2 + 16),
    GGMLType.F8_E4M3: (1, 1),
}

SUPPORTED_DEQUANT_TYPES: frozenset[GGMLType] = frozenset(
    {
        GGMLType.F32,
        GGMLType.F16,
        GGMLType.BF16,
        GGMLType.F64,
        GGMLType.I8,
        GGMLType.I16,
        GGMLType.I32,
        GGMLType.I64,
        GGMLType.Q8_0,
        GGMLType.Q4_0,
        GGMLType.Q4_1,
        GGMLType.Q5_0,
        GGMLType.Q5_1,
        GGMLType.IQ4_NL,
        GGMLType.IQ4_XS,
        GGMLType.Q4_K,
        GGMLType.Q5_K,
        GGMLType.Q6_K,
        GGMLType.Q2_K,
        GGMLType.Q3_K,
    }
)

_SCALAR_STRUCT_FMT: dict[GGUFValueType, tuple[str, int]] = {
    GGUFValueType.UINT8: ("B", 1),
    GGUFValueType.INT8: ("b", 1),
    GGUFValueType.UINT16: ("H", 2),
    GGUFValueType.INT16: ("h", 2),
    GGUFValueType.UINT32: ("I", 4),
    GGUFValueType.INT32: ("i", 4),
    GGUFValueType.FLOAT32: ("f", 4),
    GGUFValueType.BOOL: ("?", 1),
    GGUFValueType.UINT64: ("Q", 8),
    GGUFValueType.INT64: ("q", 8),
    GGUFValueType.FLOAT64: ("d", 8),
}

_SCALAR_NP_DTYPE: dict[GGUFValueType, str] = {
    GGUFValueType.UINT8: "u1",
    GGUFValueType.INT8: "i1",
    GGUFValueType.UINT16: "u2",
    GGUFValueType.INT16: "i2",
    GGUFValueType.UINT32: "u4",
    GGUFValueType.INT32: "i4",
    GGUFValueType.FLOAT32: "f4",
    GGUFValueType.BOOL: "?",
    GGUFValueType.UINT64: "u8",
    GGUFValueType.INT64: "i8",
    GGUFValueType.FLOAT64: "f8",
}


def align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    """Round offset up to the next multiple of alignment."""
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def tensor_nbytes(shape: tuple[int, ...], ggml_type: GGMLType) -> int:
    """Return encoded byte size for a tensor of torch shape and GGMLType.

    Raises ValueError if the fastest dimension (shape[-1]) is not divisible by the
    type's block size.
    """
    block_size, type_size = GGML_QUANT_SIZES[ggml_type]
    if not shape:
        n_elems = 1
        fast_dim = 1
    else:
        n_elems = 1
        for d in shape:
            n_elems *= int(d)
        fast_dim = int(shape[-1])
    if block_size > 1 and fast_dim % block_size != 0:
        raise ValueError(
            f"Fastest dimension {fast_dim} (shape {shape}) is not a multiple of "
            f"block size {block_size} for {ggml_type.name}"
        )
    if n_elems % block_size != 0:
        raise ValueError(
            f"Element count {n_elems} (shape {shape}) is not a multiple of "
            f"block size {block_size} for {ggml_type.name}"
        )
    return (n_elems // block_size) * type_size


@dataclass(frozen=True)
class GgufKV:
    """Typed GGUF metadata key-value entry."""

    key: str
    value_type: GGUFValueType
    value: Any
    array_type: GGUFValueType | None = None


@dataclass(frozen=True)
class GgufTensorInfo:
    """Metadata descriptor for one tensor inside a GGUF file."""

    name: str
    gguf_dims: tuple[int, ...]  # GGUF order: dim 0 is fastest-varying (row length)
    torch_shape: tuple[int, ...]  # PyTorch order: reversed(gguf_dims)
    ggml_type: GGMLType
    offset: int  # byte offset relative to data_offset
    n_elements: int
    n_bytes: int


# ---------------------------------------------------------------------------
# Vectorized GGML block dequantizers (raw bytes -> float32 numpy array)
# ---------------------------------------------------------------------------


def _as_u8_blocks(raw: bytes | bytearray | memoryview | np.ndarray, n_blocks: int, type_size: int) -> np.ndarray:
    expected = n_blocks * type_size
    if isinstance(raw, np.ndarray):
        arr = raw.view(np.uint8).reshape(-1)
    else:
        arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size != expected:
        raise ValueError(f"Expected {expected} bytes for {n_blocks} blocks of size {type_size}, got {arr.size}")
    return arr.reshape(n_blocks, type_size)


def _fp16_col(blocks: np.ndarray, byte_offset: int) -> np.ndarray:
    """Read a little-endian float16 scalar from each block -> float32 shape (nb, 1)."""
    return np.ascontiguousarray(blocks[:, byte_offset : byte_offset + 2]).view("<f2").astype(np.float32)


def _unpack_k4_scales_mins(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 8x 6-bit (scale, min) pairs from 12 bytes per super-block (get_scale_min_k4)."""
    # scales: (nb, 12) uint8
    sc = np.empty((scales.shape[0], 8), dtype=np.uint8)
    mn = np.empty((scales.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = scales[:, 0:4] & 0x3F
    mn[:, 0:4] = scales[:, 4:8] & 0x3F
    sc[:, 4:8] = (scales[:, 8:12] & 0x0F) | ((scales[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (scales[:, 8:12] >> 4) | ((scales[:, 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def _dequantize_q8_0(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 32
    blocks = _as_u8_blocks(raw, nb, 34)
    d = _fp16_col(blocks, 0)
    qs = blocks[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d).reshape(n_elems)


def _dequantize_q4_0(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 32
    blocks = _as_u8_blocks(raw, nb, 18)
    d = _fp16_col(blocks, 0)
    qs = blocks[:, 2:18]
    q_lo = (qs & 0x0F).astype(np.int32) - 8
    q_hi = (qs >> 4).astype(np.int32) - 8
    q = np.concatenate((q_lo, q_hi), axis=1).astype(np.float32)
    return (q * d).reshape(n_elems)


def _dequantize_q4_1(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 32
    blocks = _as_u8_blocks(raw, nb, 20)
    d = _fp16_col(blocks, 0)
    m = _fp16_col(blocks, 2)
    qs = blocks[:, 4:20]
    q_lo = (qs & 0x0F).astype(np.float32)
    q_hi = (qs >> 4).astype(np.float32)
    q = np.concatenate((q_lo, q_hi), axis=1)
    return (q * d + m).reshape(n_elems)


def _dequantize_q5_0(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 32
    blocks = _as_u8_blocks(raw, nb, 22)
    d = _fp16_col(blocks, 0)
    qh_bits = np.unpackbits(np.ascontiguousarray(blocks[:, 2:6]), axis=1, bitorder="little").astype(np.int32) << 4
    qs = blocks[:, 6:22]
    ql = np.concatenate((qs & 0x0F, qs >> 4), axis=1).astype(np.int32)
    q = ((ql | qh_bits) - 16).astype(np.float32)
    return (q * d).reshape(n_elems)


def _dequantize_q5_1(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 32
    blocks = _as_u8_blocks(raw, nb, 24)
    d = _fp16_col(blocks, 0)
    m = _fp16_col(blocks, 2)
    qh_bits = np.unpackbits(np.ascontiguousarray(blocks[:, 4:8]), axis=1, bitorder="little").astype(np.int32) << 4
    qs = blocks[:, 8:24]
    ql = np.concatenate((qs & 0x0F, qs >> 4), axis=1).astype(np.int32)
    q = (ql | qh_bits).astype(np.float32)
    return (q * d + m).reshape(n_elems)


def _dequantize_iq4_nl(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 32
    blocks = _as_u8_blocks(raw, nb, 18)
    d = _fp16_col(blocks, 0)
    qs = blocks[:, 2:18]
    idx = np.concatenate((qs & 0x0F, qs >> 4), axis=1)
    return (_KVALUES_IQ4NL_F32[idx] * d).reshape(n_elems)


def _dequantize_iq4_xs(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 256
    blocks = _as_u8_blocks(raw, nb, 136)
    d = _fp16_col(blocks, 0)  # (nb, 1)
    scales_h = np.ascontiguousarray(blocks[:, 2:4]).view("<u2")  # (nb, 1)
    scales_l = blocks[:, 4:8]  # (nb, 4)

    ls_lo = np.empty((nb, 8), dtype=np.uint8)
    ls_lo[:, 0::2] = scales_l & 0x0F
    ls_lo[:, 1::2] = scales_l >> 4
    shifts = np.arange(0, 16, 2, dtype=np.uint16)[None, :]
    ls_hi = (((scales_h >> shifts) & np.uint16(0x03)) << np.uint16(4)).astype(np.uint8)
    ls = (ls_lo | ls_hi).astype(np.int32) - 32
    dl = (d * ls.astype(np.float32))[:, :, None]  # (nb, 8, 1)

    qs = blocks[:, 8:136].reshape(nb, 8, 16)
    idx = np.concatenate((qs & 0x0F, qs >> 4), axis=2)  # (nb, 8, 32)
    return (_KVALUES_IQ4NL_F32[idx] * dl).reshape(n_elems)


def _dequantize_q4_k(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 256
    blocks = _as_u8_blocks(raw, nb, 144)
    d = _fp16_col(blocks, 0)
    dmin = _fp16_col(blocks, 2)
    sc, mn = _unpack_k4_scales_mins(blocks[:, 4:16])
    d_sub = (d * sc)[:, :, None]  # (nb, 8, 1)
    m_sub = (dmin * mn)[:, :, None]  # (nb, 8, 1)

    qs = blocks[:, 16:144].reshape(nb, 4, 32)
    q = np.stack((qs & 0x0F, qs >> 4), axis=2).reshape(nb, 8, 32).astype(np.float32)
    return (d_sub * q - m_sub).reshape(n_elems)


def _dequantize_q5_k(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 256
    blocks = _as_u8_blocks(raw, nb, 176)
    d = _fp16_col(blocks, 0)
    dmin = _fp16_col(blocks, 2)
    sc, mn = _unpack_k4_scales_mins(blocks[:, 4:16])
    d_sub = (d * sc)[:, :, None]  # (nb, 8, 1)
    m_sub = (dmin * mn)[:, :, None]  # (nb, 8, 1)

    qh = blocks[:, 16:48]  # (nb, 32)
    ql = blocks[:, 48:176].reshape(nb, 4, 32)
    q_lo = np.stack((ql & 0x0F, ql >> 4), axis=2).reshape(nb, 8, 32)
    bit_shifts = np.arange(8, dtype=np.uint8)[None, :, None]
    q_hi = ((qh[:, None, :] >> bit_shifts) & np.uint8(1)) << np.uint8(4)
    q = (q_lo + q_hi).astype(np.float32)
    return (d_sub * q - m_sub).reshape(n_elems)


def _dequantize_q6_k(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 256
    blocks = _as_u8_blocks(raw, nb, 210)
    ql = blocks[:, 0:128].reshape(nb, 2, 2, 32)
    qh = blocks[:, 128:192].reshape(nb, 2, 32)
    scales = blocks[:, 192:208].view(np.int8).astype(np.float32)  # (nb, 16)
    d = _fp16_col(blocks, 208)  # (nb, 1)

    q1 = (ql[:, :, 0, :] & 0x0F) | (((qh >> 0) & 0x03) << 4)
    q2 = (ql[:, :, 1, :] & 0x0F) | (((qh >> 2) & 0x03) << 4)
    q3 = (ql[:, :, 0, :] >> 4) | (((qh >> 4) & 0x03) << 4)
    q4 = (ql[:, :, 1, :] >> 4) | (((qh >> 6) & 0x03) << 4)
    q = (np.stack((q1, q2, q3, q4), axis=2).astype(np.int32) - 32).reshape(nb, 16, 16).astype(np.float32)
    dl = (d * scales)[:, :, None]  # (nb, 16, 1)
    return (dl * q).reshape(n_elems)


def _dequantize_q2_k(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 256
    blocks = _as_u8_blocks(raw, nb, 84)
    scales = blocks[:, 0:16]  # (nb, 16)
    qs = blocks[:, 16:80].reshape(nb, 2, 2, 16)
    d = _fp16_col(blocks, 80)  # (nb, 1)
    dmin = _fp16_col(blocks, 82)  # (nb, 1)

    dl = (d * (scales & 0x0F).astype(np.float32))[:, :, None]  # (nb, 16, 1)
    ml = (dmin * (scales >> 4).astype(np.float32))[:, :, None]  # (nb, 16, 1)

    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :, None, None]
    q = ((qs[:, :, None, :, :] >> shifts) & np.uint8(3)).reshape(nb, 16, 16).astype(np.float32)
    return (dl * q - ml).reshape(n_elems)


def _dequantize_q3_k(raw: bytes | memoryview | np.ndarray, n_elems: int) -> np.ndarray:
    nb = n_elems // 256
    blocks = _as_u8_blocks(raw, nb, 110)
    hmask = blocks[:, 0:32]  # (nb, 32)
    qs = blocks[:, 32:96].reshape(nb, 2, 2, 16)
    raw_sc = blocks[:, 96:108]  # (nb, 12)
    d = _fp16_col(blocks, 108)  # (nb, 1)

    s0 = raw_sc[:, 0:4]
    s1 = raw_sc[:, 4:8]
    s2 = raw_sc[:, 8:12]
    sc = np.concatenate(
        (
            (s0 & 0x0F) | (((s2 >> 0) & 0x03) << 4),
            (s1 & 0x0F) | (((s2 >> 2) & 0x03) << 4),
            (s0 >> 4) | (((s2 >> 4) & 0x03) << 4),
            (s1 >> 4) | (((s2 >> 6) & 0x03) << 4),
        ),
        axis=1,
    ).astype(np.int32) - 32  # (nb, 16)
    dl = (d * sc.astype(np.float32))[:, :, None]  # (nb, 16, 1)

    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :, None, None]
    q_lo = ((qs[:, :, None, :, :] >> shifts) & np.uint8(3)).reshape(nb, 16, 16).astype(np.int32)

    hm_shifts = np.arange(8, dtype=np.uint8)[None, :, None, None]
    hm_bits = ((hmask.reshape(nb, 1, 2, 16) >> hm_shifts) & np.uint8(1)).reshape(nb, 16, 16).astype(np.int32)
    q = (q_lo - (1 - hm_bits) * 4).astype(np.float32)
    return (dl * q).reshape(n_elems)


def dequantize_tensor(
    raw: bytes | bytearray | memoryview | np.ndarray,
    ggml_type: GGMLType | int,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Dequantize raw GGML tensor bytes into a float32 numpy array of the given torch shape."""
    gtype = GGMLType(ggml_type)
    n_elems = 1
    for d in shape:
        n_elems *= int(d)

    if n_elems == 0:
        return np.empty(shape, dtype=np.float32)

    block_size, type_size = GGML_QUANT_SIZES[gtype]
    if block_size > 1 and shape and int(shape[-1]) % block_size != 0:
        raise ValueError(
            f"Cannot dequantize {gtype.name}: fastest dim {shape[-1]} in shape {shape} "
            f"is not divisible by block size {block_size}"
        )

    if gtype == GGMLType.F32:
        arr = np.frombuffer(raw, dtype="<f4", count=n_elems).astype(np.float32, copy=True)
        return arr.reshape(shape)
    if gtype == GGMLType.F16:
        arr = np.frombuffer(raw, dtype="<f2", count=n_elems).astype(np.float32)
        return arr.reshape(shape)
    if gtype == GGMLType.BF16:
        u16 = np.frombuffer(raw, dtype="<u2", count=n_elems)
        arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return arr.reshape(shape)
    if gtype == GGMLType.F64:
        return np.frombuffer(raw, dtype="<f8", count=n_elems).astype(np.float32).reshape(shape)
    if gtype == GGMLType.I8:
        return np.frombuffer(raw, dtype="i1", count=n_elems).astype(np.float32).reshape(shape)
    if gtype == GGMLType.I16:
        return np.frombuffer(raw, dtype="<i2", count=n_elems).astype(np.float32).reshape(shape)
    if gtype == GGMLType.I32:
        return np.frombuffer(raw, dtype="<i4", count=n_elems).astype(np.float32).reshape(shape)
    if gtype == GGMLType.I64:
        return np.frombuffer(raw, dtype="<i8", count=n_elems).astype(np.float32).reshape(shape)

    dispatch = {
        GGMLType.Q8_0: _dequantize_q8_0,
        GGMLType.Q4_0: _dequantize_q4_0,
        GGMLType.Q4_1: _dequantize_q4_1,
        GGMLType.Q5_0: _dequantize_q5_0,
        GGMLType.Q5_1: _dequantize_q5_1,
        GGMLType.IQ4_NL: _dequantize_iq4_nl,
        GGMLType.IQ4_XS: _dequantize_iq4_xs,
        GGMLType.Q4_K: _dequantize_q4_k,
        GGMLType.Q5_K: _dequantize_q5_k,
        GGMLType.Q6_K: _dequantize_q6_k,
        GGMLType.Q2_K: _dequantize_q2_k,
        GGMLType.Q3_K: _dequantize_q3_k,
    }
    fn = dispatch.get(gtype)
    if fn is None:
        raise NotImplementedError(
            f"Dequantization is not implemented for GGMLType.{gtype.name} ({int(gtype)})"
        )
    expected_bytes = (n_elems // block_size) * type_size
    buf_len = raw.nbytes if isinstance(raw, np.ndarray) else len(raw)
    if buf_len != expected_bytes:
        raise ValueError(
            f"Buffer size mismatch for {gtype.name} shape {shape}: expected {expected_bytes}, got {buf_len}"
        )
    return fn(raw, n_elems).reshape(shape)


# ---------------------------------------------------------------------------
# Bidirectional GGUF <-> HuggingFace tensor name mapping (llama-family)
# ---------------------------------------------------------------------------

_GGUF_GLOBAL_TO_HF: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output_norm.bias": "model.norm.bias",
    "output.weight": "lm_head.weight",
    "output.bias": "lm_head.bias",
}

_HF_GLOBAL_TO_GGUF: dict[str, str] = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.language_model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "model.norm.bias": "output_norm.bias",
    "model.language_model.norm.weight": "output_norm.weight",
    "model.language_model.norm.bias": "output_norm.bias",
    "lm_head.weight": "output.weight",
    "lm_head.bias": "output.bias",
}

# Per-layer suffix mapping: GGUF `blk.{N}.{gguf_suffix}` <-> HF `model.layers.{N}.{hf_suffix}`.
# Note on MoE expert tensors: GGUF packs all experts of a layer into a single 3D tensor
# [n_experts, out, in] (torch order) named `blk.N.ffn_{gate,up,down}_exps.weight`.
# We map these cleanly to `model.layers.N.mlp.experts.{gate,up,down}_proj.weight` so
# they remain distinguishable from dense `mlp.{gate,up,down}_proj.weight` and are
# round-trippable back to GGUF.
_GGUF_LAYER_SUFFIX_TO_HF: dict[str, str] = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_q.bias": "self_attn.q_proj.bias",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_k.bias": "self_attn.k_proj.bias",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_v.bias": "self_attn.v_proj.bias",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_output.bias": "self_attn.o_proj.bias",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "attn_norm.bias": "input_layernorm.bias",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.bias": "post_attention_layernorm.bias",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "post_attention_norm.bias": "post_attention_layernorm.bias",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_gate.bias": "mlp.gate_proj.bias",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_up.bias": "mlp.up_proj.bias",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_down.bias": "mlp.down_proj.bias",
    # MoE router, shared experts, and 3D packed experts
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_inp.bias": "mlp.gate.bias",
    "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
    "ffn_gate_shexp.weight": "mlp.shared_experts.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.down_proj.weight",
    "ffn_gate_exps.weight": "mlp.experts.gate_proj.weight",
    "ffn_gate_exps.bias": "mlp.experts.gate_proj.bias",
    "ffn_up_exps.weight": "mlp.experts.up_proj.weight",
    "ffn_up_exps.bias": "mlp.experts.up_proj.bias",
    "ffn_down_exps.weight": "mlp.experts.down_proj.weight",
    "ffn_down_exps.bias": "mlp.experts.down_proj.bias",
}

_HF_LAYER_SUFFIX_TO_GGUF: dict[str, str] = {
    hf: gguf
    for gguf, hf in _GGUF_LAYER_SUFFIX_TO_HF.items()
    if gguf not in ("post_attention_norm.weight", "post_attention_norm.bias")
}

_POST_ATTN_NORM_ARCHS = frozenset({"glm4", "glm4moe", "qwen35", "gemma2", "gemma3"})

# Architectures for which llama.cpp rotates adjacent channel pairs of each head
# (LLAMA_ROPE_TYPE_NORM) while HuggingFace rotates the two halves of the head. Their GGUF
# files store the query and key rows in the pair layout, so Q and K change row order on the
# way in and out. The NEOX-style models (Qwen, GLM-4, Gemma, Phi-3, DeepSeek) share the
# HuggingFace layout and need nothing.
SPLIT_HALF_ROPE_ARCHS = frozenset({"llama", "mistral"})


def permuted_projection(hf_name: str) -> str | None:
    """"q" or "k" for a query/key projection weight, else None (the tensors RoPE reorders)."""
    if hf_name.endswith("self_attn.q_proj.weight"):
        return "q"
    if hf_name.endswith("self_attn.k_proj.weight"):
        return "k"
    return None


def permute_qk_rows(weight: torch.Tensor, num_heads: int, *, to_gguf: bool) -> torch.Tensor:
    """Swap the output rows of a query/key projection between the two RoPE layouts.

    With head index h, half a and offset b inside the half, the HuggingFace layout puts
    the channel at row h * d + a * d/2 + b and llama.cpp at h * d + 2b + a; this is the
    same swap either way (`to_gguf` picks the direction). `num_heads` is the head count of
    this projection (key heads, not query heads, for k_proj). Self-inverse as a pair.
    """
    if weight.ndim < 2:
        raise NotImplementedError(f"RoPE row permutation expects a 2D weight, got shape {tuple(weight.shape)}")
    rows = int(weight.shape[-2])
    if num_heads <= 0 or rows % num_heads:
        raise ValueError(f"{rows} output rows do not split into {num_heads} heads")
    head_dim = rows // num_heads
    if head_dim % 2:
        raise ValueError(f"head dimension {head_dim} is odd; RoPE pairs need an even one")
    shape = tuple(weight.shape)
    inner = (2, head_dim // 2) if to_gguf else (head_dim // 2, 2)
    permuted = weight.reshape(*shape[:-2], num_heads, *inner, shape[-1]).swapaxes(-3, -2)
    return permuted.reshape(shape).contiguous()

_GGUF_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_HF_LAYER_RE = re.compile(r"^(?:model\.language_model\.layers|model\.layers)\.(\d+)\.(.+)$")

_GGUF_ARCH_TO_HF_MODEL_TYPE: dict[str, str] = {
    "llama": "llama",
    "qwen2": "qwen2",
    "qwen2moe": "qwen2_moe",
    "qwen3": "qwen3",
    "qwen3moe": "qwen3_moe",
    "qwen35": "qwen3_5_text",
    "mistral": "mistral",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gemma3": "gemma3",
    "glm4": "glm4",
    "glm4moe": "glm4_moe",
    "deepseek2": "deepseek_v2",
    "phi3": "phi3",
}


def gguf_to_hf_name(gguf_name: str, arch: str | None = None) -> str:
    """Map a GGUF tensor name to its HuggingFace llama-family equivalent.

    Unknown tensor names pass through unchanged so standalone tensors remain accessible.
    """
    _ = arch
    if gguf_name in _GGUF_GLOBAL_TO_HF:
        return _GGUF_GLOBAL_TO_HF[gguf_name]
    m = _GGUF_BLK_RE.match(gguf_name)
    if m:
        layer_idx, suffix = m.group(1), m.group(2)
        hf_suffix = _GGUF_LAYER_SUFFIX_TO_HF.get(suffix)
        if hf_suffix is not None:
            return f"model.layers.{layer_idx}.{hf_suffix}"
    return gguf_name


def hf_to_gguf_name(hf_name: str, arch: str | None = None) -> str:
    """Map a HuggingFace llama-family tensor name back to its GGUF equivalent.

    Unknown tensor names pass through unchanged.
    """
    if hf_name in _HF_GLOBAL_TO_GGUF:
        return _HF_GLOBAL_TO_GGUF[hf_name]
    m = _HF_LAYER_RE.match(hf_name)
    if m:
        layer_idx, suffix = m.group(1), m.group(2)
        if arch in _POST_ATTN_NORM_ARCHS and suffix in (
            "post_attention_layernorm.weight",
            "post_attention_layernorm.bias",
        ):
            ext = suffix.rsplit(".", 1)[-1]
            return f"blk.{layer_idx}.post_attention_norm.{ext}"
        gguf_suffix = _HF_LAYER_SUFFIX_TO_GGUF.get(suffix)
        if gguf_suffix is not None:
            return f"blk.{layer_idx}.{gguf_suffix}"
    return hf_name


# ---------------------------------------------------------------------------
# GGUF v2/v3 binary reader (mmap-backed, zero external deps)
# ---------------------------------------------------------------------------


def _read_string(buf: mmap.mmap, pos: int, endian: str, file_size: int) -> tuple[str, int]:
    if pos + 8 > file_size:
        raise ValueError(f"Unexpected EOF reading GGUF string length at offset {pos}")
    (length,) = struct.unpack_from(endian + "Q", buf, pos)
    pos += 8
    end = pos + length
    if end > file_size:
        raise ValueError(f"GGUF string length {length} at offset {pos} exceeds file size {file_size}")
    return bytes(buf[pos:end]).decode("utf-8"), end


def _read_kv_value(
    buf: mmap.mmap,
    pos: int,
    vtype: GGUFValueType,
    endian: str,
    file_size: int,
) -> tuple[Any, GGUFValueType | None, int]:
    if vtype == GGUFValueType.STRING:
        val, pos = _read_string(buf, pos, endian, file_size)
        return val, None, pos

    if vtype in _SCALAR_STRUCT_FMT:
        fmt, size = _SCALAR_STRUCT_FMT[vtype]
        if pos + size > file_size:
            raise ValueError(f"Unexpected EOF reading {vtype.name} at offset {pos}")
        (val,) = struct.unpack_from(endian + fmt, buf, pos)
        return val, None, pos + size

    if vtype == GGUFValueType.ARRAY:
        if pos + 12 > file_size:
            raise ValueError(f"Unexpected EOF reading ARRAY header at offset {pos}")
        raw_etype, count = struct.unpack_from(endian + "IQ", buf, pos)
        pos += 12
        etype = GGUFValueType(raw_etype)
        if etype in _SCALAR_NP_DTYPE:
            _, esize = _SCALAR_STRUCT_FMT[etype]
            total = count * esize
            if pos + total > file_size:
                raise ValueError(f"GGUF array of {count} {etype.name} exceeds file size")
            if count == 0:
                return [], etype, pos
            dt_code = _SCALAR_NP_DTYPE[etype]
            dt = np.dtype(dt_code if esize == 1 else endian + dt_code)
            arr = np.frombuffer(buf, dtype=dt, count=count, offset=pos)
            return arr.tolist(), etype, pos + total
        if etype == GGUFValueType.STRING:
            items: list[str] = []
            for _ in range(count):
                s, pos = _read_string(buf, pos, endian, file_size)
                items.append(s)
            return items, etype, pos
        # Nested arrays (rare)
        nested: list[Any] = []
        for _ in range(count):
            sub_val, _, pos = _read_kv_value(buf, pos, etype, endian, file_size)
            nested.append(sub_val)
        return nested, etype, pos

    raise ValueError(f"Unsupported GGUF value type: {vtype!r}")


class GgufReader:
    """Memory-mapped reader for GGUF v2 and v3 files."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {self.path}")
        self._file = self.path.open("rb")
        self._file_size = self.path.stat().st_size
        if self._file_size < 24:
            self._file.close()
            raise ValueError(f"File too small to be GGUF ({self._file_size} bytes): {self.path}")
        self._mm: mmap.mmap | None = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

        try:
            self._parse()
        except Exception:
            self.close()
            raise

    def _parse(self) -> None:
        assert self._mm is not None
        mm = self._mm
        if mm[0:4] != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic in {self.path}: got {bytes(mm[0:4])!r}")

        (raw_ver,) = struct.unpack_from("<I", mm, 4)
        if (raw_ver & 0xFFFF) == 0:
            self.endian = ">"
            (version,) = struct.unpack_from(">I", mm, 4)
        else:
            self.endian = "<"
            version = raw_ver
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version {version} in {self.path}")
        self.version = int(version)

        tensor_count, kv_count = struct.unpack_from(self.endian + "QQ", mm, 8)
        pos = 24

        self.kv_entries: dict[str, GgufKV] = {}
        self.metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key, pos = _read_string(mm, pos, self.endian, self._file_size)
            if pos + 4 > self._file_size:
                raise ValueError(f"Unexpected EOF reading value type for key {key!r}")
            (raw_vtype,) = struct.unpack_from(self.endian + "I", mm, pos)
            pos += 4
            vtype = GGUFValueType(raw_vtype)
            val, arr_type, pos = _read_kv_value(mm, pos, vtype, self.endian, self._file_size)
            self.kv_entries[key] = GgufKV(key=key, value_type=vtype, value=val, array_type=arr_type)
            self.metadata[key] = val

        raw_tensors: list[tuple[str, tuple[int, ...], GGMLType, int]] = []
        for _ in range(tensor_count):
            name, pos = _read_string(mm, pos, self.endian, self._file_size)
            if pos + 4 > self._file_size:
                raise ValueError(f"Unexpected EOF reading n_dims for tensor {name!r}")
            (n_dims,) = struct.unpack_from(self.endian + "I", mm, pos)
            pos += 4
            if n_dims > GGML_MAX_DIMS:
                raise ValueError(f"Tensor {name!r} has n_dims={n_dims} > GGML_MAX_DIMS ({GGML_MAX_DIMS})")
            if pos + 8 * n_dims + 12 > self._file_size:
                raise ValueError(f"Unexpected EOF reading tensor info for {name!r}")
            gguf_dims = tuple(int(d) for d in struct.unpack_from(f"{self.endian}{n_dims}Q", mm, pos))
            pos += 8 * n_dims
            raw_type, rel_offset = struct.unpack_from(self.endian + "IQ", mm, pos)
            pos += 12
            raw_tensors.append((name, gguf_dims, GGMLType(raw_type), int(rel_offset)))

        alignment = int(self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid general.alignment={alignment}: must be a positive power of two")
        self.alignment = alignment
        self.data_offset = align_up(pos, alignment)

        self.tensors: dict[str, GgufTensorInfo] = {}
        for name, gguf_dims, gtype, rel_offset in raw_tensors:
            if name in self.tensors:
                raise ValueError(f"Duplicate tensor name {name!r} in {self.path}")
            torch_shape = tuple(reversed(gguf_dims))
            n_elems = 1
            for d in gguf_dims:
                n_elems *= d
            n_bytes = tensor_nbytes(torch_shape, gtype)
            abs_end = self.data_offset + rel_offset + n_bytes
            if abs_end > self._file_size:
                raise ValueError(
                    f"Tensor {name!r} data [{self.data_offset + rel_offset}..{abs_end}] "
                    f"exceeds file size {self._file_size}"
                )
            self.tensors[name] = GgufTensorInfo(
                name=name,
                gguf_dims=gguf_dims,
                torch_shape=torch_shape,
                ggml_type=gtype,
                offset=rel_offset,
                n_elements=n_elems,
                n_bytes=n_bytes,
            )

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None and not self._file.closed:
            self._file.close()

    def __enter__(self) -> GgufReader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", "llama"))

    def raw_tensor_bytes(self, name: str) -> bytes:
        """Return the raw encoded bytes of tensor `name`."""
        if self._mm is None:
            raise ValueError("GgufReader is closed")
        info = self.tensors[name]
        start = self.data_offset + info.offset
        return bytes(self._mm[start : start + info.n_bytes])

    def read_tensor_numpy(self, name: str) -> np.ndarray:
        """Read and dequantize tensor `name` into a float32 numpy array (torch dim order)."""
        if self._mm is None:
            raise ValueError("GgufReader is closed")
        info = self.tensors[name]
        start = self.data_offset + info.offset
        view = np.frombuffer(self._mm, dtype=np.uint8, count=info.n_bytes, offset=start)
        try:
            return dequantize_tensor(view, info.ggml_type, info.torch_shape)
        finally:
            del view

    def read_tensor(
        self,
        name: str,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Read and dequantize tensor `name` into a PyTorch tensor."""
        arr = self.read_tensor_numpy(name)
        t = torch.from_numpy(arr)
        if dtype != torch.float32:
            t = t.to(dtype=dtype)
        if str(device) != "cpu":
            t = t.to(device=device)
        return t


# ---------------------------------------------------------------------------
# ModelSource adapter for waeq encoder / inspect
# ---------------------------------------------------------------------------


def build_model_config_from_gguf(reader: GgufReader) -> dict[str, Any]:
    """Derive a HuggingFace-style model_config dict from GGUF KV metadata."""
    meta = reader.metadata
    arch = reader.architecture
    cfg: dict[str, Any] = {
        "model_type": _GGUF_ARCH_TO_HF_MODEL_TYPE.get(arch, arch),
        "gguf_architecture": arch,
    }

    kv_map = (
        (f"{arch}.context_length", "max_position_embeddings", int),
        (f"{arch}.embedding_length", "hidden_size", int),
        (f"{arch}.block_count", "num_hidden_layers", int),
        (f"{arch}.feed_forward_length", "intermediate_size", int),
        (f"{arch}.attention.head_count", "num_attention_heads", int),
        (f"{arch}.attention.head_count_kv", "num_key_value_heads", int),
        (f"{arch}.attention.layer_norm_rms_epsilon", "rms_norm_eps", float),
        (f"{arch}.rope.freq_base", "rope_theta", float),
        (f"{arch}.expert_count", "num_local_experts", int),
        (f"{arch}.expert_used_count", "num_experts_per_tok", int),
    )
    for gguf_key, hf_key, caster in kv_map:
        if gguf_key in meta:
            cfg[hf_key] = caster(meta[gguf_key])

    if "num_attention_heads" in cfg and "num_key_value_heads" not in cfg:
        cfg["num_key_value_heads"] = cfg["num_attention_heads"]

    if f"{arch}.vocab_size" in meta:
        cfg["vocab_size"] = int(meta[f"{arch}.vocab_size"])
    elif "tokenizer.ggml.tokens" in meta and isinstance(meta["tokenizer.ggml.tokens"], list):
        cfg["vocab_size"] = len(meta["tokenizer.ggml.tokens"])
    elif "token_embd.weight" in reader.tensors:
        cfg["vocab_size"] = int(reader.tensors["token_embd.weight"].torch_shape[0])

    has_emb = "token_embd.weight" in reader.tensors
    has_out = "output.weight" in reader.tensors
    cfg["tie_word_embeddings"] = bool(has_emb and not has_out)
    return cfg


class GgufModelSource:
    """Lazy GGUF checkpoint source exposing the SafeTensorsModelSource interface.

    Presents llama-family tensors under HuggingFace-style names so `group_layer_tensors`
    and `waeq encode` form cross-layer trajectories automatically. Unknown GGUF tensors
    pass through under their original GGUF names as standalone tensors.

    MoE note: GGUF stores all experts of a layer in a single 3D tensor
    `blk.N.ffn_{gate,up,down}_exps.weight` with torch shape `[n_experts, out, in]`.
    By default these map to `model.layers.N.mlp.experts.{gate,up,down}_proj.weight`;
    pass `skip_moe_experts=True` to exclude 3D packed expert tensors.
    """

    def __init__(
        self,
        source_path: str | os.PathLike[str],
        *,
        skip_moe_experts: bool = False,
    ) -> None:
        self.source_path = Path(source_path)
        self.model_dir: Path | None = None
        self.reader = GgufReader(self.source_path)
        self.model_config = build_model_config_from_gguf(self.reader)
        arch = self.reader.architecture

        self._hf_to_gguf: dict[str, str] = {}
        self._visible_shapes: dict[str, tuple[int, ...]] = {}
        self._visible_dtypes: dict[str, str] = {}

        for gname, info in self.reader.tensors.items():
            if skip_moe_experts and "_exps." in gname and len(info.torch_shape) >= 3:
                continue
            hf_name = gguf_to_hf_name(gname, arch=arch)
            if hf_name in self._hf_to_gguf:
                hf_name = gname
            self._hf_to_gguf[hf_name] = gname
            self._visible_shapes[hf_name] = info.torch_shape
            self._visible_dtypes[hf_name] = info.ggml_type.name

        self._visible_names = sorted(self._hf_to_gguf.keys())
        self.tied_weights = detect_tied_weights(set(self._visible_names), self.model_config)

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> GgufModelSource:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def tensor_names(self) -> list[str]:
        return list(self._visible_names)

    @property
    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        return dict(self._visible_shapes)

    @property
    def tensor_dtypes(self) -> dict[str, str]:
        return dict(self._visible_dtypes)

    def gguf_name_for(self, hf_name: str) -> str:
        """Return the underlying GGUF tensor name for an exposed tensor name."""
        return self._hf_to_gguf[hf_name]

    def get_tensor(self, name: str, device: torch.device | str = "cpu") -> torch.Tensor:
        """Lazily read and dequantize one tensor to float32, in the HuggingFace layout."""
        gname = self._hf_to_gguf[name]
        tensor = self.reader.read_tensor(gname, device=device, dtype=torch.float32)
        which = permuted_projection(name)
        if which is not None and self.reader.architecture in SPLIT_HALF_ROPE_ARCHS:
            heads = self.model_config["num_key_value_heads" if which == "k" else "num_attention_heads"]
            tensor = permute_qk_rows(tensor, int(heads), to_gguf=False)
        return tensor


def inspect_gguf(path: str | os.PathLike[str], *, sample_tensors: int = 12) -> dict[str, Any]:
    """Return a structured metadata, type histogram, and HF name mapping summary for a GGUF file."""
    with GgufReader(path) as reader:
        arch = reader.architecture
        type_counts: Counter[str] = Counter()
        bytes_by_type: Counter[str] = Counter()
        total_params = 0
        total_tensor_bytes = 0
        samples: list[dict[str, Any]] = []

        for idx, (gname, info) in enumerate(reader.tensors.items()):
            tname = info.ggml_type.name
            type_counts[tname] += 1
            bytes_by_type[tname] += info.n_bytes
            total_params += info.n_elements
            total_tensor_bytes += info.n_bytes
            if idx < sample_tensors:
                samples.append(
                    {
                        "gguf_name": gname,
                        "hf_name": gguf_to_hf_name(gname, arch=arch),
                        "type": tname,
                        "gguf_dims": list(info.gguf_dims),
                        "torch_shape": list(info.torch_shape),
                        "bytes": info.n_bytes,
                    }
                )

        kv_summary: dict[str, Any] = {}
        for key, kv in reader.kv_entries.items():
            if kv.value_type == GGUFValueType.ARRAY:
                kv_summary[key] = f"array[{kv.array_type.name if kv.array_type is not None else '?'} x {len(kv.value)}]"
            elif isinstance(kv.value, str) and len(kv.value) > 120:
                kv_summary[key] = kv.value[:117] + "..."
            else:
                kv_summary[key] = kv.value

        return {
            "path": str(path),
            "version": reader.version,
            "endian": "little" if reader.endian == "<" else "big",
            "alignment": reader.alignment,
            "file_bytes": reader._file_size,
            "data_offset": reader.data_offset,
            "architecture": arch,
            "kv_count": len(reader.kv_entries),
            "tensor_count": len(reader.tensors),
            "total_params": total_params,
            "total_tensor_bytes": total_tensor_bytes,
            "type_histogram": dict(sorted(type_counts.items())),
            "bytes_per_type": dict(sorted(bytes_by_type.items())),
            "model_config": build_model_config_from_gguf(reader),
            "kv_summary": kv_summary,
            "sample_tensors": samples,
        }
