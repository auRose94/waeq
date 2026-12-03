"""Per-tensor 2D DCT-II cosine equation codec.

Represents a 2D weight matrix as a truncated low-pass 2D DCT-II cosine expansion:
    W[i, j] = sum_{u=0}^{kx-1} sum_{v=0}^{ky-1} c[u, v] * phi_u(i) * psi_v(j)
where phi_u, psi_v are analytic DCT-II cosine basis functions synthesized on device.
For 1D or higher-D tensors, reshapes to 2D before applying DCT-II.
"""
from __future__ import annotations

import math

import torch

from waeq.codecs.base import array_to_bytes, bytes_to_tensor, make_blob, torch_dtype_name
from waeq.math_ops import dct2, idct2, pack_bits, unpack_bits
from waeq.types import CodecConfig, EncodedBlob


def _reshape_2d(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) == 2:
        return int(shape[0]), int(shape[1])
    if len(shape) == 1:
        return 1, int(shape[0])
    rows = int(shape[0])
    cols = 1
    for d in shape[1:]:
        cols *= int(d)
    return rows, cols


def encode_dct(name: str, tensor: torch.Tensor, config: CodecConfig) -> EncodedBlob:
    """Encode tensor via index-free low-pass 2D DCT-II with symmetric b-bit coefficient quant."""
    rows, cols = _reshape_2d(tuple(tensor.shape))
    w2d = tensor.detach().float().reshape(rows, cols)
    ratio = min(1.0, max(1e-4, float(config.dct_keep_ratio)))
    side_scale = math.sqrt(ratio)
    kx = max(1, min(rows, round(rows * side_scale)))
    ky = max(1, min(cols, round(cols * side_scale)))

    spec = dct2(w2d)
    kept = spec[:kx, :ky]

    bits = max(2, min(8, int(config.bits)))
    qmax = (1 << (bits - 1)) - 1
    max_abs = float(kept.abs().max().item()) if kept.numel() > 0 else 0.0
    scale = max_abs / qmax if max_abs > 0 else 1.0
    q_signed = torch.round(kept / scale).clamp(-qmax, qmax).to(torch.int32)
    # Shift signed [-qmax, qmax] to unsigned [0, 2*qmax] for tight bit-packing
    q_unsigned = (q_signed + qmax).to(torch.uint8).cpu().numpy()
    packed = pack_bits(q_unsigned, bits)

    return make_blob(
        name=name,
        codec="dct",
        shape=tuple(tensor.shape),
        orig_dtype=torch_dtype_name(tensor.dtype),
        meta={
            "rows": rows,
            "cols": cols,
            "kx": kx,
            "ky": ky,
            "bits": bits,
            "qmax": qmax,
            "scale": scale,
        },
        arrays={"packed_coefs": (packed, (len(packed),), "uint8")},
    )


def decode_dct(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Synthesize tensor on device from analytic DCT-II cosine basis + packed coefficients."""
    rows = int(blob.meta["rows"])
    cols = int(blob.meta["cols"])
    kx = int(blob.meta["kx"])
    ky = int(blob.meta["ky"])
    bits = int(blob.meta["bits"])
    qmax = int(blob.meta["qmax"])
    scale = float(blob.meta["scale"])

    q_unsigned = unpack_bits(blob.arrays["packed_coefs"], kx * ky, bits).reshape(kx, ky)
    q_signed = torch.from_numpy(q_unsigned.astype("int32") - qmax).to(device=device, dtype=torch.float32)
    spec = torch.zeros((rows, cols), device=device, dtype=torch.float32)
    spec[:kx, :ky] = q_signed * scale
    recon = idct2(spec)
    return recon.reshape(blob.shape).to(dtype)
