"""Per-tensor page Chebyshev polynomial equation codec.

Partitions a tensor into 1D pages of length G and represents each page p as:
    W_p(x) = sum_{k=0}^{D} c_{p,k} * T_k(x),   x in [-1, 1]
Storing only D+1 fp16 coefficients per page (compression ratio ~ G / (D + 1)).
"""
from __future__ import annotations

import torch

from waeq.codecs.base import (
    array_to_bytes,
    bytes_to_tensor,
    make_blob,
    pad_to_pages,
    torch_dtype_name,
    unpad_from_pages,
)
from waeq.math_ops import chebyshev_eval_clenshaw, chebyshev_fit_lsq, normalize_coords
from waeq.types import CodecConfig, EncodedBlob


def encode_chebyshev(name: str, tensor: torch.Tensor, config: CodecConfig) -> EncodedBlob:
    """Fit Chebyshev polynomials to 1D pages of tensor."""
    flat = tensor.detach().float().reshape(-1)
    pages, pad = pad_to_pages(flat, config.page_size)
    page_len = pages.shape[1] if pages.ndim == 2 and pages.shape[0] > 0 else 0
    if pages.shape[0] == 0:
        coeffs = torch.empty((0, 0), dtype=torch.float32)
        eff_deg = 0
    else:
        eff_deg = min(max(0, int(config.degree)), page_len - 1)
        coeffs = chebyshev_fit_lsq(pages, eff_deg)

    return make_blob(
        name=name,
        codec="chebyshev",
        shape=tuple(tensor.shape),
        orig_dtype=torch_dtype_name(tensor.dtype),
        meta={"page_size": page_len, "degree": eff_deg, "pad": pad},
        arrays={"coeffs": array_to_bytes(coeffs, "float16")},
    )


def decode_chebyshev(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Evaluate per-page Chebyshev equations via Clenshaw recurrence on target device."""
    page_size = int(blob.meta["page_size"])
    if page_size == 0:
        return torch.empty(blob.shape, device=device, dtype=dtype)
    coeffs = bytes_to_tensor(
        blob.arrays["coeffs"],
        blob.array_shapes["coeffs"],
        blob.array_dtypes["coeffs"],
        device=device,
    ).float()
    x = normalize_coords(page_size, device=device, dtype=torch.float32)
    pages = chebyshev_eval_clenshaw(coeffs, x)
    return unpad_from_pages(pages, blob.shape).to(dtype)
