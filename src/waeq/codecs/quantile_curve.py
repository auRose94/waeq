"""Smooth Quantile-Curve Equation Codec (per-page Chebyshev inverse-CDF quantization).

For each 1D page p of length G:
  - The weight distribution's sorted inverse-CDF curve Y = Q_p(u), u in [-1, 1],
    is strictly smooth and monotonic.
  - We fit a low-degree Chebyshev polynomial Q_p(u) = sum_{k=0}^D c_{p,k} T_k(u)
    to the Lloyd-refined quantile centroids of page p.
  - Each weight is stored as a tightly bit-packed b-bit coordinate q in {0..2^b - 1}
    along that curve, and reconstructed on device via Clenshaw evaluation + lookup.

At bits=4, page_size=512, degree=7: ~4.25 bits/param (~3.76x smaller than FP16)
with near-Lloyd-Max optimal nonlinear quantization accuracy.
"""
from __future__ import annotations

import torch

from waeq.codecs.base import (
    array_to_bytes,
    bytes_to_tensor,
    column_weights_to_pages,
    indices_to_pages,
    make_blob,
    pad_to_pages,
    torch_dtype_name,
    unpad_from_pages,
)
from waeq.math_ops import (
    eval_quantile_curve_pages,
    fit_quantile_curve_pages,
    pack_bits,
    unpack_bits,
)
from waeq.types import CodecConfig, EncodedBlob


def encode_quantile_curve(
    name: str,
    tensor: torch.Tensor,
    config: CodecConfig,
    *,
    indices: torch.Tensor | None = None,
    column_weights: torch.Tensor | None = None,
) -> EncodedBlob:
    """Encode tensor into per-page Chebyshev quantile curves + packed b-bit coordinates.

    `indices` (tensor-shaped level indices) bypasses nearest rounding; `column_weights`
    (per input channel of a 2D tensor) makes the codebook fit importance-weighted.
    """
    bits = max(1, min(8, int(config.bits)))
    flat = tensor.detach().float().reshape(-1)
    pages, pad = pad_to_pages(flat, config.page_size)
    num_pages = int(pages.shape[0])
    page_len = int(pages.shape[1]) if pages.ndim == 2 and num_pages > 0 else 0

    if num_pages == 0:
        coeffs = torch.empty((0, 0), dtype=torch.float16)
        packed = b""
        eff_deg = 0
    else:
        coeffs, q_idx = fit_quantile_curve_pages(
            pages,
            bits=bits,
            degree=config.degree,
            lloyd_iters=config.lloyd_iters,
            weights=column_weights_to_pages(column_weights, tensor, config.page_size),
        )
        eff_deg = int(coeffs.shape[-1]) - 1
        if indices is not None:
            q_idx = indices_to_pages(indices, num_pages, page_len)
        packed = pack_bits(q_idx.cpu().numpy(), bits)

    return make_blob(
        name=name,
        codec="quantile_curve",
        shape=tuple(tensor.shape),
        orig_dtype=torch_dtype_name(tensor.dtype),
        meta={
            "bits": bits,
            "degree": eff_deg,
            "page_size": page_len,
            "num_pages": num_pages,
            "pad": pad,
        },
        arrays={
            "coeffs": array_to_bytes(coeffs, "float16"),
            "packed_idx": (packed, (len(packed),), "uint8"),
        },
    )


def decode_quantile_curve(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Synthesize tensor on device by evaluating each page's Chebyshev curve at packed u-coords."""
    num_pages = int(blob.meta["num_pages"])
    page_len = int(blob.meta["page_size"])
    bits = int(blob.meta["bits"])
    if num_pages == 0 or page_len == 0:
        return torch.empty(blob.shape, device=device, dtype=dtype)

    coeffs = bytes_to_tensor(
        blob.arrays["coeffs"],
        blob.array_shapes["coeffs"],
        blob.array_dtypes["coeffs"],
        device=device,
    ).float()
    indices_np = unpack_bits(blob.arrays["packed_idx"], num_pages * page_len, bits).reshape(
        num_pages, page_len
    )
    indices = torch.from_numpy(indices_np).to(device=device)
    pages = eval_quantile_curve_pages(coeffs, indices, bits=bits)
    return unpad_from_pages(pages, blob.shape).to(dtype)
