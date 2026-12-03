"""Monotone PCHIP Cubic Hermite Spline Quantile-Curve Codec (`spline_quantile`).

Replaces the global Chebyshev polynomial in `quantile_curve` with a local-support,
Fritsch-Carlson monotone piecewise cubic Hermite spline (PCHIP) through K knots:
  - Strictly monotonic (zero Runge overshoot / zero oscillation near extreme tails)
  - Local support: extreme weight outliers at u = +/-1 never distort the high-density center
  - Exact endpoint pinning at the tail centroids

At bits=4, num_knots=8, page_size=512: exact same byte budget as degree-7 Chebyshev
(~4.25 bits/param, 3.76x compression vs FP16), with superior tail fidelity on heavy-tailed
LLM layers (e.g. down_proj, o_proj).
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
    eval_spline_quantile_pages,
    fit_spline_quantile_pages,
    pack_bits,
    unpack_bits,
)
from waeq.types import CodecConfig, EncodedBlob


def encode_spline_quantile(
    name: str,
    tensor: torch.Tensor,
    config: CodecConfig,
    *,
    indices: torch.Tensor | None = None,
    column_weights: torch.Tensor | None = None,
) -> EncodedBlob:
    """Encode tensor into per-page monotone PCHIP cubic Hermite quantile curves + packed coords.

    `indices` (tensor-shaped level indices) bypasses nearest rounding; `column_weights`
    (per input channel of a 2D tensor) makes the codebook fit importance-weighted.
    """
    bits = max(1, min(8, int(config.bits)))
    flat = tensor.detach().float().reshape(-1)
    pages, pad = pad_to_pages(flat, config.page_size)
    num_pages = int(pages.shape[0])
    page_len = int(pages.shape[1]) if pages.ndim == 2 and num_pages > 0 else 0

    if num_pages == 0:
        x_knots = torch.empty((0,), dtype=torch.float32)
        y_knots = torch.empty((0, 0), dtype=torch.float16)
        packed = b""
        eff_knots = 0
    else:
        x_knots, y_knots, q_idx = fit_spline_quantile_pages(
            pages,
            bits=bits,
            num_knots=config.num_knots,
            lloyd_iters=config.lloyd_iters,
            weights=column_weights_to_pages(column_weights, tensor, config.page_size),
        )
        eff_knots = int(x_knots.shape[0])
        if indices is not None:
            q_idx = indices_to_pages(indices, num_pages, page_len)
        packed = pack_bits(q_idx.cpu().numpy(), bits)

    return make_blob(
        name=name,
        codec="spline_quantile",
        shape=tuple(tensor.shape),
        orig_dtype=torch_dtype_name(tensor.dtype),
        meta={
            "bits": bits,
            "num_knots": eff_knots,
            "page_size": page_len,
            "num_pages": num_pages,
            "pad": pad,
        },
        arrays={
            "x_knots": array_to_bytes(x_knots, "float32"),
            "y_knots": array_to_bytes(y_knots, "float16"),
            "packed_idx": (packed, (len(packed),), "uint8"),
        },
    )


def decode_spline_quantile(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Synthesize tensor on device by evaluating each page's monotone PCHIP spline."""
    num_pages = int(blob.meta["num_pages"])
    page_len = int(blob.meta["page_size"])
    bits = int(blob.meta["bits"])
    if num_pages == 0 or page_len == 0:
        return torch.empty(blob.shape, device=device, dtype=dtype)

    x_knots = bytes_to_tensor(
        blob.arrays["x_knots"],
        blob.array_shapes["x_knots"],
        blob.array_dtypes["x_knots"],
        device=device,
    ).float()
    y_knots = bytes_to_tensor(
        blob.arrays["y_knots"],
        blob.array_shapes["y_knots"],
        blob.array_dtypes["y_knots"],
        device=device,
    ).float()
    indices_np = unpack_bits(blob.arrays["packed_idx"], num_pages * page_len, bits).reshape(
        num_pages, page_len
    )
    indices = torch.from_numpy(indices_np).to(device=device)
    pages = eval_spline_quantile_pages(x_knots, y_knots, indices, bits=bits)
    return unpad_from_pages(pages, blob.shape).to(dtype)
