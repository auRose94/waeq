"""Per-tensor page natural cubic spline equation codec.

Partitions a tensor into 1D pages of length G and fits K <= G L2-optimal cubic
spline knots per page, evaluating the C^2 natural cubic spline on decode.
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
from waeq.math_ops import cubic_spline_eval, cubic_spline_fit_knots
from waeq.types import CodecConfig, EncodedBlob


def encode_spline(name: str, tensor: torch.Tensor, config: CodecConfig) -> EncodedBlob:
    """Fit natural cubic spline knots to 1D pages of tensor."""
    flat = tensor.detach().float().reshape(-1)
    pages, pad = pad_to_pages(flat, config.page_size)
    page_len = pages.shape[1] if pages.ndim == 2 and pages.shape[0] > 0 else 0
    if pages.shape[0] == 0:
        x_knots = torch.empty((0,), dtype=torch.float32)
        y_knots = torch.empty((0, 0), dtype=torch.float32)
        eff_knots = 0
    else:
        eff_knots = max(1, min(int(config.num_knots), page_len))
        x_knots, y_knots = cubic_spline_fit_knots(pages, eff_knots)

    return make_blob(
        name=name,
        codec="spline",
        shape=tuple(tensor.shape),
        orig_dtype=torch_dtype_name(tensor.dtype),
        meta={"page_size": page_len, "num_knots": eff_knots, "pad": pad},
        arrays={
            "x_knots": array_to_bytes(x_knots, "float32"),
            "y_knots": array_to_bytes(y_knots, "float16"),
        },
    )


def decode_spline(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Synthesize tensor from natural cubic spline knots on target device."""
    page_size = int(blob.meta["page_size"])
    if page_size == 0:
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
    x_query = torch.arange(page_size, device=device, dtype=torch.float32)
    pages = cubic_spline_eval(x_knots, y_knots, x_query)
    return unpad_from_pages(pages, blob.shape).to(dtype)
