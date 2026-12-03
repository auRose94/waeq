"""Blockwise 2D DCT-II Transform + Quantile-Curve Codec (`dct_block`).

Upgrades legacy truncated `dct` (which zeroed out 75% of frequencies and collapsed to
1.25 dB SNR on real LLM weights) into an orthonormal blockwise transform codec:
  1. Applies orthonormal B x B blockwise 2D DCT-II (default B=16) across the tensor,
     keeping 100% of frequency components while spreading heavy-tailed spatial outliers
     smoothly across each tile (orthogonal incoherence / Gaussianization).
  2. Groups the coefficients into pages and encodes each page with a smooth monotone
     quantile curve (PCHIP or Chebyshev inverse-CDF) plus packed b-bit coordinates.
  3. On decode, evaluates the quantile curve and applies analytic blockwise 2D IDCT-II
     on device.

Two knobs, both recorded in the blob so older archives keep decoding:

  page_layout  "block_row" (default) pages the block grid row by row. "role_major" puts
               coefficients of the same frequency role from all blocks into one page; it
               was tested as a way to give each page a single variance, but in trained
               weights every role has the same variance and kurtosis (the weights are
               white), so it measured level to slightly worse and is kept only so that
               comparison can be reproduced.
  curve        "auto" (default) picks "pchip" at 6 bits and above and "chebyshev" below.
               With 64 levels to describe from 8 numbers, the monotone cubic spline
               carries about 0.45 dB more SNR than a degree-7 polynomial; with 32 or
               fewer levels both curves reproduce the codebook and the polynomial is a
               few hundredths of a dB ahead.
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
from waeq.codecs.dct import _reshape_2d
from waeq.math_ops import (
    block_dct2,
    block_idct2,
    eval_quantile_curve_pages,
    eval_spline_quantile_pages,
    fit_quantile_curve_pages,
    fit_spline_quantile_pages,
    pack_bits,
    unpack_bits,
)
from waeq.types import CodecConfig, EncodedBlob

PAGE_LAYOUTS = ("block_row", "role_major")
CURVES = ("auto", "pchip", "chebyshev")


def resolve_dct_curve(curve: str, bits: int) -> str:
    """Map the configured curve (possibly "auto") to a concrete curve for this bit width."""
    if curve == "auto":
        return "pchip" if bits >= 6 else "chebyshev"
    if curve not in CURVES:
        raise ValueError(f"unknown dct_block curve {curve!r}; expected one of {CURVES}")
    return curve


def coefficients_to_page_order(spec: torch.Tensor, block_size: int, layout: str) -> torch.Tensor:
    """Flatten a block-grid spectrum (rows, cols) into the 1D order in which pages are cut.

    role_major: axis order (v-frequency, h-frequency, block row, block column), so the first
    nr*nc values are every block's DC term, the next nr*nc are every (0, 1) term, and so on.
    """
    if layout == "block_row":
        return spec.reshape(-1)
    if layout != "role_major":
        raise ValueError(f"unknown dct_block page layout {layout!r}; expected one of {PAGE_LAYOUTS}")
    block_rows, block_cols = spec.shape[0] // block_size, spec.shape[1] // block_size
    return spec.reshape(block_rows, block_size, block_cols, block_size).permute(1, 3, 0, 2).reshape(-1)


def page_order_to_coefficients(flat: torch.Tensor, block_size: int, spec_rows: int, spec_cols: int,
                               layout: str) -> torch.Tensor:
    """Inverse of coefficients_to_page_order: rebuild the block-grid spectrum from page order."""
    if layout == "block_row":
        return flat.reshape(spec_rows, spec_cols)
    if layout != "role_major":
        raise ValueError(f"unknown dct_block page layout {layout!r}; expected one of {PAGE_LAYOUTS}")
    block_rows, block_cols = spec_rows // block_size, spec_cols // block_size
    return flat.reshape(block_size, block_size, block_rows, block_cols).permute(2, 0, 3, 1).reshape(
        spec_rows, spec_cols
    )


def encode_dct_block(name: str, tensor: torch.Tensor, config: CodecConfig) -> EncodedBlob:
    """Apply blockwise 2D DCT-II and encode all frequency coefficients via quantile curves."""
    rows, cols = _reshape_2d(tuple(tensor.shape))
    w2d = tensor.detach().float().reshape(rows, cols)
    block_size = max(2, int(config.dct_block_size))
    spec, pad_r, pad_c = block_dct2(w2d, block_size)
    if config.dct_page_layout not in PAGE_LAYOUTS:
        raise ValueError(f"unknown dct_block page layout {config.dct_page_layout!r}; "
                         f"expected one of {PAGE_LAYOUTS}")
    layout = config.dct_page_layout
    bits = max(1, min(8, int(config.bits)))
    curve = resolve_dct_curve(config.dct_curve, bits)
    flat = coefficients_to_page_order(spec, block_size, layout)
    pages, pad_1d = pad_to_pages(flat, config.page_size)
    num_pages = int(pages.shape[0])
    page_len = int(pages.shape[1]) if pages.ndim == 2 and num_pages > 0 else 0

    meta = {
        "rows": rows,
        "cols": cols,
        "spec_rows": int(spec.shape[0]),
        "spec_cols": int(spec.shape[1]),
        "block_size": block_size,
        "pad_r": pad_r,
        "pad_c": pad_c,
        "bits": bits,
        "page_size": page_len,
        "num_pages": num_pages,
        "pad_1d": pad_1d,
        "page_layout": layout,
        "curve": curve,
        "spec_numel": int(flat.numel()),
    }
    if num_pages == 0:
        arrays: dict[str, tuple[bytes, tuple[int, ...], str]] = {"packed_idx": (b"", (0,), "uint8")}
        if curve == "pchip":
            arrays["x_knots"] = array_to_bytes(torch.empty(0, dtype=torch.float32), "float32")
            arrays["y_knots"] = array_to_bytes(torch.empty((0, 0), dtype=torch.float16), "float16")
            meta["num_knots"] = 0
        else:
            arrays["coeffs"] = array_to_bytes(torch.empty((0, 0), dtype=torch.float16), "float16")
            meta["degree"] = 0
    else:
        packed = b""
        if curve == "pchip":
            x_knots, y_knots, q_idx = fit_spline_quantile_pages(
                pages, bits=bits, num_knots=config.num_knots, lloyd_iters=config.lloyd_iters
            )
            packed = pack_bits(q_idx.cpu().numpy(), bits)
            arrays = {
                "x_knots": array_to_bytes(x_knots, "float32"),
                "y_knots": array_to_bytes(y_knots, "float16"),
            }
            meta["num_knots"] = int(x_knots.shape[0])
        else:
            coeffs, q_idx = fit_quantile_curve_pages(
                pages, bits=bits, degree=config.degree, lloyd_iters=config.lloyd_iters
            )
            packed = pack_bits(q_idx.cpu().numpy(), bits)
            arrays = {"coeffs": array_to_bytes(coeffs, "float16")}
            meta["degree"] = int(coeffs.shape[-1]) - 1
        arrays["packed_idx"] = (packed, (len(packed),), "uint8")

    return make_blob(
        name=name,
        codec="dct_block",
        shape=tuple(tensor.shape),
        orig_dtype=torch_dtype_name(tensor.dtype),
        meta=meta,
        arrays=arrays,
    )


def decode_dct_block(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reconstruct coefficients from quantile curves and apply analytic blockwise 2D IDCT-II."""
    num_pages = int(blob.meta["num_pages"])
    page_len = int(blob.meta["page_size"])
    if num_pages == 0 or page_len == 0:
        return torch.empty(blob.shape, device=device, dtype=dtype)

    bits = int(blob.meta["bits"])
    spec_rows = int(blob.meta["spec_rows"])
    spec_cols = int(blob.meta["spec_cols"])
    block_size = int(blob.meta["block_size"])
    orig_rows = int(blob.meta["rows"])
    orig_cols = int(blob.meta["cols"])
    # Archives written before these knobs existed used block-row pages with Chebyshev curves.
    layout = str(blob.meta.get("page_layout", "block_row"))
    curve = str(blob.meta.get("curve", "chebyshev"))

    indices_np = unpack_bits(blob.arrays["packed_idx"], num_pages * page_len, bits).reshape(
        num_pages, page_len
    )
    indices = torch.from_numpy(indices_np).to(device=device)
    if curve == "pchip":
        x_knots = bytes_to_tensor(
            blob.arrays["x_knots"], blob.array_shapes["x_knots"], blob.array_dtypes["x_knots"], device=device
        ).float()
        y_knots = bytes_to_tensor(
            blob.arrays["y_knots"], blob.array_shapes["y_knots"], blob.array_dtypes["y_knots"], device=device
        )
        pages = eval_spline_quantile_pages(x_knots, y_knots, indices, bits=bits)
    elif curve == "chebyshev":
        coeffs = bytes_to_tensor(
            blob.arrays["coeffs"], blob.array_shapes["coeffs"], blob.array_dtypes["coeffs"], device=device
        ).float()
        pages = eval_quantile_curve_pages(coeffs, indices, bits=bits)
    else:
        raise ValueError(f"unknown dct_block curve {curve!r}")

    flat = unpad_from_pages(pages, (int(blob.meta.get("spec_numel", spec_rows * spec_cols)),))
    spec_recon = page_order_to_coefficients(flat, block_size, spec_rows, spec_cols, layout)
    spatial = block_idct2(spec_recon, block_size, orig_rows, orig_cols)
    return spatial.reshape(blob.shape).to(dtype)
