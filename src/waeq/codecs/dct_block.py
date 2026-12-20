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

Parallel encoding takes two forms:
  - "block_row" layout: the block DCT is local to one block-row and a strip's coefficients
    occupy one contiguous span of the paged 1D stream, so each block-row strip is DCT'd,
    paged, and curve-fitted independently on the pool. Strip block-row counts are chosen
    so every strip holds whole pages; the last strip replicates the global 1D edge
    padding exactly as the whole-tensor path does.
  - "role_major" layout: a page mixes the same frequency role from every block-row, so
    pages cannot be cut from a single strip. The whole-tensor DCT runs exactly as in the
    sequential path and only the dominant page-fit phase is parallelized.

The assembled blob is byte-identical to the sequential path either way.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import torch

from waeq.codecs.base import (
    array_to_bytes,
    assign_levels_to_pages,
    blob_y_knots,
    bytes_to_tensor,
    chunk_page_ranges,
    config_curve_record_layout,
    curve_record_bundle,
    fit_page_blocks_parallel,
    fit_pchip_blocks_with_record,
    float_page_block,
    make_blob,
    pad_to_pages,
    padded_row_block,
    page_geometry,
    plan_page_chunks,
    record_curve_levels,
    torch_dtype_name,
    unpad_from_pages,
    DEFAULT_CHUNK_PAGES,
)
from waeq.codecs.curve_record import curve_record_arrays
from waeq.codecs.dct import _reshape_2d
from waeq.math_ops import (
    block_dct2,
    block_dct2_padded,
    block_idct2,
    eval_quantile_curve_pages,
    eval_spline_quantile_pages,
    fit_quantile_curve_pages,
    fit_spline_quantile_pages,
    pack_bits,
    resolve_block_size,
    unpack_bits,
    unpack_bits_range,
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


def plan_dct_strips(
    rows: int,
    cols: int,
    block_size: int,
    page_size: int,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
) -> tuple[int, int, int, int, int, int, int, int, list[tuple[int, int]]]:
    """Plan block-row strips whose coefficient spans hold whole pages.

    Args:
        rows, cols: 2D shape of the (unpadded) weight matrix.
        block_size: configured block size (clamped to the matrix's larger side here).
        page_size: configured page width (shrunk to the tensor length when tiny).
        chunk_pages: target pages per strip.

    Returns:
        (b, pad_r, pad_c, padded_rows, padded_cols, page_len, num_pages, pad_1d, strips)
        where strips are [row_start, row_end) ranges over the padded row axis, page_len /
        num_pages / pad_1d replicate page_geometry on the whole coefficient stream, and
        every strip spans a multiple of b rows holding a multiple of page_len
        coefficients except that the final strip ends at the true coefficient count
        (its tail page is completed by the global 1D edge padding at fit time).
    """
    b = resolve_block_size(rows, cols, block_size)
    pad_r = (b - (rows % b)) % b
    pad_c = (b - (cols % b)) % b
    padded_rows = rows + pad_r
    padded_cols = cols + pad_c
    spec_numel = padded_rows * padded_cols
    page_len, num_pages, pad_1d = page_geometry(spec_numel, page_size)
    per_block_row = b * padded_cols
    # Block-row multiple that makes a strip's coefficient count a multiple of page_len.
    step_blocks = max(1, page_len // math.gcd(per_block_row, page_len))
    target_elems = max(1, int(chunk_pages)) * page_len
    blocks_per_strip = step_blocks * max(1, round(target_elems / (step_blocks * per_block_row)))
    blocks_total = padded_rows // b
    strips: list[tuple[int, int]] = []
    pos = 0
    while pos < blocks_total:
        end = min(blocks_total, pos + blocks_per_strip)
        strips.append((pos * b, end * b))
        pos = end
    return b, pad_r, pad_c, padded_rows, padded_cols, page_len, num_pages, pad_1d, strips


def _fit_page_block(
    pages: torch.Tensor,
    *,
    curve: str,
    bits: int,
    degree: int,
    num_knots: int,
    lloyd_iters: int,
) -> tuple[bytes, dict[str, torch.Tensor]]:
    """Fit one block of pages with the resolved curve; return (packed_bytes, knot_arrays).

    Returned arrays hold exactly what the whole-tensor path serializes: "coeffs" for the
    Chebyshev curve, or "x_knots"/"y_knots" for PCHIP.
    """
    if curve == "pchip":
        x_knots, y_knots, q_idx = fit_spline_quantile_pages(
            pages, bits=bits, num_knots=num_knots, lloyd_iters=lloyd_iters
        )
        return pack_bits(q_idx.cpu().numpy(), bits), {"x_knots": x_knots, "y_knots": y_knots}
    coeffs, q_idx = fit_quantile_curve_pages(
        pages, bits=bits, degree=degree, lloyd_iters=lloyd_iters
    )
    return pack_bits(q_idx.cpu().numpy(), bits), {"coeffs": coeffs}


def encode_dct_block(
    name: str,
    tensor: torch.Tensor,
    config: CodecConfig,
    *,
    executor: ThreadPoolExecutor | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
) -> EncodedBlob:
    """Apply blockwise 2D DCT-II and encode all frequency coefficients via quantile curves.

    With `executor=None` the whole tensor is transformed and fitted exactly as in the
    original sequential path; with an executor, block-row strips are transformed and
    fitted on the pool and the blob is byte-identical either way.

    With `config.curve_record` set (and 3 to 8 bits), a PCHIP curve's knots are stored
    as page curve records where `recordable` allows it, exactly as `spline_quantile`
    stores them; the tables need every page's knots, so the chunked paths fit all their
    chunks before the record is packed and the assignment redone against it
    (`fit_pchip_blocks_with_record`). The Chebyshev curve has no knots and the option
    does nothing there; a tensor the record refuses keeps its float16 knots.
    """
    rows, cols = _reshape_2d(tuple(tensor.shape))
    block_size = max(2, int(config.dct_block_size))
    if config.dct_page_layout not in PAGE_LAYOUTS:
        raise ValueError(f"unknown dct_block page layout {config.dct_page_layout!r}; "
                         f"expected one of {PAGE_LAYOUTS}")
    layout = config.dct_page_layout
    bits = max(1, min(8, int(config.bits)))
    curve = resolve_dct_curve(config.dct_curve, bits)
    record_layout = config_curve_record_layout(config)
    use_record = record_layout is not None and curve == "pchip" and bits >= 3
    record_fit: tuple | None = None  # (tables, packed records) when the blob carries a record

    if executor is None:
        w2d = tensor.detach().float().reshape(rows, cols)
        spec, pad_r, pad_c = block_dct2(w2d, block_size)
        flat = coefficients_to_page_order(spec, block_size, layout)
        pages, pad_1d = pad_to_pages(flat, config.page_size)
        num_pages = int(pages.shape[0])
        page_len = int(pages.shape[1]) if pages.ndim == 2 and num_pages > 0 else 0
        spec_rows = int(spec.shape[0])
        spec_cols = int(spec.shape[1])
        spec_numel = int(flat.numel())
        if num_pages == 0:
            knot_arrays: dict[str, torch.Tensor] = {}
            packed = b""
        else:
            packed, knot_arrays = _fit_page_block(
                pages, curve=curve, bits=bits, degree=config.degree,
                num_knots=config.num_knots, lloyd_iters=config.lloyd_iters,
            )
            bundle = curve_record_bundle(knot_arrays["y_knots"], record_layout) if use_record else None
            if bundle is not None:
                tables, records, unpacked = bundle
                record_fit = (tables, records)
                packed = assign_levels_to_pages(
                    lambda _: pages, record_curve_levels(knot_arrays["x_knots"], unpacked, bits),
                    [(0, num_pages)], bits=bits, executor=None,
                )[0]
    else:
        knot_arrays = {}
        packed = b""

        def _fit_blocks(builder, count: int) -> tuple[list, tuple | None]:
            """Fit `count` chunks of `builder` on the pool; (results, record fit) with a record.

            The record needs every chunk's knots, so `fit_pchip_blocks_with_record` fits
            all the chunks, packs the record for the whole tensor and assigns each chunk
            against the knots it unpacks to -- the same blob the whole-tensor path writes.
            """
            fitted = (
                fit_pchip_blocks_with_record(
                    builder, count, executor, bits=bits, num_knots=config.num_knots,
                    lloyd_iters=config.lloyd_iters, layout=record_layout,
                )
                if use_record
                else None
            )
            if fitted is None:
                return fit_page_blocks_parallel(
                    builder, count, executor, curve=curve, bits=bits, degree=config.degree,
                    num_knots=config.num_knots, lloyd_iters=config.lloyd_iters,
                ), None
            results, tables, records = fitted
            return results, (tables, records)

        if layout == "role_major":
            # role_major pages group one frequency role across all block-rows, so a page's
            # data spans every block-row and cannot be fitted from a single strip. Run the
            # whole-tensor DCT exactly as the sequential path does, then fit page chunks
            # on the pool (the page fit dominates this codec's runtime).
            w2d = tensor.detach().float().reshape(rows, cols)
            spec, pad_r, pad_c = block_dct2(w2d, block_size)
            flat = coefficients_to_page_order(spec, block_size, layout).contiguous()
            spec_rows = int(spec.shape[0])
            spec_cols = int(spec.shape[1])
            spec_numel = int(flat.numel())
            page_len, num_pages, pad_1d = page_geometry(spec_numel, config.page_size)
            if num_pages > 0:
                ranges = plan_page_chunks(num_pages, page_len, bits, chunk_pages)
                results, record_fit = _fit_blocks(
                    lambda i: float_page_block(flat, ranges[i][0], ranges[i][1], page_len, num_pages, pad_1d),
                    len(ranges),
                )
                packed = b"".join(p for p, _ in results)
                first = results[0][1]
                knot_arrays = {
                    key: (first[key] if key == "x_knots" else torch.cat(
                        [r[1][key] for r in results], dim=0).contiguous())
                    for key in first
                }
        else:
            b, pad_r, pad_c, padded_rows, padded_cols, page_len, num_pages, pad_1d, strips = (
                plan_dct_strips(rows, cols, block_size, config.page_size, chunk_pages)
            )
            spec_numel = padded_rows * padded_cols
            if num_pages == 0:
                # Mirror the sequential path's meta for empty tensors: no pages, no page width.
                page_len = 0
            spec_rows = padded_rows
            spec_cols = padded_cols

            def _strip_pages(idx: int) -> torch.Tensor:
                r0, r1 = strips[idx]
                block = padded_row_block(w2d, r0, r1, padded_rows, pad_r)
                spec_strip, _, _ = block_dct2_padded(block, b)
                flat_strip = coefficients_to_page_order(spec_strip, b, layout).reshape(-1)
                if r1 == padded_rows and pad_1d > 0:
                    flat_strip = torch.cat([flat_strip, flat_strip[-1:].expand(pad_1d)])
                return flat_strip.reshape(-1, page_len)

            w2d = tensor.detach().reshape(rows, cols)
            if num_pages > 0:
                results, record_fit = _fit_blocks(_strip_pages, len(strips))
                packed = b"".join(p for p, _ in results)
                # Every strip yields the identical shared x_knots grid; only per-page arrays
                # (y_knots, coeffs) are concatenated in strip order.
                first = results[0][1]
                knot_arrays = {
                    key: (first[key] if key == "x_knots" else torch.cat(
                        [r[1][key] for r in results], dim=0).contiguous())
                    for key in first
                }

    meta = {
        "rows": rows,
        "cols": cols,
        "spec_rows": spec_rows,
        "spec_cols": spec_cols,
        "block_size": block_size,
        "pad_r": pad_r,
        "pad_c": pad_c,
        "bits": bits,
        "page_size": page_len,
        "num_pages": num_pages,
        "pad_1d": pad_1d,
        "page_layout": layout,
        "curve": curve,
        "spec_numel": spec_numel,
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
    elif curve == "pchip":
        x_knots = knot_arrays["x_knots"]
        arrays = {"x_knots": array_to_bytes(x_knots, "float32")}
        meta["num_knots"] = int(x_knots.shape[0])
        if record_fit is not None:
            tables, records = record_fit
            arrays.update(curve_record_arrays(tables, records))
            meta["curve_record"] = int(record_layout.width)
        else:
            arrays["y_knots"] = array_to_bytes(knot_arrays["y_knots"], "float16")
    else:
        coeffs = knot_arrays["coeffs"]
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
    *,
    executor: ThreadPoolExecutor | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
) -> torch.Tensor:
    """Reconstruct coefficients from quantile curves and apply analytic blockwise 2D IDCT-II.

    With an executor, indices are unpacked and pages evaluated per chunk of pages
    (bounding index/page memory to one chunk); the blockwise IDCT still runs over the
    whole spectrum exactly as in the sequential path. Results are identical.
    """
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

    if executor is None:
        indices_np = unpack_bits(blob.arrays["packed_idx"], num_pages * page_len, bits).reshape(
            num_pages, page_len
        )
        indices = torch.from_numpy(indices_np).to(device=device)
        if curve == "pchip":
            x_knots = bytes_to_tensor(
                blob.arrays["x_knots"], blob.array_shapes["x_knots"], blob.array_dtypes["x_knots"], device=device
            ).float()
            y_knots = blob_y_knots(blob, num_pages, device)
            pages = eval_spline_quantile_pages(x_knots, y_knots, indices, bits=bits)
        elif curve == "chebyshev":
            coeffs = bytes_to_tensor(
                blob.arrays["coeffs"], blob.array_shapes["coeffs"], blob.array_dtypes["coeffs"], device=device
            ).float()
            pages = eval_quantile_curve_pages(coeffs, indices, bits=bits)
        else:
            raise ValueError(f"unknown dct_block curve {curve!r}")
    else:
        if curve == "pchip":
            x_knots = bytes_to_tensor(
                blob.arrays["x_knots"], blob.array_shapes["x_knots"], blob.array_dtypes["x_knots"], device=device
            ).float()
            y_knots = blob_y_knots(blob, num_pages, device)
            coeffs = None
        elif curve == "chebyshev":
            coeffs = bytes_to_tensor(
                blob.arrays["coeffs"], blob.array_shapes["coeffs"], blob.array_dtypes["coeffs"], device=device
            ).float()
            x_knots, y_knots = None, None
        else:
            raise ValueError(f"unknown dct_block curve {curve!r}")
        pages = torch.empty((num_pages, page_len), device=device, dtype=torch.float32)
        ranges = chunk_page_ranges(num_pages, chunk_pages)
        futures = []
        for p0, p1 in ranges:
            indices_p = torch.from_numpy(
                unpack_bits_range(blob.arrays["packed_idx"], p0 * page_len, (p1 - p0) * page_len, bits)
            ).reshape(p1 - p0, page_len).to(device=device)
            if curve == "pchip":
                futures.append(executor.submit(
                    eval_spline_quantile_pages, x_knots, y_knots[p0:p1], indices_p, bits=bits))
            else:
                futures.append(executor.submit(
                    eval_quantile_curve_pages, coeffs[p0:p1], indices_p, bits=bits))
        for (p0, p1), fut in zip(ranges, futures):
            pages[p0:p1] = fut.result()

    flat = unpad_from_pages(pages, (int(blob.meta.get("spec_numel", spec_rows * spec_cols)),))
    spec_recon = page_order_to_coefficients(flat, block_size, spec_rows, spec_cols, layout)
    spatial = block_idct2(spec_recon, block_size, orig_rows, orig_cols)
    return spatial.reshape(blob.shape).to(dtype)
