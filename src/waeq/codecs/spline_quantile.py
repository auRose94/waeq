"""Monotone PCHIP Cubic Hermite Spline Quantile-Curve Codec (`spline_quantile`).

Replaces the global Chebyshev polynomial in `quantile_curve` with a local-support,
Fritsch-Carlson monotone piecewise cubic Hermite spline (PCHIP) through K knots:
  - Strictly monotonic (zero Runge overshoot / zero oscillation near extreme tails)
  - Local support: extreme weight outliers at u = +/-1 never distort the high-density center
  - Exact endpoint pinning at the tail centroids

At bits=4, num_knots=8, page_size=512: exact same byte budget as degree-7 Chebyshev
(~4.25 bits/param, 3.76x compression vs FP16), with superior tail fidelity on heavy-tailed
LLM layers (e.g. down_proj, o_proj).

Like `quantile_curve`, the per-page fit can run in contiguous page chunks on a thread
pool (`executor=` kwargs); chunk results concatenate into byte-identical archives for
any worker count.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch

from waeq.codecs.base import (
    DEFAULT_CHUNK_PAGES,
    array_to_bytes,
    bytes_to_tensor,
    chunk_page_ranges,
    column_weights_to_pages,
    config_curve_record_layout,
    curve_record_bundle,
    fit_page_blocks_parallel,
    fit_pchip_blocks_with_record,
    float_page_block,
    indices_to_pages,
    make_blob,
    pad_to_pages,
    page_geometry,
    plan_page_chunks,
    record_curve_levels,
    assign_levels_to_pages,
    blob_y_knots,
    torch_dtype_name,
    unpad_from_pages,
)
from waeq.codecs.curve_record import curve_record_arrays
from waeq.math_ops import (
    eval_spline_quantile_pages,
    fit_spline_quantile_pages,
    pack_bits,
    unpack_bits,
    unpack_bits_range,
)
from waeq.types import CodecConfig, EncodedBlob


def encode_spline_quantile(
    name: str,
    tensor: torch.Tensor,
    config: CodecConfig,
    *,
    indices: torch.Tensor | None = None,
    column_weights: torch.Tensor | None = None,
    executor: ThreadPoolExecutor | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
) -> EncodedBlob:
    """Encode tensor into per-page monotone PCHIP cubic Hermite quantile curves + packed coords.

    `indices` (tensor-shaped level indices) bypasses nearest rounding; `column_weights`
    (per input channel of a 2D tensor) makes the codebook fit importance-weighted. Both
    take the whole-tensor path.

    With `executor=None` (the default) the whole tensor is encoded exactly as in the
    original sequential path. With an executor, pages are fitted in contiguous chunks
    on the pool; the assembled blob is byte-identical either way.

    With `config.curve_record` set (and 3 to 8 bits), the fitted knots are stored as
    page curve records where `recordable` allows it: the weights are assigned against
    the knots the records unpack to, so the pages need their knots fitted before the
    record's tables can be, and the chunked path fits every chunk first (see
    `fit_pchip_blocks_with_record`). A tensor the record refuses keeps its float16 knots.
    """
    bits = max(1, min(8, int(config.bits)))
    layout = config_curve_record_layout(config)
    use_record = layout is not None and bits >= 3
    record_fit: tuple | None = None  # (tables, packed records) when the blob carries a record
    if executor is None or indices is not None or column_weights is not None:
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
            bundle = curve_record_bundle(y_knots, layout) if use_record else None
            if bundle is not None:
                tables, records, unpacked = bundle
                record_fit = (tables, records)
                if indices is not None:
                    # compensation chose these indices against the record's knots already
                    q_idx = indices_to_pages(indices, num_pages, page_len)
                    packed = pack_bits(q_idx.cpu().numpy(), bits)
                else:
                    packed = assign_levels_to_pages(
                        lambda _: pages, record_curve_levels(x_knots, unpacked, bits),
                        [(0, num_pages)], bits=bits, executor=None,
                    )[0]
            else:
                if indices is not None:
                    q_idx = indices_to_pages(indices, num_pages, page_len)
                packed = pack_bits(q_idx.cpu().numpy(), bits)

    else:
        flat = tensor.detach().reshape(-1)
        page_len, num_pages, pad = page_geometry(flat.numel(), config.page_size)
        if num_pages == 0:
            # Mirror the sequential path's meta for empty tensors: no pages, no page width.
            page_len = 0
            x_knots = torch.empty((0,), dtype=torch.float32)
            y_knots = torch.empty((0, 0), dtype=torch.float16)
            packed = b""
            eff_knots = 0

        else:
            ranges = plan_page_chunks(num_pages, page_len, bits, chunk_pages)

            def block(i: int) -> torch.Tensor:
                return float_page_block(flat, ranges[i][0], ranges[i][1], page_len, num_pages, pad)

            results = None
            if use_record:
                fitted = fit_pchip_blocks_with_record(
                    block,
                    len(ranges),
                    executor,
                    bits=bits,
                    num_knots=config.num_knots,
                    lloyd_iters=config.lloyd_iters,
                    layout=layout,
                )
                if fitted is not None:
                    results, tables, records = fitted
                    record_fit = (tables, records)
            if results is None:
                results = fit_page_blocks_parallel(
                    block,
                    len(ranges),
                    executor,
                    curve="pchip",
                    bits=bits,
                    degree=config.degree,
                    num_knots=config.num_knots,
                    lloyd_iters=config.lloyd_iters,
                )
            x_knots = results[0][1]["x_knots"].contiguous()
            y_knots = torch.cat([r[1]["y_knots"] for r in results], dim=0).contiguous()
            packed = b"".join(r[0] for r in results)
            eff_knots = int(x_knots.shape[0])

    meta = {
        "bits": bits,
        "num_knots": eff_knots,
        "page_size": page_len,
        "num_pages": num_pages,
        "pad": pad,
    }
    arrays = {"x_knots": array_to_bytes(x_knots, "float32")}
    if record_fit is not None:
        tables, records = record_fit
        arrays.update(curve_record_arrays(tables, records))
        meta["curve_record"] = int(layout.width)
    else:
        arrays["y_knots"] = array_to_bytes(y_knots, "float16")
    arrays["packed_idx"] = (packed, (len(packed),), "uint8")
    return make_blob(
        name=name,
        codec="spline_quantile",
        shape=tuple(tensor.shape),
        orig_dtype=torch_dtype_name(tensor.dtype),
        meta=meta,
        arrays=arrays,
    )


def decode_spline_quantile(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
    *,
    executor: ThreadPoolExecutor | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
) -> torch.Tensor:
    """Synthesize tensor on device by evaluating each page's monotone PCHIP spline.

    With an executor, indices are unpacked and pages evaluated per chunk and written
    into the output in page order; results are identical to the sequential path.
    """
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
    y_knots = blob_y_knots(blob, num_pages, device)
    if executor is None:
        indices_np = unpack_bits(blob.arrays["packed_idx"], num_pages * page_len, bits).reshape(
            num_pages, page_len
        )
        indices = torch.from_numpy(indices_np).to(device=device)
        pages = eval_spline_quantile_pages(x_knots, y_knots, indices, bits=bits)
    else:
        pages = torch.empty((num_pages, page_len), device=device, dtype=torch.float32)
        ranges = chunk_page_ranges(num_pages, chunk_pages)
        futures = [
            executor.submit(
                lambda p0=p0, p1=p1: eval_spline_quantile_pages(
                    x_knots,
                    y_knots[p0:p1],
                    torch.from_numpy(
                        unpack_bits_range(blob.arrays["packed_idx"], p0 * page_len, (p1 - p0) * page_len, bits)
                    ).reshape(p1 - p0, page_len).to(device=device),
                    bits=bits,
                )
            )
            for p0, p1 in ranges
        ]
        for (p0, p1), fut in zip(ranges, futures):
            pages[p0:p1] = fut.result()
    return unpad_from_pages(pages, blob.shape).to(dtype)
