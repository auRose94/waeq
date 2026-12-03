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

The page fit is independent per page, so encoding and decoding can also run in
contiguous page chunks on a thread pool (`executor=` kwargs). Chunk boundaries are
chosen so the tightly packed bitstream of concatenated chunks is byte-identical to
the whole-tensor bitstream, and the trailing edge padding is replicated only in the
final chunk, so archives are the same bytes for any worker count.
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
    fit_page_blocks_parallel,
    float_page_block,
    indices_to_pages,
    make_blob,
    pad_to_pages,
    page_geometry,
    plan_page_chunks,
    torch_dtype_name,
    unpad_from_pages,
)
from waeq.math_ops import (
    eval_quantile_curve_pages,
    fit_quantile_curve_pages,
    pack_bits,
    unpack_bits,
    unpack_bits_range,
)
from waeq.types import CodecConfig, EncodedBlob


def encode_quantile_curve(
    name: str,
    tensor: torch.Tensor,
    config: CodecConfig,
    *,
    indices: torch.Tensor | None = None,
    column_weights: torch.Tensor | None = None,
    executor: ThreadPoolExecutor | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
) -> EncodedBlob:
    """Encode tensor into per-page Chebyshev quantile curves + packed b-bit coordinates.

    `indices` (tensor-shaped level indices) bypasses nearest rounding; `column_weights`
    (per input channel of a 2D tensor) makes the codebook fit importance-weighted. Both
    take the whole-tensor path.

    With `executor=None` (the default) the whole tensor is encoded exactly as in the
    original sequential path. With an executor, pages are fitted in contiguous chunks
    on the pool; the assembled blob is byte-identical either way.
    """
    bits = max(1, min(8, int(config.bits)))
    if executor is None or indices is not None or column_weights is not None:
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

    else:
        flat = tensor.detach().reshape(-1)
        page_len, num_pages, pad = page_geometry(flat.numel(), config.page_size)
        if num_pages == 0:
            # Mirror the sequential path's meta for empty tensors: no pages, no page width.
            page_len = 0
            coeffs = torch.empty((0, 0), dtype=torch.float16)
            packed = b""
            eff_deg = 0

        else:
            ranges = plan_page_chunks(num_pages, page_len, bits, chunk_pages)
            results = fit_page_blocks_parallel(
                lambda i: float_page_block(flat, ranges[i][0], ranges[i][1], page_len, num_pages, pad),
                len(ranges),
                executor,
                curve="chebyshev",
                bits=bits,
                degree=config.degree,
                num_knots=config.num_knots,
                lloyd_iters=config.lloyd_iters,
            )
            coeffs = torch.cat([r[1]["coeffs"] for r in results], dim=0).contiguous()
            packed = b"".join(r[0] for r in results)
            eff_deg = int(coeffs.shape[-1]) - 1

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
    *,
    executor: ThreadPoolExecutor | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
) -> torch.Tensor:
    """Synthesize tensor on device by evaluating each page's Chebyshev curve at packed u-coords.

    With an executor, indices are unpacked and pages evaluated per chunk of pages and
    written into the output in page order, bounding peak memory to one chunk instead of
    a whole tensor of index and page buffers. Results are identical to the sequential path.
    """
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
    if executor is None:
        indices_np = unpack_bits(blob.arrays["packed_idx"], num_pages * page_len, bits).reshape(
            num_pages, page_len
        )
        indices = torch.from_numpy(indices_np).to(device=device)
        pages = eval_quantile_curve_pages(coeffs, indices, bits=bits)
    else:
        pages = torch.empty((num_pages, page_len), device=device, dtype=torch.float32)
        ranges = chunk_page_ranges(num_pages, chunk_pages)
        futures = [
            executor.submit(
                lambda p0=p0, p1=p1: eval_quantile_curve_pages(
                    coeffs[p0:p1],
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
