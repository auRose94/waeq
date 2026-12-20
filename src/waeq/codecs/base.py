"""Base utilities and helpers for pure equation codecs."""
from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import TypeVar

import numpy as np
import torch

from waeq.codecs.curve_record import (
    CurveTables,
    RecordLayout,
    fit_curve_record,
    pack_curve_records,
    recordable,
    unpack_curve_records,
)
from waeq.types import CodecConfig, EncodedBlob

_T = TypeVar("_T")

# Page-chunk target used by the chunked encode/decode primitives: a chunk of this many
# pages (about 2 MB of float32 at the default page size) fits in L2/L3 cache and keeps
# per-worker peak memory tiny while amortizing per-job dispatch overhead.
DEFAULT_CHUNK_PAGES = 1024
# Upper bound for workers=0 / workers=None ("auto"); the machine may report more cores
# than the caller is allowed to saturate.
MAX_AUTO_WORKERS = 32

_DTYPE_TO_NP: dict[str, np.dtype] = {
    "float16": np.dtype("<f2"),
    "float32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
    "int8": np.dtype("i1"),
    "uint8": np.dtype("u1"),
    "int16": np.dtype("<i2"),
    "uint16": np.dtype("<u2"),
    "int32": np.dtype("<i4"),
    "uint32": np.dtype("<u4"),
}


def torch_dtype_name(dtype: torch.dtype) -> str:
    """Return canonical string name for a torch dtype."""
    mapping = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
        torch.float64: "float64",
    }
    return mapping.get(dtype, str(dtype).replace("torch.", ""))


def parse_torch_dtype(name: str) -> torch.dtype:
    """Parse canonical dtype string back to torch.dtype."""
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported torch dtype name: {name!r}")
    return mapping[name]


def array_to_bytes(arr: np.ndarray | torch.Tensor, dtype_name: str) -> tuple[bytes, tuple[int, ...], str]:
    """Serialize a tensor or ndarray to canonical little-endian bytes."""
    if isinstance(arr, torch.Tensor):
        # numpy has no bfloat16, so convert through float32 (exact for every bf16 value).
        if arr.dtype == torch.bfloat16:
            arr = arr.detach().float()
        np_arr = arr.detach().cpu().numpy()
    else:
        np_arr = np.asarray(arr)
    target_dt = _DTYPE_TO_NP[dtype_name]
    casted = np.ascontiguousarray(np_arr.astype(target_dt, copy=False))
    return casted.tobytes(), tuple(int(s) for s in casted.shape), dtype_name


def bytes_to_tensor(
    data: bytes,
    shape: tuple[int, ...],
    dtype_name: str,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Deserialize canonical little-endian bytes back into a torch Tensor."""
    np_dt = _DTYPE_TO_NP[dtype_name]
    arr = np.frombuffer(data, dtype=np_dt).reshape(shape).copy()
    return torch.from_numpy(arr).to(device)


def pad_to_pages(flat: torch.Tensor, page_size: int) -> tuple[torch.Tensor, int]:
    """Pad a 1D tensor to a multiple of page_size and reshape to (num_pages, page_size).

    Pads with the last element value (edge padding) rather than zero so curve
    endpoints stay smooth and don't create artificial discontinuities.
    """
    n = flat.numel()
    if n == 0:
        return flat.reshape(0, page_size), 0
    g = max(1, min(int(page_size), n))
    rem = n % g
    pad = (g - rem) % g
    if pad > 0:
        tail = flat[-1:].expand(pad)
        padded = torch.cat([flat, tail], dim=0)
    else:
        padded = flat
    return padded.reshape(-1, g), pad


def unpad_from_pages(pages: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    """Flatten pages back to orig_shape, dropping any trailing edge padding."""
    numel = 1
    for d in orig_shape:
        numel *= d
    return pages.reshape(-1)[:numel].reshape(orig_shape)


def indices_to_pages(indices: torch.Tensor, num_pages: int, page_size: int) -> torch.Tensor:
    """Reshape level indices given in tensor order (any shape) to (num_pages, page_size) uint8.

    Indices produced outside the codec (error compensation) cover the tensor's elements in
    row-major order; trailing padding elements are set to level 0.
    """
    flat = indices.detach().reshape(-1).to(torch.uint8)
    total = num_pages * page_size
    if flat.numel() > total:
        raise ValueError(f"got {flat.numel()} indices for {total} page slots")
    if flat.numel() < total:
        flat = torch.cat([flat, torch.zeros(total - flat.numel(), dtype=torch.uint8, device=flat.device)])
    return flat.reshape(num_pages, page_size)


def column_weights_to_pages(column_weights: torch.Tensor, tensor: torch.Tensor, page_size: int) -> torch.Tensor | None:
    """Spread per-input-channel importance (cols,) of a 2D tensor over its pages (P, G)."""
    if column_weights is None or tensor.ndim != 2:
        return None
    cols = int(tensor.shape[1])
    pages, pad = pad_to_pages(tensor.detach().float().reshape(-1), page_size)
    col_of_element = torch.arange(pages.numel(), device=tensor.device) % cols
    return column_weights.to(tensor.device)[col_of_element].reshape(pages.shape).contiguous()


def make_blob(
    *,
    name: str,
    codec: str,
    shape: tuple[int, ...],
    orig_dtype: str,
    meta: dict,
    arrays: dict[str, tuple[bytes, tuple[int, ...], str]],
) -> EncodedBlob:
    """Build an immutable EncodedBlob from serialized array tuples."""
    return EncodedBlob(
        name=name,
        codec=codec,
        shape=tuple(int(d) for d in shape),
        orig_dtype=orig_dtype,
        meta=dict(meta),
        arrays={k: v[0] for k, v in arrays.items()},
        array_shapes={k: v[1] for k, v in arrays.items()},
        array_dtypes={k: v[2] for k, v in arrays.items()},
    )


# ---------------------------------------------------------------------------
# Worker pool & chunked processing (additive threading helpers)
# ---------------------------------------------------------------------------

def resolve_workers(workers: int | None) -> int:
    """Normalize a worker count to a positive integer.

    1 means sequential (today's whole-tensor behaviour). 0 or None means auto:
    os.cpu_count() capped at MAX_AUTO_WORKERS. Negative or non-integer values
    raise ValueError.
    """
    if workers is None:
        return min(MAX_AUTO_WORKERS, os.cpu_count() or 1)
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise ValueError(f"workers must be an int or None, got {type(workers).__name__}")
    if workers < 0:
        raise ValueError(f"workers must be >= 0 (0 = auto), got {workers}")
    if workers == 0:
        return min(MAX_AUTO_WORKERS, os.cpu_count() or 1)
    return workers


@contextmanager
def torch_thread_pool(workers: int) -> Iterator[ThreadPoolExecutor | None]:
    """Run a scoped ThreadPoolExecutor with torch intra-op threads pinned to 1.

    Pool workers each run their torch ops single-threaded so `workers` threads use
    `workers` cores instead of every job spawning the whole torch pool. The previous
    torch thread count is restored on exit, including when a job raises. Yields None
    when workers <= 1 so callers can treat sequential and pooled execution uniformly;
    no torch thread state is touched in that case.

    While this context is active the main thread must not run heavy torch compute:
    intra-op parallelism is disabled process-wide for the duration.
    """
    if workers <= 1:
        yield None
        return
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="waeq-worker")
    try:
        yield executor
    finally:
        executor.shutdown(wait=True)
        torch.set_num_threads(prev_threads)


def run_chunk_jobs(jobs: Sequence[Callable[[], _T]], executor: ThreadPoolExecutor | None) -> list[_T]:
    """Run per-chunk jobs in submission order, optionally on a pool.

    Results are always assembled in deterministic order regardless of completion
    order, so archive bytes are identical for any worker count. Exceptions propagate
    from `result()` at the failing chunk's position. With no executor (or a single
    job) everything runs inline in the calling thread.
    """
    if executor is None or len(jobs) <= 1:
        return [job() for job in jobs]
    futures: list[Future] = [executor.submit(job) for job in jobs]
    return [fut.result() for fut in futures]


def page_geometry(numel: int, page_size: int) -> tuple[int, int, int]:
    """Return (page_len, num_pages, pad) exactly as `pad_to_pages` computes them.

    A tensor shorter than page_size becomes one page of its own length (page_len
    shrinks), so callers must use this geometry rather than assuming page_size.
    """
    n = max(0, int(numel))
    g = max(1, min(int(page_size), n)) if n > 0 else int(page_size)
    rem = n % g
    pad = (g - rem) % g
    num_pages = (n + pad) // g
    return g, num_pages, pad


def chunk_page_ranges(num_pages: int, chunk_pages: int) -> list[tuple[int, int]]:
    """Split [0, num_pages) into contiguous [start, end) page ranges of <= chunk_pages pages."""
    cp = max(1, int(chunk_pages))
    return [(start, min(num_pages, start + cp)) for start in range(0, num_pages, cp)]


def pack_chunk_step(page_len: int, bits: int) -> int:
    """Smallest chunk_pages multiple that keeps every packed chunk byte-aligned.

    pack_bits pads each call's bitstream up to a byte boundary. Concatenating per-chunk
    packed bytes therefore only reproduces the whole-tensor bitstream if every chunk
    except the last holds a multiple of 8/gcd(bits, 8) elements. Chunk lengths are
    multiples of page_len, so chunk_pages must be a multiple of the value returned here.
    The final chunk needs no alignment: its stream end (including the zero bit padding)
    coincides with the whole-tensor stream end.
    """
    if page_len <= 0:
        return 1
    align = 8 // math.gcd(bits, 8)
    step = align // math.gcd(int(page_len), align)
    return max(1, step)


def plan_page_chunks(num_pages: int, page_len: int, bits: int, chunk_pages: int = DEFAULT_CHUNK_PAGES) -> list[tuple[int, int]]:
    """Plan byte-aligned page chunks for encode: ranges whose packed bytes concatenate exactly."""
    step = pack_chunk_step(page_len, bits)
    aligned = max(step, (int(chunk_pages) // step) * step)
    return chunk_page_ranges(num_pages, aligned)


def float_page_block(
    flat: torch.Tensor,
    p0: int,
    p1: int,
    page_len: int,
    num_pages: int,
    pad: int,
) -> torch.Tensor:
    """Return pages [p0, p1) as a float32 (p1-p0, page_len) block.

    Reproduces pad_to_pages' edge padding exactly: only the final chunk appends the
    repeated last element, and the float32 conversion of a slice is elementwise
    identical to converting the whole tensor first.
    """
    sl = flat[p0 * page_len : p1 * page_len]
    if p1 == num_pages and pad > 0:
        sl = torch.cat([sl, sl[-1:].expand(pad)])
    return sl.float().reshape(p1 - p0, page_len)


def padded_row_block(
    w2d: torch.Tensor,
    r0: int,
    r1: int,
    padded_rows: int,
    pad_r: int,
) -> torch.Tensor:
    """Return rows [r0, r1) as a float32 block, replicating block_dct2's edge row padding.

    Only the final block (ending at padded_rows) appends copies of the tensor's true
    last row, so a strip is bit-identical to the corresponding rows of the whole-tensor
    padded matrix.
    """
    sl = w2d[r0:r1]
    if r1 == padded_rows and pad_r > 0:
        sl = torch.cat([sl, w2d[-1:, :].expand(pad_r, w2d.shape[1])])
    return sl.float()


def fit_page_blocks_parallel(
    blocks: Callable[[int], torch.Tensor],
    count: int,
    executor: ThreadPoolExecutor | None,
    *,
    curve: str,
    bits: int,
    degree: int,
    num_knots: int,
    lloyd_iters: int,
) -> list[tuple[bytes, dict[str, torch.Tensor]]]:
    """Fit `count` blocks of pages (via a pure block-builder) on a pool, whole-path-exactly.

    The sequential codecs decide between binary-search and brute-force quantization by a
    monotonicity check over ALL pages at once. Chunk-wise decisions can disagree on
    degenerate (repeated-level) curves, so each fitted block also reports its curve
    levels and monotonicity; if any block is non-monotone the sequential path would have
    brute-force assigned every page, and the locally-monotone blocks are re-assigned to
    match. On real weights every page is monotone and the fast path runs once.

    Args:
        blocks: pure function mapping block index -> (pages, page_len) float32 2D tensor
            of shape (pages_in_block, page_len). Called once per block initially and
            again only for re-assigned blocks when a non-monotone page exists anywhere
            (never on real model weights).
        count: number of blocks.
        executor: pool for the jobs; None or a single block runs inline.

    Returns:
        One (packed_bytes, arrays) pair per block, in block order. arrays carries
        "coeffs" for the Chebyshev curve or "x_knots"/"y_knots" for PCHIP; "x_knots" is
        identical across blocks, so callers may take it from the first entry.
    """
    from waeq.math_ops import (
        assign_nearest_levels,
        eval_fitted_curve_levels,
        fit_quantile_curve_pages,
        fit_spline_quantile_pages,
        pack_bits,
    )

    def _job(i: int) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, bool]:
        block = blocks(i)
        if curve == "pchip":
            x_knots, y_knots, q_idx = fit_spline_quantile_pages(
                block, bits=bits, num_knots=num_knots, lloyd_iters=lloyd_iters,
            )
            arrays = {"x_knots": x_knots, "y_knots": y_knots}
        else:
            coeffs, q_idx = fit_quantile_curve_pages(
                block, bits=bits, degree=degree, lloyd_iters=lloyd_iters,
            )
            arrays = {"coeffs": coeffs}
        levels = eval_fitted_curve_levels(curve, arrays, bits)
        mono = bool(torch.all(levels[:, 1:] >= levels[:, :-1]).item())
        return arrays, q_idx, levels, mono

    pieces = run_chunk_jobs([(lambda i=i: _job(i)) for i in range(count)], executor)
    if all(mono for *_, mono in pieces):
        return [(pack_bits(q.cpu().numpy(), bits), arrays) for arrays, q, _, _ in pieces]

    # A non-monotone page anywhere means the whole-tensor path brute-forces every page;
    # redo the locally-monotone blocks (which used the binary-search shortcut) the same way.
    todo = [i for i, (*_, mono) in enumerate(pieces) if mono]
    fixed = iter(
        run_chunk_jobs(
            [
                (lambda i=i: assign_nearest_levels(blocks(i), pieces[i][2]))
                for i in todo
            ],
            executor,
        )
    )
    out: list[tuple[bytes, dict[str, torch.Tensor]]] = []
    for i, (arrays, q_idx, _, mono) in enumerate(pieces):
        if mono:
            q_idx = next(fixed)
        out.append((pack_bits(q_idx.cpu().numpy(), bits), arrays))
    return out


# ---------------------------------------------------------------------------
# Page curve records (waeq.codecs.curve_record) in the curve codecs
# ---------------------------------------------------------------------------

def config_curve_record_layout(config: CodecConfig) -> RecordLayout | None:
    """The record layout `config.curve_record` asks for, or None for the float16 knots of 0.

    Any width but the layouts' own raises, as `layout_of` does: a configuration that
    names a record must name one that exists.
    """
    if not config.curve_record:
        return None
    from waeq.codecs.curve_record import layout_of

    return layout_of({"curve_record": int(config.curve_record)})


def curve_record_bundle(
    y_knots: torch.Tensor,
    layout: RecordLayout,
) -> tuple[CurveTables, torch.Tensor, torch.Tensor] | None:
    """Fit, pack and unpack a tensor's curve record from its fitted page knots.

    Returns (tables, packed records, the knots the records unpack to), or None when
    `recordable` refuses the knots -- the blob then keeps its float16 knots and its
    meta carries no curve_record. The encoder unpacks what it packed: the third tensor
    is exactly what every decoder gets, and the weights are assigned against its levels.
    """
    if not recordable(y_knots, layout):
        return None
    tables = fit_curve_record(y_knots, layout)
    records = pack_curve_records(y_knots, tables, layout)
    unpacked = unpack_curve_records(records, int(y_knots.shape[0]), tables, layout)
    return tables, records, unpacked


def record_curve_levels(x_knots: torch.Tensor, unpacked_knots: torch.Tensor, bits: int) -> torch.Tensor:
    """The level values a record blob decodes to, before any index picks one.

    The PCHIP of the unpacked knots at the 2^bits grid, the same evaluation
    `eval_spline_quantile_pages` makes from the knots a decoder holds.
    """
    from waeq.math_ops import normalize_coords, pchip_eval

    u_grid = normalize_coords(1 << int(bits), device=unpacked_knots.device, dtype=torch.float32)
    return pchip_eval(x_knots.to(unpacked_knots.device).float(), unpacked_knots.float(), u_grid)


def blob_y_knots(blob: EncodedBlob, num_pages: int, device: torch.device | str) -> torch.Tensor:
    """The float32 knots a page-coded blob decodes from: its own, or the record's.

    A meta with `curve_record` stores the page curves as records instead of float16
    knots: the tables and the packed stream rebuild the knots every decoder gets, as
    `unpack_curve_records` gives them. The records are unpacked on the CPU and moved
    after, so an archive on disk never needs its bytes on the device to decode them.
    """
    from waeq.codecs.curve_record import layout_of, tables_of

    layout = layout_of(blob.meta)
    if layout is None:
        return bytes_to_tensor(
            blob.arrays["y_knots"],
            blob.array_shapes["y_knots"],
            blob.array_dtypes["y_knots"],
            device=device,
        ).float()
    tables = tables_of(
        {
            "curve_templates": bytes_to_tensor(
                blob.arrays["curve_templates"],
                blob.array_shapes["curve_templates"],
                blob.array_dtypes["curve_templates"],
            ),
            "curve_steps": bytes_to_tensor(
                blob.arrays["curve_steps"],
                blob.array_shapes["curve_steps"],
                blob.array_dtypes["curve_steps"],
            ),
        },
        blob.meta,
    )
    records = bytes_to_tensor(
        blob.arrays["knot_records"],
        blob.array_shapes["knot_records"],
        blob.array_dtypes["knot_records"],
    )
    return unpack_curve_records(records, num_pages, tables, layout).to(device=device).float()


def assign_levels_to_pages(
    get_pages: Callable[[int], torch.Tensor],
    levels: torch.Tensor,
    spans: Sequence[tuple[int, int]],
    *,
    bits: int,
    executor: ThreadPoolExecutor | None,
) -> list[bytes]:
    """Assign pages to their nearest level and pack the indices, one byte string a span.

    The decision between the searchsorted shortcut and the brute-force search is made
    once over the whole tensor's levels, and each span's arithmetic is `_assign_to_curve`'s,
    so the concatenated bytes are the whole-tensor assignment whatever the spans are cut to.
    """
    from waeq.math_ops import assign_nearest_levels, pack_bits

    mono = bool(torch.all(levels[:, 1:] >= levels[:, :-1]).item())

    def _job(i: int) -> bytes:
        p0, p1 = spans[i]
        pages = get_pages(i)
        span_levels = levels[p0:p1]
        if mono:
            mids = (0.5 * (span_levels[:, :-1] + span_levels[:, 1:])).contiguous()
            q_idx = torch.searchsorted(mids, pages).to(torch.uint8)
        else:
            q_idx = assign_nearest_levels(pages, span_levels)
        return pack_bits(q_idx.cpu().numpy(), bits)

    return run_chunk_jobs([(lambda i=i: _job(i)) for i in range(len(spans))], executor)


def fit_pchip_blocks_with_record(
    blocks: Callable[[int], torch.Tensor],
    count: int,
    executor: ThreadPoolExecutor | None,
    *,
    bits: int,
    num_knots: int,
    lloyd_iters: int,
    layout: RecordLayout,
) -> tuple[list[tuple[bytes, dict[str, torch.Tensor]]], CurveTables, torch.Tensor] | None:
    """Fit page chunks with the PCHIP fit of today, then give the whole tensor its curve record.

    Two passes, because the tables need every page's knots: the chunks are fitted first
    (the knots are identical to the whole-tensor fit's); the record is then fitted and
    packed over the whole tensor's knots, and the weights are assigned per chunk against
    the knots the records unpack to, which is what the decoder holds. Returns one
    (packed bytes, fitted arrays) pair per chunk plus the record's tables and packed
    stream, or None when `recordable` refuses the knots: the caller then encodes as
    without a record (and fits again, on the ordinary path).
    """
    from waeq.math_ops import fit_spline_quantile_pages

    def _job(i: int) -> dict[str, torch.Tensor]:
        x_knots, y_knots, _ = fit_spline_quantile_pages(
            blocks(i), bits=bits, num_knots=num_knots, lloyd_iters=lloyd_iters,
        )
        # The fit's own indices are dropped: the assignment is redone against the record.
        return {"x_knots": x_knots, "y_knots": y_knots}

    pieces = run_chunk_jobs([(lambda i=i: _job(i)) for i in range(count)], executor)
    y_knots = torch.cat([piece["y_knots"] for piece in pieces], dim=0).contiguous()
    bundle = curve_record_bundle(y_knots, layout)
    if bundle is None:
        return None
    tables, records, unpacked = bundle
    levels = record_curve_levels(pieces[0]["x_knots"], unpacked, bits)
    spans: list[tuple[int, int]] = []
    start = 0
    for piece in pieces:
        spans.append((start, start + int(piece["y_knots"].shape[0])))
        start = spans[-1][1]
    packed = assign_levels_to_pages(blocks, levels, spans, bits=bits, executor=executor)
    return [(packed[i], pieces[i]) for i in range(count)], tables, records

