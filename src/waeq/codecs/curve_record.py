"""The page curve record: a page's eight float16 knots as 67, 73 or 35 bits.

A page of `spline_quantile` stores its curve as eight float16 knots, 128 bits for 512
weights. The knots do not need the room: what a curve costs by is the spacing of its
levels, not their exact positions. So the record keeps the page's largest tail knot in
float16 (the scale M), which end holds it, the other tail as a share of M in 256ths, the
index of one of the tensor's curves, and each inner knot's difference from its curve in
steps of 2^-s_k. docs/curve-records.md fixes the format; this module is its arithmetic
as pure functions over tensors, importing nothing from the codecs, so the codecs, error
compensation and the measurement scripts all read and write the same bytes.

Two properties are load-bearing and under test:

- Every decoder gets the same knots. M has eleven significant bits, the tail eight and
  an inner knot's integer at most thirteen, so each product is exact in float32; a
  decoder rounds once, to float16, ties to even, and takes a running maximum. Nothing
  here rounds twice.
- The fit gives the same bytes whatever the thread count and however the pages were
  fitted in chunks. Its means are exactly rounded sums (`math.fsum`), the rest is numpy
  arithmetic added in a fixed order, and every tie goes to the lowest index.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

TAIL_BITS = 8            # a tail's share of the maximum, in 256ths
SAMPLE_PAGES = 16384     # pages the fit reads when a tensor has more

# A record is 16 bits of maximum, 1 bit of end and TAIL_BITS bits of tail before the
# curve; what follows is log2(curves) bits of curve and 6 * inner_bits bits of residual.
_HEAD_BITS = 16 + 1 + TAIL_BITS
_INNER_KNOTS = 6         # the inner knots, the second through the seventh of a page's eight
_TEMPLATES_LIMIT = 4095  # a curve's coordinate is kept within this, in steps of 2^-s_k
_STEPS_LIMIT = 12        # the finest step a curve's coordinate keeps, 2^-12 of the maximum
_PACK_PAGES = 1 << 16    # pages a packing or unpacking pass holds at once


@dataclass(frozen=True)
class RecordLayout:
    width: int       # bits a page's record
    curves: int      # curves in the tensor's table
    inner_bits: int  # bits an inner knot's difference from its curve


LAYOUTS: dict[int, RecordLayout] = {
    67: RecordLayout(width=67, curves=64, inner_bits=6),
    73: RecordLayout(width=73, curves=64, inner_bits=7),
    35: RecordLayout(width=35, curves=1024, inner_bits=0),
}

# The widths the command line offers. 35 joined 67 and 73 on 2026-12-20, when the benchmark of
# docs/curve-records.md found its paired NLL against float16 knots within two standard errors of
# zero at 4, 5 and 6 bits on Qwen2.5-1.5B-Instruct.
OFFERED: tuple[int, ...] = (67, 73, 35)


@dataclass(frozen=True)
class CurveTables:
    templates: torch.Tensor   # int16, (curves, 6)
    steps: torch.Tensor       # uint8, (6,)


# 2.0 ** -s and 2.0 ** s for every step the tables keep, exact in float32 and float64.
_INV_STEPS_F32 = torch.tensor([2.0 ** -s for s in range(_STEPS_LIMIT + 1)], dtype=torch.float32)
_POW2_F64 = torch.tensor([2.0 ** s for s in range(_STEPS_LIMIT + 1)], dtype=torch.float64)
_INV_POW2_F64 = torch.tensor([2.0 ** -s for s in range(_STEPS_LIMIT + 1)], dtype=torch.float64)
_BIT_WEIGHTS = (1 << torch.arange(8, dtype=torch.int64))


def layout_of(meta: Mapping[str, Any]) -> RecordLayout | None:
    """The layout a blob's meta asks for, or None when it holds no curve_record."""
    width = meta.get("curve_record")
    if width is None:
        return None
    try:
        return LAYOUTS[int(width)]
    except (KeyError, ValueError):
        raise ValueError(f"meta holds curve_record {width!r}, which is not one of {sorted(LAYOUTS)}") from None


def record_bytes(pages: int, layout: RecordLayout) -> int:
    """The bytes a tensor's curves take as records: the stream, the templates and the steps,
    each array padded to eight bytes as the container stores it. Against pages * 16, the
    float16 knots they replace, it says whether a record saves anything."""
    stream = (pages * layout.width + 7) // 8
    return _padded8(stream) + _padded8(layout.curves * _INNER_KNOTS * 2) + _padded8(_INNER_KNOTS)


def recordable(knots: torch.Tensor, layout: RecordLayout) -> bool:
    """Whether a tensor's fitted knots may take the record, as docs/curve-records.md decides.

    The knots must be eight a page and finite, there must be at least as many pages as the
    layout has curves, the record with its tables must take fewer bytes than the float16
    knots it replaces (a small blob would carry a curve table dearer than what the records
    save), and every page's tails must straddle zero: the first knot at most 0, the last
    at least 0. The record also asks at least eight levels (bits 3 to 8), which the
    codec's configuration decides and the caller checks; a fit below eight levels gives
    fewer than eight knots and fails the shape check here already.
    """
    if knots.ndim != 2 or knots.shape[1] != 8:
        return False
    pages = int(knots.shape[0])
    if pages < layout.curves or record_bytes(pages, layout) >= pages * 16:
        return False
    if not bool(torch.isfinite(knots).all().item()):
        return False  # a knot that is not a number is not one of the eight; the record would store it as garbage
    first, last = knots[:, 0], knots[:, -1]
    return bool(torch.all(first <= 0).item() and torch.all(last >= 0).item())


def fit_curve_record(knots: torch.Tensor, layout: RecordLayout, *, sample_pages: int = SAMPLE_PAGES) -> CurveTables:
    """Fit a tensor's curve table and steps from its pages' fitted knots.

    `knots` is (pages, 8), the float16 knots today's page fit gives (a float32 tensor
    that holds float16 values is taken as the float16 values it holds). The fit reads
    every page up to `sample_pages`, else the pages at floor(i * pages / sample_pages),
    leaving pages whose knots are all zero out of it; every page of the tensor is then
    measured against the curves it fitted. Means are exactly rounded sums, distances are
    added in a fixed order and ties go to the lowest index, so the tables come out the
    same whatever the thread count and however the pages were fitted in chunks.

    A tensor whose every knot is zero gets a table of zeros at the default step: its
    pages take records of zeros and decode to zeros.
    """
    if knots.ndim != 2 or knots.shape[1] != 8:
        raise ValueError(f"knots must be (pages, 8), got {tuple(knots.shape)}")
    if sample_pages < 1:
        raise ValueError(f"sample_pages must be at least 1, got {sample_pages}")
    _curve_bits(layout)
    kn = knots.detach().cpu().to(torch.float16).numpy().astype(np.float64)
    scales = np.maximum(np.abs(kn[:, 0]), np.abs(kn[:, 7]))
    picked = _sample_indices(kn.shape[0], int(sample_pages))
    picked = picked[scales[picked] > 0.0]
    if picked.size == 0:
        return CurveTables(
            templates=torch.zeros((layout.curves, _INNER_KNOTS), dtype=torch.int16),
            steps=torch.full((_INNER_KNOTS,), _STEPS_LIMIT, dtype=torch.uint8),
        )
    points = kn[picked, 1:7] / scales[picked, None]
    curves = _lloyd(points, layout.curves)
    assign = _nearest_curve(points, curves)
    templates, steps = _rounded_tables(points, curves, assign, layout.inner_bits)
    return CurveTables(templates=torch.from_numpy(templates), steps=torch.from_numpy(steps))


def pack_curve_records(knots: torch.Tensor, tables: CurveTables, layout: RecordLayout) -> torch.Tensor:
    """The bitstream of one record a page, the first page's at the first bit: uint8, (bytes,).

    Every page's tails must straddle zero, as `recordable` checks; a page whose maximum
    is 0 (its knots all zero, or too small for float16) takes a record of zeros, which
    decodes to zeros. A residual beyond the code's range is clipped to it.
    """
    fields = _page_fields(knots, tables, layout)
    curve_bits = _curve_bits(layout)
    pages = int(fields["maximum"].shape[0])
    if pages == 0:
        return torch.empty(0, dtype=torch.uint8)
    # Chunks end on a byte, so packing in chunks concatenates to the whole tensor's stream.
    step = _byte_step(layout.width)
    chunk = max(step, (_PACK_PAGES // step) * step)
    pieces: list[torch.Tensor] = []
    for start in range(0, pages, chunk):
        stop = min(pages, start + chunk)
        block = torch.zeros((stop - start, layout.width), dtype=torch.uint8)
        _place(block, 0, fields["maximum"][start:stop], 16)
        _place(block, 16, fields["end"][start:stop], 1)
        _place(block, 17, fields["tail"][start:stop], TAIL_BITS)
        _place(block, 25, fields["curve"][start:stop], curve_bits)
        for k in range(_INNER_KNOTS):
            _place(
                block,
                25 + curve_bits + k * layout.inner_bits,
                fields["residual"][start:stop, k],
                layout.inner_bits,
            )
        pieces.append(_bytes_of(block))
    return torch.cat(pieces)


def unpack_curve_records(
    records: torch.Tensor,
    num_pages: int,
    tables: CurveTables,
    layout: RecordLayout,
) -> torch.Tensor:
    """The knots every decoder gets: float16, (pages, 8), monotone.

    Each field's product is exact in float32 and rounds once, to float16, ties to even;
    the eight knots then take a running maximum, which is what makes a page monotone:
    before it, a residual that was clipped, or two fitted knots within a step of each
    other, can put one above the next.
    """
    knots32, knots16 = _decoded_knots(records, num_pages, tables, layout)
    return torch.cummax(knots16, dim=1).values


def curve_record_arrays(tables: CurveTables, records: torch.Tensor) -> dict[str, tuple[bytes, tuple[int, ...], str]]:
    """The three arrays in the form waeq.codecs.base.make_blob takes.

    `knot_records` is the packed stream, uint8; `curve_templates` is int16, (curves, 6);
    `curve_steps` is uint8, (6,). All little-endian, as every array of a blob is.
    """
    stream = bytes(records.detach().cpu().to(torch.uint8).contiguous().numpy().tobytes())
    templates = np.ascontiguousarray(tables.templates.detach().cpu().numpy().astype("<i2", copy=False))
    steps = np.ascontiguousarray(tables.steps.detach().cpu().numpy().astype("u1", copy=False))
    return {
        "knot_records": (stream, (len(stream),), "uint8"),
        "curve_templates": (templates.tobytes(), (int(templates.shape[0]), _INNER_KNOTS), "int16"),
        "curve_steps": (steps.tobytes(), (_INNER_KNOTS,), "uint8"),
    }


def tables_of(arrays: Mapping[str, torch.Tensor], meta: Mapping[str, Any]) -> CurveTables:
    """The tables, from the tensors waeq.codecs.base.bytes_to_tensor gives for the two table arrays."""
    layout = layout_of(meta)
    if layout is None:
        raise ValueError("tables_of needs a meta with curve_record; this blob has no record")
    tables = CurveTables(templates=arrays["curve_templates"], steps=arrays["curve_steps"])
    _checked_tables(tables, layout)
    return tables


# ---------------------------------------------------------------------------
# The layout's numbers
# ---------------------------------------------------------------------------

def _curve_bits(layout: RecordLayout) -> int:
    """The curve field's width, and that the layout's numbers hold together."""
    curve_bits = layout.width - _HEAD_BITS - _INNER_KNOTS * layout.inner_bits
    if curve_bits < 0 or layout.curves != (1 << curve_bits):
        raise ValueError(
            f"a {layout.width}-bit record cannot hold {layout.curves} curves: its width must be "
            f"{_HEAD_BITS} + log2(curves) + {_INNER_KNOTS} * inner_bits"
        )
    return curve_bits


def _checked_tables(tables: CurveTables, layout: RecordLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """The tables as contiguous CPU tensors, or what a layout's tables must look like.

    Exactly the layout's curves: the shaders read the count of curves from the shape of
    `curve_templates` and the width of the record from the meta, and the two must say
    the same layout.
    """
    templates, steps = tables.templates, tables.steps
    if templates.ndim != 2 or tuple(templates.shape) != (layout.curves, _INNER_KNOTS) or templates.dtype != torch.int16:
        raise ValueError(
            f"templates must be int16 ({layout.curves}, {_INNER_KNOTS}), "
            f"got {tuple(templates.shape)} {templates.dtype}"
        )
    if steps.ndim != 1 or tuple(steps.shape) != (_INNER_KNOTS,) or steps.dtype != torch.uint8:
        raise ValueError(f"steps must be uint8 ({_INNER_KNOTS},), got {tuple(steps.shape)} {steps.dtype}")
    if bool((steps.detach().cpu().to(torch.int64) > _STEPS_LIMIT).any()):
        raise ValueError(f"a step must be at most {_STEPS_LIMIT}, got {steps.tolist()}")
    return templates.detach().contiguous().cpu(), steps.detach().cpu()


def _byte_step(width: int) -> int:
    """Pages a packing chunk needs for its bits to end on a byte.

    A chunk whose bits do not end on a byte would leave its padding in the middle of the
    stream, so chunks come in multiples of the page count that makes width a multiple of
    8; the last chunk is padded once, at the stream's end.
    """
    return max(1, 8 // math.gcd(width, 8))


def _padded8(count: int) -> int:
    """A byte count as the container stores its array: to the next multiple of eight."""
    return (count + 7) // 8 * 8


# ---------------------------------------------------------------------------
# The fit: the sample, the curves, the steps
# ---------------------------------------------------------------------------

def _sample_indices(num_pages: int, sample_pages: int) -> np.ndarray:
    """The pages the fit reads: every page up to `sample_pages`, else floor(i * pages / sample_pages)."""
    if num_pages <= sample_pages:
        return np.arange(num_pages, dtype=np.int64)
    return np.arange(sample_pages, dtype=np.int64) * num_pages // sample_pages


def _squared_distances(points: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Squared distance of each point from one curve, the six terms added from the first knot to the last."""
    diff = points - curve
    total = diff[:, 0] * diff[:, 0]
    for k in range(1, diff.shape[1]):
        total = total + diff[:, k] * diff[:, k]
    return total


def _nearest_curve(points: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """Each point's nearest curve, ties to the lowest index (numpy's argmin returns the first minimum)."""
    num_curves = curves.shape[0]
    chunk = max(1, (1 << 21) // num_curves)
    out = np.empty(points.shape[0], dtype=np.int64)
    for start in range(0, points.shape[0], chunk):
        block = points[start:start + chunk]
        diff = block[:, None, :] - curves[None, :, :]
        total = diff[..., 0] * diff[..., 0]
        for k in range(1, block.shape[1]):
            total += diff[..., k] * diff[..., k]
        out[start:block.shape[0] + start] = np.argmin(total, axis=1)
    return out


def _means(points: np.ndarray, assign: np.ndarray, num_curves: int) -> np.ndarray:
    """Each curve's mean, the exactly rounded sum of its points' coordinates over their count.

    A curve with no points is left at 0: the caller moves the empty ones itself, from
    their own positions.
    """
    order = np.argsort(assign, kind="stable")
    ordered = points[order]
    edges = np.searchsorted(assign[order], np.arange(num_curves + 1))
    out = np.zeros((num_curves, points.shape[1]), dtype=np.float64)
    for c in range(num_curves):
        lo, hi = int(edges[c]), int(edges[c + 1])
        if lo == hi:
            continue
        block = ordered[lo:hi]
        for k in range(points.shape[1]):
            out[c, k] = math.fsum(block[:, k].tolist()) / (hi - lo)
    return out


def _lloyd(points: np.ndarray, num_curves: int) -> np.ndarray:
    """Lloyd's algorithm over the sample: the spec's start and its stops.

    The first curve is the point nearest the sample's mean and each next one the point
    farthest from the curves so far (its nearest distance the largest, ties to the
    lowest index). Then up to 25 rounds: every point takes its nearest curve, a curve
    moves to the mean of its points, and an empty one takes the point farthest from
    itself. It stops when a round moves no point.
    """
    n = points.shape[0]
    mean = np.array([math.fsum(points[:, k].tolist()) / n for k in range(points.shape[1])])
    curves = np.empty((num_curves, points.shape[1]), dtype=np.float64)
    curves[0] = points[int(np.argmin(_squared_distances(points, mean)))]
    best = _squared_distances(points, curves[0])
    for c in range(1, num_curves):
        curves[c] = points[int(np.argmax(best))]
        np.minimum(best, _squared_distances(points, curves[c]), out=best)
    assign = _nearest_curve(points, curves)
    for _ in range(25):
        fresh = _means(points, assign, num_curves)
        empty = np.flatnonzero(np.bincount(assign, minlength=num_curves) == 0)
        fresh[empty] = curves[empty]
        for c in empty:
            fresh[c] = points[int(np.argmax(_squared_distances(points, fresh[c])))]
        curves = fresh
        moved = _nearest_curve(points, curves)
        if np.array_equal(moved, assign):
            break
        assign = moved
    return curves


def _rounded_tables(
    points: np.ndarray,
    curves: np.ndarray,
    assign: np.ndarray,
    inner_bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The steps each inner knot keeps and the curves rounded to them.

    The step of knot k covers its residual's 99.9th percentile (`numpy.quantile`,
    linear) with the two's-complement reach of the code, rounded down to a power of
    two and kept between 2^0 and 2^-12; with no residual field, the step is 2^-12.
    The exponent is read with `math.frexp`, so it does not depend on a logarithm's
    last bit. The curves are then rounded to their knots' steps and kept within the
    template.
    """
    steps = np.full(_INNER_KNOTS, _STEPS_LIMIT, dtype=np.uint8)
    if inner_bits > 0:
        reach = (1 << (inner_bits - 1)) - 1
        residual = np.abs(points - curves[assign])
        for k in range(_INNER_KNOTS):
            r = float(np.quantile(residual[:, k], 0.999))
            if r > 0.0:
                steps[k] = min(_STEPS_LIMIT, max(0, math.frexp(reach / r)[1] - 1))
    scaled = np.rint(curves * (2.0 ** steps.astype(np.float64))[None, :])
    templates = np.clip(scaled, -_TEMPLATES_LIMIT, _TEMPLATES_LIMIT).astype(np.int16)
    return templates, steps


# ---------------------------------------------------------------------------
# The records: the fields of every page, their bits, and their knots again
# ---------------------------------------------------------------------------

def _page_fields(knots: torch.Tensor, tables: CurveTables, layout: RecordLayout) -> dict[str, torch.Tensor]:
    """Every page's record fields from its knots, and which pages had a residual clipped.

    The arithmetic of the fields that another implementation would repeat is float64:
    the tail's 256 * |tail| / M and the residual's (knot / M - curve) * 2^s_k round
    half to even from the same expressions the format writes. A page whose maximum is
    0 takes a record of zeros, which clips nothing.
    """
    kn = knots.detach().cpu().to(torch.float16)
    if kn.ndim != 2 or kn.shape[1] != 8:
        raise ValueError(f"knots must be (pages, 8), got {tuple(kn.shape)}")
    templates, steps = _checked_tables(tables, layout)
    first, last = kn[:, 0], kn[:, 7]
    if bool((first > 0).any()) or bool((last < 0).any()):
        raise ValueError(
            "a record needs tails that straddle zero: every page's first knot at most 0 and its last at least 0"
        )
    m16 = torch.maximum(first.abs(), last.abs())
    end = (last.abs() >= first.abs()).to(torch.int64)  # a tie is 1
    m = m16.to(torch.float64)
    safe = torch.where(m > 0, m, torch.ones_like(m))
    other = torch.where(end == 1, first, last)
    t = torch.round(256.0 * other.abs().to(torch.float64) / safe)
    t = t.clamp(max=(1 << TAIL_BITS) - 1).to(torch.int64)
    t = torch.where(m > 0, t, torch.zeros_like(t))
    unit = kn[:, 1:7].to(torch.float64) / safe[:, None]
    rounded = templates.to(torch.float64) * _INV_POW2_F64[steps.to(torch.int64)][None, :]
    curve = _nearest_curve_torch(unit, rounded)
    if layout.inner_bits > 0:
        raw = torch.round((unit - rounded[curve]) * _POW2_F64[steps.to(torch.int64)])
        lo = -(1 << (layout.inner_bits - 1))
        hi = (1 << (layout.inner_bits - 1)) - 1
        clipped = ((raw < lo) | (raw > hi)).any(dim=1)  # a page with any residual past the code
        residual = raw.clamp(min=lo, max=hi).to(torch.int64)
    else:
        residual = torch.zeros((kn.shape[0], _INNER_KNOTS), dtype=torch.int64)
        clipped = torch.zeros((kn.shape[0],), dtype=torch.bool)
    zero = m == 0
    maximum = m16.view(torch.int16).to(torch.int64) & 0xFFFF
    return {
        "maximum": torch.where(zero, torch.zeros_like(maximum), maximum),
        "end": torch.where(zero, torch.zeros_like(end), end),
        "tail": torch.where(zero, torch.zeros_like(t), t),
        "curve": torch.where(zero, torch.zeros_like(curve), curve),
        "residual": torch.where(zero[:, None], torch.zeros_like(residual), residual),
        "clipped": clipped & ~zero,
    }


def _nearest_curve_torch(points: torch.Tensor, curves: torch.Tensor) -> torch.Tensor:
    """Each point's nearest curve in torch, the six terms added from the first knot to the last.

    torch's argmin returns the first minimum, so ties go to the lowest index as the
    fit's numpy assignment does. Chunks keep the (points, curves, 6) distance cube
    small; the chunks change no result, each point's distance cube row is its own.
    """
    num_curves = curves.shape[0]
    chunk = max(1, (1 << 20) // num_curves)
    out = torch.empty(points.shape[0], dtype=torch.int64)
    for start in range(0, points.shape[0], chunk):
        block = points[start:start + chunk]
        diff = block[:, None, :] - curves[None, :, :]
        total = diff[..., 0] * diff[..., 0]
        for k in range(1, block.shape[1]):
            total = total + diff[..., k] * diff[..., k]
        out[start:block.shape[0] + start] = torch.argmin(total, dim=1)
    return out


def _place(block: torch.Tensor, offset: int, values: torch.Tensor, nbits: int) -> None:
    """Write a field's bits into the block's columns, least significant bit first."""
    if nbits == 0:
        return
    shifts = torch.arange(nbits, dtype=torch.int64)
    block[:, offset:offset + nbits] = ((values[:, None] >> shifts) & 1).to(torch.uint8)


def _bytes_of(block: torch.Tensor) -> torch.Tensor:
    """A block of record bits as bytes: eight bits a byte, least significant first."""
    flat = block.reshape(-1)
    pad = (-flat.numel()) % 8
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)])
    words = flat.reshape(-1, 8).to(torch.int64)
    return (words * _BIT_WEIGHTS[None, :]).sum(dim=1).to(torch.uint8)


def _field_value(bits: torch.Tensor, offset: int, nbits: int) -> torch.Tensor:
    """A field's unsigned value, built from the block's columns bit by bit."""
    value = torch.zeros(bits.shape[0], dtype=torch.int64)
    for j in range(nbits):
        value |= bits[:, offset + j].to(torch.int64) << j
    return value


def _decoded_knots(
    records: torch.Tensor,
    num_pages: int,
    tables: CurveTables,
    layout: RecordLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The records' knots as the decoder's exact float32 products, and rounded to float16.

    The running maximum of `unpack_curve_records` is not taken here, so the exactness
    of each knot can be checked against the rational its fields write.
    """
    rec = records.detach().cpu().to(torch.uint8).reshape(-1)
    pages = int(num_pages)
    if pages < 0:
        raise ValueError(f"num_pages must not be negative, got {pages}")
    curve_bits = _curve_bits(layout)
    want = (pages * layout.width + 7) // 8
    if rec.numel() != want:
        raise ValueError(
            f"the record stream holds {rec.numel()} bytes but {pages} pages of "
            f"{layout.width} bits need {want}"
        )
    templates, steps = _checked_tables(tables, layout)
    steps_list = steps.to(torch.int64).tolist()
    knots32 = torch.empty((pages, 8), dtype=torch.float32)
    for start in range(0, pages, _PACK_PAGES):
        stop = min(pages, start + _PACK_PAGES)
        n = stop - start
        bits = torch.empty((n, layout.width), dtype=torch.uint8)
        page_idx = torch.arange(start, stop, dtype=torch.int64)
        for b in range(layout.width):
            at = page_idx * layout.width + b
            bits[:, b] = (rec[at >> 3] >> (at & 7)) & 1
        maximum = _field_value(bits, 0, 16)
        m16 = torch.where(maximum < 0x8000, maximum, maximum - 0x10000).to(torch.int16).view(torch.float16)
        end = bits[:, 16]
        tail = _field_value(bits, 17, TAIL_BITS)
        curve = _field_value(bits, 25, curve_bits)
        m = m16.to(torch.float32)
        held = torch.where(end != 0, m, -m)
        share = tail.to(torch.float32) * m * (2.0 ** -TAIL_BITS)
        other = torch.where(end != 0, -share, share)
        other = torch.where(tail == 0, torch.zeros_like(other), other)
        combined = templates[curve].to(torch.int64)
        if layout.inner_bits > 0:
            for k in range(_INNER_KNOTS):
                off = 25 + curve_bits + k * layout.inner_bits
                v = _field_value(bits, off, layout.inner_bits)
                half = 1 << (layout.inner_bits - 1)
                combined[:, k] += torch.where(v >= half, v - (1 << layout.inner_bits), v)
        inner = torch.empty((n, _INNER_KNOTS), dtype=torch.float32)
        for k in range(_INNER_KNOTS):
            factor = float(_INV_STEPS_F32[steps_list[k]])
            inner[:, k] = combined[:, k].to(torch.float32) * m * factor
        knots32[start:stop, 0] = torch.where(end != 0, other, held)
        knots32[start:stop, 1:7] = inner
        knots32[start:stop, 7] = torch.where(end != 0, held, other)
    # A knot that is zero is +0, the pattern 0x0000, whatever the maximum made of the two
    # zeros: -M with M = 0 and a negative template times M = 0 both make -0.0, and x + 0.0
    # turns a -0.0 into a +0.0 and changes no other value.
    return knots32, knots32.to(torch.float16) + 0.0
