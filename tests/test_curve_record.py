"""Unit tests for the page curve record: the layout by hand, the decoder's exactness, the fit's determinism."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from waeq.codecs.base import bytes_to_tensor
from waeq.codecs.curve_record import (
    LAYOUTS,
    OFFERED,
    SAMPLE_PAGES,
    TAIL_BITS,
    CurveTables,
    RecordLayout,
    _decoded_knots,
    _lloyd,
    _page_fields,
    _rounded_tables,
    _sample_indices,
    curve_record_arrays,
    fit_curve_record,
    layout_of,
    pack_curve_records,
    record_bytes,
    recordable,
    tables_of,
    unpack_curve_records,
)
from waeq.math_ops import _assign_to_curve, fit_spline_quantile_pages, normalize_coords, pchip_eval

WIDTHS = (67, 73, 35)


def _layout(width: int) -> RecordLayout:
    return LAYOUTS[width]


def _curve_bits(width: int) -> int:
    return width - 25 - 6 * _layout(width).inner_bits


def _f16_bits(x: float) -> int:
    return int(np.array([x], dtype=np.float16).view(np.uint16)[0])


def _bits_f16(bits: int) -> np.float16:
    return np.array([bits], dtype=np.uint16).view(np.float16)[0]


def _record_int(width: int, maximum: int, end: int, tail: int, curve: int, residuals: tuple[int, ...]) -> int:
    """A record's integer, its fields written least significant bit first as the format's table says."""
    layout = _layout(width)
    assert len(residuals) == 6 and (layout.inner_bits > 0 or not any(residuals))
    value = maximum | (end << 16) | (tail << 17) | (curve << 25)
    for k, resid in enumerate(residuals):
        value |= (resid & ((1 << layout.inner_bits) - 1)) << (25 + _curve_bits(width) + k * layout.inner_bits)
    assert 0 <= value < (1 << width)
    return value


def _stream(width: int, records: list[int]) -> bytes:
    """The bitstream by hand: page p's record at bit p * width, little bit-order, bytes little-endian."""
    value = 0
    for p, rec in enumerate(records):
        value |= rec << (p * width)
    return value.to_bytes((len(records) * width + 7) // 8, "little")


def _hand_tables(width: int) -> CurveTables:
    """Hand-made tables whose every value is known: small templates at a step that divides them evenly."""
    layout = _layout(width)
    templates = torch.zeros((layout.curves, 6), dtype=torch.int16)
    for c in range(layout.curves):
        for k in range(6):
            if width == 35:
                templates[c, k] = ((c * 7 + k * 13) % 17 - 8) * 100
            else:
                templates[c, k] = (c * 7 + k * 13) % 17 - 8
    return CurveTables(templates=templates, steps=torch.full((6,), 3 if width != 35 else 12, dtype=torch.uint8))


def _hand_knots(width: int, fields: dict, tables: CurveTables) -> np.ndarray:
    """The knots the definition gives: exact rationals, rounded once to float16, then the running maximum."""
    layout = _layout(width)
    m = Fraction(float(_bits_f16(fields["maximum"])))
    templ = tables.templates[fields["curve"]].to(torch.int64).numpy().tolist()
    steps = tables.steps.numpy().tolist()
    held = m if fields["end"] else -m
    other = m * Fraction((-1 if fields["end"] else 1) * fields["tail"], 1 << TAIL_BITS) if fields["tail"] else Fraction(0)
    inner = [m * Fraction(int(templ[k]) + int(fields["residuals"][k]), 2 ** int(steps[k])) for k in range(6)]
    ordered = [other, *inner, held] if fields["end"] else [held, *inner, other]
    exact32 = np.array([np.float32(float(v)) for v in ordered], dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):  # a record past float16's reach overflows, as the decoder's does
        return np.maximum.accumulate(exact32.astype(np.float16))


def _fields(maximum: int, end: int, tail: int, curve: int, residuals: tuple[int, ...]) -> dict:
    return {"maximum": maximum, "end": end, "tail": tail, "curve": curve, "residuals": residuals}


def _heavy_pages(seed: int, pages: int) -> torch.Tensor:
    """Heavy-tailed weights as a page tensor: Student-t, the tails a page's curve exists for."""
    rng = np.random.default_rng(seed)
    return torch.from_numpy((rng.standard_t(3.0, (pages, 512)) * 0.05).astype(np.float32))


def _snr_db(truth: torch.Tensor, back: torch.Tensor) -> float:
    return float(10 * torch.log10(truth.double().pow(2).sum() / (truth.double() - back.double()).pow(2).sum()))


# ---------------------------------------------------------------------------
# The layouts and their meta
# ---------------------------------------------------------------------------

def test_the_layouts_hold_their_numbers() -> None:
    assert OFFERED == (67, 73, 35)
    for width, (curves, inner) in {67: (64, 6), 73: (64, 7), 35: (1024, 0)}.items():
        layout = _layout(width)
        assert (layout.width, layout.curves, layout.inner_bits) == (width, curves, inner)
        # 16 bits of maximum, 1 of end, 8 of tail, log2(curves) of curve, 6 * inner_bits of residual
        assert width == 16 + 1 + 8 + int(math.log2(curves)) + 6 * inner
    assert layout_of({}) is None
    assert layout_of({"curve_record": 67}) is _layout(67)
    assert layout_of({"curve_record": "35"}) is _layout(35)
    with pytest.raises(ValueError, match="not one of"):
        layout_of({"curve_record": 36})


# ---------------------------------------------------------------------------
# The layout by hand
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("width", WIDTHS)
def test_a_record_written_by_hand_unpacks_to_hand_computed_knots(width: int) -> None:
    """Fields to bytes with nothing but the table in docs/curve-records.md, and back to knots."""
    layout = _layout(width)
    tables = _hand_tables(width)
    residuals = (0,) * 6
    cases = [
        # end 1: the last knot is +M, the first the other tail, negative
        _fields(_f16_bits(4.0), 1, 128, 3, residuals),  # first knot -2.0
        # end 0: the first knot is -M, the last the other tail, positive
        _fields(_f16_bits(4.0), 0, 96, 5, residuals),  # last knot 1.5
        # t = 0: the other tail is +0
        _fields(_f16_bits(4.0), 1, 0, 0, residuals),
        # a page of all zeros: a record of zeros
        _fields(0, 0, 0, 0, residuals),
        # a tie of tail magnitudes: end 1, and the tail tops out at 255/256
        _fields(_f16_bits(4.0), 1, 255, 2, residuals),
    ]
    if layout.inner_bits > 0:
        lo, hi = -(1 << (layout.inner_bits - 1)), (1 << (layout.inner_bits - 1)) - 1
        cases.append(_fields(_f16_bits(2.0), 0, 8, 1, (lo, hi, lo, hi, lo, hi)))
        # a page whose residual pushes one inner knot past the next: the running maximum holds it up
        cases.append(_fields(_f16_bits(4.0), 1, 128, 3, (1, -1, 0, 2, -2, 3)))
    records = [_record_int(width, **case) for case in cases]
    records_tensor = torch.from_numpy(np.frombuffer(_stream(width, records), dtype=np.uint8).copy())
    back = unpack_curve_records(records_tensor, len(records), tables, layout)
    want = np.stack([_hand_knots(width, case, tables) for case in cases])
    assert back.dtype == torch.float16 and back.shape == (len(records), 8)
    assert torch.equal(back, torch.from_numpy(want))
    # the stream is the length the format says, even when the records do not fill the last byte
    assert records_tensor.numel() == (len(records) * width + 7) // 8


@pytest.mark.parametrize("width", WIDTHS)
def test_knots_packed_by_the_module_are_the_hand_written_bytes(width: int) -> None:
    """Knots whose fields are known pack to the bytes the hand writer makes, and come back the same."""
    layout = _layout(width)
    tables = _hand_tables(width)
    curve = 3
    m = 4.0
    if width == 35:
        # no residual field: the curve carries the inner knots at the default step of 2^-12
        step = 12
        templates = [-512, -256, 0, 256, 512, 1024]
        inner = [t * m / 4096 for t in templates]  # [-0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    else:
        step = 3
        templates = [-4, -2, 1, 2, 4, 6]
        inner = [t * m / 8 for t in templates]  # [-2.0, -1.0, 0.5, 1.0, 2.0, 3.0]
    tables.templates[curve] = torch.tensor(templates, dtype=torch.int16)
    tables.steps[:] = step
    knots = torch.tensor([[-2.0, *inner, m]], dtype=torch.float16)
    # maximum 4.0, end 1 (|last| the larger), tail 128 (|-2| is half of 4), curve 3, residuals 0
    fields = _fields(_f16_bits(m), 1, 128, curve, (0,) * 6)
    by_hand = torch.from_numpy(np.frombuffer(_stream(width, [_record_int(width, **fields)]), dtype=np.uint8).copy())
    packed = pack_curve_records(knots, tables, layout)
    assert torch.equal(packed, by_hand)
    assert torch.equal(unpack_curve_records(packed, 1, tables, layout), knots)
    # the tie packs as end 1 with the tail at its top, and decodes a shade inside -M
    tied = torch.tensor([[-m, *inner, m]], dtype=torch.float16)
    fields_tied = _fields(_f16_bits(m), 1, 255, curve, (0,) * 6)
    by_hand_tied = torch.from_numpy(
        np.frombuffer(_stream(width, [_record_int(width, **fields_tied)]), dtype=np.uint8).copy()
    )
    assert torch.equal(pack_curve_records(tied, tables, layout), by_hand_tied)
    back = unpack_curve_records(by_hand_tied, 1, tables, layout)
    assert float(back[0, 0]) == float(-255.0 / 256 * m) and float(back[0, 7]) == m
    # a knot of -0.0 has no magnitude: the tail takes +0 and decodes as +0, never -0
    zero_tail = torch.tensor([[-0.0, *inner, m]], dtype=torch.float16)
    back_zero = unpack_curve_records(pack_curve_records(zero_tail, tables, layout), 1, tables, layout)
    assert int(back_zero[0, 0].view(torch.int16)) == 0  # +0.0, bit for bit
    # a page of all zeros packs a record of zeros and decodes to zeros
    zeros = torch.zeros((1, 8), dtype=torch.float16)
    zero_record = pack_curve_records(zeros, tables, layout)
    assert zero_record.eq(0).all() and zero_record.numel() == (width + 7) // 8
    assert torch.equal(unpack_curve_records(zero_record, 1, tables, layout), zeros)


def test_the_running_maximum_holds_a_clipped_inner_knot_up() -> None:
    """A residual that pushes an inner knot past its neighbour is caught by the running maximum."""
    width = 67
    layout = _layout(width)
    tables = _hand_tables(width)
    tables.templates[3] = 0  # the inner knots come from the residuals alone
    fields = _fields(_f16_bits(4.0), 1, 128, 3, (2, -2, 0, 4, -4, 6))
    # inner knots 4 * (0 + resid) / 8: [1, -1, 0, 2, -2, 3]; tails -2 and +4
    back = unpack_curve_records(
        torch.from_numpy(np.frombuffer(_stream(width, [_record_int(width, **fields)]), dtype=np.uint8).copy()),
        1, tables, layout,
    )
    want = np.maximum.accumulate(np.array([-2.0, 1.0, -1.0, 0.0, 2.0, -2.0, 3.0, 4.0], dtype=np.float16))
    assert torch.equal(back, torch.from_numpy(want.reshape(1, 8)))
    assert float(back[0, 2]) == 1.0 and float(back[0, 5]) == 2.0


def test_the_records_of_several_pages_sit_one_after_the_other() -> None:
    """Three records share a stream; page 1's first bit follows page 0's last, at width 67 an odd number."""
    width = 67
    layout = _layout(width)
    tables = _hand_tables(width)
    cases = [
        _fields(_f16_bits(4.0), 1, 128, 3, (0,) * 6),
        _fields(_f16_bits(2.0), 0, 64, 9, (0,) * 6),
        _fields(_f16_bits(8.0), 1, 255, 63, (0,) * 6),
    ]
    records = torch.from_numpy(np.frombuffer(_stream(width, [_record_int(width, **c) for c in cases]), dtype=np.uint8).copy())
    assert records.numel() == (3 * width + 7) // 8  # 201 bits: 25 bytes and a bit
    back = unpack_curve_records(records, 3, tables, layout)
    want = np.stack([_hand_knots(width, c, tables) for c in cases])
    assert torch.equal(back, torch.from_numpy(want))


# ---------------------------------------------------------------------------
# The decoder's exactness
# ---------------------------------------------------------------------------

def test_random_records_decode_to_the_exact_rationals_rounded_once() -> None:
    """The float32 knots are the exact rationals the fields write; float16 is their single rounding."""
    rng = np.random.default_rng(5)
    width = 73
    layout = _layout(width)
    tables = _hand_tables(width)
    pages = 64
    cases = []
    for _ in range(pages):
        magnitude = float(np.float16(2.0 ** rng.uniform(-20.0, 16.0)))
        cases.append(_fields(
            _f16_bits(magnitude),
            int(rng.integers(2)),
            int(rng.integers(0, 256)),
            int(rng.integers(0, 64)),
            tuple(int(v) for v in rng.integers(-64, 64, 6)),
        ))
    cases.append(_fields(_f16_bits(65504.0), 1, 255, 63, (-64, 63, -64, 63, -64, 63)))  # the largest float16
    cases.append(_fields(_f16_bits(2.0 ** -24), 0, 1, 0, (-64, 63, 0, 1, -1, 2)))  # the smallest subnormal step
    records = torch.from_numpy(np.frombuffer(_stream(width, [_record_int(width, **c) for c in cases]), dtype=np.uint8).copy())
    knots32, knots16 = _decoded_knots(records, len(cases), tables, layout)
    for p, case in enumerate(cases):
        m = Fraction(float(_bits_f16(case["maximum"])))
        templ = tables.templates[case["curve"]].to(torch.int64).numpy().tolist()
        steps = tables.steps.numpy().tolist()
        held = m if case["end"] else -m
        other = m * Fraction((-1 if case["end"] else 1) * case["tail"], 1 << TAIL_BITS)
        inner = [m * Fraction(int(templ[k]) + int(case["residuals"][k]), 2 ** int(steps[k])) for k in range(6)]
        ordered = [other, *inner, held] if case["end"] else [held, *inner, other]
        for k, value in enumerate(ordered):
            # the float32 knot is the exact rational, bit for bit: the product is exact
            assert np.float32(float(value)) == float(knots32[p, k].item()), (p, k)
            assert Fraction(float(knots32[p, k].item())) == value
        # one rounding, to float16, ties to even, from the exact value (a record past float16's
        # reach overflows, and torch and numpy overflow the same way)
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = np.array([np.float16(float(value)) for value in ordered], dtype=np.float16)
            assert np.array_equal(knots16[p].numpy(), rounded)
    back = unpack_curve_records(records, len(cases), tables, layout)
    assert back.dtype == torch.float16
    # every knot is a float16 value, and the running maximum is the last thing that touches them
    assert torch.equal(back.float().to(torch.float16), back)
    with np.errstate(over="ignore", invalid="ignore"):
        monotone = [i for i in range(len(cases)) if np.all(np.diff(_hand_knots(width, cases[i], tables).astype(np.float32)) >= 0)]
    assert monotone  # the random draw made some monotone records; on them the maximum changes nothing
    want = np.stack([_hand_knots(width, cases[i], tables) for i in monotone])
    assert torch.equal(back[monotone], torch.from_numpy(want))


# ---------------------------------------------------------------------------
# The fit's pieces, by hand
# ---------------------------------------------------------------------------

def _points(rows: list[float]) -> np.ndarray:
    """(n, 6) points that differ only in their first knot, so distances are hand arithmetic."""
    return np.array([[v, 0.0, 0.0, 0.0, 0.0, 0.0] for v in rows], dtype=np.float64)


def test_the_curves_start_at_the_mean_and_the_farthest_points() -> None:
    points = _points([0.0, 1.0, 3.0, 10.0])
    curves = _lloyd(points, 2)
    # the mean is 3.5; its nearest point is 3; the farthest from {3} is 10; then 0, 1 and 3 sit
    # with their own start, whose mean is 4/3, and no point moves again
    assert curves[1, 0] == 10.0
    assert curves[0, 0] == pytest.approx(4.0 / 3.0)


def test_an_empty_curve_takes_the_point_farthest_from_itself() -> None:
    points = _points([0.0, 1.0, 2.0])
    curves = _lloyd(points, 4)
    # the start is 1, its nearest; then 0 and 2, and the fourth curve takes the point 0 again
    # (nothing is farther from the curves so far), so every point sits with one of the first
    # three and the fourth is empty. It takes the point farthest from itself, 2; without that
    # move it would still sit at 0 and the fourth curve would never come back.
    assert sorted(curves[:, 0].tolist()) == [0.0, 1.0, 2.0, 2.0]


def test_the_steps_come_from_the_999th_percentile_of_the_residual() -> None:
    points = np.array([[v, 0.0, 0.0, 0.0, 0.0, 0.0] for v in (0.0, 1.0, 2.0, 3.0)], dtype=np.float64)
    curves = np.zeros((1, 6), dtype=np.float64)
    assign = np.zeros(4, dtype=np.int64)
    templates, steps = _rounded_tables(points, curves, assign, 6)
    # the residual is the point itself; its 99.9th percentile, linear, is 2.997, and
    # floor(log2(31 / 2.997)) is 3
    assert steps[0] == 3
    templates, steps = _rounded_tables(np.zeros((4, 6)), np.zeros((1, 6)), assign, 6)
    assert steps.tolist() == [12] * 6  # no residual at all: the default step
    huge = np.full((4, 6), 1.0e9)
    templates, steps = _rounded_tables(huge, np.zeros((1, 6)), assign, 6)
    assert steps.tolist() == [0] * 6  # kept at 0 from below
    # with no residual field the step is the default and the templates carry the knots
    templates, steps = _rounded_tables(points, np.full((1, 6), 1000.0 / 4096), assign, 0)
    assert steps.tolist() == [12] * 6 and templates[0, 0] == 1000


def test_the_templates_round_half_to_even_and_clip() -> None:
    curves = np.array([[2.5 / 256, -1.5 / 256, 4095.5 / 256, -5000.0 / 256, 0.125, -0.125]], dtype=np.float64)
    points = curves + 0.3  # a residual whose 99.9th percentile lands the step at 2^-8
    templates, steps = _rounded_tables(points, curves, np.zeros(1, dtype=np.int64), 8)
    assert steps.tolist() == [8] * 6  # floor(log2(127 / 0.3)) is 8, so a template counts in 1/256ths
    # curves * 256: 2.5 rounds to 2 (even), -1.5 to -2 (even), 4095.5 to 4096 and clips to 4095,
    # -5000 clips to -4095
    assert templates[0, 0] == 2 and templates[0, 1] == -2
    assert templates[0, 2] == 4095 and templates[0, 3] == -4095


# ---------------------------------------------------------------------------
# The fit of a whole tensor
# ---------------------------------------------------------------------------

def test_the_sample_is_what_the_formula_says_and_the_fit_reads_nothing_else() -> None:
    """A tensor with more pages than the sample holds fits the same as its sampled pages alone."""
    rng = np.random.default_rng(7)
    knots = torch.from_numpy((rng.standard_t(3.0, (17000, 8)) * 0.05).astype(np.float16))
    knots[::50] = 0.0  # pages of all zeros, left out of the sample
    layout = _layout(67)
    full = fit_curve_record(knots, layout)
    picked = np.floor(np.arange(SAMPLE_PAGES) * 17000 // SAMPLE_PAGES).astype(np.int64)
    picked = picked[knots[picked].abs().amax(1) > 0]  # the formula, then the zero pages, by hand
    subset = fit_curve_record(knots[picked], layout)  # every page of the subset is the same sample, in order
    assert torch.equal(full.templates, subset.templates) and torch.equal(full.steps, subset.steps)
    assert _sample_indices(17000, SAMPLE_PAGES).tolist()[:3] == [0, 1, 2]
    assert _sample_indices(17000, SAMPLE_PAGES)[-1] == 16998
    assert _sample_indices(100, SAMPLE_PAGES).tolist() == list(range(100))
    # a tensor of all-zero knots gets zero tables and its pages pack to records of zeros
    zero_tables = fit_curve_record(torch.zeros((64, 8), dtype=torch.float16), layout)
    assert zero_tables.templates.eq(0).all() and zero_tables.steps.eq(12).all()
    zero_records = pack_curve_records(torch.zeros((64, 8), dtype=torch.float16), zero_tables, layout)
    assert zero_records.eq(0).all() and zero_records.numel() == (64 * 67 + 7) // 8


def test_pages_fitted_in_chunks_give_the_same_knots_and_the_same_record() -> None:
    pages = _heavy_pages(11, 3000)
    whole_x, whole_y, _ = fit_spline_quantile_pages(pages, bits=4, num_knots=8)
    pieces = []
    at = 0
    for size in (1, 737, 1111, 29, 1122):
        piece_x, piece_y, _ = fit_spline_quantile_pages(pages[at:at + size], bits=4, num_knots=8)
        pieces.append(piece_y)
        at += size
    assert at == pages.shape[0]
    chunked_y = torch.cat(pieces)
    assert torch.equal(whole_y, chunked_y)  # the knots the chunks give are the whole tensor's
    for width in (67, 35):
        layout = _layout(width)
        whole = pack_curve_records(whole_y, fit_curve_record(whole_y, layout), layout)
        chunked = pack_curve_records(chunked_y, fit_curve_record(chunked_y, layout), layout)
        assert whole.numel() == (3000 * width + 7) // 8
        assert torch.equal(whole, chunked)


def test_the_fit_and_the_pack_do_not_depend_on_the_thread_count() -> None:
    pages = _heavy_pages(12, 512)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        x_knots, y16, _ = fit_spline_quantile_pages(pages, bits=4, num_knots=8)
        bytes_low = []
        for width in WIDTHS:
            layout = _layout(width)
            tables = fit_curve_record(y16, layout)
            bytes_low.append((
                tables.templates.numpy().tobytes(),
                tables.steps.numpy().tobytes(),
                bytes(pack_curve_records(y16, tables, layout).numpy()),
            ))
        torch.set_num_threads(8)
        bytes_high = []
        for width in WIDTHS:
            layout = _layout(width)
            tables = fit_curve_record(y16, layout)
            bytes_high.append((
                tables.templates.numpy().tobytes(),
                tables.steps.numpy().tobytes(),
                bytes(pack_curve_records(y16, tables, layout).numpy()),
            ))
    finally:
        torch.set_num_threads(old)
    assert bytes_low == bytes_high


# ---------------------------------------------------------------------------
# The fallback conditions and the round trip
# ---------------------------------------------------------------------------

def _straddling_knots(pages: int) -> torch.Tensor:
    rng = np.random.default_rng(21)
    knots = torch.from_numpy((rng.standard_t(3.0, (pages, 8)) * 0.05).astype(np.float16))
    knots[:, 0] = -knots[:, 0].abs() - 0.01
    knots[:, 7] = knots[:, 7].abs() + 0.01
    return knots


def test_the_fallback_conditions() -> None:
    # The record is taken from the first page count at which it and its tables are smaller than
    # the float16 knots they replace, as the container stores the three arrays. The counts are
    # worked out from the format: 67 bits a page against 16 bytes, 768 bytes of templates and 8
    # of steps; so for 73; and for 35, with 12,288 bytes of templates.
    for width, first in ((67, 103), (73, 115), (35, 1059)):
        layout = _layout(width)
        assert record_bytes(first, layout) < 16 * first
        assert record_bytes(first - 1, layout) >= 16 * (first - 1)
        assert recordable(_straddling_knots(first), layout)
        assert not recordable(_straddling_knots(first - 1), layout)  # the tables outweigh the saving
        assert not recordable(_straddling_knots(layout.curves - 1), layout)  # fewer pages than curves
        assert not recordable(_straddling_knots(first)[:, :7], layout)  # the fit gave 7 knots
        strays = _straddling_knots(first)
        strays[3, 0] = 0.02  # a first knot above zero
        assert not recordable(strays, layout)
        strays = _straddling_knots(first)
        strays[3, 7] = -0.02  # a last knot below zero
        assert not recordable(strays, layout)
        strays = _straddling_knots(first)
        strays[3, 4] = float("nan")  # the tails cannot be compared, so the page is not recordable
        assert not recordable(strays, layout)


def test_what_a_record_takes_is_what_the_arrays_hold() -> None:
    for width in WIDTHS:
        layout = _layout(width)
        pages = 517  # a stream that does not end on a byte at any of the widths
        _x, y16, _ = fit_spline_quantile_pages(_heavy_pages(19, pages), bits=4, num_knots=8)
        tables = fit_curve_record(y16, layout)
        records = pack_curve_records(y16, tables, layout)
        arrays = curve_record_arrays(tables, records)
        held = sum(-(-len(raw) // 8) * 8 for raw, _shape, _dtype in arrays.values())
        assert record_bytes(pages, layout) == held


def test_packing_refuses_tails_that_do_not_straddle() -> None:
    tables = _hand_tables(67)
    bad = torch.zeros((1, 8), dtype=torch.float16)
    bad[0, 0] = 0.5  # a first knot above zero
    with pytest.raises(ValueError, match="straddle"):
        pack_curve_records(bad, tables, _layout(67))
    bad[0, 0], bad[0, 7] = -0.5, -0.25  # a last knot below zero
    with pytest.raises(ValueError, match="straddle"):
        pack_curve_records(bad, tables, _layout(67))


@pytest.mark.parametrize("width", (67, 73))
def test_fitted_knots_round_trip_through_the_record(width: int) -> None:
    pages = _heavy_pages(13, 200)  # 200 records of 67 or 73 bits do not fill their last byte
    x_knots, y16, _ = fit_spline_quantile_pages(pages, bits=4, num_knots=8)
    layout = _layout(width)
    assert recordable(y16, layout)
    tables = fit_curve_record(y16, layout)
    records = pack_curve_records(y16, tables, layout)
    assert records.numel() == (200 * width + 7) // 8
    back = unpack_curve_records(records, 200, tables, layout)
    assert torch.isfinite(back).all()
    assert bool((back[:, 1:] >= back[:, :-1]).all())  # monotone, always
    # the held tail is the fitted knot, bit for bit
    m = torch.maximum(y16[:, 0].abs(), y16[:, 7].abs())
    end = y16[:, 7].abs() >= y16[:, 0].abs()
    held_got = torch.where(end, back[:, 7], back[:, 0])
    held_want = torch.where(end, y16[:, 7], y16[:, 0])
    assert torch.equal(held_got, held_want)
    # the other tail is within half a 256th of the maximum of the fitted knot
    other_got = torch.where(end, back[:, 0], back[:, 7])
    other_want = torch.where(end, y16[:, 0], y16[:, 7])
    assert bool(((other_got - other_want).abs() <= m / (1 << TAIL_BITS)).all())
    # an unclipped inner knot is within a step of its curve of the fitted knot
    fields = _page_fields(y16, tables, layout)
    step = m[:, None] * (2.0 ** -tables.steps.to(torch.int64).to(torch.float32))[None, :]
    inner_err = (back[:, 1:7].float() - y16[:, 1:7]).abs()
    assert bool((inner_err[~fields["clipped"]] <= 2.0 * step[~fields["clipped"]]).all())


def test_a_clipped_residual_is_caught_and_the_knots_stay_monotone() -> None:
    pages = _heavy_pages(14, 128)
    x_knots, y16, _ = fit_spline_quantile_pages(pages, bits=4, num_knots=8)
    layout = _layout(67)
    tables = fit_curve_record(y16, layout)
    forced = y16.clone()
    forced[0, 1:7] = 2.0 * y16[0, 7]  # every inner knot past the maximum: no curve's residual can fit
    fields = _page_fields(forced, tables, layout)
    assert bool(fields["clipped"][0])
    back = unpack_curve_records(pack_curve_records(forced, tables, layout), 128, tables, layout)
    assert bool((back[:, 1:] >= back[:, :-1]).all())  # monotone, even where a residual was clipped


# ---------------------------------------------------------------------------
# Quality: the record scores like the float16 knots it replaces
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("width", (67, 73))
@pytest.mark.parametrize("bits", (4, 6))
def test_the_record_scores_like_the_float16_knots_on_heavy_tails(width: int, bits: int) -> None:
    pages = _heavy_pages(17, 128)
    x_knots, y16, _ = fit_spline_quantile_pages(pages, bits=bits, num_knots=8)
    u = normalize_coords(1 << bits)
    levels = pchip_eval(x_knots, y16, u)
    ref = torch.gather(levels, 1, _assign_to_curve(pages, levels).to(torch.int64))
    layout = _layout(width)
    tables = fit_curve_record(y16, layout)
    back = unpack_curve_records(pack_curve_records(y16, tables, layout), 128, tables, layout)
    levels_back = pchip_eval(x_knots, back.float(), u)
    rec = torch.gather(levels_back, 1, _assign_to_curve(pages, levels_back).to(torch.int64))
    delta = _snr_db(pages, rec) - _snr_db(pages, ref)
    assert abs(delta) <= 0.05, (width, bits, delta)


# ---------------------------------------------------------------------------
# The arrays and the tables of an archive
# ---------------------------------------------------------------------------

def test_the_arrays_round_trip_through_bytes_and_the_meta_says_the_layout() -> None:
    pages = _heavy_pages(15, 64)
    _x, y16, _ = fit_spline_quantile_pages(pages, bits=4, num_knots=8)
    layout = _layout(67)
    tables = fit_curve_record(y16, layout)
    records = pack_curve_records(y16, tables, layout)
    arrays = curve_record_arrays(tables, records)
    assert set(arrays) == {"knot_records", "curve_templates", "curve_steps"}
    assert arrays["knot_records"][1] == (records.numel(),) and arrays["knot_records"][2] == "uint8"
    assert arrays["curve_templates"][1] == (64, 6) and arrays["curve_templates"][2] == "int16"
    assert arrays["curve_steps"][1] == (6,) and arrays["curve_steps"][2] == "uint8"
    back_tables = tables_of(
        {
            "curve_templates": bytes_to_tensor(*arrays["curve_templates"]),
            "curve_steps": bytes_to_tensor(*arrays["curve_steps"]),
        },
        {"curve_record": 67},
    )
    assert torch.equal(back_tables.templates, tables.templates)
    assert torch.equal(back_tables.steps, tables.steps)
    with pytest.raises(ValueError, match="no record"):
        tables_of({}, {})
    # a table of another count of curves is not this layout's: the shaders read the count
    # from the shape and the width from the meta, and the two must agree
    for bad_rows in ((32, 6), (33, 6), (128, 6)):
        with pytest.raises(ValueError, match="templates must be"):
            tables_of(
                {
                    "curve_templates": torch.zeros(bad_rows, dtype=torch.int16),
                    "curve_steps": torch.zeros(6, dtype=torch.uint8),
                },
                {"curve_record": 67},
            )
    # the records the arrays carry unpack to the knots the codec stored
    back = unpack_curve_records(
        bytes_to_tensor(*arrays["knot_records"]), 64, back_tables, layout_of({"curve_record": 67})
    )
    assert back.dtype == torch.float16 and bool(torch.isfinite(back).all())
