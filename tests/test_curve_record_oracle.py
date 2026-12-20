"""The page curve record oracle against values worked out by hand, from docs/curve-records.md alone.

Every expected bit pattern and byte here was derived with integers on paper first: float16
patterns from sign, exponent and mantissa fields, the record bytes from the field offsets
(maximum at bit 0, end at 16, tail at 17, curve at 25, the residuals after it), and the knots
from the spec's products before their rounding.
"""
from __future__ import annotations

import json
import random
from fractions import Fraction

import pytest

import curve_record_oracle as oracle

L67, L73, L35 = oracle.LAYOUTS[67], oracle.LAYOUTS[73], oracle.LAYOUTS[35]


def _fields(maximum: int, end: int, tail: int, curve: int, residuals: tuple[int, ...]) -> oracle.PageFields:
    return oracle.PageFields(maximum, end, tail, curve, residuals)


def _zeros(curves: int) -> oracle.CurveTables:
    return oracle.CurveTables(((0, 0, 0, 0, 0, 0),) * curves, (0, 0, 0, 0, 0, 0))


def test_the_three_layouts_of_the_spec_are_self_consistent() -> None:
    for width, curves, inner_bits in ((67, 64, 6), (73, 64, 7), (35, 1024, 0)):
        layout = oracle.RecordLayout(width, curves, inner_bits)
        assert layout.curve_bits == (curves - 1).bit_length()
        assert 16 + 1 + 8 + layout.curve_bits + 6 * inner_bits == width
    assert set(oracle.LAYOUTS) == {67, 73, 35}
    with pytest.raises(ValueError):
        oracle.RecordLayout(67, 64, 7)  # a width that holds neither 6 nor 7 bits of residual
    with pytest.raises(ValueError):
        oracle.RecordLayout(70, 64, 6)  # curve_bits would be 5, one bit short of 64 curves


def test_end_zero_and_one_with_a_tail_of_zero() -> None:
    # M of one: the first knot is -M when end is 0, the last +M when end is 1, and the other
    # tail is plus zero, bit pattern 0, never minus zero
    tables = _zeros(64)
    for end, knot0, knot7 in ((0, 0xBC00, 0x0000), (1, 0x0000, 0x3C00)):
        fields = _fields(15360, end, 0, 0, (0,) * 6)
        bits, exact = oracle.page_knots(fields, tables)
        assert bits[0] == knot0 and bits[7] == knot7 and all(bit == 0 for bit in bits[1:7])
        # the knot of a tail of zero is the plus zero, pattern 0: knot7 when end, knot0 when not
        assert exact[0] == (-1 if end == 0 else 0) and exact[7] == (0 if end == 0 else 1)
    assert oracle.encode_page_records([_fields(15360, 0, 0, 0, (0,) * 6)], L67) == bytes(
        [0x00, 0x3C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
    assert oracle.encode_page_records([_fields(15360, 1, 0, 0, (0,) * 6)], L67) == bytes(
        [0x00, 0x3C, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])


def test_a_page_of_all_zeros_is_a_record_of_zeros_and_decodes_to_plus_zero() -> None:
    fields = _fields(0, 0, 0, 0, (0,) * 6)
    assert oracle.encode_page_records([fields], L67) == bytes(9)
    bits, exact = oracle.page_knots(fields, _zeros(64))
    assert bits == (0,) * 8  # -M of an M of zero is plus zero all the same
    assert exact == (0,) * 8


def test_a_knot_exactly_on_a_float16_tie_rounds_to_even() -> None:
    # M = 1025*2^-10 (pattern 0x3C01), s = 1, template 3: the knot is 3075*2^-11, the tie
    # between 1537*2^-10 and 1538*2^-10; the even mantissa wins, so up to 0x3E02
    tie_tables = oracle.CurveTables(((3, 0, 0, 0, 0, 0),), (1, 1, 1, 1, 1, 1))
    bits, exact = oracle.page_knots(_fields(15361, 1, 0, 0, (0,) * 6), tie_tables)
    assert bits == (0,) + (15874,) * 7
    assert exact == (0,) + (Fraction(3075, 2048),) * 7
    # the same tie one unit down rounds down to the even neighbour, 1536*2^-10
    assert oracle.float16_round_bits(Fraction(3073, 2048)) == 15872
    # ties in the subnormal range: 2^-25 between 0 and 2^-24 goes to the even 0,
    # 3*2^-25 between 2^-24 and 2*2^-24 goes to the even 2, 1023.5 units to the smallest normal
    assert oracle.float16_round_bits(Fraction(1, 1 << 25)) == 0
    assert oracle.float16_round_bits(Fraction(3, 1 << 25)) == 2
    assert oracle.float16_round_bits(Fraction(2047, 1 << 25)) == 1024
    # a tail of 128 of a subnormal M is exactly 2^-25, so the tail knot is plus zero; the
    # residuals of 1 and 3 sit on ties too when s is 1
    tie_steps = oracle.CurveTables(((0, 0, 0, 0, 0, 0),), (1, 1, 1, 1, 1, 1))
    bits, exact = oracle.page_knots(_fields(1, 0, 128, 0, (1, 3, 0, 0, 0, 0)), tie_steps)
    assert bits == (32769, 0, 2, 2, 2, 2, 2, 2)
    assert exact == (Fraction(-1, 1 << 24), Fraction(1, 1 << 25)) + (Fraction(3, 1 << 25),) * 6


def test_a_negative_product_too_small_for_float16_is_plus_zero() -> None:
    # M = 2^-24 with a tail of 1: the first knot is -2^-32 and the first inner knot -2^-36,
    # both under half of one unit, so IEEE rounds either to a minus zero; the record says a
    # knot that is zero is plus zero, 0x0000, whichever way it got there
    tables = oracle.CurveTables(((1, 0, 0, 0, 0, 0),), (12,) * 6)
    bits, exact = oracle.page_knots(_fields(1, 1, 1, 0, (-2, 0, 0, 0, 0, 0)), tables)
    assert bits == (0, 0, 0, 0, 0, 0, 0, 1)
    assert exact == (Fraction(-1, 1 << 32), Fraction(-1, 1 << 36)) + (0,) * 5 + (Fraction(1, 1 << 24),)
    # the positive product of the same size needs no help: IEEE already gives it 0x0000
    bits, _ = oracle.page_knots(_fields(1, 1, 1, 0, (2, 0, 0, 0, 0, 0)), tables)
    assert bits == (0, 0, 0, 0, 0, 0, 0, 1)


def test_a_maximum_in_the_subnormal_range() -> None:
    # M = 2^-24: the tail of 200 is 200*2^-32, which rounds to one unit, and the six inner
    # knots are their templates' counts of one unit, down to the smallest normal at 1024
    tables = oracle.CurveTables(((5, -5, 1000, -1000, 1023, 1024),), (0,) * 6)
    fields = _fields(1, 1, 200, 0, (0,) * 6)
    bits, exact = oracle.page_knots(fields, tables)
    assert bits == (32769, 5, 5, 1000, 1000, 1023, 1024, 1024)
    assert exact == (Fraction(-200, 1 << 32), Fraction(5, 1 << 24), Fraction(5, 1 << 24),
                     Fraction(1000, 1 << 24), Fraction(1000, 1 << 24), Fraction(1023, 1 << 24),
                     Fraction(1, 1 << 14), Fraction(1, 1 << 14))
    assert oracle.encode_page_records([fields], L67) == bytes(
        [0x01, 0x00, 0x91, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00])  # tail 200 at bits 17..24
    # M = 2^-14, the smallest normal, with templates of 4095 at s = 12: the inner knots are
    # 1023.75 units, and the last knot clamps to the running maximum of 4096 units
    tables = oracle.CurveTables(((4095, -4095, 4095, -4095, 4095, 4095),), (12,) * 6)
    bits, exact = oracle.page_knots(_fields(1024, 1, 255, 0, (0,) * 6), tables)
    assert bits == (33788, 1024, 1024, 1024, 1024, 1024, 1024, 1024)
    assert exact == (Fraction(-255, 1 << 22),) + (Fraction(4095, 1 << 26),) * 6 + (Fraction(1, 1 << 14),)
    assert oracle.encode_page_records([_fields(1024, 1, 255, 0, (0,) * 6)], L67) == bytes(
        [0x00, 0x04, 0xFF, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00])  # a tail of 255 fills bits 17..24


def test_residuals_at_both_limits_of_the_code_sign_extend() -> None:
    # with zero templates and s = 0 the inner knots are the residuals themselves in units of
    # M: max(0, -32) staying 0 and not 32 is what the two's complement read proves, and the
    # inner knots of 31 outgrow M of one, so the running maximum clamps the rest at 31
    tables = _zeros(64)
    bits, exact = oracle.page_knots(_fields(15360, 1, 0, 0, (-32, 31, -32, 31, -32, 31)), tables)
    assert bits == (0, 0, 20416, 20416, 20416, 20416, 20416, 20416)  # 31 is 0x4FC0
    assert exact == (0, 0, 31, 31, 31, 31, 31, 31)
    # the 7-bit code of the 73-bit record at its limits, on a curve index of 5
    bits, exact = oracle.page_knots(_fields(15360, 1, 0, 5, (-64, 63, -64, 63, -64, 63)), tables)
    assert bits == (0, 0, 21472, 21472, 21472, 21472, 21472, 21472)  # 63 is 0x53E0
    assert exact == (0, 0, 63, 63, 63, 63, 63, 63)
    for fields in (_fields(15360, 1, 0, 0, (-32, 31, -32, 31, -32, 31)),
                   _fields(15360, 1, 0, 5, (-64, 63, -64, 63, -64, 63))):
        layout = L67 if fields.residuals[0] == -32 else L73
        stream = oracle.encode_page_records([fields], layout)
        assert oracle.decode_page_fields(stream, 1, layout) == [fields]


def test_knots_only_become_monotone_at_the_running_maximum() -> None:
    # inner knots of 1/2, 1/4, 1/8, 1/16, 1/32 and 2^-12 after a first knot of -1/8: only the
    # running maximum makes the page's knots non-decreasing, and the last knot of 1 survives it
    tables = oracle.CurveTables(((1, 1, 1, 1, 1, 1),), (1, 2, 3, 4, 5, 12))
    bits, exact = oracle.page_knots(_fields(15360, 1, 32, 0, (0,) * 6), tables)
    assert bits == (45056, 14336, 14336, 14336, 14336, 14336, 14336, 15360)
    assert exact == (Fraction(-1, 8),) + (Fraction(1, 2),) * 6 + (Fraction(1),)


def test_a_stream_of_records_that_do_not_start_on_a_byte_boundary() -> None:
    # two 67-bit records: the second begins at bit 67, three bits into byte 8. The bytes were
    # written out bit by bit from the field offsets: bit 10 of page 0's maximum (0x0400), its
    # end bit at 16; page 1's maximum bit at 77, its tail's top bit at 91, its curve of 63 at
    # 92..97, residual 31 of 6 bits at 98..102, -32 as 100000 with its one at 109, and so on
    # to the last residual's bit at 133; bits 134 and 135 are padding and zero
    page0 = _fields(1024, 1, 0, 0, (0,) * 6)
    page1 = _fields(1024, 0, 128, 63, (31, -32, 31, -32, 31, -32))
    stream = oracle.encode_page_records([page0, page1], L67)
    assert len(stream) == 17  # 134 bits of records round up to 17 bytes
    assert list(stream) == [0x00, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00,
                            0xF8, 0x7F, 0xE0, 0x07, 0x7E, 0x20]
    assert oracle.decode_page_fields(stream, 2, L67) == [page0, page1]
    knots = oracle.decode_page_knots(stream, 2, _zeros(64), L67)
    assert knots[0] == ((0, 0, 0, 0, 0, 0, 0, 1024), (0, 0, 0, 0, 0, 0, 0, Fraction(1, 16384)))
    # page 1: first knot -2^-14, the inner knots of +-31/32 of 2^-14 clamped to 31*2^-14,
    # the tail of 2^-15 under it; 31*2^-14 needs the normal pattern 0x17C0 = 6080
    assert knots[1] == ((33792, 6080, 6080, 6080, 6080, 6080, 6080, 6080),
                        (Fraction(-1, 16384),) + (Fraction(31, 16384),) * 7)


def test_the_width_35_record_has_a_curve_but_no_residuals() -> None:
    # curve 700 in ten bits, its bytes by hand: 700 = 1010111100, so bits 27..30, 32 and 34
    # of the record, and 35 bits make 5 bytes with three bits of padding
    tables_rows = [(0, 0, 0, 0, 0, 0)] * 1024
    tables_rows[700] = (4095, -4095, 2048, -2048, 1, 0)
    tables = oracle.CurveTables(tuple(tables_rows), (12,) * 6)
    fields = _fields(15360, 1, 128, 700, (0,) * 6)
    assert oracle.encode_page_records([fields], L35) == bytes([0x00, 0x3C, 0x01, 0x79, 0x05])
    assert oracle.decode_page_fields(bytes([0x00, 0x3C, 0x01, 0x79, 0x05]), 1, L35) == [fields]
    bits, exact = oracle.page_knots(fields, tables)
    assert bits == (47104, 15360, 15360, 15360, 15360, 15360, 15360, 15360)
    # the knots of 4095*2^-12 are the tie between 2047 and 2048 of 2^-11, to the even 2048,
    # so the first inner knot rounds to one and the maximum holds the rest there
    assert exact == (Fraction(-1, 2),) + (Fraction(4095, 4096),) * 6 + (Fraction(1),)
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 1, 128, 700, (1, 0, 0, 0, 0, 0)), L35)


def test_float16_round_bits_rounds_to_even_and_raises_past_the_top() -> None:
    # patterns derived by hand: (value, bits)
    cases = [
        (Fraction(0), 0),
        (Fraction(1), 15360),  # 0x3C00
        (Fraction(1, 2), 14336),  # 0x3800
        (Fraction(-2), 32768 + 16384),  # 0xC000
        (Fraction(1, 1 << 24), 1),  # the smallest subnormal
        (Fraction(1, 1 << 25), 0),  # the tie between nothing and one unit
        (Fraction(3, 1 << 25), 2),  # the tie between one unit and two
        (Fraction(1, 1 << 14), 1024),  # the smallest normal
        (Fraction(1, 3), 13653),  # 1365.333 of 2^-12, down
        (Fraction(-1, 3), 32768 + 13653),
        (Fraction(2048), 26624),  # the rounding climbs into the next binade: 2^11
        (Fraction(65504), 31743),  # 0x7BFF, the largest finite
        (Fraction(65519), 31743),  # 2047.469 of 32, still under the tie
        (Fraction(-65, 256), 32768 + 13328),  # 0xB410, a mantissa of 16 in the binade of 1/4
    ]
    for value, bits in cases:
        assert oracle.float16_round_bits(value) == bits, value
    for value in (Fraction(65520), Fraction(65521), Fraction(-65520), Fraction(1 << 20)):
        with pytest.raises(OverflowError):
            oracle.float16_round_bits(value)  # from the tie with infinity up, nothing fits


def test_bits_value_round_trips_through_rounding() -> None:
    patterns = [0x0000, 0x0001, 0x03FF, 0x0400, 0x0401, 0x17C0, 0x3C00, 0x3C01, 0x7BFF,
                0x8001, 0x83FC, 0xBC00, 0xD2C0, 0x9800, 0xFBFF]
    for bits in patterns:
        value = oracle.float16_bits_value(bits)
        assert oracle.float16_round_bits(value) == bits, bits
    assert oracle.float16_bits_value(0x8000) == 0  # minus zero is zero
    for bad in (0x7C00, 0xFC01, 0x7FFF):
        with pytest.raises(ValueError):
            oracle.float16_bits_value(bad)
    with pytest.raises(ValueError):
        oracle.float16_bits_value(1 << 16)


def test_encode_refuses_fields_outside_the_format() -> None:
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 0, 0, 0, (32,) * 6), L67)  # 32 is one past +31
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 0, 0, 0, (-33,) * 6), L67)
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 0, 0, 0, (-65,) * 6), L73)
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 0, 0, 64, (0,) * 6), L67)  # 64 curves are 0..63
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 0, 256, 0, (0,) * 6), L67)  # the tail is 8 bits
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 2, 0, 0, (0,) * 6), L67)  # the end is 1 bit
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(1 << 16, 0, 0, 0, (0,) * 6), L67)  # 16 bits of maximum
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 0, 0, 0, (1,) * 6), L35)  # no code, no residual
    with pytest.raises(ValueError):
        oracle.encode_page_record(_fields(15360, 0, 0, 0, (0,) * 5), L67)  # six residuals, always


def test_decode_refuses_a_stream_that_ends_early() -> None:
    with pytest.raises(ValueError):
        oracle.decode_page_fields(bytes(8), 1, L67)  # nine bytes for one 67-bit record
    with pytest.raises(ValueError):
        oracle.decode_page_fields(b"", 1, L35)
    assert oracle.decode_page_fields(bytes(17), 2, L67)[1].maximum == 0  # bits past the records are never read


def _pack_by_hand(pages: list[oracle.PageFields], layout: oracle.RecordLayout) -> bytes:
    """The stream the plain way: every field's bits in order, then a bit a byte from the low end."""
    bits: list[int] = []
    for fields in pages:
        for value, width in [(fields.maximum, 16), (fields.end, 1), (fields.tail, 8),
                             (fields.curve, layout.curve_bits)]:
            bits += [(value >> i) & 1 for i in range(width)]
        for residual in fields.residuals:
            bits += [(residual >> i) & 1 for i in range(layout.inner_bits)]
    out = bytearray(-(-len(bits) // 8))
    for at, bit in enumerate(bits):
        out[at // 8] |= bit << (at % 8)
    return bytes(out)


def test_random_fields_round_trip_and_decode_to_knots_that_are_float16_values() -> None:
    # a maximum under 4 with templates within +-64 keeps every product a float16 can hold even
    # at s = 0, so nothing here raises
    rng = random.Random(1848)
    for layout in (L67, L73, L35):
        if layout.inner_bits == 6:
            low, high = -32, 31
        elif layout.inner_bits == 7:
            low, high = -64, 63
        else:
            low = high = 0
        tables = oracle.CurveTables(
            tuple(tuple(rng.randint(-64, 64) for _ in range(6)) for _ in range(layout.curves)),
            tuple(rng.randint(0, 12) for _ in range(6)),
        )
        pages = []
        for _ in range(150):
            residuals = tuple(rng.randint(low, high) for _ in range(6)) if layout.inner_bits else (0,) * 6
            maximum = rng.randint(0, 16) << 10 | rng.randint(0, 1023)
            pages.append(_fields(maximum, rng.randint(0, 1), rng.randint(0, 255),
                                 rng.randrange(layout.curves), residuals))
        stream = oracle.encode_page_records(pages, layout)
        assert stream == _pack_by_hand(pages, layout)  # the oracle's packing is the plain one
        assert oracle.decode_page_fields(stream, len(pages), layout) == pages  # decode undoes encode
        for fields, (bits, exact) in zip(pages, oracle.decode_page_knots(stream, len(pages), tables, layout)):
            want_bits, want_exact = oracle.page_knots(fields, tables)
            assert bits == want_bits and exact == want_exact
            for pattern in bits:
                assert pattern & 0x7C00 != 0x7C00  # every knot is a float16 value
            assert all(exact[i] <= exact[i + 1] for i in range(7))  # the running maximum monotone
            assert exact[0] <= 0 <= exact[7]  # the first knot at or under zero, the last at or over


def test_the_committed_golden_file_is_what_this_module_writes() -> None:
    document = oracle.build_golden_document()
    assert sum(len(case["pages"]) for case in document["cases"]) >= 200
    assert {case["layout"]["width"] for case in document["cases"]} == {67, 73, 35}
    for case in document["cases"]:
        layout = oracle.RecordLayout(case["layout"]["width"], case["layout"]["curves"],
                                     case["layout"]["inner_bits"])
        pages = [oracle.PageFields(page["maximum"], page["end"], page["tail"], page["curve"],
                                   tuple(page["residuals"])) for page in case["pages"]]
        assert oracle.encode_page_records(pages, layout).hex() == case["records"]
        tables = oracle.CurveTables(tuple(tuple(row) for row in case["tables"]["templates"]),
                                    tuple(case["tables"]["steps"]))
        for page, bits_row, exact_row in zip(pages, case["knots_float16_bits"], case["knots_exact"]):
            bits, exact = oracle.page_knots(page, tables)
            assert list(bits) == bits_row
            assert [[value.numerator, value.denominator] for value in exact] == exact_row
    written = json.dumps(document, indent=2, allow_nan=False) + "\n"
    assert oracle.GOLDEN_PATH.read_text(encoding="utf-8") == written
