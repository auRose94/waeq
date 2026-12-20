"""Cross-checks of the production curve record against this oracle's golden vectors.

`waeq.codecs.curve_record` is the production implementation of docs/curve-records.md; the oracle
(tests/curve_record_oracle.py) is a second, independent one, and
tests/data/curve_record_golden.json holds the vectors both must agree on. The production module
is imported inside each test, so a failure names its cross-check, and the oracle's own suite in
test_curve_record_oracle.py stands on its own.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch

import curve_record_oracle as oracle

GOLDEN = Path(__file__).with_name("data") / "curve_record_golden.json"


def _document() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _oracle_layout(case: dict) -> oracle.RecordLayout:
    meta = case["layout"]
    return oracle.RecordLayout(meta["width"], meta["curves"], meta["inner_bits"])


def _bits_of(tensor) -> list[list[int]]:
    """The float16 bit patterns of a (pages, 8) tensor, unsigned, one row a page."""
    flat = (tensor.contiguous().view(torch.int16).to(torch.int32).bitwise_and(0xFFFF)
            .reshape(-1).tolist())
    return [flat[i:i + 8] for i in range(0, len(flat), 8)]


def _tensor(bits_rows: list[list[int]]):
    """A float16 (pages, 8) tensor from the unsigned bit patterns."""
    flat = [value - 65536 if value >= 32768 else value for row in bits_rows for value in row]
    return torch.tensor(flat, dtype=torch.int16).view(torch.float16).reshape(len(bits_rows), 8)


def _random_knot_bits(rng: random.Random, layout: oracle.RecordLayout,
                      tables: oracle.CurveTables) -> list[list[int]]:
    """The knots of random pages a record can hold: monotone, first at or under zero, last at
    or over it, and every product a float16 can hold (a maximum under 4 with templates within
    +-64 keeps that so even at s = 0)."""
    if layout.inner_bits == 6:
        low, high = -32, 31
    elif layout.inner_bits == 7:
        low, high = -64, 63
    else:
        low = high = 0
    rows = []
    for _ in range(2000):
        residuals = tuple(rng.randint(low, high) for _ in range(6)) if layout.inner_bits else (0,) * 6
        fields = oracle.PageFields(rng.randint(0, 16) << 10 | rng.randint(0, 1023), rng.randint(0, 1),
                                   rng.randint(0, 255), rng.randrange(layout.curves), residuals)
        bits, _ = oracle.page_knots(fields, tables)
        rows.append(list(bits))
    return rows


def test_unpack_gives_the_golden_knots() -> None:
    from waeq.codecs.curve_record import CurveTables, RecordLayout, unpack_curve_records
    for case in _document()["cases"]:
        layout = RecordLayout(case["layout"]["width"], case["layout"]["curves"],
                              case["layout"]["inner_bits"])
        tables = CurveTables(torch.tensor(case["tables"]["templates"], dtype=torch.int16),
                             torch.tensor(case["tables"]["steps"], dtype=torch.uint8))
        records = torch.tensor(list(bytes.fromhex(case["records"])), dtype=torch.uint8)
        out = unpack_curve_records(records, len(case["pages"]), tables, layout)
        assert out.shape == (len(case["pages"]), 8) and out.dtype == torch.float16
        assert _bits_of(out) == case["knots_float16_bits"]


def test_pack_and_unpack_agree_with_the_oracle_on_random_pages() -> None:
    from waeq.codecs.curve_record import CurveTables, RecordLayout, pack_curve_records, unpack_curve_records
    rng = random.Random(20261219)
    for case in _document()["cases"]:
        layout = RecordLayout(case["layout"]["width"], case["layout"]["curves"],
                              case["layout"]["inner_bits"])
        templates = tuple(tuple(rng.randint(-64, 64) for _ in range(6)) for _ in range(layout.curves))
        steps = tuple(rng.randint(0, 12) for _ in range(6))
        tables = CurveTables(torch.tensor(templates, dtype=torch.int16),
                             torch.tensor(steps, dtype=torch.uint8))
        oracle_tables = oracle.CurveTables(templates, steps)
        knots = _tensor(_random_knot_bits(rng, _oracle_layout(case), oracle_tables))
        records = pack_curve_records(knots, tables, layout)
        assert records.dtype == torch.uint8
        nbytes = bytes(records.tolist())
        assert len(nbytes) == -(-2000 * layout.width // 8)
        produced = _bits_of(unpack_curve_records(records, 2000, tables, layout))
        decoded = [list(bits) for bits, _ in
                   oracle.decode_page_knots(nbytes, 2000, oracle_tables, _oracle_layout(case))]
        assert decoded == produced


def test_pack_reproduces_the_oracle_bytes_for_hand_chosen_fields() -> None:
    # every page here decodes to knots an encoder can read its fields back from and every
    # inner product is exact in float16, so the fields an encoder derives from the knots are
    # the fields below, and its bytes must be the oracle's. The bit rows were worked out by
    # hand; they are asserted so the oracle's own reading is checked against them too. The
    # tables hold exactly the layout's curves, as an archive has them.
    from waeq.codecs.curve_record import CurveTables, RecordLayout, pack_curve_records
    cases = []
    templates67 = [(0,) * 6] * 64
    templates67[3] = (-1024, -512, 1024, 1023, 512, 1024)
    templates67[7] = (-2048, -1024, -512, -256, -128, -64)
    fields67 = [
        # end 0, a tail of 255: the maximum clamps the fifth and sixth knots, and the
        # residuals the encoder derives from the clamped knots clip back to the ones below
        oracle.PageFields(15360, 0, 255, 3, (-32, -32, 31, 31, 31, 31)),
        oracle.PageFields(15360, 0, 0, 7, (0,) * 6),  # end 0, a tail of 0: the first knot is -M
        oracle.PageFields(15360, 1, 255, 0, (0,) * 6),  # end 1, a tail of 255
        oracle.PageFields(15360, 1, 0, 0, (0,) * 6),  # end 1, a tail of 0
        oracle.PageFields(0, 0, 0, 0, (0,) * 6),  # a page of all zeros: a record of zeros
    ]
    bits67 = [
        [48128, 46112, 45120, 13343, 13343, 13343, 13343, 15352],
        [48128, 47104, 46080, 45056, 44032, 43008, 41984, 0],
        [48120, 0, 0, 0, 0, 0, 0, 15360],
        [0, 0, 0, 0, 0, 0, 0, 15360],
        [0] * 8,
    ]
    cases.append((oracle.RecordLayout(67, 64, 6), templates67, fields67, bits67))
    templates73 = [(0,) * 6] * 64
    templates73[2] = (-1984, -992, 0, 992, 1500, 1984)
    fields73 = [oracle.PageFields(15360, 0, 255, 2, (-64, -32, 0, 63, 47, 63))]
    bits73 = [[48128, 47104, 46080, 0, 13343, 13835, 14335, 15352]]
    cases.append((oracle.RecordLayout(73, 64, 7), templates73, fields73, bits73))
    templates35 = [(0,) * 6] * 1024
    templates35[700] = (128, 256, 512, 1024, 1500, 1984)
    fields35 = [oracle.PageFields(15360, 1, 128, 700, (0,) * 6)]
    bits35 = [[47104, 10240, 11264, 12288, 13312, 13788, 14272, 15360]]
    cases.append((oracle.RecordLayout(35, 1024, 0), templates35, fields35, bits35))
    for layout, templates, pages, bits_rows in cases:
        tables = CurveTables(torch.tensor(templates, dtype=torch.int16),
                             torch.tensor((12,) * 6, dtype=torch.uint8))
        oracle_tables = oracle.CurveTables(tuple(tuple(row) for row in templates), (12,) * 6)
        for fields, bits_row in zip(pages, bits_rows):
            decoded, _ = oracle.page_knots(fields, oracle_tables)
            assert list(decoded) == bits_row, fields
        knots = _tensor(bits_rows)
        records = pack_curve_records(knots, tables, layout)
        assert bytes(records.tolist()) == oracle.encode_page_records(pages, layout)


def test_layout_of_reads_the_manifest_meta() -> None:
    from waeq.codecs.curve_record import layout_of
    for width, curves, inner_bits in ((67, 64, 6), (73, 64, 7), (35, 1024, 0)):
        found = layout_of({"curve_record": width, "bits": 4, "num_pages": 12})
        assert found is not None
        assert (found.width, found.curves, found.inner_bits) == (width, curves, inner_bits)
    assert layout_of({}) is None
    assert layout_of({"bits": 4}) is None
