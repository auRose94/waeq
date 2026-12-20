"""An independent oracle for the page curve record: docs/curve-records.md and nothing else.

Pure Python: integers and fractions.Fraction, no torch and no numpy. It exists so a second
implementation of the format can be checked against the first, and so decoders in other
languages have vectors to test against (tests/data/curve_record_golden.json, which the block
at the foot of this file regenerates). The fit of a tensor's curves is the encoder's business
and is not implemented: the tables come in as given.

The bitstream is the one `pack_bits` writes: fields are contiguous, each field least
significant bit first, bytes filled from their low end, records end to end with the first
page's record at the first bit.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

GOLDEN_PATH = Path(__file__).with_name("data") / "curve_record_golden.json"

# A record is 16 bits of maximum, 1 of end and 8 of tail before its curve index.
_FIXED_BITS = 25
_MAX_PATTERN = 0xFFFF

_SMALLEST_NORMAL = Fraction(1, 16384)  # 2^-14: below this a float16 steps by subnormals
_SUBNORMAL_STEP = Fraction(1, 16777216)  # 2^-24
# Halfway between 65504, the largest finite float16, and the infinity after it; the tie rounds
# to even and infinity is not a number, so this value and beyond cannot be held.
_OVERFLOW_TIE = Fraction(65520)


def _pow2(exponent: int) -> Fraction:
    """2^exponent exactly, for negative exponents too."""
    if exponent >= 0:
        return Fraction(1 << exponent)
    return Fraction(1, 1 << -exponent)


def _nearest_multiple(value: Fraction, unit: Fraction) -> int:
    """The integer n with n*unit nearest `value`, ties to the even n."""
    scaled = value / unit
    floor = scaled.numerator // scaled.denominator
    rest = scaled - floor
    if rest > Fraction(1, 2):
        return floor + 1
    if rest < Fraction(1, 2):
        return floor
    return floor if floor % 2 == 0 else floor + 1


def float16_round_bits(value: Fraction) -> int:
    """The float16 bit pattern nearest `value`, ties to even, subnormals included.

    Raises OverflowError from the tie at 65520 in magnitude upward, where the nearest float16
    is no longer finite.
    """
    if not isinstance(value, Fraction):
        value = Fraction(value)
    sign = value < 0
    magnitude = -value if sign else value
    if magnitude >= _OVERFLOW_TIE:
        raise OverflowError(f"{value} does not fit a finite float16")
    if magnitude == 0:
        return 0
    if magnitude < _SMALLEST_NORMAL:
        units = _nearest_multiple(magnitude, _SUBNORMAL_STEP)
        # units can reach 1024 at the tie with the smallest normal, whose pattern is the same
        return (units | (1 << 15)) if sign else units
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    while _pow2(exponent) > magnitude:
        exponent -= 1
    while _pow2(exponent + 1) <= magnitude:
        exponent += 1
    units = _nearest_multiple(magnitude, _pow2(exponent - 10))
    if units == 2048:
        # the rounding climbed into the next binade; its bottom is the pattern, and the top of
        # the range is out already, so this is never the exponent of an infinity
        bits = (exponent + 16) << 10
        return bits | (1 << 15) if sign else bits
    bits = ((exponent + 15) << 10) | (units - 1024)
    return bits | (1 << 15) if sign else bits


def float16_bits_value(bits: int) -> Fraction:
    """The exact value of a finite float16 bit pattern; minus zero is zero.

    Raises ValueError on the patterns of infinity and NaN, which are no values.
    """
    if not 0 <= bits <= _MAX_PATTERN:
        raise ValueError(f"{bits} is not a 16-bit pattern")
    exponent = (bits >> 10) & 0x1F
    mantissa = bits & 0x3FF
    if exponent == 0x1F:
        raise ValueError(f"the pattern {bits:#06x} is an infinity or a NaN, not a value")
    if exponent == 0:
        magnitude = mantissa * _SUBNORMAL_STEP
    else:
        magnitude = (1024 + mantissa) * _pow2(exponent - 25)
    return -magnitude if bits >> 15 else magnitude


@dataclass(frozen=True)
class RecordLayout:
    """A record's layout: its width in bits, how many curves it indexes and how many bits a
    residual takes.

    A record is the 25 fixed bits, log2(curves) bits of curve index and six residuals of
    inner_bits each, so the width and the curve count fix everything.
    """

    width: int
    curves: int
    inner_bits: int

    @property
    def curve_bits(self) -> int:
        return self.width - _FIXED_BITS - 6 * self.inner_bits

    def __post_init__(self) -> None:
        curve_bits = self.curve_bits
        if curve_bits < 1 or curve_bits != (self.curves - 1).bit_length():
            raise ValueError(f"a width of {self.width} does not hold {self.curves} curves and "
                             f"six residuals of {self.inner_bits} bits")


@dataclass(frozen=True)
class PageFields:
    """A page's record fields: what encode writes and decode reads, before the tables say what
    they mean.

    `maximum` is the float16 bit pattern of M; `end` is 1 when the page's last knot holds M and
    0 when its first does; `tail` is the other tail's magnitude in 256ths of M; the six
    residuals are two's complement in the layout's code.
    """

    maximum: int
    end: int
    tail: int
    curve: int
    residuals: tuple[int, ...]


@dataclass(frozen=True)
class CurveTables:
    """The fitted curves: six inner knots to a curve, and the step exponent of each.

    An inner knot is templates[curve][k] steps of 2^-steps[k] of the page's maximum wide.
    """

    templates: tuple[tuple[int, ...], ...]
    steps: tuple[int, ...]


LAYOUTS: dict[int, RecordLayout] = {
    67: RecordLayout(67, 64, 6),
    73: RecordLayout(73, 64, 7),
    35: RecordLayout(35, 1024, 0),
}


def _checked(fields: PageFields, layout: RecordLayout) -> None:
    if not 0 <= fields.maximum <= _MAX_PATTERN:
        raise ValueError(f"maximum {fields.maximum} is not a 16-bit float pattern")
    if fields.end not in (0, 1):
        raise ValueError(f"end must be 0 or 1, got {fields.end}")
    if not 0 <= fields.tail <= 255:
        raise ValueError(f"tail {fields.tail} does not fit 8 bits")
    if not 0 <= fields.curve < layout.curves:
        raise ValueError(f"curve {fields.curve} is not one of the {layout.curves} curves")
    if len(fields.residuals) != 6:
        raise ValueError(f"six residuals are needed, got {len(fields.residuals)}")
    low = -(1 << (layout.inner_bits - 1)) if layout.inner_bits else 0
    high = (1 << (layout.inner_bits - 1)) - 1 if layout.inner_bits else 0
    for k, residual in enumerate(fields.residuals):
        if not low <= residual <= high:
            raise ValueError(f"residual {k} = {residual} does not fit the "
                             f"{layout.inner_bits}-bit code [{low}, {high}]")


def encode_page_record(fields: PageFields, layout: RecordLayout) -> int:
    """One page's record as a `width`-bit integer, its fields least significant bit first."""
    _checked(fields, layout)
    record = fields.maximum | fields.end << 16 | fields.tail << 17 | fields.curve << 25
    if layout.inner_bits:
        for k, residual in enumerate(fields.residuals):
            at = _FIXED_BITS + layout.curve_bits + k * layout.inner_bits
            record |= (residual & ((1 << layout.inner_bits) - 1)) << at
    return record


def encode_page_records(pages: list[PageFields], layout: RecordLayout) -> bytes:
    """The records of a list of pages, end to end, least significant bit first into bytes."""
    out = bytearray(-(-len(pages) * layout.width // 8))
    for i, fields in enumerate(pages):
        record = encode_page_record(fields, layout)
        base = i * layout.width
        for bit in range(layout.width):
            if record >> bit & 1:
                at = base + bit
                out[at >> 3] |= 1 << (at & 7)
    return bytes(out)


def _read(data: bytes | bytearray, at: int, width: int) -> int:
    """The `width`-bit little-endian field of the stream at bit `at`."""
    value = 0
    for i in range(width):
        bit = at + i
        value |= (data[bit >> 3] >> (bit & 7) & 1) << i
    return value


def _signed(value: int, width: int) -> int:
    """A two's complement field's value."""
    if width and value >> (width - 1):
        return value - (1 << width)
    return value


def decode_page_fields(records: bytes | bytearray, num_pages: int, layout: RecordLayout) -> list[PageFields]:
    """The fields of a stream's first `num_pages` records; bits after them are not read."""
    if num_pages < 0:
        raise ValueError(f"num_pages must not be negative, got {num_pages}")
    needed = -(-num_pages * layout.width // 8)
    if len(records) < needed:
        raise ValueError(f"{num_pages} records take {needed} bytes, the stream has {len(records)}")
    fields = []
    for i in range(num_pages):
        base = i * layout.width
        residuals = tuple(
            _signed(_read(records, base + _FIXED_BITS + layout.curve_bits + k * layout.inner_bits,
                          layout.inner_bits), layout.inner_bits)
            for k in range(6)
        )
        fields.append(PageFields(_read(records, base, 16), _read(records, base + 16, 1),
                                 _read(records, base + 17, 8), _read(records, base + 25, layout.curve_bits),
                                 residuals))
    return fields


def page_knots(fields: PageFields, tables: CurveTables) -> tuple[tuple[int, ...], tuple[Fraction, ...]]:
    """A page's eight knots from its fields and the tables.

    Returns the float16 bit patterns and, alongside them, the exact values they are rounded
    from: the products of the spec, exact in float32, after the running maximum the decoder
    takes. A knot the maximum clamped holds the product that clamped it. A knot that is zero,
    or too small for a float16, is plus zero, pattern 0, whichever sign its product had: a
    knot of no magnitude never reads 0x8000.
    """
    if len(tables.steps) != 6:
        raise ValueError(f"six step exponents are needed, got {len(tables.steps)}")
    if not 0 <= fields.curve < len(tables.templates):
        raise ValueError(f"curve {fields.curve} is not among the {len(tables.templates)} curves the tables hold")
    if len(fields.residuals) != 6:
        raise ValueError(f"six residuals are needed, got {len(fields.residuals)}")
    row = tables.templates[fields.curve]
    if len(row) != 6:
        raise ValueError(f"curve {fields.curve} has {len(row)} inner knots, six are needed")
    m = float16_bits_value(fields.maximum)
    held = m if fields.end else -m
    other = 0 if fields.tail == 0 else (-m if fields.end else m) * fields.tail / 256
    exact = [other if fields.end else held]
    for k in range(6):
        exact.append(m * (row[k] + fields.residuals[k]) * _pow2(-tables.steps[k]))
    exact.append(held if fields.end else other)
    running: list[Fraction] = []
    top: Fraction | None = None
    for value in exact:
        top = value if top is None or value > top else top
        running.append(top)
    bits: list[int] = []
    for value in running:
        pattern = float16_round_bits(value)
        # IEEE rounds a product under half of one unit to a minus zero when it was negative;
        # the record says a knot that is zero is plus zero, 0x0000, whichever way it got there
        bits.append(0 if pattern == 0x8000 else pattern)
    return tuple(bits), tuple(running)


def decode_page_knots(records: bytes | bytearray, num_pages: int, tables: CurveTables,
                      layout: RecordLayout) -> list[tuple[tuple[int, ...], tuple[Fraction, ...]]]:
    """The knots of a stream's first `num_pages` pages, patterns and exact values a page."""
    return [page_knots(fields, tables) for fields in decode_page_fields(records, num_pages, layout)]


# ---------------------------------------------------------------------------
# The golden vectors: cases for decoders in other languages, written to
# tests/data/curve_record_golden.json so a regeneration only rewrites that file.
# ---------------------------------------------------------------------------

# Curves at the edges of what a table holds: large positive, large negative, alternating, and
# a last row of zeros a page with a large maximum can sit on.
def _golden_templates(rng: random.Random, curves: int) -> list[list[int]]:
    templates = [[4095] * 6, [-4095] * 6, [4095, -4095, 4095, -4095, 4095, -4095]]
    for _ in range(3, curves - 1):
        templates.append([rng.randint(-4095, 4095) for _ in range(6)])
    templates.append([0] * 6)
    return templates


def _code_range(inner_bits: int) -> tuple[int, int]:
    if not inner_bits:
        return 0, 0
    return -(1 << (inner_bits - 1)), (1 << (inner_bits - 1)) - 1


def _largest_safe_residual(step: int, code_max: int) -> int:
    # M at most 65504: a residual of this size keeps the product under the tie at 65520
    return min(code_max, (65519 << step) // 65504)


def _edge_pages(layout: RecordLayout, steps: tuple[int, ...]) -> list[PageFields]:
    """The hand-picked pages of a case: zeros, ties, subnormals, code limits, a maximum a
    residual could push past float16."""
    low, high = _code_range(layout.inner_bits)
    safe = tuple(_largest_safe_residual(step, high) for step in steps)
    zeros = (0,) * 6
    at_limits = (low, high, low, high, low, high) if layout.inner_bits else zeros
    two_ties = (1, 3, 0, 0, 0, 0) if layout.inner_bits else zeros
    ones = (1,) * 6 if layout.inner_bits else zeros
    return [
        PageFields(0, 0, 0, 0, zeros),  # the page of all zeros
        PageFields(0x3C00, 1, 0, 3, zeros),  # M of one, no tail
        PageFields(0x3C00, 0, 255, 4, zeros),  # the tail knot nearly as large as M
        PageFields(0x3C00, 1, 1, 2, at_limits),  # residuals at both limits of the code
        PageFields(1, 1, 200, 5, zeros),  # a subnormal maximum, the tail a subnormal of its own
        PageFields(1, 0, 128, 6, two_ties),  # a tail and a residual exactly on ties
        PageFields(0x7BFF, 1, 2, layout.curves - 1, safe if layout.inner_bits else zeros),
        PageFields(0x3C00, 1, 32, layout.curves - 1, ones),  # monotone only after the maximum
    ]


def _random_fields(rng: random.Random, layout: RecordLayout) -> PageFields:
    low, high = _code_range(layout.inner_bits)
    if layout.inner_bits:
        residuals = []
        for _ in range(6):
            pick = rng.random()
            if pick < 0.2:
                residuals.append(low)
            elif pick < 0.4:
                residuals.append(high)
            else:
                residuals.append(rng.randint(low, high))
    else:
        residuals = [0] * 6
    # steps are at least 1 in the golden tables, so a maximum under 8 keeps every product
    # of a page under the tie at 65520
    maximum = rng.randint(0, 17) << 10 | rng.randint(0, 1023)
    return PageFields(maximum, rng.randint(0, 1), rng.randint(0, 255), rng.randrange(layout.curves),
                      tuple(residuals))


def _golden_case(name: str, layout: RecordLayout, steps: tuple[int, ...], num_random: int,
                 rng: random.Random) -> dict:
    templates = _golden_templates(rng, layout.curves)
    tables = CurveTables(tuple(tuple(row) for row in templates), steps)
    pages = _edge_pages(layout, steps) + [_random_fields(rng, layout) for _ in range(num_random)]
    records = encode_page_records(pages, layout)
    knots = [page_knots(page, tables) for page in pages]
    return {
        "name": name,
        "layout": {"width": layout.width, "curves": layout.curves, "inner_bits": layout.inner_bits},
        "tables": {"templates": templates, "steps": list(steps)},
        "pages": [{"maximum": page.maximum, "end": page.end, "tail": page.tail, "curve": page.curve,
                   "residuals": list(page.residuals)} for page in pages],
        "records": records.hex(),
        "knots_float16_bits": [list(bits) for bits, _ in knots],
        "knots_exact": [[[value.numerator, value.denominator] for value in exact] for _, exact in knots],
    }


def build_golden_document() -> dict:
    """The golden vectors: three cases over the three layouts, 211 pages in all."""
    rng = random.Random(20261219)
    return {
        "note": "Golden vectors for the page curve record of docs/curve-records.md: with the "
                "layout and tables of a case, the records must decode to the knots listed, "
                "float16 bit patterns and the exact values they are rounded from. Generated "
                "by tests/curve_record_oracle.py; running that module rewrites this file.",
        "cases": [
            _golden_case("width67", LAYOUTS[67], (12, 5, 1, 1, 3, 8), 72, rng),
            _golden_case("width73", LAYOUTS[73], (2, 12, 7, 4, 9, 1), 62, rng),
            _golden_case("width35", LAYOUTS[35], (12, 1, 1, 5, 2, 10), 53, rng),
        ],
    }


def write_golden_document(path: Path | None = None) -> None:
    """Rewrite the golden file from the cases above."""
    path = path or GOLDEN_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(build_golden_document(), indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    write_golden_document()
