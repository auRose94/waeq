"""The compute shaders against the Python decoders: the same weights to the bit, on every device.

A weight is the Python decoder's to the bit only if every operation in it rounds as x86's does.
Sums and products do on any conforming device; division and the conversion to float16 do not
(the AMD Radeon 8060S under RADV divides to within a ULP and truncates to float16), so the
shaders make both out of sums and products, and these tests hold them to NumPy's.

The model built from them is held to torch running the archive's decoded weights in float32:
its logits to within float32 noise, and its greedy tokens the same.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from conftest import build_tiny_hf_llama_checkpoint
from waeq.codecs import decode_tensor, encode_tensor
from waeq.codecs.base import pad_to_pages
from waeq.codecs.entropy_levels import encode_entropy_levels, page_scales, unit_values
from waeq.codecs.layer_trajectory import decode_trajectory_basis
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.entropy import cell_indices, fit_levels
from waeq.math_ops import eval_spline_quantile_pages, normalize_coords, pack_bits, unpack_bits
from waeq.shader.build import SHADERS, build, includes, source_text, spirv_path
from waeq.shader.decode import Equations, PageData, decode, levels_bytes, of_basis, of_blob, of_entry, read_as_pages, readable_as_pages, weight_bytes, weights
from waeq.shader.export import AXIS, NFC, SPIRV, axis_at, export_godot, nfc_tables
from waeq.shader.model import FULL, Layer, RESIDENCIES, ROWS, ShaderCausalLM, WAVE_OUTPUTS, prompt_chunks, read_into, read_shape
from waeq.shader.spirv import float_bits, pack, push_constant_bytes, push_constant_layout
from waeq.shader.vk import Buffer, Device, HostError, devices
from waeq.types import CodecConfig, EncodedBlob


def _buildable() -> bool:
    """Whether the shaders build here, which takes a C compiler, Vulkan's headers and glslc and
    no device at all: false where any of them is missing."""
    try:
        build()
        return True
    except (RuntimeError, OSError):
        return False


def _device_indices() -> list[int]:
    """Every device the host can open, building the shaders to find out; none when it cannot."""
    try:
        return [index for index, _, _ in devices()]
    except (HostError, RuntimeError, OSError):
        return []


BUILDABLE = _buildable()
requires_build = pytest.mark.skipif(not BUILDABLE, reason="the shaders do not build here: no C compiler, Vulkan headers or glslc")
INDICES = _device_indices()
requires_vulkan = pytest.mark.skipif(not INDICES, reason="no Vulkan compute device, or nothing to build the shaders with")


@pytest.fixture(scope="module", params=INDICES or [0])
def device(request) -> Device:
    with Device(request.param) as opened:
        yield opened


def _divide(device: Device, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the device's own a / b, exact_div's a / b) as float32 bits."""
    count = a.size
    source = device.buffer(8 * count)
    source.write(np.stack([a, b], axis=1).reshape(-1).view(np.uint32))
    native, exact = device.buffer(4 * count), device.buffer(4 * count)
    device.begin()
    device.dispatch("division", (source, native, exact), {"count": count}, x=(count + 63) // 64)
    device.submit()
    return native.read(np.empty(count, np.uint32)), exact.read(np.empty(count, np.uint32))


def _division_families() -> list[tuple[np.ndarray, np.ndarray, str]]:
    rng = np.random.default_rng(0)
    # quotients as a page's curve takes them: a in [-4, 4], |b| in [0.05, 8]
    a = (rng.standard_normal(200_000) * 0.5).astype(np.float32)
    b = (np.exp(rng.uniform(-3, 2, 200_000)) * rng.choice([-1.0, 1.0], 200_000)).astype(np.float32)
    random = (a, b, "random")
    # mantissas of 12 significant bits against all-zero and all-one mantissas: rounding's edges
    pick = rng.choice([0, 0x7FF], 200_000).astype(np.uint32)
    am = (rng.integers(0, 2**12, 200_000, dtype=np.uint32) << 11) | pick
    bm = (rng.integers(0, 2**12, 200_000, dtype=np.uint32) << 11) | rng.choice([0, 0x7FF], 200_000).astype(np.uint32)
    ae = rng.integers(118, 136, 200_000, dtype=np.uint32)
    be = rng.integers(118, 136, 200_000, dtype=np.uint32)
    hard = (((ae << 23) | am).view(np.float32), ((be << 23) | bm).view(np.float32), "mantissas with zeros and ones")
    families = [random, hard]
    # every mantissa there is, against divisors a knot gap and a slope are like
    mantissa = np.arange(1 << 24, dtype=np.uint32)
    for d in (np.float32(2.0 / 7), np.float32(1.5), np.float32(7.0), np.float32(-1.75)):
        families.append((((np.uint32(127) << 23) | mantissa).view(np.float32), np.full(1 << 24, d, np.float32), f"every mantissa over {float(d)!r}"))
    # exact ties and the floats next to them: b a power of two, a an odd 25-bit number over 2^25
    n = np.arange(1 << 14, dtype=np.int64) * 2 + 1
    for k in range(-6, 7):
        for num, name in ((n, "a tie"), (n + 1, "even above a tie"), (n - 1, "even below a tie"), (2 * n + 1, "half a step from a tie")):
            a = (num * 2.0 ** (k - 25)).astype(np.float32)
            families.append((a, np.full(a.size, np.float32(2.0**k), np.float32), f"{name}, b = 2^{k}"))
    return families


@requires_vulkan
@pytest.mark.parametrize("family", range(len(_division_families())))
def test_division_rounds_as_x86_does(device, family: int) -> None:
    """exact_div is the quotient rounded to nearest even, as NumPy divides on x86."""
    a, b, name = _division_families()[family]
    native, exact = _divide(device, a, b)
    expected = (a / b).view(np.uint32)
    assert np.array_equal(exact, expected), f"{name}: {int((exact != expected).sum())} of {a.size} quotients differ"


def _conversion_sweep() -> np.ndarray:
    """float32 bit patterns: every exponent against mantissas that end a rounding, then random."""
    rng = np.random.default_rng(1)
    sign = np.array([0, 0x80000000], np.uint32)
    mantissas = np.array([0, 1, 0x7FF, 0x800, 0x0FFF, 0x1000, 0x1001, 0x1FFF, 0x3FFFFF, 0x7FFFFF], np.uint32)
    grid = (np.arange(256, dtype=np.uint32)[:, None, None] << 23) | (mantissas[None, :, None]) | sign[None, None, :]
    # exactly halfway between two float16, and one float32 ULP either side, subnormal results included
    ties = []
    for exponent in list(range(103, 113)) + list(range(113, 143)):
        for m in (0, 1, 0x155, 0x200, 0x201, 0x3FE, 0x3FF):
            for low in (0x1000, 0x0FFF, 0x1001, 0x0000, 0x1FFF):
                for s in (0, 0x80000000):
                    ties.append(s | (exponent << 23) | (m << 13) | low)
    bits = np.concatenate([grid.reshape(-1), np.array(ties, np.uint32), rng.integers(0, 2**32, 100_000, dtype=np.uint32)])
    return bits[~np.isnan(bits.view(np.float32))]


@requires_vulkan
def test_float16_conversions_round_as_x86_does(device) -> None:
    """f32_to_f16_bits rounds to nearest even as NumPy's cast does, and f16_bits_to_f32 is exact."""
    bits = _conversion_sweep()
    count = bits.size
    source = device.buffer(4 * count)
    source.write(bits)
    halves, widened = device.buffer(8 * count), device.buffer(8 * count)
    device.begin()
    device.dispatch("conversions", (source, halves, widened), {"count": count}, x=(count + 63) // 64)
    device.submit()
    packed = halves.read(np.empty(2 * count, np.uint32))[1::2]
    values = bits.view(np.float32)
    with np.errstate(over="ignore"):
        expected = values.astype(np.float16)
    assert np.array_equal(packed, expected.view(np.uint16).astype(np.uint32))
    # widening: every float16 there is
    source.write(np.arange(65536, dtype=np.uint32))
    device.begin()
    device.dispatch("conversions", (source, halves, widened), {"count": 65536}, x=1024)
    device.submit()
    every = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32).view(np.uint32)
    got = widened.read(np.empty(2 * 65536, np.uint32))[1::2]
    finite = ~np.isnan(every.view(np.float32))
    assert np.array_equal(got[finite], every[finite])


def _tensors() -> dict[str, torch.Tensor]:
    """Weights of the kinds a page codec meets: smooth, heavy-tailed, tiny, coarse, constant."""
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    zero_pages = torch.randn(260, 512)
    zero_pages[3:9] = 0.0
    tiny_pages = torch.randn(260, 512) * 1e-9
    tiny_pages[3:9] *= 1e-12
    return {
        "gaussian": torch.randn(260, 512),
        "heavy tail": torch.from_numpy(rng.standard_t(2, size=(513, 511))).float(),
        "tiny": torch.randn(260, 512) * 1e-7,
        "coarse": torch.randint(-3, 4, (130, 512)).float() / 4,
        "odd shape": torch.randn(333, 511),
        "zero pages": zero_pages,
        "subnormal pages": tiny_pages,
        "one value": torch.full((70, 64), 0.25),
        "zeros": torch.zeros(33, 512),
    }


# (codec, kind, bits, curve_record): the curve_record is the width of the page curve record the
# codec is asked to store the knots as, 0 for the float16 knots. A tensor of a kind takes a
# record only where the record and its tables are smaller than the knots they replace, from 103
# pages at 67 bits, so the kinds a record case names have to be more pages than that.
CURVE_CASES = [
    ("spline_quantile", "gaussian", 2, 0), ("spline_quantile", "gaussian", 6, 0), ("spline_quantile", "gaussian", 8, 0),
    ("spline_quantile", "gaussian", 4, 67), ("spline_quantile", "gaussian", 6, 67), ("spline_quantile", "gaussian", 4, 73),
    ("spline_quantile", "heavy tail", 4, 67), ("spline_quantile", "tiny", 6, 67), ("spline_quantile", "coarse", 3, 67),
    ("spline_quantile", "odd shape", 5, 67), ("spline_quantile", "zero pages", 4, 67), ("spline_quantile", "subnormal pages", 4, 67),
    ("quantile_curve", "gaussian", 3, 0), ("quantile_curve", "gaussian", 4, 0), ("quantile_curve", "gaussian", 6, 0),
    ("quantile_curve", "heavy tail", 4, 0), ("quantile_curve", "tiny", 6, 0), ("quantile_curve", "coarse", 5, 0),
    ("quantile_curve", "odd shape", 4, 0), ("quantile_curve", "subnormal pages", 4, 0),
]
LEVEL_CASES = [
    ("gaussian", 2.0), ("gaussian", 4.0), ("gaussian", 4.219), ("gaussian", 6.0),
    ("heavy tail", 3.0), ("odd shape", 4.0), ("one value", 4.0), ("zeros", 3.0),
    ("zero pages", 4.0), ("subnormal pages", 4.0),
]


@requires_vulkan
@pytest.mark.parametrize("codec, kind, bits, curve_record", CURVE_CASES, ids=[f"{codec}-{kind}-{bits}-{record or 'f16'}" for codec, kind, bits, record in CURVE_CASES])
def test_curve_pages_are_the_python_decoders_to_the_bit(device, equations, codec: str, kind: str, bits: int, curve_record: int) -> None:
    tensor = _tensors()[kind]
    blob = encode_tensor("w", tensor, CodecConfig(codec=codec, bits=bits, page_size=512, curve_record=curve_record))
    expected = decode_tensor(blob, dtype=torch.float16).numpy().view(np.uint16)
    assert np.array_equal(decode(device, blob, equations=equations).view(np.uint16), expected)


@requires_vulkan
@pytest.mark.parametrize("codec, kind, bits, curve_record", CURVE_CASES, ids=[f"{codec}-{kind}-{bits}-{record or 'f16'}" for codec, kind, bits, record in CURVE_CASES])
def test_the_levels_are_what_their_coordinates_name(device, equations, codec: str, kind: str, bits: int, curve_record: int) -> None:
    """The levels a page keeps, read back from the device, give the tensor through the blob's own
    coordinates, to the bit the decoder writes its weights: so a matrix kernel that takes a weight
    from the levels multiplies the weight it would have read. The same curve pages as above, with
    the knots as float16 and as records, and the Chebyshev pages."""
    tensor = _tensors()[kind]
    blob = encode_tensor("w", tensor, CodecConfig(codec=codec, bits=bits, page_size=512, curve_record=curve_record))
    raw, data = of_blob(blob)
    payload = device.buffer((len(raw) + 255) // 256 * 256 + 256)
    payload.write(raw)
    device.begin()
    held = equations.levels(payload, data)
    device.submit()
    assert held.size == levels_bytes(data)
    pages, per_page = int(data.meta["num_pages"]), 1 << bits
    table = held.read(np.empty(held.size // 4, np.uint32)).view(np.uint16)[: pages * per_page].reshape(pages, per_page)
    numel = tensor.numel()
    named = table[np.arange(numel) // 512, unpack_bits(blob.arrays["packed_idx"], numel, bits)]
    assert np.array_equal(named, decode(device, blob, equations=equations).view(np.uint16).reshape(-1))


# (width, bits): a real tensor encoded by the codec with a curve record, of more pages than the
# record pays at for its width, at a narrow width and a wide one.
RECORD_END_TO_END = [(67, 4), (67, 6), (73, 4), (73, 6), (35, 4), (35, 6)]


def _record_tensor(width: int) -> torch.Tensor:
    """A real tensor of more pages than a record of this width pays at: 103 pages at 67 bits, 115
    at 73 and 1,059 at 35, and a few more, so the codec stores one."""
    pages = {67: 103, 73: 115, 35: 1059}[width]
    torch.manual_seed(width)
    return torch.randn(pages + 4, 512)


@requires_vulkan
@pytest.mark.parametrize("width, bits", RECORD_END_TO_END, ids=[f"{width}-{bits}" for width, bits in RECORD_END_TO_END])
def test_a_record_encoded_by_the_codec_is_the_python_decoders_to_the_bit(device, equations, width: int, bits: int) -> None:
    """A spline_quantile blob the codec encoded with curve_record, on a real tensor of more pages
    than the record pays at: the kernel's weights are decode_tensor's, the Python decoder's, to
    the bit."""
    blob = encode_tensor("w", _record_tensor(width), CodecConfig(codec="spline_quantile", bits=bits, page_size=512, curve_record=width))
    assert blob.meta["curve_record"] == width  # the tensor is past where the record pays
    expected = decode_tensor(blob, dtype=torch.float16).numpy().view(np.uint16)
    assert np.array_equal(decode(device, blob, equations=equations).view(np.uint16), expected)


@requires_vulkan
@pytest.mark.parametrize("width, bits", RECORD_END_TO_END, ids=[f"{width}-{bits}" for width, bits in RECORD_END_TO_END])
def test_the_levels_a_thread_a_page_makes_are_the_decoded_weights_to_the_bit(device, equations, width: int, bits: int) -> None:
    """The levels of recorded pages, which `levels_spline_record` makes with a thread to a page:
    read back, they give the tensor through the blob's own coordinates, to the bit the other kernel
    writes its weights, at every width of a record. A workgroup of 64 threads that writes a page's
    weights and a thread that writes its levels alone agree on what a level is."""
    blob = encode_tensor("w", _record_tensor(width), CodecConfig(codec="spline_quantile", bits=bits, page_size=512, curve_record=width))
    raw, data = of_blob(blob)
    payload = device.buffer((len(raw) + 255) // 256 * 256 + 256)
    payload.write(raw)
    device.begin()
    held = equations.levels(payload, data)
    device.submit()
    pages, per_page = int(data.meta["num_pages"]), 1 << bits
    table = held.read(np.empty(held.size // 4, np.uint32)).view(np.uint16)[: pages * per_page].reshape(pages, per_page)
    numel = _record_tensor(width).numel()
    named = table[np.arange(numel) // 512, unpack_bits(blob.arrays["packed_idx"], numel, bits)]
    assert np.array_equal(named, decode(device, blob, equations=equations).view(np.uint16).reshape(-1))


@requires_vulkan
def test_the_levels_of_recorded_pages_are_made_a_thread_a_page(device, equations, monkeypatch) -> None:
    """Where the levels alone are made, pages whose knots come from records go to
    `levels_spline_record`, the 64 threads of a workgroup to 64 pages, and pages whose knot values
    are float16 in the archive to `decode_spline_quantile`, a workgroup to a page; a decode of
    weights is the other kernel's always, a workgroup to a page. As the Godot runtime dispatches them."""
    asked: list[tuple[str, int]] = []  # a kernel, and the workgroups it was given
    dispatch = device.dispatch

    def kept(kernel, buffers, push, **how):
        asked.append((kernel, how.get("x", 1)))
        return dispatch(kernel, buffers, push, **how)

    monkeypatch.setattr(device, "dispatch", kept)
    for recorded in (67, 0):
        blob = encode_tensor("w", _tensors()["gaussian"], CodecConfig(codec="spline_quantile", bits=4, page_size=512, curve_record=recorded))
        raw, data = of_blob(blob)
        payload = device.buffer((len(raw) + 255) // 256 * 256 + 256)
        payload.write(raw)
        pages = int(data.meta["num_pages"])
        device.begin()
        equations.levels(payload, data)
        device.submit()
        assert asked[-1] == (("levels_spline_record", (pages + 63) // 64) if recorded else ("decode_spline_quantile", pages)), asked
        asked.clear()
        decode(device, blob, equations=equations)
        assert ("decode_spline_quantile", pages) in asked, asked


def test_a_record_is_taken_only_where_it_pays() -> None:
    """The codec's rule on the size: a blob takes a record only when the record and its tables
    are smaller than the float16 knots they replace. From 103 pages at 67 bits, 115 at 73 and
    1,059 at 35; a smaller tensor keeps its float16 knots and has no curve_record in its meta.
    No device."""
    config = CodecConfig(codec="spline_quantile", bits=4, page_size=512)
    for width, without, with_record in ((67, 100, 120), (73, 110, 130), (35, 1000, 1100)):
        torch.manual_seed(width)
        for pages, wants_record in ((without, False), (with_record, True)):
            blob = encode_tensor("w", torch.randn(pages, 512), replace(config, curve_record=width))
            assert ("curve_record" in blob.meta) == wants_record, (width, pages)


# The reference decoding of a record stream, kept for the golden vectors, where the
# reference must not be the codec: an independent reading of docs/curve-records.md, held to the
# oracle's own.


def _knots_of_records(records: bytes, templates: np.ndarray, steps: np.ndarray, num_pages: int, rec_bits: int, curves: int) -> np.ndarray:
    """The float16 knots a record stream decodes to, as docs/curve-records.md gives them: the
    knots in order, each a product exact in float32, then a running maximum over the eight, each
    rounded once to float16, ties to even. A knot that is zero is +0 after the maximum, the
    pattern 0x0000, whichever way it got there: it was zero, or too small for float16."""
    curve_bits = (curves - 1).bit_length()
    inner_bits = (rec_bits - 25 - curve_bits) // 6
    bits = np.unpackbits(np.frombuffer(records, np.uint8), bitorder="little")
    exact = np.empty((num_pages, 8), np.float32)
    for page in range(num_pages):
        at = page * rec_bits

        def field(offset: int, width: int) -> int:
            return sum(int(bits[at + offset + i]) << i for i in range(width))

        maximum = field(0, 16)
        end = field(16, 1)
        tail = field(17, 8)
        curve = field(25, curve_bits)
        m = np.array([maximum], np.uint16).view(np.float16)[0].astype(np.float32)
        other = np.float32(0.0)
        if tail != 0:
            share = np.float32(tail) * np.float32(2.0**-8) * m
            other = -share if end == 1 else share
        row = np.empty(8, np.float32)
        row[0] = other if end == 1 else -m
        row[7] = m if end == 1 else other
        for k in range(1, 7):
            residual = field(25 + curve_bits + (k - 1) * inner_bits, inner_bits)
            if inner_bits and residual >= (1 << (inner_bits - 1)):
                residual -= 1 << inner_bits
            row[k] = m * np.float32(int(templates[curve][k - 1]) + residual) * np.float32(2.0**-int(steps[k - 1]))
        exact[page] = row
    # a knot that is zero is +0 after the maximum, the pattern 0x0000, whichever way it got
    # there: it was zero, or too small for float16
    knots = np.maximum.accumulate(exact, axis=1).astype(np.float16)
    knots[knots == 0.0] = 0.0
    return knots


def test_the_reference_decoding_of_the_golden_records_is_the_oracles() -> None:
    """The package's own reference decoding of the records, which the device tests here are held
    to, against the oracle's golden vectors: the same float16 bit patterns for every knot of all
    211 pages, the zeros and the ties included. No device, and nothing of the oracle's decoding
    but its own."""
    from curve_record_oracle import GOLDEN_PATH, LAYOUTS, CurveTables, decode_page_knots

    document = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    for case in document["cases"]:
        width = case["layout"]["width"]
        tables = CurveTables(
            tuple(tuple(int(value) for value in row) for row in case["tables"]["templates"]),
            tuple(int(step) for step in case["tables"]["steps"]),
        )
        records = bytes.fromhex(case["records"])
        pages = len(case["pages"])
        mine = _knots_of_records(records, np.array(case["tables"]["templates"], np.int16), np.array(case["tables"]["steps"], np.uint8), pages, width, case["layout"]["curves"]).view(np.uint16)
        theirs = np.array([bits for bits, _ in decode_page_knots(records, pages, tables, LAYOUTS[width])], dtype=np.uint16)
        assert np.array_equal(mine, theirs), width


GOLDEN_CASE_BITS = {67: 4, 73: 5, 35: 3}


@requires_vulkan
@pytest.mark.parametrize("width", [67, 73, 35])
def test_the_golden_records_are_the_oracles_to_the_bit(device, equations, width: int) -> None:
    """The oracle's golden vectors (tests/data/curve_record_golden.json, written from
    docs/curve-records.md alone, with no decoder of this package in it): a case's record bytes,
    curve templates and steps go into a blob as they stand, the reference knots are the float16
    bit patterns the file says the records decode to, and the kernel's weights are their pchip
    evaluation's at the levels, to the bit. Nothing here runs the package's own record decoding.
    The pages carry the ties, the subnormal and largest-finite maximums, residuals at both limits
    of the code and the page of all zeros, so a reference nobody's decoder wrote holds the zeros
    rule and the ties too."""
    from curve_record_oracle import GOLDEN_PATH

    case = next(case for case in json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["cases"] if case["layout"]["width"] == width)
    pages = len(case["pages"])
    bits = GOLDEN_CASE_BITS[width]
    templates = np.array(case["tables"]["templates"], dtype=np.int16)
    steps = np.array(case["tables"]["steps"], dtype=np.uint8)
    records = bytes.fromhex(case["records"])
    rng = np.random.default_rng(width)
    x_knots = np.linspace(-1.0, 1.0, 8, dtype=np.float32)
    indices = rng.integers(0, 1 << bits, (pages, 512))
    blob = EncodedBlob(
        name=f"golden_{width}",
        codec="spline_quantile",
        shape=(pages * 512,),
        orig_dtype="float32",
        meta={"bits": bits, "num_knots": 8, "page_size": 512, "num_pages": pages, "pad": 0, "curve_record": width},
        arrays={
            "x_knots": x_knots.tobytes(),
            "knot_records": records,
            "curve_templates": templates.tobytes(),
            "curve_steps": steps.tobytes(),
            "packed_idx": pack_bits(indices.reshape(-1), bits),
        },
        array_shapes={"x_knots": (8,), "knot_records": (len(records),), "curve_templates": (int(templates.shape[0]), 6), "curve_steps": (6,), "packed_idx": (int(indices.size),)},
        array_dtypes={"x_knots": "float32", "knot_records": "uint8", "curve_templates": "int16", "curve_steps": "uint8", "packed_idx": "uint8"},
    )
    knots = np.array(case["knots_float16_bits"], dtype=np.uint16).view(np.float16).reshape(pages, 8)
    levels = eval_spline_quantile_pages(torch.from_numpy(x_knots), torch.from_numpy(knots.astype(np.float32)), torch.from_numpy(indices.astype(np.int64)), bits)
    want = levels.reshape(-1).to(torch.float16).numpy().view(np.uint16)
    assert np.array_equal(decode(device, blob, equations=equations).reshape(-1).view(np.uint16), want)


@requires_vulkan
@pytest.mark.parametrize("kind, code_bits", LEVEL_CASES)
def test_entropy_levels_are_the_python_decoders_to_the_bit(device, equations, kind: str, code_bits: float) -> None:
    tensor = _tensors()[kind]
    config = CodecConfig(codec="entropy_levels", bits=4, code_bits=code_bits, page_size=512)
    blob = encode_entropy_levels("w", tensor, config)
    expected = decode_tensor(blob, dtype=torch.float16).numpy().view(np.uint16)
    assert np.array_equal(decode(device, blob, equations=equations).view(np.uint16), expected)


@requires_vulkan
def test_entropy_levels_with_cells_chosen_off_the_nearest(device, equations) -> None:
    """The cells error compensation moves a weight to, which nearest rounding never writes, come
    back at their own level: the code is read from what was stored, not from the grid."""
    torch.manual_seed(3)
    tensor = torch.randn(300, 512)
    config = CodecConfig(codec="entropy_levels", bits=4, code_bits=4.0, page_size=512)
    pages, _ = pad_to_pages(tensor.reshape(-1), config.page_size)
    scale = page_scales(pages.numpy())
    unit = unit_values(pages.numpy(), scale)
    grid = fit_levels(unit.reshape(-1), 4.0)
    nearest, _ = cell_indices(unit, grid.step)
    steps = np.random.default_rng(4).integers(-2, 3, nearest.shape)
    moved = np.clip(nearest + steps, 0, grid.centroids.size - 1)
    blob = encode_entropy_levels(
        "w", tensor, config, indices=torch.from_numpy(moved).reshape(tensor.shape), grid=grid
    )
    expected = decode_tensor(blob, dtype=torch.float16).numpy().view(np.uint16)
    assert np.array_equal(decode(device, blob, equations=equations).view(np.uint16), expected)
    plain = decode_tensor(encode_entropy_levels("w", tensor, config), dtype=torch.float16).numpy().view(np.uint16)
    assert not np.array_equal(expected, plain)


@requires_vulkan
def test_plain_float16_is_copied_to_the_bit(device, equations) -> None:
    tensor = torch.randn(1537).half()
    blob = encode_tensor("w", tensor, CodecConfig(codec="passthrough", page_size=512))
    expected = decode_tensor(blob, dtype=torch.float16).numpy().view(np.uint16)
    assert np.array_equal(decode(device, blob, equations=equations).view(np.uint16), expected)


@requires_vulkan
@pytest.mark.parametrize("codec", ["passthrough", "spline_quantile", "quantile_curve", "entropy_levels"])
def test_a_decode_writes_where_it_is_told(device, equations, codec: str) -> None:
    """A tensor decoded into a larger buffer at a byte of its own, as a layer's experts are into
    one buffer side by side: the Python decoder's weights land there, to the bit, and the words
    around them are as they were."""
    tensor = _tensors()["gaussian"][:70]  # whole pages: nothing of a last one is padded
    config = CodecConfig(codec=codec, bits=4, code_bits=4.0, page_size=512)
    blob = encode_entropy_levels("w", tensor, config) if codec == "entropy_levels" else encode_tensor("w", tensor, config)
    raw, data = of_blob(blob)
    payload = device.buffer((len(raw) + 255) // 256 * 256 + 256)
    payload.write(raw)
    at = 4096
    room = device.buffer(at + weight_bytes(data) + 256)
    guard = np.full(room.size // 4, 0xDEADBEEF, np.uint32)
    room.write(guard)
    device.begin()
    equations.decode(payload, data, out=(room, at))
    device.submit()
    words = room.read(np.empty(guard.size, np.uint32))
    expected = decode_tensor(blob, dtype=torch.float16).numpy().reshape(-1).view(np.uint16)
    assert np.array_equal(words[at // 4 :].view(np.uint16)[: expected.size], expected)
    after = at // 4 + expected.size // 2
    assert np.array_equal(words[: at // 4], guard[: at // 4]) and np.array_equal(words[after:], guard[after:])


@requires_vulkan
@pytest.mark.parametrize("codec", ["passthrough", "spline_quantile", "quantile_curve", "entropy_levels"])
def test_a_tensor_past_what_a_binding_reaches_is_decoded(device, codec: str) -> None:
    """An archive larger than a binding reaches: a tensor's pages are read from a binding that
    begins before its first array, wherever in the archive the tensor lies. The reach is made
    small here, as a few GiB of a device are to an archive that is larger."""
    tensor = _tensors()["gaussian"][:70]
    config = CodecConfig(codec=codec, bits=4, code_bits=4.0, page_size=512)
    blob = encode_entropy_levels("w", tensor, config) if codec == "entropy_levels" else encode_tensor("w", tensor, config)
    raw, data = of_blob(blob)
    expected = decode_tensor(blob, dtype=torch.float16).numpy().reshape(-1).view(np.uint16)
    far = 400_000  # where the tensor lies in the archive, well past the reach
    payload = device.buffer(far + len(raw) + 256)
    payload.write(raw, offset=far)
    placed = replace(data, arrays={name: at + far for name, at in data.arrays.items()})
    equations = Equations(device, max_range=128 * 1024)  # the reach: the tensor fits in one binding, not where it lies
    device.begin()
    out = equations.decode(payload, placed)
    device.submit()
    assert np.array_equal(weights(out, placed).reshape(-1).view(np.uint16), expected), codec


@requires_vulkan
def test_a_tensor_wider_than_a_binding_reaches_is_refused(device) -> None:
    """One tensor whose pages take more than a binding reaches: refused, since no place to begin
    the binding would let the decoders read all of it."""
    blob = encode_tensor("w", _tensors()["gaussian"][:70], CodecConfig(codec="passthrough", page_size=512))
    raw, data = of_blob(blob)
    payload = device.buffer(len(raw))
    payload.write(raw)
    with pytest.raises(ValueError, match="a binding on this device reaches 1024"):
        Equations(device, max_range=1024).decode(payload, data)


def test_a_binding_begins_before_a_tensor_past_the_reach() -> None:
    """Where a tensor lies beyond what a binding reaches, the binding begins 256 bytes before its
    first array at most, and the arrays are read from there: arithmetic on offsets, on no device.
    A tensor within the reach is bound as it was, and one wider than the reach is refused."""
    reach = SimpleNamespace(max_range=256)
    near = PageData("passthrough", (4,), {}, {"a": 0, "b": 100}, None, {"a": 100, "b": 50})
    assert Equations.within_reach(reach, "payload", near) == ("payload", near)
    far = replace(near, arrays={"a": 1024, "b": 1100})
    assert Equations.within_reach(reach, "payload", far) == (("payload", 1024), replace(far, arrays={"a": 0, "b": 76}))
    with pytest.raises(ValueError, match="reaches 256"):
        Equations.within_reach(reach, "payload", replace(near, sizes={"a": 100, "b": 300}))


@pytest.fixture(scope="module")
def equations(device) -> Equations:
    return Equations(device)


@requires_vulkan
@pytest.mark.parametrize(
    "sub_codec, bits",
    [("spline_quantile", 4), ("spline_quantile", 6), ("quantile_curve", 4), ("entropy_levels", 4)],
)
def test_every_tensor_of_an_archive_is_the_python_decoders_to_the_bit(
    device, equations, tmp_path: Path, tiny_hf_llama_factory, sub_codec: str, bits: int
) -> None:
    """Through the container's own layout, in one batch from one uploaded payload: the norms and
    biases it keeps as plain float16, the embedding on its own, and every layer of a trajectory."""
    source = tiny_hf_llama_factory(tmp_path / f"src_{sub_codec}_{bits}", tied=True)
    archive = tmp_path / f"{sub_codec}_{bits}.waeq"
    encode_safetensors_model(
        source, archive, CodecConfig(codec="hybrid", hybrid_sub_codec=sub_codec, bits=bits, page_size=512), device="cpu"
    )
    with WaeqReader(archive) as reader:
        raw = reader.read_payload()
        payload = device.buffer((len(raw) + 255) // 256 * 256 + 256)
        payload.write(raw)
        decoded: dict[str, tuple[object, object]] = {}
        device.begin()
        for name in reader.tensor_names:
            entry, k = reader.lookup_member(name)
            data = of_entry(reader, entry) if k is None else of_basis(reader, entry, k)
            decoded[name] = (data, equations.decode(payload, data, out=device.buffer(weight_bytes(data))))
        device.submit()
        assert device.batch_length == len(reader.tensor_names)
        for name, (data, out) in decoded.items():
            entry, k = reader.lookup_member(name)
            blob = reader.read_blob(entry)
            expected = (
                decode_tensor(blob, dtype=torch.float16) if k is None else decode_trajectory_basis(blob, k).to(torch.float16)
            )
            assert name and np.array_equal(weights(out, data).view(np.uint16), expected.numpy().view(np.uint16)), name


def test_what_is_read_as_pages_and_what_its_levels_take() -> None:
    """The rule for a tensor the matrix kernels read as pages, and the room its levels take. No
    device."""
    def data(codec: str, bits: int, page_len: int, pages: int = 4) -> PageData:
        return PageData(codec, (pages * page_len,), {"bits": bits, "page_size": page_len, "num_pages": pages}, {})

    for bits in range(1, 8):
        assert readable_as_pages(data("spline_quantile", bits, 512)), bits
        assert readable_as_pages(data("quantile_curve", bits, 512)), bits
    # a page's levels take less room than its coordinates, since both are read for every weight:
    # at 8 bits in pages of 512 the two are the float16 they would replace
    assert not readable_as_pages(data("spline_quantile", 8, 512))
    assert readable_as_pages(data("spline_quantile", 8, 1024))
    assert not readable_as_pages(data("spline_quantile", 4, 64)) and readable_as_pages(data("spline_quantile", 3, 64))
    # a page that is not a power of two, and a codec whose pages keep no levels
    assert not readable_as_pages(data("spline_quantile", 4, 300))
    assert not readable_as_pages(data("entropy_levels", 4, 512)) and not readable_as_pages(data("passthrough", 4, 512))
    # only what a matrix kernel reads as a matrix, or the embedding, is read as pages: a norm's
    # gain, a bias, a router's correction and a convolution are the float16 they are expanded to,
    # whatever an archive codes them in
    matrices = (
        "embed_tokens.weight", "lm_head.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.qkv_proj.weight", "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.0.linear_attn.in_proj_qkv.weight", "model.layers.0.linear_attn.in_proj_qkvz.weight", "model.layers.0.linear_attn.in_proj_ba.weight",
        "model.layers.1.mlp.gate_proj.weight", "model.layers.1.mlp.gate_up_proj.weight", "model.layers.1.mlp.gate.weight",
        "model.layers.1.mlp.shared_expert_gate.weight", "model.layers.1.mlp.shared_experts.down_proj.weight", "model.layers.1.mlp.experts.2.down_proj.weight",
    )
    for name in matrices:
        assert read_as_pages(name, data("spline_quantile", 4, 512)), name
    for name in (
        "model.norm.weight", "model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.q_norm.weight", "model.layers.0.linear_attn.norm.weight",
        "model.layers.0.self_attn.softmax_offset", "model.layers.0.self_attn.q_proj.bias", "lm_head.bias", "model.layers.1.mlp.gate.e_score_correction_bias",
        "model.layers.0.linear_attn.conv1d.weight", "model.layers.0.linear_attn.A_log", "model.layers.0.linear_attn.dt_bias",
    ):
        assert not read_as_pages(name, data("spline_quantile", 4, 512)), name
    assert not read_as_pages("model.layers.0.self_attn.o_proj.weight", data("entropy_levels", 4, 512))
    # the levels: a page's `2**bits` in float16, to a whole number of words
    assert levels_bytes(data("spline_quantile", 4, 512, pages=103)) == 103 * 16 * 2
    assert levels_bytes(data("spline_quantile", 6, 512, pages=3)) == 3 * 64 * 2
    assert levels_bytes(data("spline_quantile", 1, 512, pages=3)) == 16
    assert levels_bytes(data("spline_quantile", 4, 512, pages=0)) == 0


@requires_build
def test_push_constants_are_packed_by_name() -> None:
    """The members a shader reads are read from its SPIR-V, and a dispatch is packed against them."""
    layout = push_constant_layout(spirv_path("decode_passthrough").read_bytes())
    assert layout == {"out_words": 0, "at": 4, "out_at": 8}
    assert push_constant_bytes(spirv_path("decode_passthrough").read_bytes()) == 12
    assert pack(layout, {"out_words": 0x01020304, "at": 5, "out_at": 6}) == bytes.fromhex("040302010500000006000000")
    # a member left out, and a value for one the shader does not have
    with pytest.raises(ValueError, match="out_words"):
        pack(layout, {"at": 5, "out_at": 6})
    with pytest.raises(ValueError, match="slots"):
        pack(layout, {"out_words": 1, "at": 5, "out_at": 6, "slots": 2})


@requires_build
def test_a_member_a_shader_never_reads_is_not_there_to_pass() -> None:
    """glslc drops the push members a shader never reads, which is why none is listed by hand."""
    assert "out_words" not in push_constant_layout(spirv_path("decode_spline_quantile").read_bytes())
    assert set(push_constant_layout(spirv_path("decode_spline_quantile").read_bytes())) == {
        "slots", "page_len", "num_pages", "bits", "knots", "levels", "x_at", "y_at", "idx_at", "out_at",
        "rec_at", "rec_bits", "tpl_at", "steps_at", "curve_bits", "inner_bits", "levels_only",
    }


def test_the_float_helpers_are_one_copy() -> None:
    """A shader that divides or converts uses waeq_float.glsl, and nothing carries its own copy."""
    glsl = Path(__file__).resolve().parents[1] / "shader" / "glsl"
    shared = (glsl / "waeq_float.glsl").read_text()
    for name, shader in SHADERS.items():
        path = glsl / shader.source
        text = path.read_text()
        needs = any(word in text for word in ("exact_div", "f32_to_f16_bits", "f16_bits_to_f32", "half_of("))
        has = glsl / "waeq_float.glsl" in includes(path)
        assert needs == has, f"{name} {'uses the shared helpers without including them' if needs else 'includes what it does not use'}"
        for helper in ("precise float exact_div(", "uint f32_to_f16_bits(", "float f16_bits_to_f32("):
            assert text.count(helper) == 0 or path.name == "waeq_float.glsl", f"{name} carries a copy of {helper}"
    inlined = source_text("decode_spline_quantile")
    assert not re.search(r"^\s*#include", inlined, re.MULTILINE), "an include directive was left in the text"
    assert "precise float exact_div(" in inlined and "uint f32_to_f16_bits(" in inlined
    assert inlined.startswith("#version 450\n")
    # and what reads a matrix's pages is one copy too, in waeq_pages.glsl
    pages = (glsl / "waeq_pages.glsl").read_text()
    assert not re.search(r"^\s*#include", pages, re.MULTILINE), "the pages helpers include a file"
    for name, shader in SHADERS.items():
        text = (glsl / shader.source).read_text()
        reads = "waeq_pages.glsl" in text
        uses = any(word in text for word in ("stream(", "take(", "pair_word(", "level_half("))
        assert reads == uses, f"{name} {'uses the pages helpers without including them' if uses else 'includes what it does not use'}"
        for helper in ("uvec2 stream(", "uint take(", "uint level_half(", "uint pair_word(", "void set_pages("):
            assert text.count(helper) == 0, f"{name} carries a copy of {helper}"
            assert pages.count(helper) == 1, f"the pages helpers carry {helper} {pages.count(helper)} times"
    for name in ("linear_pages", "linear_pages4", "linear16_pages", "embed_pages"):
        inlined = source_text(name)
        assert "uvec2 stream(" in inlined and not re.search(r"^\s*#include", inlined, re.MULTILINE), name
    for name in ("linear", "linear16", "embed"):
        plain = source_text(name)
        assert "uvec2 stream(" not in plain and "binding = 6" not in plain, name
        assert not re.search(r"^\s*#include", plain, re.MULTILINE), name


@requires_vulkan
@pytest.mark.parametrize("device_local", [False, True], ids=["mapped", "device-memory"])
def test_a_buffer_s_bytes_come_back_as_they_went(device, device_local: bool):
    """More than a staging buffer's worth, in each kind of buffer: one the host maps, and one in
    device memory, which goes through the staging buffer a piece at a time, the same memory
    written by the GPU and read by the host over again. The staging buffer, and on an integrated
    GPU a mapped one, is memory the host caches: each piece after the first asks whether the host
    sees what the GPU wrote into what it had just read."""
    rng = np.random.default_rng(3)
    data = rng.integers(0, 2**32, 9_000_000, dtype=np.uint32)  # 36 MB, over a staging buffer's 32
    buffer = device.buffer(data.nbytes, device_local=device_local)
    for sent in (data, data[::-1]):
        buffer.write(sent)
        assert (buffer.read(np.empty_like(data)) == sent).all()


@requires_vulkan
@pytest.mark.parametrize("device_local", [False, True])
def test_the_host_puts_bytes_into_a_mapped_buffer_s_own_memory(device, device_local: bool, tmp_path: Path) -> None:
    """`view` is the memory the device reads, where the host may put bytes itself, a file's among
    them with `read_into`, and `flush` makes them the device's: they come back as they went. None
    for a buffer the host cannot map, whose `flush` is refused."""
    payload = bytes(range(256)) * 64
    source = tmp_path / "pages.bin"
    source.write_bytes(payload)
    buffer = device.buffer(len(payload) + 8, device_local=device_local)
    view = buffer.view(8, len(payload))
    if view is None:
        assert not buffer.mapped
        with pytest.raises(HostError, match="device memory"):
            buffer.flush(0, 4)
        return
    fd = os.open(source, os.O_RDONLY)
    try:
        read_into(view, fd, 0)
    finally:
        os.close(fd)
    buffer.flush(8, len(payload))
    assert buffer.read(np.empty(len(payload), np.uint8), 8).tobytes() == payload
    view[:4] = b"\x01\x02\x03\x04"
    buffer.flush(8, 4)
    assert buffer.read(np.empty(4, np.uint8), 8).tobytes() == b"\x01\x02\x03\x04"
    with pytest.raises(ValueError, match="lie outside a buffer"):
        buffer.view(0, len(payload) + 9)


def _copier(device: Device, rows: int = 1) -> tuple[Buffer, np.ndarray]:
    """The block of parameters a `slice` dispatch takes for `rows` rows of its own."""
    params = device.buffer(32)
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    return params, np.array([1.0, 2.0, 3.0, 4.0], np.float32)


def _copy(device: Device, params: Buffer, source: Buffer, out: Buffer, width: int = 4, skip: int = 0) -> None:
    """One dispatch of the copier: `width` floats of `source` from its float `skip` into `out`."""
    device.dispatch("slice", (params, source, out), {"width": width, "stride": 4, "skip": skip}, x=(width + 63) // 64)


@requires_vulkan
def test_a_dispatch_after_a_later_submit_reads_what_the_one_before_it_wrote(device) -> None:
    """A later submit queues and goes on, and the dispatch recorded after it is another stretch
    of the same slot, queued behind the first: the device runs them in order, and the second
    reads what the first wrote, which a copy of a copy gives. The ordinary submit waits for
    everything queued, what a later submit queued before it not excepted."""
    if not device.is_software:
        pytest.skip("a later submit is tried on the software device, that no hardware queue is raced")
    params, wanted = _copier(device)
    source, middle, out = device.buffer(16), device.buffer(16), device.buffer(16)
    source.write(wanted)
    device.begin()
    _copy(device, params, source, middle)
    device.submit(wait=False)
    _copy(device, params, middle, out)
    device.submit()
    np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), wanted)
    device.replay()
    np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), wanted)


@requires_vulkan
def test_a_read_and_a_write_after_a_later_submit_wait_and_see_what_it_wrote(device) -> None:
    """Nothing the host does to a buffer of a stretch it only queued touches the device before it
    has run: a read waits for everything queued and sees what it wrote, and a write waits, so it
    lands after and comes back as it went."""
    if not device.is_software:
        pytest.skip("a later submit is tried on the software device, that no hardware queue is raced")
    params, wanted = _copier(device)
    source, out = device.buffer(16), device.buffer(16)
    source.write(wanted)
    device.begin()
    _copy(device, params, source, out)
    device.submit(wait=False)
    np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), wanted)
    sent = np.array([9.0, 8.0, 7.0, 6.0], np.float32)
    out.write(sent)
    device.submit()  # the slot is recording still: ended, that the device of the next test is idle
    np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), sent)


@requires_vulkan
def test_a_slot_recorded_across_later_submits_replays_its_stretches_in_order(device) -> None:
    """Three stretches queued a later submit at a time: the last of them takes the last float of
    what the middle one laid down, so a stretch run before its turn would say another number.
    The count of dispatches a slot holds is the three stretches' together, and a replay runs
    them all in order again, and again."""
    if not device.is_software:
        pytest.skip("a later submit is tried on the software device, that no hardware queue is raced")
    params, wanted = _copier(device)
    source, middle, out = device.buffer(16), device.buffer(16), device.buffer(16)
    source.write(wanted)
    kept = np.array([1.0, 1.0, 1.0, 1.0], np.float32)  # what the out holds where no copy writes
    out.write(kept)
    device.begin()
    _copy(device, params, source, middle)  # the middle holds the whole
    _copy(device, params, middle, out, width=1, skip=3)  # the out holds the last of it
    device.submit(wait=False)
    _copy(device, params, source, middle)  # the middle laid down again
    device.submit(wait=False)
    _copy(device, params, middle, out, width=1, skip=3)  # and the out takes its last once more
    device.submit()
    assert device.batch_length == 4  # two dispatches a stretch apart, then one and one
    np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), [wanted[3], *kept[1:]])
    for _ in range(2):
        device.replay()
        assert device.batch_length == 4
        np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), [wanted[3], *kept[1:]])


@requires_vulkan
def test_a_slot_begun_again_while_its_later_submits_are_still_queued_is_safe(device) -> None:
    """begin resets a slot whose stretches are still queued: it waits for them, and what it
    records after is the batch of its own, its dispatches counted from nothing."""
    if not device.is_software:
        pytest.skip("a later submit is tried on the software device, that no hardware queue is raced")
    params, wanted = _copier(device)
    source, out = device.buffer(16), device.buffer(16)
    source.write(wanted)
    device.begin()
    _copy(device, params, source, out)
    device.submit(wait=False)
    device.begin()
    assert device.batch_length == 0
    sent = np.array([5.0, 5.0, 5.0, 5.0], np.float32)
    source.write(sent)
    _copy(device, params, source, out)
    device.submit()
    np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), sent)


def _software_alone(device: Device) -> Device:
    """A device of its own on the software device, where a test tries what would race a hardware
    queue, or wants a buffer's id to be given away again to the next buffer made, as it is only on
    a device where nothing else was freed; none where the device of the tests is not that one."""
    if not device.is_software:
        pytest.skip("tried on the software device, that no hardware queue is raced")
    fresh = Device(-1)
    if not fresh.is_software:
        fresh.close()
        pytest.skip("the device of the test is the one WQ_VK_DEVICE names, and this is not it")
    return fresh


@requires_vulkan
def test_a_buffer_freed_while_a_queued_stretch_binds_it_is_safe(device) -> None:
    """A stretch queued binds a buffer the host frees before the device has run it: the pins
    hold the buffer until the slot is begun again, which has waited for the queue by then, and
    the id is given away only after, the buffer made of it holding its own bytes."""
    with _software_alone(device) as fresh:
        params, wanted = _copier(fresh)
        source, held, out = fresh.buffer(16), fresh.buffer(16), fresh.buffer(16)
        source.write(wanted)
        fresh.begin()
        _copy(fresh, params, source, held)
        fresh.submit(wait=False)
        was = held.id
        held.close()
        fresh.begin()  # waits for the queued stretch, and its pins fall with it
        again = fresh.buffer(16)  # the freed id, given away again
        assert again.id == was
        sent = np.array([7.0, 1.0, 7.0, 3.0], np.float32)
        again.write(sent)
        _copy(fresh, params, again, out)
        fresh.submit()
        np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), sent)


@requires_vulkan
def test_a_set_kept_for_bindings_is_never_bound_again_by_a_freed_buffer_s_id(device) -> None:
    """A set is kept for eight bindings the second time they are given. A buffer of them freed
    lets its id go, and every table is emptied: a buffer of the same id after is another buffer,
    whose bytes the copy of the same bindings reads, and not what the freed one held. A device of
    its own, that the id freed is the id the next buffer takes."""
    with _software_alone(device) as fresh:
        params, wanted = _copier(fresh)
        source, out = fresh.buffer(16), fresh.buffer(16)
        source.write(wanted)
        for _ in range(2):  # given twice: a set is kept for them the second time
            fresh.begin()
            _copy(fresh, params, source, out)
            fresh.submit()
        was = source.id
        source.close()
        fresh.begin()  # the pins fall, and the freed buffer with them
        again = fresh.buffer(16)  # the id given away again, another buffer
        assert again.id == was
        sent = np.array([13.0, 14.0, 15.0, 16.0], np.float32)
        again.write(sent)
        _copy(fresh, params, again, out)  # the same ids the set was kept by: the table was emptied
        fresh.submit()
        np.testing.assert_array_equal(out.read(np.empty(4, np.float32)), sent)


@requires_vulkan
def test_a_table_of_kept_sets_that_fills_is_emptied_and_goes_on_right(device) -> None:
    """A table holds 4096 kept sets, one for bindings given twice. Given twice each for more
    bindings than it holds, it fills, is emptied, and the pools of its sets go at the begin after;
    and every copy reads the four floats its own offsets say, the first of all among them when
    they are asked again at the end."""
    with _software_alone(device) as fresh:
        count = 4096 + 300
        params, _ = _copier(fresh)
        source, out = fresh.buffer(4 * (count + 3)), fresh.buffer(4 * count)
        floats = np.arange(count + 3, dtype=np.float32)
        source.write(floats)
        fresh.begin()
        for i in range(count):
            bindings = (params, (source, 4 * i), (out, 4 * i))
            push = {"width": 4, "stride": 4, "skip": 0}
            fresh.dispatch("slice", bindings, push, x=1)
            fresh.dispatch("slice", bindings, push, x=1, independent=True)  # the same again, kept
        fresh.submit()
        np.testing.assert_array_equal(out.read(np.empty(count, np.float32)), floats[:count])
        for i in (0, 1, count // 2, count - 1):  # asked again after the table was emptied
            fresh.begin()
            fresh.dispatch("slice", (params, (source, 4 * i), (out, 4 * i)), {"width": 4, "stride": 4, "skip": 0}, x=1)
            fresh.submit()
        np.testing.assert_array_equal(out.read(np.empty(count, np.float32)), floats[:count])


@requires_vulkan
def test_a_buffer_wider_than_a_binding_reaches_is_read_over_the_whole_of_it(device) -> None:
    """A buffer larger than a binding reaches, bound whole: its first bytes, and the last 256 of
    what `wq_info` says a binding reaches, are the buffer's own, and what lies past the reach is
    read through a binding begun there. RADV says a binding reaches 2^32 - 1 bytes, and one of
    exactly that many, over a payload of 4.6 GiB, gave a page codec nothing it could decode on the
    Radeon 8060S; 256 bytes less reads right. So the host binds that much and says it, and what
    lies past the reach is placed from nearer: none of the reach is read from beyond it."""
    reach = device.max_storage_range
    width = 64  # the floats of 256 bytes: what a binding stops short of what the device says
    try:
        big = device.buffer(reach + 2 * 1024 * 1024)
    except HostError as refused:
        pytest.skip(f"this device makes no buffer wider than a binding reaches: {refused}")
    rng = np.random.default_rng(11)
    # where in the buffer a row lies, and the binding it is read through: the buffer's own at its start and
    # again over the last words of the reach, then one begun past the reach
    past = reach + 1024 * 1024
    places = [(0, big), ((reach // 4 - width) * 4, big), (past, (big, past))]  # a byte, and the binding
    params, out = device.buffer(32), device.buffer(4 * width)
    params.write(np.array([0, 1], np.uint32))
    for at, bound in places:
        wanted = rng.standard_normal(width).astype(np.float32)
        big.write(wanted, offset=at)
        device.begin()
        # the buffer's own binding holds the row at its offset; one begun elsewhere holds it first
        device.dispatch("slice", (params, bound, out), {"width": width, "stride": width, "skip": at // 4 if bound is big else 0}, x=1)
        device.submit()
        np.testing.assert_array_equal(out.read(np.empty(width, np.float32)), wanted, err_msg=f"the bytes at {at}")


@requires_vulkan
def test_a_godot_project_is_given_what_it_needs(device, equations, tmp_path: Path) -> None:
    """For a Godot project: the SPIR-V of every shader as it was built, the curve axis exactly as
    the equations upload it to a device, since a script doing double arithmetic could not be held
    to make it to the bit, and the tables NFC takes."""
    written = export_godot(tmp_path)
    assert sorted(Path(path).name for path in written) == sorted([f"{name}.spv" for name in SHADERS] + [AXIS, NFC])
    assert json.loads((tmp_path / NFC).read_text()) == json.loads(json.dumps(nfc_tables()))  # a table's keys are text in the file
    for name in SHADERS:
        assert (tmp_path / SPIRV / f"{name}.spv").read_bytes() == spirv_path(name).read_bytes(), name
    axis = (tmp_path / AXIS).read_bytes()
    assert len(axis) == equations.axis.size
    assert axis == equations.axis.read(np.empty(len(axis), np.uint8)).tobytes()
    for bits in range(1, 9):
        assert axis_at(bits) == equations.axis_at(bits), bits


@requires_build
def test_the_shaders_are_compute_shaders() -> None:
    from waeq.shader.spirv import entry_point

    for name in SHADERS:
        assert entry_point(spirv_path(name).read_bytes()) == ("compute", "main"), name


# The model


@dataclass(frozen=True)
class TinyModel:
    """The tiny Llama in an archive, its config, and the weights the Python decoders give it."""

    archive: Path
    config: LlamaConfig
    state: dict[str, torch.Tensor]


def _encode_tiny(directory: Path, sub_codec: str, bits: int, curve_record: int = 0) -> TinyModel:
    source = build_tiny_hf_llama_checkpoint(directory / "source", tied=True)
    archive = directory / "tiny.waeq"
    encode_safetensors_model(
        source, archive, CodecConfig(codec="hybrid", hybrid_sub_codec=sub_codec, bits=bits, page_size=512, curve_record=curve_record), device="cpu"
    )
    state: dict[str, torch.Tensor] = {}
    with WaeqReader(archive) as reader:
        for name in reader.tensor_names:
            entry, k = reader.lookup_member(name)
            blob = reader.read_blob(entry)
            state[name] = (
                decode_tensor(blob, dtype=torch.float16) if k is None else decode_trajectory_basis(blob, k).to(torch.float16)
            )
    return TinyModel(archive, LlamaConfig.from_pretrained(source), state)


# (sub_codec, bits, curve_record): the tiny checkpoint's tensors are 8 to 16 pages, and no record
# is smaller than its knots below about a hundred pages, so this entry is the plumbing of a
# configured record through an archive whose every blob keeps its float16 knots; the wide model
# below is where the records are taken.
TINY = [("spline_quantile", 6, 0), ("spline_quantile", 6, 67), ("quantile_curve", 4, 0), ("entropy_levels", 4, 0)]


@pytest.fixture(scope="session")
def tiny_archives(tmp_path_factory) -> dict[tuple[str, int, int], TinyModel]:
    return {(codec, bits, record): _encode_tiny(tmp_path_factory.mktemp(f"tiny_{codec}_{bits}_{record}"), codec, bits, record) for codec, bits, record in TINY}


def _evaluated_bytes(model: TinyModel) -> int:
    """The float16 bytes of the tensors an archive keeps as pages, which the device holds apart
    from it under `weights`; the rest lie in it as plain float16 and are read where they lie."""
    with WaeqReader(model.archive) as reader:
        pages = {name for name in reader.tensor_names if reader.lookup_member(name)[0].codec != "passthrough"}
    return sum(t.numel() for name, t in model.state.items() if name in pages) * 2


def _held_bytes(model: TinyModel) -> dict[str, int]:
    """What the device holds apart from an archive under `pages`, by tensor: the levels of a tensor
    the matrix kernels read as pages, and the float16 of one they do not, as under `weights`."""
    held: dict[str, int] = {}
    with WaeqReader(model.archive) as reader:
        for name in reader.tensor_names:
            entry, k = reader.lookup_member(name)
            if entry.codec == "passthrough":
                continue
            data = of_entry(reader, entry) if k is None else of_basis(reader, entry, k)
            held[name] = levels_bytes(data) if readable_as_pages(data) else weight_bytes(data)
    return held


# a token; a row short of a chunk; a chunk and one row; two chunks; and a ragged tail
PROMPTS = [[1], [2, 3], [1, 5, 7, 8, 9, 3, 12], [3] * 17, list(range(20, 52)), (list(range(4, 30)) * 2)[:50]]
NEW_TOKENS = 12


@pytest.fixture(scope="session")
def reference(tiny_archives) -> dict[tuple[str, int], tuple[list[np.ndarray], list[list[int]]]]:
    """torch with each archive's weights in float32: the logits of every prompt, and what follows it greedily."""
    out = {}
    for which, model in tiny_archives.items():
        net = LlamaForCausalLM(model.config).float()
        net.load_state_dict(model.state, strict=False)
        net.eval()
        with torch.no_grad():
            logits = [net(torch.tensor([prompt])).logits[0].numpy() for prompt in PROMPTS]
            greedy = [
                net.generate(torch.tensor([prompt]), max_new_tokens=NEW_TOKENS, do_sample=False)[0].tolist()[len(prompt) :]
                for prompt in PROMPTS
            ]
        out[which] = (logits, greedy)
    return out


RESIDENCY_CASES = [(residency, *entry) for residency in RESIDENCIES for entry in TINY]


@requires_vulkan
@pytest.mark.parametrize("residency, codec, bits, curve_record", RESIDENCY_CASES)
def test_the_model_is_torch_with_its_decoded_weights(device, tiny_archives, reference, residency: str, codec: str, bits: int, curve_record: int):
    """The logits of every prompt to within float32 noise of torch's, and the same greedy tokens
    after it: with the weights evaluated at load, evaluated anew by every step, and never
    expanded at all, the kernels reading the pages of the archive."""
    model = tiny_archives[(codec, bits, curve_record)]
    logits, greedy = reference[(codec, bits, curve_record)]
    with ShaderCausalLM.from_waeq(model.archive, device=device, residency=residency) as lm:
        if residency == "weights":
            assert lm.weights_bytes == _evaluated_bytes(model)
        elif residency == "equations":
            # the embedding alone is evaluated at load: each layer's pages wait in the archive
            assert lm.weights_bytes == 128 * 64 * 2
        else:
            # the levels of what is read as pages; the entropy code's pages have none, and are expanded
            held = _held_bytes(model)
            assert lm.weights_bytes == sum(held.values())
            if codec != "entropy_levels":
                assert all(held[name] < 2 * model.state[name].numel() for name in held)
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5)
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, prompt


@requires_vulkan
@pytest.mark.parametrize("codec, bits, curve_record", [entry for entry in TINY if entry[0] != "entropy_levels"], ids=[f"{c}-{b}-{r or 'f16'}" for c, b, r in TINY if c != "entropy_levels"])
def test_under_pages_a_step_is_the_step_under_weights_to_the_bit(device, tiny_archives, codec: str, bits: int, curve_record: int):
    """The same archive under `pages` and under `weights`: the logits of a prompt are one array's
    bits, and the tokens that follow a prompt are the same, greedy and sampled. A weight taken
    from its page's level is the float16 the matrix kernel would have read."""
    model = tiny_archives[(codec, bits, curve_record)]
    prompt = list(range(4, 30))
    outs = []
    for residency in ("weights", "pages"):
        with ShaderCausalLM.from_waeq(model.archive, device=device, residency=residency) as lm:
            outs.append((lm.logits(prompt).view(np.uint32), lm.generate(prompt, 40), lm.generate(prompt, 40, temperature=0.7, top_k=20, seed=7)))
    assert np.array_equal(outs[0][0], outs[1][0])
    assert outs[0][1] == outs[1][1] and outs[0][2] == outs[1][2]


def build_wide_hf_llama_checkpoint(model_dir: Path, *, tied: bool = True) -> Path:
    """A Llama checkpoint whose every page-coded tensor is more pages than a curve record pays
    at: hidden 256 over a vocabulary of 1,024, two layers, an MLP of 512 and as many key heads as
    query ones, 128 to 512 pages a matrix, where the tiny checkpoint's 8 to 16 would keep their
    float16 knots whatever the configuration asked. The tokenizer is a word level one, which the
    Godot script does not read; the tests that run a model give it prompts as ids."""
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "once": 3, "upon": 4, "a": 5, "time": 6, "the": 7, "fox": 8, "ran": 9}
    for i in range(len(vocab), 1024):
        vocab[f"tok{i}"] = i
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    fast_tok.save_pretrained(str(model_dir))

    cfg = LlamaConfig(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        tie_word_embeddings=tied,
    )
    model = LlamaForCausalLM(cfg).half()
    cfg.save_pretrained(str(model_dir))

    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if tied and "lm_head.weight" in sd:
        del sd["lm_head.weight"]
    save_file(sd, str(model_dir / "model.safetensors"))
    return model_dir


@dataclass(frozen=True)
class RecordModel:
    """The wide Llama in an archive whose matrices keep curve records, its config, and the
    weights the Python decoders give it."""

    archive: Path
    config: LlamaConfig
    state: dict[str, torch.Tensor]
    records: tuple[str, ...]  # the tensors whose blobs took one


def _encode_record_model(directory: Path) -> RecordModel:
    """The wide checkpoint as a hybrid trajectory of spline_quantile pages with the record
    configured: every matrix takes one, and the Python decoders' weights are read back for the
    reference the model is held to."""
    source = build_wide_hf_llama_checkpoint(directory / "source", tied=True)
    archive = directory / "records.waeq"
    encode_safetensors_model(
        source, archive, CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=4, page_size=512, curve_record=67), device="cpu"
    )
    state: dict[str, torch.Tensor] = {}
    page_coded: list[str] = []
    records: list[str] = []
    with WaeqReader(archive) as reader:
        for name in reader.tensor_names:
            entry, k = reader.lookup_member(name)
            blob = reader.read_blob(entry)
            state[name] = (
                decode_tensor(blob, dtype=torch.float16) if k is None else decode_trajectory_basis(blob, k).to(torch.float16)
            )
            if entry.codec == "passthrough":
                continue  # the norms are plain float16
            page_coded.append(name)
            if "curve_record" in blob.meta or any("curve_record" in meta for meta in blob.meta.get("sub_metas", ())):
                records.append(name)
    assert len(records) == len(page_coded)  # every page-coded tensor of the wide model is past where the record pays
    return RecordModel(archive, LlamaConfig.from_pretrained(source), state, tuple(sorted(records)))


@pytest.fixture(scope="session")
def record_model(tmp_path_factory) -> RecordModel:
    return _encode_record_model(tmp_path_factory.mktemp("record_model"))


@pytest.fixture(scope="session")
def record_reference(record_model) -> tuple[list[np.ndarray], list[list[int]]]:
    """torch with the archive's weights in float32: the logits of every prompt, and what follows
    it greedily."""
    net = LlamaForCausalLM(record_model.config).float()
    net.load_state_dict(record_model.state, strict=False)
    net.eval()
    with torch.no_grad():
        logits = [net(torch.tensor([prompt])).logits[0].numpy() for prompt in PROMPTS]
        greedy = [
            net.generate(torch.tensor([prompt]), max_new_tokens=NEW_TOKENS, do_sample=False)[0].tolist()[len(prompt) :]
            for prompt in PROMPTS
        ]
    return logits, greedy


@requires_vulkan
@pytest.mark.parametrize("residency", RESIDENCIES)
def test_a_model_whose_matrices_take_records_is_torch_with_its_decoded_weights(device, record_model, record_reference, residency: str):
    """The wide Llama, a hybrid trajectory whose every matrix is a spline_quantile blob with its
    own curve records, against torch running the Python decoders' weights in float32: the logits
    of every prompt to within float32 noise, and the same greedy tokens after it, with the
    weights evaluated at load and evaluated anew by every step."""
    logits, greedy = record_reference
    with ShaderCausalLM.from_waeq(record_model.archive, device=device, residency=residency) as lm:
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5)
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, prompt


@pytest.fixture
def recycled_memory(monkeypatch) -> None:
    """Every buffer made from here starts as 0xFF. Vulkan does not promise that the memory a buffer
    is given is zero, and a driver hands back what an earlier free left: on a runner that had run
    a session's tests it was never a number as a float, and no token's id as a word, where at
    home the same buffers came as zeros."""
    original = Buffer.__init__

    def dirty(self: Buffer, device: Device, size: int, device_local: bool) -> None:
        original(self, device, size, device_local)
        self.write(np.full(self.size, 0xFF, np.uint8))

    monkeypatch.setattr(Buffer, "__init__", dirty)


@requires_vulkan
@pytest.mark.parametrize("residency", RESIDENCIES)
def test_a_model_opened_where_fresh_memory_is_not_zero_is_torch_s(device, tiny_archives, reference, recycled_memory, residency: str):
    """Every buffer of the model starts as 0xFF: what a kernel reads before anything wrote it
    is a number that is not one, and a token that is no token. The batches a model records as it
    opens are run once as they are recorded, on the parameters and the tokens as they then stand,
    and a kernel that asks for inputs past a row multiplies them by nothing: neither may be left
    to what the driver's memory held. The logits of every prompt to within float32 noise of
    torch's, and the same greedy tokens after it."""
    model = tiny_archives[("spline_quantile", 6, 0)]
    logits, greedy = reference[("spline_quantile", 6, 0)]
    with ShaderCausalLM.from_waeq(model.archive, device=device, residency=residency) as lm:
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5)
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, prompt


@requires_vulkan
@pytest.mark.parametrize("residency", RESIDENCIES)
def test_the_wide_model_opened_where_fresh_memory_is_not_zero_is_torch_s(device, record_model, record_reference, recycled_memory, residency: str):
    """The wide Llama on the same memory, where a layer's projections are rows of two steps of
    weights where the kernel asks for four, so each reads past the rows of its inputs: against
    torch running the Python decoders' weights in float32."""
    logits, greedy = record_reference
    with ShaderCausalLM.from_waeq(record_model.archive, device=device, residency=residency) as lm:
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5)
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, prompt


# (inputs, outputs): sizes that end inside a wave's four outputs and across many; widths whose
# last weights are read a word at a time (four past a multiple of eight, two past it, and under
# eight), and rows of one, three and five steps where four are asked for at a time; and fewer
# outputs than a wave takes, where a bias has an odd number of halves
MATRIX_CASES = [(64, 64), (128, 64), (64, 128), (100, 70), (64, 130), (66, 130), (192, 1536), (1536, 192), (12, 6), (4, 2), (6, 5), (384, 6), (640, 6)]


@requires_vulkan
@pytest.mark.parametrize("kernel", ["linear", "linear16"])
def test_a_layer_s_matrix_multiplies_as_numpy_does(device, kernel: str):
    """y = x W^T + bias + residual from float16 weights, the residual being what y holds coming
    in: a token in the first row, and a chunk of sixteen rows at once in the wide shader, four
    outputs to a wave of the kernel's threads in both, over the rows there are and no more: a
    prompt's last chunk holds few, and the rest keep what they held."""
    rng = np.random.default_rng(0)
    params = device.buffer(32)
    none = device.buffer(16)
    for inputs, outputs in MATRIX_CASES:
        x = rng.standard_normal((16, inputs)).astype(np.float32)
        w = (rng.standard_normal((outputs, inputs)) * 0.1).astype(np.float16)
        bias = (rng.standard_normal(outputs) * 0.1).astype(np.float16)
        residual = rng.standard_normal((16, outputs)).astype(np.float32)
        # a bias of an odd number of halves keeps its last in a word, which the buffer holds whole
        x_b, w_b, y_b = [device.buffer(array.nbytes) for array in (x, w, residual)]
        bias_b = device.buffer(-(-bias.nbytes // 4) * 4)
        for buffer, array in zip((x_b, w_b, y_b, bias_b), (x, w, residual, bias)):
            buffer.write(array)
        for rows in (16, 9, 4, 1) if kernel == "linear16" else (1,):
            params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
            y_b.write(residual)
            device.begin()
            device.dispatch(
                kernel,
                (params, x_b, w_b, y_b, bias_b, none),
                {"inputs": inputs, "outputs": outputs, "x_stride": inputs, "y_stride": outputs, "flags": 3, "select": 0, "per_row": 0},
                x=(outputs + WAVE_OUTPUTS - 1) // WAVE_OUTPUTS,
            )
            device.submit()
            want = residual.copy()
            want[:rows] = x[:rows] @ w.astype(np.float32).T + bias.astype(np.float32) + residual[:rows]
            np.testing.assert_allclose(y_b.read(np.empty((16, outputs), np.float32)), want, rtol=1e-4, atol=1e-5)


# (inputs, outputs): rows of one step where four are asked for at a time, of one and a half, of
# three, and of five with six weights more
UNREAD_CASES = [(128, 64), (192, 70), (384, 64), (646, 64)]


@requires_vulkan
@pytest.mark.parametrize("kernel", ["linear", "linear16"])
def test_a_layer_s_matrix_reads_no_input_past_the_rows_the_block_holds(device, kernel: str):
    """The inputs of the rows past those the block names are never read. A lane asks for four steps
    of a row's weights before it uses the first, and a row of fewer steps than that is asked for
    the rest of against zeros, from where the row's inputs would go on: the next row's, and past
    the last row whatever the buffer holds. Zero times those is nothing while they are numbers,
    and the rows of a chunk past its tokens are never written: a driver is not promised that what
    they hold is a number. So they hold what is not, here, and the rows the block names come out
    as numpy says."""
    rng = np.random.default_rng(0)
    params = device.buffer(32)
    none = device.buffer(16)
    for inputs, outputs in UNREAD_CASES:
        x = rng.standard_normal((16, inputs)).astype(np.float32)
        w = (rng.standard_normal((outputs, inputs)) * 0.1).astype(np.float16)
        bias = (rng.standard_normal(outputs) * 0.1).astype(np.float16)
        residual = rng.standard_normal((16, outputs)).astype(np.float32)
        x_b, w_b, y_b = [device.buffer(array.nbytes) for array in (x, w, residual)]
        bias_b = device.buffer(-(-bias.nbytes // 4) * 4)
        for buffer, array in zip((x_b, w_b, y_b, bias_b), (x, w, residual, bias)):
            buffer.write(array)
        for rows in (16, 9, 4, 1) if kernel == "linear16" else (1,):
            # every row past the block's holds what is not a number, as far as the buffer goes
            if rows < 16:
                x_b.write(np.full((16 - rows, inputs), np.nan, np.float32), offset=rows * inputs * 4)
            params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
            y_b.write(residual)
            device.begin()
            device.dispatch(
                kernel,
                (params, x_b, w_b, y_b, bias_b, none),
                {"inputs": inputs, "outputs": outputs, "x_stride": inputs, "y_stride": outputs, "flags": 3, "select": 0, "per_row": 0},
                x=(outputs + WAVE_OUTPUTS - 1) // WAVE_OUTPUTS,
            )
            device.submit()
            want = residual.copy()
            want[:rows] = x[:rows] @ w.astype(np.float32).T + bias.astype(np.float32) + residual[:rows]
            np.testing.assert_allclose(y_b.read(np.empty((16, outputs), np.float32)), want, rtol=1e-4, atol=1e-5)


SELECT_CASES = [(64, 128, 64, 5, 2), (16, 50, 30, 7, 3), (100, 260, 200, 3, 1), (4, 12, 6, 3, 2), (4, 6, 5, 2, 1)]  # rows, hidden, outputs, experts, a slot each row has; the last two over a narrow matrix


@requires_vulkan
@pytest.mark.parametrize("rows, hidden, outputs, count, per_row", SELECT_CASES)
def test_a_slot_s_matrix_is_the_one_its_slot_chose(device, rows: int, hidden: int, outputs: int, count: int, per_row: int):
    """y[s] = x[s / per_row] W[chosen[s]]^T + bias + residual, the residual being what y holds
    coming in: the matrix kernel over slots, each reading the expert it chose out of as many kept
    side by side."""
    rng = np.random.default_rng(1)
    slots = rows * per_row
    x = rng.standard_normal((rows, hidden)).astype(np.float32)
    matrices = (rng.standard_normal((count, outputs, hidden)) * 0.1).astype(np.float16)
    chosen = rng.integers(0, count, slots).astype(np.uint32)
    bias = (rng.standard_normal(outputs) * 0.1).astype(np.float16)
    residual = rng.standard_normal((slots, outputs)).astype(np.float32)
    x_b, w_b, y_b, chosen_b = [device.buffer(array.nbytes) for array in (x, matrices, residual, chosen)]
    bias_b = device.buffer(-(-bias.nbytes // 4) * 4)  # a whole number of words, as above
    for buffer, array in zip((x_b, w_b, y_b, bias_b, chosen_b), (x, matrices, residual, bias, chosen)):
        buffer.write(array)
    params = device.buffer(32)
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    device.begin()
    device.dispatch(
        "linear",
        (params, x_b, w_b, y_b, bias_b, chosen_b),
        {"inputs": hidden, "outputs": outputs, "x_stride": hidden, "y_stride": outputs, "flags": 3, "select": outputs * hidden // 2, "per_row": per_row},
        x=(outputs + WAVE_OUTPUTS - 1) // WAVE_OUTPUTS,
        y=slots,
    )
    device.submit()
    want = np.einsum("rk,rok->ro", x.repeat(per_row, axis=0), matrices[chosen].astype(np.float32)) + bias.astype(np.float32) + residual
    np.testing.assert_allclose(y_b.read(np.empty((slots, outputs), np.float32)), want, rtol=1e-4, atol=1e-5)


def _as_pages(rng, outputs: int, inputs: int, bits: int, page_len: int) -> tuple[np.ndarray, bytes, np.ndarray]:
    """A matrix as the archive keeps a page-coded one: its float16 weights, the stream of its
    coordinates (`bits` bits a weight, the first weight's first), and its levels, a row of
    `2**bits` float16 a page. The two are anything at all: what the kernels do with them does not
    depend on how a page codec chose them."""
    numel = outputs * inputs
    pages = -(-numel // page_len)
    levels = (rng.standard_normal((pages, 1 << bits)) * 0.1).astype(np.float16)
    coordinates = rng.integers(0, 1 << bits, pages * page_len)
    weights_ = np.take_along_axis(levels, coordinates.reshape(pages, page_len), axis=1).reshape(-1)[:numel].reshape(outputs, inputs)
    return weights_, pack_bits(coordinates, bits), levels


# pages of 512, as every archive cuts them; and of 2 to 1,024, where a wave's step and a lane's
# eight lie across pages, with rows that end inside a step and inside a lane's eight
PAGE_CASES = [(inputs, outputs, 512) for inputs, outputs in MATRIX_CASES] + [
    (66, 130, 8), (100, 70, 16), (192, 1536, 64), (130, 6, 4), (64, 64, 2), (1536, 192, 1024), (640, 6, 8), (384, 6, 32),
    (260, 200, 512),  # rows that fill whole steps and begin inside a word of four-bit coordinates
]


@requires_vulkan
@pytest.mark.parametrize("built", ["", "4"], ids=["general", "four-bits"])
@pytest.mark.parametrize("kernel", ["linear", "linear16"])
@pytest.mark.parametrize("bits", range(1, 9))
def test_a_matrix_read_from_its_pages_is_the_float16_matrix(device, kernel: str, bits: int, built: str):
    """y = x W^T + bias + residual with W read as pages, at every width from 1 to 8 bits: what the
    kernel gives from the float16 of the same weights, to the bit, and NumPy's to float32 noise.
    The stream begins past junk in its buffer and ends inside its last word, with no word after
    it; the levels begin past junk in theirs. The kernel built for four bits a coordinate and
    pages of 512 is held to the same, on the pages it is built for and on no others."""
    if built and (kernel != "linear" or bits != 4):
        pytest.skip("a token's kernel alone is built for four bits, and for pages of four bits alone")
    rng = np.random.default_rng(bits)
    params = device.buffer(32)
    none = device.buffer(16)
    for inputs, outputs, page_len in PAGE_CASES:
        if built and page_len != 512:
            continue  # the kernel built for pages of 512 reads none other
        w, stream, levels = _as_pages(rng, outputs, inputs, bits, page_len)
        x = rng.standard_normal((16, inputs)).astype(np.float32)
        bias = (rng.standard_normal(outputs) * 0.1).astype(np.float16)
        residual = rng.standard_normal((16, outputs)).astype(np.float32)
        x_b, w_b, from_float16, from_pages = [device.buffer(array.nbytes) for array in (x, w, residual, residual)]
        bias_b = device.buffer(-(-bias.nbytes // 4) * 4)
        # the buffer holds the whole of the word the last coordinate lies in, and nothing after
        pages_b = device.buffer(64 + -(-len(stream) // 4) * 4)
        pages_b.write(np.full(64, 0xFF, np.uint8))
        pages_b.write(np.frombuffer(stream, np.uint8), 64)
        levels_b = device.buffer(32 + levels.nbytes)
        levels_b.write(np.full(32, 0xFF, np.uint8))
        levels_b.write(levels, 32)
        for buffer, array in zip((x_b, w_b, bias_b), (x, w, bias)):
            buffer.write(array)
        for rows in (16, 9, 4, 1) if kernel == "linear16" else (1,):
            params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
            from_float16.write(residual)
            from_pages.write(residual)
            push = {"inputs": inputs, "outputs": outputs, "x_stride": inputs, "y_stride": outputs, "flags": 3, "select": 0, "per_row": 0}
            device.begin()
            device.dispatch(kernel, (params, x_b, w_b, from_float16, bias_b, none), push, x=(outputs + WAVE_OUTPUTS - 1) // WAVE_OUTPUTS)
            device.dispatch(
                kernel + "_pages" + built,
                (params, x_b, pages_b, from_pages, bias_b, none, levels_b, None),
                {**push, "bits": bits, "page_shift": page_len.bit_length() - 1, "idx_at": 64, "levels_at": 32},
                x=(outputs + WAVE_OUTPUTS - 1) // WAVE_OUTPUTS,
            )
            device.submit()
            got = from_pages.read(np.empty((16, outputs), np.float32))
            assert np.array_equal(got, from_float16.read(np.empty((16, outputs), np.float32))), (inputs, outputs, page_len, rows)
            want = residual.copy()
            want[:rows] = x[:rows] @ w.astype(np.float32).T + bias.astype(np.float32) + residual[:rows]
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


@requires_vulkan
@pytest.mark.parametrize("built", ["", "4"], ids=["general", "four-bits"])
@pytest.mark.parametrize("rows, hidden, outputs, count, per_row", SELECT_CASES)
def test_a_slot_s_pages_are_the_ones_its_slot_chose(device, rows: int, hidden: int, outputs: int, count: int, per_row: int, built: str):
    """y[s] = x[s / per_row] W[chosen[s]]^T + bias + residual over pages: each slot reads the
    expert it chose through the table that says where every expert's coordinates and levels begin.
    The experts are of different widths and page sizes, and lie in one binding of coordinates and
    one of levels with junk between them. Where every expert's pages are of four bits and 512
    weights, the kernel built for them gives what the general one gives, to the bit."""
    rng = np.random.default_rng(1)
    slots = rows * per_row
    x = rng.standard_normal((rows, hidden)).astype(np.float32)
    chosen = rng.integers(0, count, slots).astype(np.uint32)
    bias = (rng.standard_normal(outputs) * 0.1).astype(np.float16)
    residual = rng.standard_normal((slots, outputs)).astype(np.float32)
    streams, tables, matrices = bytearray(b"\xFF" * 64), [], []
    all_levels = bytearray(b"\xFF" * 32)
    for index in range(count):
        bits, page_len = (4, 512) if built else (1 + index % 8, (512, 16, 8, 64, 4, 2, 1024, 32)[index % 8])
        w, stream, levels = _as_pages(rng, outputs, hidden, bits, page_len)
        streams += bytes(-len(streams) % 8)
        all_levels += bytes(-len(all_levels) % 8)
        tables += [len(streams), len(all_levels), bits, page_len.bit_length() - 1]
        streams += stream
        all_levels += levels.tobytes()
        matrices.append(w)
    matrices = np.stack(matrices)
    x_b, y_b, chosen_b = [device.buffer(array.nbytes) for array in (x, residual, chosen)]
    built_b = device.buffer(residual.nbytes)  # where the kernel built for four bits writes
    bias_b = device.buffer(-(-bias.nbytes // 4) * 4)
    pages_b, levels_b, table_b = device.buffer(-(-len(streams) // 4) * 4), device.buffer(len(all_levels)), device.buffer(16 * count)
    for buffer, array in zip((x_b, y_b, built_b, bias_b, chosen_b), (x, residual, residual, bias, chosen)):
        buffer.write(array)
    pages_b.write(np.frombuffer(bytes(streams), np.uint8))
    levels_b.write(np.frombuffer(bytes(all_levels), np.uint8))
    table_b.write(np.array(tables, np.uint32))
    params = device.buffer(32)
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    said = {"inputs": hidden, "outputs": outputs, "x_stride": hidden, "y_stride": outputs, "flags": 3, "select": 1, "per_row": per_row, "bits": 0, "page_shift": 0, "idx_at": 0, "levels_at": 0}
    groups = (outputs + WAVE_OUTPUTS - 1) // WAVE_OUTPUTS
    device.begin()
    device.dispatch("linear_pages", (params, x_b, pages_b, y_b, bias_b, chosen_b, levels_b, table_b), said, x=groups, y=slots)
    if built:
        device.dispatch("linear_pages" + built, (params, x_b, pages_b, built_b, bias_b, chosen_b, levels_b, table_b), said, x=groups, y=slots)
    device.submit()
    got = y_b.read(np.empty((slots, outputs), np.float32))
    if built:
        assert np.array_equal(got, built_b.read(np.empty((slots, outputs), np.float32))), (rows, hidden, outputs, count, per_row)
    want = np.einsum("rk,rok->ro", x.repeat(per_row, axis=0), matrices[chosen].astype(np.float32)) + bias.astype(np.float32) + residual
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


@requires_vulkan
def test_a_slot_whose_expert_s_table_says_so_is_left_to_another_dispatch(device) -> None:
    """The top bit of an expert's third word in the table says its pages lie in what another
    dispatch binds: a slot that chose that expert writes nothing, and its row of y stays as it
    was, for the other dispatch to write. Two dispatches over the slots, each with the bit on the
    experts the other binds, give what one gives over them all; and one with the bit on every
    expert leaves y as it found it."""
    rng = np.random.default_rng(1)
    rows, hidden, outputs, count, per_row = 4, 64, 32, 5, 2
    slots = rows * per_row
    x = rng.standard_normal((rows, hidden)).astype(np.float32)
    chosen = rng.integers(0, count, slots).astype(np.uint32)
    bias = (rng.standard_normal(outputs) * 0.1).astype(np.float16)
    residual = rng.standard_normal((slots, outputs)).astype(np.float32)
    streams, tables, matrices = bytearray(b"\xFF" * 64), [], []
    all_levels = bytearray(b"\xFF" * 32)
    for index in range(count):
        bits, page_len = 1 + index % 8, (512, 16, 8, 64, 4, 2, 1024, 32)[index % 8]
        w, stream, levels = _as_pages(rng, outputs, hidden, bits, page_len)
        streams += bytes(-len(streams) % 8)
        all_levels += bytes(-len(all_levels) % 8)
        tables += [len(streams), len(all_levels), bits, page_len.bit_length() - 1]
        streams += stream
        all_levels += levels.tobytes()
        matrices.append(w)
    matrices = np.stack(matrices)
    x_b, y_b, chosen_b = [device.buffer(array.nbytes) for array in (x, residual, chosen)]
    bias_b = device.buffer(-(-bias.nbytes // 4) * 4)
    pages_b, levels_b = device.buffer(-(-len(streams) // 4) * 4), device.buffer(len(all_levels))
    table_b = device.buffer(16 * count)
    for buffer, array in zip((x_b, y_b, bias_b, chosen_b), (x, residual, bias, chosen)):
        buffer.write(array)
    pages_b.write(np.frombuffer(bytes(streams), np.uint8))
    levels_b.write(np.frombuffer(bytes(all_levels), np.uint8))
    params = device.buffer(32)
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    words = np.array(tables, np.uint32).reshape(count, 4)
    somewhere = (chosen.min() + 1) % count  # an expert whose slots one dispatch binds, and the other leaves

    def run(elsewhere: np.ndarray) -> None:
        table_b.write(np.where(elsewhere[:, None], words | np.array([0, 0, 1 << 31, 0], np.uint32), words).reshape(-1))
        device.begin()
        device.dispatch(
            "linear_pages",
            (params, x_b, pages_b, y_b, bias_b, chosen_b, levels_b, table_b),
            {"inputs": hidden, "outputs": outputs, "x_stride": hidden, "y_stride": outputs, "flags": 3, "select": 1, "per_row": per_row, "bits": 0, "page_shift": 0, "idx_at": 0, "levels_at": 0},
            x=(outputs + WAVE_OUTPUTS - 1) // WAVE_OUTPUTS,
            y=slots,
        )
        device.submit()

    run(np.ones(count, bool))
    np.testing.assert_array_equal(y_b.read(np.empty((slots, outputs), np.float32)), residual)  # every slot left to another dispatch
    elsewhere = np.arange(count) != somewhere
    run(~elsewhere)
    run(elsewhere)
    want = np.einsum("rk,rok->ro", x.repeat(per_row, axis=0), matrices[chosen].astype(np.float32)) + bias.astype(np.float32) + residual
    np.testing.assert_allclose(y_b.read(np.empty((slots, outputs), np.float32)), want, rtol=1e-4, atol=1e-5)
    assert (chosen == somewhere).any() and (chosen != somewhere).any()


def test_where_a_byte_is_past_what_a_push_constant_holds_the_buffer_is_bound_from_nearer() -> None:
    """`Equations.from_nearer`: a byte a push constant holds, 32 bits of it, leaves the buffer whole;
    past it the buffer is bound from 256 bytes before the byte at most and the byte told from
    there. A host that binds whole buffers only, as Godot's does, writes no further than that."""
    assert Equations.from_nearer("buffer", 0) == ("buffer", 0)
    assert Equations.from_nearer("buffer", 2**32 - 1) == ("buffer", 2**32 - 1)
    assert Equations.from_nearer("buffer", 2**32) == (("buffer", 2**32), 0)
    assert Equations.from_nearer("buffer", 2**32 + 2**31 + 300) == (("buffer", 2**32 + 2**31 + 256), 44)


@requires_vulkan
@pytest.mark.parametrize("codec", ["spline_quantile", "quantile_curve"])
def test_levels_are_written_right_past_4_gib_into_a_buffer(device, equations, codec: str) -> None:
    """A buffer wider than a push constant's 32 bits of a byte: the levels written at a byte past
    4 GiB into it are the tensor's own, and the byte they would have wrapped to, the buffer's
    start, is left as it was."""
    try:
        big = device.buffer(2**32 + (1 << 20))
    except HostError as refused:
        pytest.skip(f"this device makes no buffer of 4 GiB: {refused}")
    blob = encode_tensor("w", _tensors()["gaussian"][:70], CodecConfig(codec=codec, bits=4, page_size=512))
    raw, data = of_blob(blob)
    payload = device.buffer((len(raw) + 255) // 256 * 256 + 256)
    payload.write(raw)
    device.begin()
    whole = equations.levels(payload, data)
    device.submit()
    guard = np.arange(4096, dtype=np.uint8).tobytes()
    big.write(guard)
    at = 2**32 + 4096
    device.begin()
    assert equations.levels(payload, data, out=(big, at)) is big
    device.submit()
    want = whole.read(np.empty(whole.size // 4, np.uint32))
    np.testing.assert_array_equal(big.read(np.empty(whole.size // 4, np.uint32), at), want)
    assert big.read(np.empty(4096, np.uint8)).tobytes() == guard


@requires_vulkan
@pytest.mark.parametrize("bits, page_len", [(4, 512), (1, 8), (7, 64), (6, 2)])
def test_an_embedding_is_read_from_its_pages(device, bits: int, page_len: int):
    """The rows of an embedding that tokens name, read from its pages: what the kernel gives from
    the float16 of the same rows, to the bit."""
    rng = np.random.default_rng(3)
    rows, hidden = 300, 66
    w, stream, levels = _as_pages(rng, rows, hidden, bits, page_len)
    ids = rng.integers(0, rows, 16).astype(np.uint32)
    params, tokens = device.buffer(32), device.buffer(64)
    tokens.write(ids)
    w_b, pages_b, levels_b = device.buffer(w.nbytes), device.buffer(-(-len(stream) // 4) * 4), device.buffer(levels.nbytes)
    from_float16, from_pages = device.buffer(4 * 16 * hidden), device.buffer(4 * 16 * hidden)
    w_b.write(w)
    pages_b.write(np.frombuffer(stream, np.uint8))
    levels_b.write(levels)
    device.begin()
    device.dispatch("embed", (params, tokens, w_b, from_float16), {"hidden": hidden}, x=16)
    device.dispatch(
        "embed_pages", (params, tokens, pages_b, from_pages, None, None, levels_b),
        {"hidden": hidden, "rows": rows, "bits": bits, "page_shift": page_len.bit_length() - 1, "idx_at": 0, "levels_at": 0},
        x=16,
    )
    device.submit()
    assert np.array_equal(from_pages.read(np.empty((16, hidden), np.uint32)), from_float16.read(np.empty((16, hidden), np.uint32)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    apart = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return apart / apart.sum(axis=-1, keepdims=True)


def _routed(logits: np.ndarray, way: dict) -> tuple[np.ndarray, np.ndarray]:
    """What a router gives a row, in NumPy: the experts it goes to, the largest first and the least
    index where two are equal, and the weight each is under."""
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64))) if way["sigmoid"] else _softmax(logits.astype(np.float64))
    by = scores + way["correction"]
    if way["groups"] > 1:
        # a group's score is its two largest to choose by added, and only the best groups are chosen from
        width = len(by) // way["groups"]
        groups = np.sort(by.reshape(way["groups"], width), axis=-1)[:, -2:].sum(axis=-1)
        kept = sorted(range(way["groups"]), key=lambda g: (-groups[g], g))[: way["keep"]]
        for g in range(way["groups"]):
            if g not in kept:
                by[g * width : (g + 1) * width] = -np.inf
    order = sorted(range(len(by)), key=lambda e: (-by[e], e))[: way["taken"]]
    weights = np.array([scores[e] for e in order])
    if way["normalise"]:
        weights /= weights.sum() + (1e-20 if way["epsilon"] else 0.0)
    return np.array(order), weights * way["scale"]


# a router as a family has it: how many experts a token goes to, whether a score is its logit's
# sigmoid, whether the chosen share out their scores, with what epsilon, in how many groups of which
# how many are kept, under what scale, and whether a correction is added to choose by and left out
ROUTES = [
    dict(name="qwen3_s", experts=200, taken=8, sigmoid=False, normalise=True, epsilon=False, groups=1, keep=1, scale=1.0, corrected=False),
    dict(name="qwen2_s", experts=64, taken=4, sigmoid=False, normalise=False, epsilon=False, groups=1, keep=1, scale=1.0, corrected=False),
    dict(name="flint_s", experts=300, taken=6, sigmoid=True, normalise=True, epsilon=False, groups=1, keep=1, scale=1.0, corrected=False),
    dict(name="glm_s_in_one_group", experts=160, taken=8, sigmoid=True, normalise=True, epsilon=True, groups=1, keep=1, scale=2.5, corrected=True),
    dict(name="glm_s_in_three_groups", experts=12, taken=4, sigmoid=True, normalise=True, epsilon=True, groups=3, keep=2, scale=2.5, corrected=True),
    dict(name="glm_s_in_groups_of_two_kept", experts=256, taken=6, sigmoid=True, normalise=True, epsilon=True, groups=8, keep=5, scale=0.7, corrected=True),
]


@requires_vulkan
@pytest.mark.parametrize("way", ROUTES, ids=[way["name"] for way in ROUTES])
def test_a_router_picks_as_numpy_does(device, way: dict):
    """route.comp: which experts each row goes to and with what weight, over more rows than
    blocks of work there are and more experts than threads in one."""
    rng = np.random.default_rng(3)
    rows = 9
    logits = rng.standard_normal((rows, way["experts"])).astype(np.float32) * 3
    correction = (rng.standard_normal(way["experts"]) * 0.3).astype(np.float32) if way["corrected"] else np.zeros(way["experts"], np.float32)
    params, logits_b, correction_b = device.buffer(32), device.buffer(logits.nbytes), device.buffer(correction.nbytes)
    chosen, routing = device.buffer(4 * rows * way["taken"]), device.buffer(4 * rows * way["taken"])
    logits_b.write(logits)
    correction_b.write(correction)
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    device.begin()
    device.dispatch(
        "route",
        (params, logits_b, correction_b, chosen, routing),
        {
            "experts": way["experts"],
            "taken": way["taken"],
            "flags": (1 if way["sigmoid"] else 0) | (2 if way["normalise"] else 0) | (4 if way["epsilon"] else 0),
            "groups": way["groups"],
            "keep": way["keep"],
            "scale_bits": float_bits(np.float32(way["scale"])),
        },
        y=rows,
    )
    device.submit()
    want = [_routed(logits[row], {**way, "correction": correction}) for row in range(rows)]
    assert np.array_equal(chosen.read(np.empty((rows, way["taken"]), np.uint32)), np.array([pick for pick, _ in want]))
    np.testing.assert_allclose(routing.read(np.empty((rows, way["taken"]), np.float32)), np.array([weights for _, weights in want]), rtol=1e-5, atol=0)


@requires_vulkan
def test_a_router_breaks_a_tie_by_the_least_index(device):
    """Two experts with the same score to choose by: the one with the least index goes first, and
    so does a group with the same score as another's."""
    experts = 8
    for way in ({**ROUTES[0], "taken": 3, "experts": experts}, {**ROUTES[3], "taken": 2, "experts": experts, "groups": 2, "keep": 1}):
        logits = np.zeros((1, experts), np.float32)
        params, logits_b, correction_b = device.buffer(32), device.buffer(4 * experts), device.buffer(4 * experts)
        chosen, routing = device.buffer(4 * way["taken"]), device.buffer(4 * way["taken"])
        logits_b.write(logits)
        correction_b.write(np.zeros(experts, np.float32))
        params.write(np.array([0, 1, 0, 0, 0, 0, 0, 0], np.uint32))
        device.begin()
        device.dispatch(
            "route",
            (params, logits_b, correction_b, chosen, routing),
            {
                "experts": experts,
                "taken": way["taken"],
                "flags": (1 if way["sigmoid"] else 0) | (2 if way["normalise"] else 0) | (4 if way["epsilon"] else 0),
                "groups": way["groups"],
                "keep": way["keep"],
                "scale_bits": float_bits(np.float32(way["scale"])),
            },
        )
        device.submit()
        pick, weights = _routed(logits[0], {**way, "correction": np.zeros(experts)})
        assert chosen.read(np.empty(way["taken"], np.uint32)).tolist() == pick.tolist(), way["name"]
        np.testing.assert_allclose(routing.read(np.empty(way["taken"], np.float32)), weights, rtol=1e-6, atol=0)


@requires_vulkan
@pytest.mark.parametrize("flags", [0, 1, 3])
def test_what_the_experts_made_is_summed_under_their_weights(device, flags: int):
    """moe_sum.comp: a row's experts' outputs under the router's weights, beside the shared
    expert's where the model has one, under the sigmoid of a scale where it gates it, over the
    residual it reads through its own binding."""
    rng = np.random.default_rng(4)
    rows, taken, hidden = 5, 3, 96  # a width that ends inside a block
    made = rng.standard_normal((rows * taken, hidden)).astype(np.float32)
    routing = rng.random((rows, taken)).astype(np.float32)
    residual = rng.standard_normal((rows, hidden)).astype(np.float32)
    shared, scale = rng.standard_normal((rows, hidden)).astype(np.float32), rng.standard_normal((rows, 1)).astype(np.float32)
    want = residual + np.einsum("rj,rjo->ro", routing, made.reshape(rows, taken, hidden))
    if flags & 1:
        want = want + (1.0 / (1.0 + np.exp(-scale)) * shared if flags & 2 else shared)
    params = device.buffer(32)
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    made_b, routing_b, shared_b, scale_b, out = [device.buffer(array.nbytes) for array in (made, routing, shared, scale, residual)]
    for buffer, array in zip((made_b, routing_b, shared_b, scale_b, out), (made, routing, shared, scale, residual)):
        buffer.write(array)
    device.begin()
    device.dispatch("moe_sum", (params, made_b, routing_b, shared_b, scale_b, out), {"hidden": hidden, "taken": taken, "flags": flags}, x=(hidden + 63) // 64, y=rows + 2)
    device.submit()
    np.testing.assert_allclose(out.read(np.empty((rows, hidden), np.float32)), want, rtol=1e-5, atol=1e-5)


@requires_vulkan
@pytest.mark.parametrize("width", [16, 32, 48, 64, 96])
def test_the_activation_leaves_the_row_after_the_last_one_alone(device, width: int):
    """swiglu.comp over a row narrower than its block of 64 threads: a thread past the width
    reads what stands next in the buffer, which is the next row's, and writes nothing there. Two
    rows are asked for of three, so the third is no block's to write: a device that let the
    second row's spare threads into it would be seen, where two rows that race for the same one
    may be lucky."""
    rng = np.random.default_rng(6)
    rows = 2
    gate, up = rng.standard_normal((rows + 1, width)).astype(np.float32), rng.standard_normal((rows + 1, width)).astype(np.float32)
    params, gate_b, up_b = device.buffer(32), device.buffer(gate.nbytes), device.buffer(up.nbytes)
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    gate_b.write(gate)
    up_b.write(up)
    device.begin()
    device.dispatch("swiglu", (params, up_b, gate_b), {"width": width}, x=(width + 63) // 64, y=rows + 1)
    device.submit()
    got = gate_b.read(np.empty((rows + 1, width), np.float32))
    np.testing.assert_allclose(got[:rows], gate[:rows] / (1.0 + np.exp(-gate[:rows])) * up[:rows], rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(got[rows], gate[rows])


SLICE_CASES = [(32, 96, 64, 1), (16, 48, 16, 16), (100, 260, 60, 3), (7, 21, 14, 5)]


@requires_vulkan
@pytest.mark.parametrize("width, stride, skip, rows", SLICE_CASES)
def test_rows_are_copied_out_of_the_middle_of_a_buffer(device, width: int, stride: int, skip: int, rows: int):
    """slice.comp: what a family that fuses its matrices keeps after the first of a row, the keys
    and the values after the queries, brought into a buffer of their own a row at a time."""
    source = np.random.default_rng(5).standard_normal(rows * stride).astype(np.float32)
    src, dst, params = device.buffer(source.nbytes), device.buffer(4 * width * rows), device.buffer(32)
    src.write(source)
    params.write(np.array([0, rows], np.uint32))
    device.begin()
    device.dispatch("slice", (params, src, dst), {"width": width, "stride": stride, "skip": skip}, x=(width + 63) // 64, y=rows)
    device.submit()
    np.testing.assert_array_equal(dst.read(np.empty((rows, width), np.float32)), source.reshape(rows, stride)[:, skip : skip + width])


# Qwen3.5's layers: a convolution with a state, a gated delta rule, a norm under a gate, a gate on
# attention's output, and a norm that adds one to its gain. Each against a reference in double, the
# parameters as a kernel reads them: float16, as an archive holds them.


def _words(values: np.ndarray) -> np.ndarray:
    """Values as a buffer holds them for a kernel: float16, two to a word, whatever shape they had."""
    flat = values.reshape(-1).astype(np.float16)
    return np.concatenate([flat, np.zeros(len(flat) % 2, np.float16)]).view(np.uint32)


def _held(values: np.ndarray) -> np.ndarray:
    """What a kernel reads of values bound as float16, in double for a reference."""
    return values.astype(np.float16).astype(np.float64)


def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-z))


def _convolved(x: np.ndarray, state: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A channel's inputs over the kernel places up to each of the rows, the ones before the chunk
    in the state, each by its weight and summed, and silu of that; and the state left, which holds
    the last inputs. In double. `state` and `w` are [channels][kernel]."""
    kernel = state.shape[1]
    places = np.concatenate([state.T[1:], x.astype(np.float64)], 0)  # the kernel - 1 before the chunk, then the chunk
    made = np.stack([(places[t : t + kernel] * w.T).sum(0) for t in range(len(x))])
    return _silu(made), np.concatenate([state.T, x.astype(np.float64)], 0)[-kernel:].T


def _ruled(mixed, betas, steps, a_log, dt_bias, state, key_heads, value_heads) -> tuple[np.ndarray, np.ndarray]:
    """The gated delta rule a row at a time, in double, as transformers writes the step: what it
    makes and the state it leaves. `state` is [value heads][key coordinate][value coordinate], and
    a row of `mixed` is its queries, then its keys, then its values."""
    key_dim, value_dim = state.shape[1], state.shape[2]
    key_width = key_heads * key_dim
    made = np.zeros((len(mixed), value_heads * value_dim))
    for t, row in enumerate(mixed.astype(np.float64)):
        query, key = row[:key_width].reshape(key_heads, key_dim), row[key_width : 2 * key_width].reshape(key_heads, key_dim)
        value = row[2 * key_width :].reshape(value_heads, value_dim)
        # a head reads the key of its group where the model has fewer key heads than value heads
        query, key = np.repeat(query, value_heads // key_heads, 0), np.repeat(key, value_heads // key_heads, 0)
        query = query * (key_dim**-0.5) / np.sqrt((query * query).sum(-1, keepdims=True) + 1e-6)
        key = key / np.sqrt((key * key).sum(-1, keepdims=True) + 1e-6)
        decay = np.exp(-np.exp(a_log) * np.log(1.0 + np.exp(steps[t] + dt_bias)))
        share = 1.0 / (1.0 + np.exp(-betas[t]))
        state = state * decay[:, None, None]
        remembered = np.einsum("hkv,hk->hv", state, key)
        delta = (value - remembered) * share[:, None]
        state = state + key[:, :, None] * delta[:, None, :]
        made[t] = np.einsum("hkv,hk->hv", state, query).reshape(-1)
    return made, state


CONV_CASES = [(96, 4, 5), (130, 4, 1), (64, 3, 16)]  # channels, the kernel, the rows of a first chunk


@requires_vulkan
@pytest.mark.parametrize("channels, kernel, rows", CONV_CASES)
def test_the_convolution_reads_what_came_before_the_chunk(device, channels: int, kernel: int, rows: int):
    """conv.comp: a channel's window over the rows of a chunk and the inputs the state holds before
    them, and the state left holding the last inputs. A width that ends inside a block, a kernel
    that is not four, a chunk of one row: two chunks land where one run over both would."""
    rng = np.random.default_rng(17)
    first, then = rng.standard_normal((rows, channels)).astype(np.float32), rng.standard_normal((1, channels)).astype(np.float32)
    w, state = _held(rng.standard_normal((channels, kernel))), rng.standard_normal((channels, kernel)).astype(np.float32)
    params, x, held, y, weights = [device.buffer(n) for n in (32, first.nbytes, state.nbytes, first.nbytes, channels * kernel * 2)]
    weights.write(_words(w))
    held.write(state)
    whole, left = _convolved(np.concatenate([first, then]), state, w)
    made = []
    for count, chunk in ((rows, first), (1, then)):
        params.write(np.array([0, count, 0, 0, 0, 0, 0, 0], np.uint32))
        x.write(chunk)
        device.begin()
        device.dispatch("conv", (params, x, held, y, weights), {"conv_dim": channels, "kernel": kernel}, x=(channels + 63) // 64)
        device.submit()
        made.append(y.read(np.empty((count, channels), np.float32)))
    np.testing.assert_allclose(np.concatenate(made), whole, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(held.read(np.empty_like(state)), left, rtol=1e-5, atol=1e-7)


DELTA_CASES = [(2, 128, 4, 128), (2, 16, 4, 96)]  # key heads, key coordinates, value heads, value coordinates


@requires_vulkan
@pytest.mark.parametrize("key_heads, key_dim, value_heads, value_dim", DELTA_CASES)
def test_the_delta_rule_keeps_what_it_read(device, key_heads: int, key_dim: int, value_heads: int, value_dim: int):
    """delta.comp: a chunk of rows and then a token, against the rule in double: what it makes and
    the state it leaves. Heads that share keys, the width Qwen3.5 keeps, and one that ends inside
    a block."""
    rng = np.random.default_rng(19)
    key_width, value_width = key_heads * key_dim, value_heads * value_dim
    conv_dim = 2 * key_width + value_width

    def draw(count):
        return tuple((rng.standard_normal((count, width)) * size).astype(np.float32) for width, size in ((conv_dim, 0.5), (value_heads, 2), (value_heads, 2)))

    first, then = draw(5), draw(1)
    a_log, dt_bias = _held(rng.uniform(0.0, 2.7, value_heads)), _held(rng.uniform(-1.0, 1.0, value_heads))
    state = (rng.standard_normal((value_heads, key_dim, value_dim)) * 0.05).astype(np.float32)
    params = device.buffer(32)
    mixed, betas, steps, a, dt, held, y = [
        device.buffer(n) for n in (80 * conv_dim, 80 * value_heads, 80 * value_heads, 4 * value_heads, 4 * value_heads, state.nbytes, 80 * value_width)
    ]
    a.write(_words(a_log))
    dt.write(_words(dt_bias))
    held.write(state)
    whole, left = _ruled(
        np.concatenate([first[0], then[0]]), np.concatenate([first[1], then[1]]), np.concatenate([first[2], then[2]]), a_log, dt_bias, state.astype(np.float64), key_heads, value_heads
    )
    made = []
    for count, (rows, shares, sizes) in ((5, first), (1, then)):
        params.write(np.array([0, count, 0, 0, 0, 0, 0, 0], np.uint32))
        for buffer, array in ((mixed, rows), (betas, shares), (steps, sizes)):
            buffer.write(array)
        device.begin()
        device.dispatch(
            "delta",
            (params, mixed, betas, steps, a, dt, held, y),
            {
                "key_heads": key_heads,
                "key_dim": key_dim,
                "value_heads": value_heads,
                "value_dim": value_dim,
                "conv_dim": conv_dim,
                "scale_bits": float_bits(np.float32(key_dim**-0.5)),
            },
            x=(value_width + 63) // 64,
        )
        device.submit()
        made.append(y.read(np.empty((count, value_width), np.float32)))
    np.testing.assert_allclose(np.concatenate(made), whole, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(held.read(np.empty_like(state)), left, rtol=1e-4, atol=1e-6)


@requires_vulkan
@pytest.mark.parametrize("width, heads", [(16, 4), (96, 3)])
def test_a_head_is_normed_under_its_gate(device, width: int, heads: int):
    """gnorm.comp: an RMSNorm over a head's coordinates, by its gain, under silu of a gate of the
    head's own; a head that ends inside a block."""
    rng = np.random.default_rng(23)
    rows = 5
    x, z = rng.standard_normal((rows, heads, width)).astype(np.float32), rng.standard_normal((rows, heads, width)).astype(np.float32)
    gain = _held(rng.standard_normal(width))
    want = gain * (x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)) * _silu(z)
    params, xb, zb, gb, y = [device.buffer(n) for n in (32, x.nbytes, z.nbytes, 4 * width, x.nbytes)]
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    xb.write(x.reshape(rows, -1))
    zb.write(z.reshape(rows, -1))
    gb.write(_words(gain))
    device.begin()
    device.dispatch("gnorm", (params, xb, zb, gb, y), {"width": width, "stride": heads * width, "eps_bits": float_bits(np.float32(1e-6))}, x=heads, y=rows)
    device.submit()
    np.testing.assert_allclose(y.read(np.empty((rows, heads * width), np.float32)), want.reshape(rows, -1), rtol=1e-5, atol=1e-6)


@requires_vulkan
@pytest.mark.parametrize("heads, head_dim", [(4, 32), (3, 16)])
def test_the_attention_output_goes_under_its_gate(device, heads: int, head_dim: int):
    """gate.comp: each coordinate of a layer's attention output under the sigmoid of the gate its
    head made, which lies after the head's queries in what the query matrix wrote."""
    rng = np.random.default_rng(29)
    rows, width = 5, heads * head_dim
    attn = rng.standard_normal((rows, width)).astype(np.float32)
    queries = rng.standard_normal((rows, heads, 2 * head_dim)).astype(np.float32)
    want = attn * (1.0 / (1.0 + np.exp(-queries[:, :, head_dim:].reshape(rows, width))))
    params, out, q = device.buffer(32), device.buffer(attn.nbytes), device.buffer(queries.nbytes)
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    out.write(attn)
    q.write(queries.reshape(rows, -1))
    device.begin()
    device.dispatch("gate", (params, out, q), {"heads": heads, "head_dim": head_dim}, x=(width + 63) // 64, y=rows)
    device.submit()
    np.testing.assert_allclose(out.read(np.empty((rows, width), np.float32)), want, rtol=1e-5, atol=1e-6)


@requires_vulkan
@pytest.mark.parametrize("flags, one", [(0, 0.0), (1, 1.0), (4, 0.0)])
def test_a_norm_adds_one_to_its_gain_where_its_family_does(device, flags: int, one: float):
    """rmsnorm.comp: a family that adds one to its gain before it multiplies by it, Qwen3.5's, and
    one that multiplies by the gain as the checkpoint keeps it. Another bit of the flag adds nothing."""
    rng = np.random.default_rng(31)
    hidden, rows = 96, 3
    x, gain = rng.standard_normal((rows, hidden)).astype(np.float32), _held(rng.standard_normal(hidden))
    want = (one + gain) * (x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6))
    params, xb, gb, y = [device.buffer(n) for n in (32, x.nbytes, 4 * hidden, x.nbytes)]
    params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    xb.write(x)
    gb.write(_words(gain))
    device.begin()
    device.dispatch("rmsnorm", (params, xb, gb, y), {"hidden": hidden, "stride": hidden, "eps_bits": float_bits(np.float32(1e-6)), "flags": flags}, x=rows)
    device.submit()
    np.testing.assert_allclose(y.read(np.empty((rows, hidden), np.float32)), want, rtol=1e-5, atol=1e-6)


def test_a_prompt_is_prefilled_up_to_but_not_including_its_last_token() -> None:
    """The chunks a prompt is prefilled in: every token but the last, which the decode step takes.
    A last chunk that would reach that token is cut short: a linear-attention layer keeps what it
    reads, and would read it twice. A prompt of one token has no chunk before the step."""
    for length in range(1, 70):
        tokens = list(range(length))
        chunks = prompt_chunks(tokens)
        assert [token for chunk in chunks for token in chunk] == tokens[:-1], f"a prompt of {length} tokens"
        assert all(1 <= len(chunk) <= ROWS for chunk in chunks)
    assert prompt_chunks([7]) == []


def _sample(device: Device, logits: np.ndarray, *, temperature: float, top_k: int, seed: int, steps: int) -> tuple[list[int], np.ndarray]:
    """The sampler on fixed logits, run `steps` times from one recording as a decoder step runs
    it: the tokens chosen, and the parameters block it left."""
    params, values, tokens = device.buffer(32), device.buffer(4 * len(logits)), device.buffer(16)
    params.write(np.zeros(8, np.uint32))
    tokens.write(np.zeros(4, np.uint32))
    values.write(np.array(logits, np.float32))
    device.begin()
    device.dispatch(
        "sample",
        (params, values, tokens),
        {"vocab": len(logits), "temperature_bits": float_bits(np.float32(temperature)), "top_k": top_k, "seed": seed},
    )
    device.submit()
    one = np.empty(1, np.uint32)
    chosen = [int(tokens.read(one)[0])]
    for _ in range(steps - 1):
        device.replay()
        chosen.append(int(tokens.read(one)[0]))
    return chosen, params.read(np.empty(8, np.uint32))


SAMPLER_STEPS = 800


@requires_vulkan
def test_the_sampler_draws_from_the_top_k_under_the_temperature(device):
    """The sampler on fixed logits, 800 recorded steps at a time, as a decoder step runs it.

    Four tokens carry the weights 1:2:4:8 and the rest nothing: the heaviest is taken when cold,
    the four in proportion when warm, and only the heaviest two when two are asked for. Ties
    share a rank, as in torch's top_k. A seed replays its draws, and a step leaves the position
    and the step one further.
    """
    weights = np.array([1.0, 2.0, 4.0, 8.0])
    logits = np.full(8, -np.inf, np.float32)
    logits[1:5] = np.log(weights)
    steps = SAMPLER_STEPS
    assert set(_sample(device, logits, temperature=0.0, top_k=0, seed=0, steps=8)[0]) == {4}
    # a tie takes the lowest index, as torch.argmax takes it
    assert _sample(device, np.zeros(8, np.float32), temperature=0.0, top_k=0, seed=0, steps=1)[0] == [0]

    def none(*kept: int) -> list[float]:
        """A weight for every token: 1 for those kept, 0 for the rest."""
        return [1.0 if t in kept else 0.0 for t in range(8)]

    def share(values: np.ndarray, temperature: float, top_k: int, expected: list[float], seed: int = 1) -> list[int]:
        """The tokens chosen lie within four standard deviations of `steps` times their share."""
        chosen, state = _sample(device, values, temperature=temperature, top_k=top_k, seed=seed, steps=steps)
        counts = np.array([chosen.count(t) for t in range(len(values))], dtype=np.float64)
        part = np.array(expected) / sum(expected)
        off = np.abs(counts - steps * part)
        allowed = 4 * np.sqrt(steps * part * (1 - part))
        assert (off <= allowed).all(), f"taken {counts[(off > allowed)]}, expected {np.round((steps * part)[off > allowed], 1)}"
        assert state[0] == steps and state[4] == steps, "a step leaves the position and the step one further"
        return chosen

    # every token kept, at two temperatures: 1:2:4:8, and their square roots
    warm = share(logits, 1.0, 0, [0, 1, 2, 4, 8, 0, 0, 0])
    assert warm == _sample(device, logits, temperature=1.0, top_k=0, seed=1, steps=steps)[0], "a seed replays its draws"
    share(logits, 2.0, 0, [0, 1, 2**0.5, 2, 8**0.5, 0, 0, 0])
    # the three heaviest at half the temperature: their weights squared
    share(logits, 0.5, 3, [0, 0, 4, 16, 64, 0, 0, 0])
    # the heaviest two only, in their proportion; and the heaviest alone
    share(logits, 1.0, 2, [0, 0, 0, 4, 8, 0, 0, 0])
    share(logits, 1.0, 1, none(4))
    # ties share a rank: the two equal to the largest are both in at 1 or at 2
    tied = np.full(8, -np.inf, np.float32)
    tied[[1, 2, 3]] = [3.0, 3.0, 0.0]
    share(tied, 1.0, 1, none(1, 2))
    share(tied, 1.0, 2, none(1, 2))
    share(tied, 1.0, 3, [0, 1, 1, np.exp(-3.0), 0, 0, 0, 0])
    # a vocabulary wider than the 64 threads, its tokens past a thread's first: 4 to 2
    wide = np.full(150, -np.inf, np.float32)
    wide[[3, 70, 140]] = np.log([1.0, 4.0, 2.0])
    share(wide, 1.0, 2, [4.0 if t == 70 else 2.0 if t == 140 else 0.0 for t in range(150)])
    # a share longer than what a thread asks for at a time: a token of no weight in a later part
    # of the same thread's share never takes the draw from the one before it
    long = np.full(6000, -np.inf, np.float32)
    long[3] = np.log(8.0)
    long[3 + 64 * 70] = -30.0
    assert set(_sample(device, long, temperature=1.0, top_k=0, seed=3, steps=steps)[0]) == {3}
    # a logit that is not a number is never drawn, wherever it lies
    unhinged = logits.copy()
    unhinged[[6, 7]] = [np.nan, np.nan]
    share(unhinged, 1.0, 0, [0, 1, 2, 4, 8, 0, 0, 0])
    share(unhinged, 1.0, 6, [0, 1, 2, 4, 8, 0, 0, 0])


@requires_vulkan
def test_generation_takes_what_it_is_asked_and_stops_where_it_should(device, tiny_archives):
    prompt = PROMPTS[2]
    with ShaderCausalLM.from_waeq(tiny_archives[TINY[0]].archive, device=device, max_positions=40) as lm:
        greedy = lm.generate(prompt, 30)
        # the likeliest of the top_k is the likeliest token, however warm
        assert lm.generate(prompt, 30, temperature=1.0, top_k=1) == greedy
        # the first generation after the step is recorded again for new settings is the one a
        # replay of it gives: recording runs the batch once, before there is a prompt to spoil
        warm = lm.generate(prompt, 30, temperature=1.0, top_k=8, seed=5)
        assert warm == lm.generate(prompt, 30, temperature=1.0, top_k=8, seed=5)
        assert warm[len(prompt) :] != greedy[len(prompt) :], "a seed is never drawn"
        # a token in `stop` ends the generation, and it is the last of what comes back
        assert lm.generate(prompt, 30, stop=[greedy[len(prompt)]]) == prompt + [greedy[len(prompt)]]
        # 40 positions take the prompt's 7 tokens and 33 of its own; the 34th is never read back
        assert len(lm.generate(prompt, 100)) == 7 + 34
        with pytest.raises(ValueError, match="new tokens"):
            lm.generate(prompt, 0)
        with pytest.raises(ValueError, match="positions"):
            lm.generate([1] * 41, 1)
        with pytest.raises(ValueError, match="tokens 0 to"):
            lm.generate([999], 1)
        with pytest.raises(ValueError, match="at least one token"):
            lm.generate([], 1)
    with pytest.raises(ValueError, match="residency"):
        ShaderCausalLM.from_waeq(tiny_archives[TINY[0]].archive, device=device, residency="streaming")


def _saying(reader: WaeqReader, **config) -> SimpleNamespace:
    """The reader of an archive whose manifest says what a test wants about its model."""
    return SimpleNamespace(
        manifest=replace(reader.manifest, model_config={**reader.manifest.model_config, **config}),
        lookup_member=reader.lookup_member,
        tensor_names=reader.tensor_names,
        path=reader.path,
    )


def test_the_shape_is_read_from_the_archive(tiny_archives):
    with WaeqReader(tiny_archives[TINY[0]].archive) as reader:
        shape = read_shape(reader)
        assert (shape.layers, shape.hidden, shape.intermediate, shape.vocab) == (4, 64, 128, 128)
        assert (shape.heads, shape.kv_heads, shape.head_dim, shape.q_width, shape.kv_width) == (4, 2, 16, 64, 32)
        assert (shape.eps, shape.fused) == (1e-6, False)
        # every layer attends in full, and turns by the one table, as wide as a head
        assert shape.plan == (Layer("full_attention", 0, 0),) * 4
        assert len(shape.ropes) == 1 and shape.ropes[0].width == 16 and not shape.ropes[0].has_long


@pytest.mark.parametrize(
    "config, refused_because",
    [
        ({"hidden_act": "gelu_pytorch_tanh"}, "silu"),
        ({"rope_scaling": {"rope_type": "dynamic", "factor": 4.0}}, "rotary"),
        ({"layer_types": ["linear_attention"] * 4}, "kinds layer 0 as linear_attention"),  # the archive keeps attention there
        ({"layer_types": ["chunked_attention"] * 4}, "linear attention, and these layers"),
        ({"layer_types": ["full_attention", "sliding_attention"] * 2}, "sliding_window"),
        ({"vocab_size": 1000}, "1000 tokens"),
        ({"num_key_value_heads": 3}, "whole heads"),
    ],
)
def test_what_the_shaders_do_not_run_is_refused_by_the_config_alone(tiny_archives, config: dict, refused_because: str):
    """Before a device is touched: an archive whose model is not what the shaders know is refused."""
    with WaeqReader(tiny_archives[TINY[0]].archive) as reader:
        with pytest.raises((NotImplementedError, ValueError), match=refused_because):
            read_shape(_saying(reader, **config))
