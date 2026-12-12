"""The compute shaders against the Python decoders: the same weights to the bit, on every device.

A weight is the Python decoder's to the bit only if every operation in it rounds as x86's does.
Sums and products do on any conforming device; division and the conversion to float16 do not
(the AMD Radeon 8060S under RADV divides to within a ULP and truncates to float16), so the
shaders make both out of sums and products, and these tests hold them to NumPy's.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

from waeq.codecs import decode_tensor, encode_tensor
from waeq.codecs.base import pad_to_pages
from waeq.codecs.entropy_levels import encode_entropy_levels, page_scales, unit_values
from waeq.codecs.layer_trajectory import decode_trajectory_basis
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.entropy import cell_indices, fit_levels
from waeq.shader.build import SHADERS, build, includes, source_text, spirv_path
from waeq.shader.decode import Equations, decode, of_basis, of_entry, weight_bytes, weights
from waeq.shader.spirv import pack, push_constant_bytes, push_constant_layout
from waeq.shader.vk import Device, HostError, devices
from waeq.types import CodecConfig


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


CURVE_CASES = [
    ("spline_quantile", "gaussian", 2), ("spline_quantile", "gaussian", 6), ("spline_quantile", "gaussian", 8),
    ("spline_quantile", "heavy tail", 4), ("spline_quantile", "tiny", 6), ("spline_quantile", "coarse", 3),
    ("spline_quantile", "odd shape", 5), ("spline_quantile", "zero pages", 4), ("spline_quantile", "subnormal pages", 4),
    ("quantile_curve", "gaussian", 3), ("quantile_curve", "gaussian", 4), ("quantile_curve", "gaussian", 6),
    ("quantile_curve", "heavy tail", 4), ("quantile_curve", "tiny", 6), ("quantile_curve", "coarse", 5),
    ("quantile_curve", "odd shape", 4), ("quantile_curve", "subnormal pages", 4),
]
LEVEL_CASES = [
    ("gaussian", 2.0), ("gaussian", 4.0), ("gaussian", 4.219), ("gaussian", 6.0),
    ("heavy tail", 3.0), ("odd shape", 4.0), ("one value", 4.0), ("zeros", 3.0),
    ("zero pages", 4.0), ("subnormal pages", 4.0),
]


@requires_vulkan
@pytest.mark.parametrize("codec, kind, bits", CURVE_CASES)
def test_curve_pages_are_the_python_decoders_to_the_bit(device, equations, codec: str, kind: str, bits: int) -> None:
    tensor = _tensors()[kind]
    blob = encode_tensor("w", tensor, CodecConfig(codec=codec, bits=bits, page_size=512))
    expected = decode_tensor(blob, dtype=torch.float16).numpy().view(np.uint16)
    assert np.array_equal(decode(device, blob, equations=equations).view(np.uint16), expected)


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


@requires_build
def test_push_constants_are_packed_by_name() -> None:
    """The members a shader reads are read from its SPIR-V, and a dispatch is packed against them."""
    layout = push_constant_layout(spirv_path("decode_passthrough").read_bytes())
    assert layout == {"out_words": 0, "at": 4}
    assert push_constant_bytes(spirv_path("decode_passthrough").read_bytes()) == 8
    assert pack(layout, {"out_words": 0x01020304, "at": 5}) == bytes.fromhex("0403020105000000")
    # a member left out, and a value for one the shader does not have
    with pytest.raises(ValueError, match="out_words"):
        pack(layout, {"at": 5})
    with pytest.raises(ValueError, match="slots"):
        pack(layout, {"out_words": 1, "at": 5, "slots": 2})


@requires_build
def test_a_member_a_shader_never_reads_is_not_there_to_pass() -> None:
    """glslc drops the push members a shader never reads, which is why none is listed by hand."""
    assert "out_words" not in push_constant_layout(spirv_path("decode_spline_quantile").read_bytes())
    assert set(push_constant_layout(spirv_path("decode_spline_quantile").read_bytes())) == {
        "slots", "page_len", "num_pages", "bits", "knots", "levels", "x_at", "y_at", "idx_at"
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


@requires_build
def test_the_shaders_are_compute_shaders() -> None:
    from waeq.shader.spirv import entry_point

    for name in SHADERS:
        assert entry_point(spirv_path(name).read_bytes()) == ("compute", "main"), name
