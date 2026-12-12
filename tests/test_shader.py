"""The compute shaders against the Python decoders: the same weights to the bit, on every device.

A weight is the Python decoder's to the bit only if every operation in it rounds as x86's does.
Sums and products do on any conforming device; division and the conversion to float16 do not
(the AMD Radeon 8060S under RADV divides to within a ULP and truncates to float16), so the
shaders make both out of sums and products, and these tests hold them to NumPy's.

The model built from them is held to torch running the archive's decoded weights in float32:
its logits to within float32 noise, and its greedy tokens the same.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from conftest import build_tiny_hf_llama_checkpoint
from waeq.codecs import decode_tensor, encode_tensor
from waeq.codecs.base import pad_to_pages
from waeq.codecs.entropy_levels import encode_entropy_levels, page_scales, unit_values
from waeq.codecs.layer_trajectory import decode_trajectory_basis
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.entropy import cell_indices, fit_levels
from waeq.shader.build import SHADERS, build, includes, source_text, spirv_path
from waeq.shader.decode import Equations, decode, of_basis, of_entry, weight_bytes, weights
from waeq.shader.export import AXIS, SPIRV, axis_at, export_godot
from waeq.shader.model import ShaderCausalLM, read_shape
from waeq.shader.spirv import float_bits, pack, push_constant_bytes, push_constant_layout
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


@requires_vulkan
def test_a_godot_project_is_given_what_it_needs(device, equations, tmp_path: Path) -> None:
    """For a Godot project: the SPIR-V of every shader as it was built, and the curve axis exactly
    as the equations upload it to a device, since a script doing double arithmetic could not be
    held to make it to the bit."""
    written = export_godot(tmp_path)
    assert sorted(Path(path).name for path in written) == sorted([f"{name}.spv" for name in SHADERS] + [AXIS])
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


def _encode_tiny(directory: Path, sub_codec: str, bits: int) -> TinyModel:
    source = build_tiny_hf_llama_checkpoint(directory / "source", tied=True)
    archive = directory / "tiny.waeq"
    encode_safetensors_model(
        source, archive, CodecConfig(codec="hybrid", hybrid_sub_codec=sub_codec, bits=bits, page_size=512), device="cpu"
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


TINY = [("spline_quantile", 6), ("quantile_curve", 4), ("entropy_levels", 4)]


@pytest.fixture(scope="session")
def tiny_archives(tmp_path_factory) -> dict[tuple[str, int], TinyModel]:
    return {(codec, bits): _encode_tiny(tmp_path_factory.mktemp(f"tiny_{codec}"), codec, bits) for codec, bits in TINY}


def _evaluated_bytes(model: TinyModel) -> int:
    """The float16 bytes of the tensors an archive keeps as pages, which the device holds apart
    from it under `weights`; the rest lie in it as plain float16 and are read where they lie."""
    with WaeqReader(model.archive) as reader:
        pages = {name for name in reader.tensor_names if reader.lookup_member(name)[0].codec != "passthrough"}
    return sum(t.numel() for name, t in model.state.items() if name in pages) * 2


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


RESIDENCY_CASES = [(residency, codec, bits) for residency in ("weights", "equations") for codec, bits in TINY]


@requires_vulkan
@pytest.mark.parametrize("residency, codec, bits", RESIDENCY_CASES)
def test_the_model_is_torch_with_its_decoded_weights(device, tiny_archives, reference, residency: str, codec: str, bits: int):
    """The logits of every prompt to within float32 noise of torch's, and the same greedy tokens
    after it, with the weights evaluated at load and evaluated anew by every step."""
    model = tiny_archives[(codec, bits)]
    logits, greedy = reference[(codec, bits)]
    with ShaderCausalLM.from_waeq(model.archive, device=device, residency=residency) as lm:
        # under `equations` the embedding alone is evaluated at load: each layer's pages wait in the archive
        assert lm.weights_bytes == _evaluated_bytes(model) if residency == "weights" else lm.weights_bytes == 128 * 64 * 2
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5)
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, prompt


MATRIX_CASES = [(64, 64), (128, 64), (64, 128), (100, 70), (64, 130), (66, 130), (192, 1536), (1536, 192)]


@requires_vulkan
@pytest.mark.parametrize("kernel", ["linear", "linear16"])
def test_a_layer_s_matrix_multiplies_as_numpy_does(device, kernel: str):
    """y = x W^T + bias + residual from float16 weights: a token in the first row, and sixteen
    rows at once in the wide shader, over sizes that end inside a tile and across many."""
    rng = np.random.default_rng(0)
    params = device.buffer(32)
    params.write(np.array([0, 16, 0, 0, 0, 0, 0, 0], np.uint32))
    rows = 16 if kernel == "linear16" else 1
    for inputs, outputs in MATRIX_CASES:
        x = rng.standard_normal((16, inputs)).astype(np.float32)
        w = (rng.standard_normal((outputs, inputs)) * 0.1).astype(np.float16)
        bias = (rng.standard_normal(outputs) * 0.1).astype(np.float16)
        residual = rng.standard_normal((rows, outputs)).astype(np.float32)
        x_b, w_b, y_b, bias_b, residual_b = [device.buffer(array.nbytes) for array in (x, w, residual, bias, residual)]
        for buffer, array in zip((x_b, w_b, bias_b, residual_b), (x, w, bias, residual)):
            buffer.write(array)
        device.begin()
        device.dispatch(
            kernel,
            (params, x_b, w_b, y_b, bias_b, residual_b),
            {"inputs": inputs, "outputs": outputs, "x_stride": inputs, "y_stride": outputs, "flags": 3},
            x=(outputs + 63) // 64,
        )
        device.submit()
        want = x[:rows] @ w.astype(np.float32).T + bias.astype(np.float32) + residual
        np.testing.assert_allclose(y_b.read(np.empty((rows, outputs), np.float32)), want, rtol=1e-4, atol=1e-5)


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
        ShaderCausalLM.from_waeq(tiny_archives[TINY[0]].archive, device=device, residency="pages")


def _saying(reader: WaeqReader, **config) -> SimpleNamespace:
    """The reader of an archive whose manifest says what a test wants about its model."""
    return SimpleNamespace(
        manifest=replace(reader.manifest, model_config={**reader.manifest.model_config, **config}),
        lookup_member=reader.lookup_member,
    )


def test_the_shape_is_read_from_the_archive(tiny_archives):
    with WaeqReader(tiny_archives[TINY[0]].archive) as reader:
        shape = read_shape(reader)
        assert (shape.layers, shape.hidden, shape.intermediate, shape.vocab) == (4, 64, 128, 128)
        assert (shape.heads, shape.kv_heads, shape.head_dim, shape.q_width, shape.kv_width) == (4, 2, 16, 64, 32)
        assert (shape.eps, shape.rope_theta, shape.window) == (1e-6, 10000.0, 0)


@pytest.mark.parametrize(
    "config, refused_because",
    [
        ({"hidden_act": "gelu_pytorch_tanh"}, "silu"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rotate"),
        ({"layer_types": ["full_attention", "sliding_attention"] * 2}, "every layer alike"),
        ({"vocab_size": 1000}, "1000 tokens"),
        ({"num_key_value_heads": 3}, "whole heads"),
    ],
)
def test_what_the_shaders_do_not_run_is_refused_by_the_config_alone(tiny_archives, config: dict, refused_because: str):
    """Before a device is touched: an archive whose model is not what the shaders know is refused."""
    with WaeqReader(tiny_archives[TINY[0]].archive) as reader:
        with pytest.raises((NotImplementedError, ValueError), match=refused_because):
            read_shape(_saying(reader, **config))
