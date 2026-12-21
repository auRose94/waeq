"""GLM-5.3-Flash's linear attention on a device, held to transformers.

The layer is ``Glm5NextTextLinearAttention``, Kimi's KDA: three projections, a depthwise
convolution at their door, a decay a key channel has, the delta rule over the state a head
keeps, a norm under a sigmoid gate, and the output matrix. A tiny whole ``Glm5NextTextModel``
is built in float32 on the weights its archive decodes, forward hooks on each layer's
``self_attn`` take what goes in and what comes out, and the module on the device is held to
those pairs: a token at a time over a state several tokens deep, against the recurrent path
transformers takes for a token with a cache; a prompt of rows at once, against the chunked path
it takes for more, and against the same rows one at a time through the module itself; a reset
and a second sequence after it; and both forms of the gate, under its lower bound and by the
softplus. The archive keeps the convolution's weights as a released checkpoint does, three
tensors beside the projections they belong to.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import DynamicCache
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

from waeq.codecs import decode_tensor
from waeq.codecs.layer_trajectory import decode_trajectory_basis
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.shader.decode import decode
from waeq.shader.glm5_linear import ROWS, LinearAttention
from waeq.shader.vk import Device, HostError, devices
from waeq.types import CodecConfig


def _indices() -> list[int]:
    """Every device the host can open, building the shaders to find out; none when it cannot."""
    try:
        return [index for index, _, _ in devices()]
    except (HostError, RuntimeError, OSError):
        return []


INDICES = _indices()
requires_vulkan = pytest.mark.skipif(not INDICES, reason="no Vulkan compute device")


@pytest.fixture(scope="module", params=INDICES or [0])
def device(request) -> Device:
    with Device(request.param) as opened:
        yield opened


TINY = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    layer_types=["linear_attention"] * 2,
    mlp_layer_types=["dense", "dense"],
    linear_num_heads=4,
    linear_head_dim=16,
    linear_conv_kernel_dim=4,
    q_lora_rank=32,
    index_topk=16,
    index_kpool=16,
    max_position_embeddings=256,
    pad_token_id=None,
    bos_token_id=1,
    eos_token_id=2,
    rms_norm_eps=1e-5,
    tie_word_embeddings=True,
)
CODEC = CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=6, page_size=512)
IDS = list(range(5, 18))  # a prompt of 13, one token past every width a chunk of it takes
SECOND = list(range(30, 38))  # a fresh sequence, taken after a reset
MASK = {"linear_attention": None, "indexed_attention": None}  # no layer is indexed, so no mask is asked of one


@dataclass(frozen=True)
class Reference:
    """A tiny layer held to transformers: its archive, the weights the archive decodes to, and
    what transformers makes of them on those weights, a token at a time and as one chunk."""

    archive: Path
    config: Glm5NextTextConfig
    tokens: list[list[tuple[np.ndarray, np.ndarray]]]  # a layer's (in, out) pairs, one a token
    chunk: list[tuple[np.ndarray, np.ndarray]]  # the prompt's rows at once, a layer's (in, out)
    second: list[list[tuple[np.ndarray, np.ndarray]]]  # the fresh sequence after, a layer's pairs


def _released(state: dict[str, torch.Tensor], config: Glm5NextTextConfig) -> dict[str, torch.Tensor]:
    """The module's names as a released checkpoint keeps them: the convolution as three tensors
    beside the projections they belong to, and the gate's own flat under ``self_attn``."""
    qkv = config.linear_num_heads * config.linear_head_dim
    kept = {}
    for name, tensor in state.items():
        found = re.fullmatch(r"layers\.(\d+)\.self_attn\.(.+)", name)
        if not found:
            kept[name] = tensor
            continue
        at, rest = f"layers.{found[1]}.self_attn", found[2]
        if rest == "conv1d.weight":
            for part, called in enumerate(("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight")):
                kept[f"{at}.{called}"] = tensor[part * qkv : (part + 1) * qkv]
        elif rest.startswith("forget_gate."):
            kept[f"{at}.{rest[len('forget_gate.') :]}"] = tensor
        else:
            kept[name] = tensor
    return kept


def _module(state: dict[str, torch.Tensor], config: Glm5NextTextConfig) -> dict[str, torch.Tensor]:
    """The release's names as the module keeps them, the conversion the checkpoint mapping does:
    the three convolutions into one, and the gate's own under ``forget_gate``."""
    qkv = config.linear_num_heads * config.linear_head_dim
    kept = {}
    for name, tensor in state.items():
        found = re.fullmatch(r"layers\.(\d+)\.self_attn\.(.+)", name)
        if not found:
            kept[name] = tensor
            continue
        at, rest = f"layers.{found[1]}.self_attn", found[2]
        if rest in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
            part = ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"].index(rest)
            held = kept.setdefault(f"{at}.conv1d.weight", [None] * 3)
            held[part] = tensor
            continue
        if rest in ("f_a_proj.weight", "f_b_proj.weight", "dt_bias", "A_log"):
            kept[f"{at}.forget_gate.{rest}"] = tensor
            continue
        kept[name] = tensor
    return {name: torch.cat(tensor) if isinstance(tensor, list) else tensor for name, tensor in kept.items()}


def _seeded(config: Glm5NextTextConfig) -> DynamicCache:
    """A cache whose linear-attention layers hold nothing yet, so that a first token takes the
    recurrent path transformers takes for one: the empty states are there, and are zero."""
    cache = DynamicCache(config=config)
    heads, dim, kernel = config.linear_num_heads, config.linear_head_dim, config.linear_conv_kernel_dim
    for layer in range(config.num_hidden_layers):
        cache.update_conv_state(torch.zeros(1, 3 * heads * dim, kernel), layer)
        cache.update_recurrent_state(torch.zeros(1, heads, dim, dim), layer)
    return cache


def _captured(net: Glm5NextTextModel) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
    """What each layer's ``self_attn`` is given and gives back, taken by a forward hook a layer."""
    seen: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in net.layers]
    handles = []
    for at, layer in enumerate(net.layers):
        def hook(module, args, kwargs, output, at=at):
            seen[at].append((kwargs["hidden_states"], output))
        handles.append(layer.self_attn.register_forward_hook(hook, with_kwargs=True))
    return seen, handles


def _reference(directory: Path, lower_bound: float | None) -> Reference:
    """A tiny model of the layer, archived as a released checkpoint is, and transformers over the
    weights the archive decodes: the tokens one at a time with a cache, the prompt at once, and a
    fresh sequence one at a time."""
    config = Glm5NextTextConfig(**{**TINY, "linear_lower_bound": lower_bound})
    torch.manual_seed(42)
    released = _released(Glm5NextTextModel(config).float().state_dict(), config)
    source = directory / "source"
    source.mkdir(parents=True)
    config.save_pretrained(source)
    save_file({name: tensor.contiguous().half() for name, tensor in released.items()}, source / "model.safetensors")
    archive = directory / "tiny.waeq"
    encode_safetensors_model(source, archive, CODEC, device="cpu")
    with WaeqReader(archive) as reader:
        decoded = {}
        for name in reader.tensor_names:
            entry, basis = reader.lookup_member(name)
            blob = reader.read_blob(entry)
            decoded[name] = decode_tensor(blob, dtype=torch.float16) if basis is None else decode_trajectory_basis(blob, basis).to(torch.float16)

    net = Glm5NextTextModel(config).float().eval()
    net.load_state_dict({name: array.float() for name, array in _module(decoded, config).items()})
    pairs = {}
    with torch.no_grad():
        for called, ids in (("tokens", IDS), ("second", SECOND)):
            seen, handles = _captured(net)
            cache = _seeded(config)
            for token in ids:
                net(torch.tensor([[token]]), attention_mask=MASK, cache=cache, use_cache=True)
            for handle in handles:
                handle.remove()
            pairs[called] = [
                [(pair[0][0, 0].numpy(), pair[1][0, 0].numpy()) for pair in layer_seen] for layer_seen in seen
            ]
        seen, handles = _captured(net)
        cache = _seeded(config)
        net(torch.tensor([IDS]), attention_mask=MASK, cache=cache, use_cache=True)
        for handle in handles:
            handle.remove()
        chunk = [(pair[0][0].numpy(), pair[1][0].numpy()) for layer_seen in seen for pair in layer_seen]
    return Reference(archive, config, pairs["tokens"], chunk, pairs["second"])


@pytest.fixture(scope="session")
def bounded(tmp_path_factory) -> Reference:
    """The gate under its lower bound, as the release keeps it."""
    return _reference(tmp_path_factory.mktemp("kda_bounded"), -5.0)


@pytest.fixture(scope="session")
def softplus(tmp_path_factory) -> Reference:
    """The gate by the softplus, for a model that keeps no lower bound."""
    return _reference(tmp_path_factory.mktemp("kda_softplus"), None)


@pytest.fixture(scope="module", params=["bounded", "softplus"])
def variant(request) -> Reference:
    return request.getfixturevalue(request.param)


class Host:
    """What ``LinearAttention.step`` assumes of the runtime, with the plain matrix kernels of this
    repo in its place, dispatched as ``ShaderCausalLM._linear`` dispatches them: a bias nowhere,
    no residual, and no expert for a slot to choose."""

    def __init__(self, device: Device, held: dict[str, object], hidden: int) -> None:
        self.device = device
        self.hidden = hidden
        self.params = device.buffer(32)
        self.chosen = device.buffer(16)  # where a matrix kernel that may select binds and does not read
        self.x = device.buffer(ROWS * hidden * 4)
        self.out = device.buffer(ROWS * hidden * 4)
        self._held = held

    def binding(self, name: str):
        return self._held[name]

    def matmul(self, kernel: str, x, weight: str, out, *, inputs: int, outputs: int, rows: int, alongside: bool = False) -> None:
        buffer, at = out if isinstance(out, tuple) else (out, 0)
        self.device.dispatch(
            kernel,
            (self.params, x, self._held[weight], (buffer, at), None, self.chosen),
            {"inputs": inputs, "outputs": outputs, "x_stride": inputs, "y_stride": outputs, "flags": 0, "select": 0, "per_row": 0},
            x=(outputs + 3) // 4,
            y=rows,
            independent=alongside,
        )


def _held(device: Device, archive: Path) -> dict[str, object]:
    """The layer's tensors, as the archive holds them, decoded on the device and read where they
    lie: float16, whatever an archive codes them in."""
    with WaeqReader(archive) as reader:
        held = {}
        for name in reader.tensor_names:
            if ".self_attn." not in name:
                continue
            entry, basis = reader.lookup_member(name)
            blob = reader.read_blob(entry)
            # the encoder keeps tensors that pay for it as a trajectory's bases, a layer one of
            # them; the device and the Python decoders give the same float16 either way
            array = decode(device, blob) if basis is None else decode_trajectory_basis(blob, basis).to(torch.float16).numpy()
            buffer = device.buffer(-(-array.nbytes // 4) * 4)  # padded to the word the kernels read
            buffer.write(array)
            held[name] = buffer
    return held


def _made(device: Device, reference: Reference) -> tuple[Host, list[LinearAttention]]:
    """A layer of the reference on the device, one a decoder layer, over a host of its own."""
    held = _held(device, reference.archive)
    host = Host(device, held, reference.config.hidden_size)
    config = reference.config
    attentions = [
        LinearAttention(
            host,
            layer,
            config.hidden_size,
            config.linear_num_heads,
            config.linear_head_dim,
            config.linear_conv_kernel_dim,
            config.linear_lower_bound,
            config.rms_norm_eps,
        )
        for layer in range(config.num_hidden_layers)
    ]
    return host, attentions


def _step(device: Device, host: Host, attention: LinearAttention, rows: int, x: np.ndarray) -> np.ndarray:
    """One recording of one layer over ``rows`` rows of ``x``, and what it wrote."""
    host.params.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    host.x.write(np.ascontiguousarray(x, np.float32))
    device.begin()
    attention.step("linear" if rows == 1 else "linear16", rows)
    device.submit()
    return host.out.read(np.empty((rows, host.hidden), np.float32))


def _wants(layer_pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """What transformers made, a layer's rows of it, one a token."""
    return np.stack([left for _entered, left in layer_pairs])


def _tokens(device: Device, host: Host, attentions: list[LinearAttention], pairs: list[list[tuple[np.ndarray, np.ndarray]]]) -> list[np.ndarray]:
    """The layers' outputs a token at a time over ``pairs``, what transformers was given, a
    layer's rows of what it made."""
    return [
        np.stack([
            _step(device, host, attention, 1, entered[None, :])[0]
            for entered, _left in layer_pairs
        ])
        for attention, layer_pairs in zip(attentions, pairs)
    ]


@requires_vulkan
def test_a_token_at_a_time_follows_the_recurrent_path(device, variant):
    """One token at a time over a state, thirteen tokens deep, against the recurrent path
    transformers takes for a token with a cache."""
    host, attentions = _made(device, variant)
    made = _tokens(device, host, attentions, variant.tokens)
    worst = 0.0
    for layer, rows in enumerate(made):
        want = _wants(variant.tokens[layer])
        np.testing.assert_allclose(rows, want, rtol=1e-4, atol=1e-4)
        worst = max(worst, float(np.abs(rows - want).max()))
    print(f"\n{variant.config.linear_lower_bound}: a token at a time, worst |made - transformers| = {worst:.2e}")


@requires_vulkan
@pytest.mark.parametrize("rows", [4, 13])
def test_a_chunk_is_its_rows_one_at_a_time_and_the_model_s(device, variant, rows):
    """A prompt's first ``rows`` in one step, against the chunked path transformers takes for more
    than a token, and against the same rows one at a time through the module itself."""
    host, attentions = _made(device, variant)
    at_once = []
    one_by_one = [[] for _ in attentions]
    for attention in attentions:
        attention.reset()
    for layer, (entered, _left) in enumerate(variant.chunk):
        at_once.append(_step(device, host, attentions[layer], rows, entered[:rows]))
    for attention in attentions:
        attention.reset()
    for place in range(rows):
        for layer, (entered, _left) in enumerate(variant.chunk):
            one_by_one[layer].append(_step(device, host, attentions[layer], 1, entered[place : place + 1])[0])
    one_by_one = [np.stack(made) for made in one_by_one]
    worst_chunk, worst_rows = 0.0, 0.0
    for layer in range(len(attentions)):
        want = variant.chunk[layer][1][:rows]
        np.testing.assert_allclose(at_once[layer], want, rtol=1e-4, atol=1e-4)
        worst_chunk = max(worst_chunk, float(np.abs(at_once[layer] - want).max()))
        np.testing.assert_allclose(at_once[layer], one_by_one[layer], rtol=1e-5, atol=1e-5)
        worst_rows = max(worst_rows, float(np.abs(at_once[layer] - one_by_one[layer]).max()))
    print(f"\n{variant.config.linear_lower_bound}, {rows} rows: worst |made - transformers| = {worst_chunk:.2e}, worst |chunk - a row at a time| = {worst_rows:.2e}")


@requires_vulkan
def test_reset_leaves_nothing_and_a_second_sequence_follows(device, variant):
    """A prompt taken twice about a reset comes out the same, and the sequence after the reset is
    the one transformers gives a cache that began empty."""
    host, attentions = _made(device, variant)
    first = _tokens(device, host, attentions, variant.tokens)
    for attention in attentions:
        attention.reset()
    again = _tokens(device, host, attentions, variant.tokens)
    for layer in range(len(attentions)):
        assert np.array_equal(first[layer], again[layer])
    for attention in attentions:
        attention.reset()
    after = _tokens(device, host, attentions, variant.second)
    worst = 0.0
    for layer, rows in enumerate(after):
        want = _wants(variant.second[layer])
        np.testing.assert_allclose(rows, want, rtol=1e-4, atol=1e-4)
        worst = max(worst, float(np.abs(rows - want).max()))
    print(f"\n{variant.config.linear_lower_bound}: after a reset, worst |made - transformers| = {worst:.2e}")


@requires_vulkan
def test_a_step_is_a_handful_of_dispatches(device, variant):
    """A token's step is twelve dispatches: three projections, the convolution, the gate's four,
    the rule, the norm, and the output matrix. A whole model's step stays a few hundred of them."""
    host, attentions = _made(device, variant)
    _step(device, host, attentions[0], 1, np.zeros((1, host.hidden), np.float32))
    assert device.batch_length == 12
