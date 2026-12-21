"""The GLM-5 sparse attention layer against transformers in float32, on the archive's own weights.

A tiny ``Glm5NextTextModel`` of the family is built, archived, and decoded; transformers runs it
whole with a forward hook on each sparse layer's ``self_attn``, which sees the layer's input as
the decoder layer passes it, normed, and its output as ``o_proj`` left it, before the residual
goes back on. Those pairs are what ``SparseAttention`` is held to, a layer at a time, in float32
on both sides: the archive's float16 weights read exactly, the arithmetic in float32.

The tiny model's ``index_topk`` is 8 in groups of 4, and the prompts run past the point where
the selection drops positions, so the indexer's top-k is really exercised: a 25-token prompt
keeps every position up to 11 tokens and drops some from the twelfth on.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

from test_shader_models import _archived
from waeq.shader.glm5_sparse import SparseAttention
from waeq.shader.vk import Device, HostError, devices

# what the tiny model and its layers are, against the real model's numbers: hidden 4096,
# 64 heads, q_lora_rank 1536, kv_lora_rank 512, a head's queries and values 256, an indexer of
# 32 heads of 128 taking 2048 of every 4 tokens' groups. The indexer has 16 heads, not the 4 a
# smaller index would hold: a head's dot gone under the relu is zero for every head of a group
# one time in 2^heads, and groups that score exactly nothing tie exactly, which a selection as
# long as this one meets in the small and never meets in the 32 heads of the real model
LAYERS = 3
HIDDEN, HEADS = 64, 4
Q_LORA, KV_LORA, QK, V = 32, 16, 16, 16
INDEX_HEADS, INDEX_DIM, INDEX_TOPK, INDEX_KPOOL = 16, 16, 8, 4
LENGTH = 25  # past the 11 positions the selection keeps whole
VOCAB = 128
POSITIONS = 64  # the cache each module keeps
TOLERANCE = 1e-4


@dataclass(frozen=True)
class Latent:
    """The layer's dimensions, as ``waeq.shader.glm5`` reads them from a config of the family."""

    heads: int
    q_rank: int
    kv_rank: int
    qk_dim: int
    v_dim: int
    index_heads: int
    index_dim: int
    index_topk: int
    pool: int
    compress: bool
    tail: bool
    interleave: bool


@dataclass(frozen=True)
class Shape:
    """What a block asks the host for besides its buffers: the model's hidden width."""

    hidden: int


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


def _config() -> Glm5NextTextConfig:
    return Glm5NextTextConfig(
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        vocab_size=VOCAB,
        max_position_embeddings=256,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        rms_norm_eps=1e-5,
        attention_bias=False,
        q_lora_rank=Q_LORA,
        kv_lora_rank=KV_LORA,
        qk_nope_head_dim=QK,
        qk_rope_head_dim=0,
        v_head_dim=V,
        index_n_heads=INDEX_HEADS,
        index_head_dim=INDEX_DIM,
        index_topk=INDEX_TOPK,
        index_kpool=INDEX_KPOOL,
        index_kpool_always_select_tail=True,
        layer_types=["indexed_attention"] * LAYERS,
        indexer_types=["full"] * LAYERS,
        mlp_layer_types=["dense"] * LAYERS,
        tie_word_embeddings=True,
    )


def _ids(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (1, LENGTH), generator=generator)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny model's archive, and its tensors as the archive decodes them, in float16."""
    torch.manual_seed(42)
    state = {name: tensor.half() for name, tensor in Glm5NextTextModel(_config()).state_dict().items()}
    return _archived(tmp_path_factory.mktemp("tiny_glm5_sparse"), _config(), state)


@pytest.fixture(scope="module")
def pairs(tiny):
    """What transformers' own layers do, a sparse layer at a time: for each of two sequences,
    the input its ``self_attn`` was given and the output it left, ``[token][hidden]`` a layer."""
    model = Glm5NextTextModel(_config()).eval()
    model.load_state_dict({name: tensor.float() for name, tensor in tiny.state.items()})
    out = {}
    for seed in (7, 8):
        seen: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []
        for index, module in enumerate(model.layers):
            if getattr(module.self_attn, "indexer", None) is not None:
                handles.append(module.self_attn.register_forward_hook(_capture(seen, index), with_kwargs=True))
        with torch.no_grad():
            model(_ids(seed), use_cache=False)
        for handle in handles:
            handle.remove()
        out[seed] = seen
    return out


def _capture(seen: dict, index: int):
    """A hook on one ``self_attn``: what it was given, normed, and what it left."""

    def hook(module, args, kwargs, output):
        left = output[0] if isinstance(output, tuple) else output
        seen[index] = (kwargs["hidden_states"].detach().squeeze(0), left.detach().squeeze(0))

    return hook


class Host:
    """What ``SparseAttention`` may assume of the runtime's ``ShaderCausalLM``, by the ``linear``
    and ``linear16`` kernels as ``_linear`` dispatches them: a matrix is
    ``out[:rows, :outputs] = x[:rows, :inputs] @ W.T``, weights and gains the float16 of the
    archive's tensors, float32 in and out. ``alongside`` is the runtime's `alongside`: a matrix
    that needs nothing the dispatch before it wrote is recorded as the independent one."""

    def __init__(self, device: Device, state: dict[str, torch.Tensor]):
        self.device = device
        self.shape = Shape(HIDDEN)
        self.x = device.buffer(4 * 16 * HIDDEN)
        self.out = device.buffer(4 * 16 * HIDDEN)
        self.params = device.buffer(32)
        self.chosen = device.buffer(16)  # the matrix kernel wants it bound and does not read it
        self._tensors = {}
        for name, tensor in state.items():
            words = tensor.to(torch.float16).contiguous().numpy().view(np.uint16).reshape(-1)
            if len(words) % 2:  # a buffer of halves is padded to a whole word
                words = np.pad(words, (0, 1))
            buffer = device.buffer(max(int(words.nbytes), 4))
            buffer.write(words)
            self._tensors[name] = buffer

    def place(self, rows: int) -> None:
        """The parameter block a step reads its rows from, before the batch is begun."""
        self.params.write(np.array([0, rows, 0, 0], np.uint32))

    def matmul(self, kernel: str, x, weight: str, out, *, inputs: int, outputs: int, rows: int, alongside: bool = False) -> None:
        self.device.dispatch(
            kernel,
            (self.params, x, self._tensors[weight], out, None, self.chosen),
            {"inputs": inputs, "outputs": outputs, "x_stride": inputs, "y_stride": outputs, "flags": 0, "select": 0, "per_row": 0},
            x=(outputs + 3) // 4,
            y=1,
            independent=alongside,
        )

    def binding(self, name: str):
        return self._tensors[name]


def _attention(device: Device, host: Host, layer: int) -> SparseAttention:
    return SparseAttention(
        host,
        layer,
        POSITIONS,
        latent=Latent(
            heads=HEADS,
            q_rank=Q_LORA,
            kv_rank=KV_LORA,
            qk_dim=QK,
            v_dim=V,
            index_heads=INDEX_HEADS,
            index_dim=INDEX_DIM,
            index_topk=INDEX_TOPK,
            pool=INDEX_KPOOL,
            compress=True,
            tail=True,
            interleave=True,
        ),
        eps=1e-5,
        index_eps=1e-6,
    )


def _step(device: Device, host: Host, attention: SparseAttention, rows_in: np.ndarray, kernel: str) -> np.ndarray:
    """One step over one or more rows of the layer's input: the rows in, ``o_proj``'s result out."""
    rows_in = np.asarray(rows_in, np.float32).reshape(-1, HIDDEN)
    host.x.write(np.ascontiguousarray(rows_in))
    host.place(len(rows_in))
    device.begin()
    attention.step(kernel, len(rows_in))
    device.submit()
    return host.out.read(np.empty((len(rows_in), HIDDEN), np.float32))


def _tokens_one_at_a_time(device: Device, host: Host, attention: SparseAttention, inside: np.ndarray) -> np.ndarray:
    """The tokens of a prompt, a step of one row each."""
    return np.stack([_step(device, host, attention, row, "linear")[0] for row in inside])


def _diff(ours: np.ndarray, want: np.ndarray) -> float:
    return float(np.abs(ours - want).max())


@requires_vulkan
def test_tokens_one_at_a_time(device, tiny, pairs):
    """Every token of a prompt through a step of its own, several layers deep, past where the
    selection starts dropping positions."""
    host = Host(device, tiny.state)
    worst = 0.0
    for layer in range(LAYERS):
        attention = _attention(device, host, layer)
        inside, left = pairs[7][layer]
        worst = max(worst, _diff(_tokens_one_at_a_time(device, host, attention, inside.numpy()), left.numpy()))
    assert worst <= TOLERANCE, f"the worst token, {worst}"


@requires_vulkan
def test_a_prompt_in_chunks(device, tiny, pairs):
    """A prompt of 25 rows in steps of 7, 5 and 13, against transformers' own layers and against
    the same rows one at a time through this code."""
    host = Host(device, tiny.state)
    worst, stepwise = 0.0, 0.0
    for layer in range(LAYERS):
        attention = _attention(device, host, layer)
        inside, left = pairs[7][layer]
        ours, at = [], 0
        for rows in (7, 5, 13):
            ours.append(_step(device, host, attention, inside[at : at + rows].numpy(), "linear16"))
            at += rows
        ours = np.concatenate(ours)
        worst = max(worst, _diff(ours, left.numpy()))
        attention.reset()
        alone = _tokens_one_at_a_time(device, host, attention, inside.numpy())
        worst = max(worst, _diff(alone, left.numpy()))
        stepwise = max(stepwise, float(np.abs(alone - ours).max()))
    assert worst <= TOLERANCE, f"the worst row, {worst}"
    assert stepwise <= TOLERANCE, f"a chunk against its rows one at a time, {stepwise}"


@requires_vulkan
def test_reset_and_a_second_sequence(device, tiny, pairs):
    """A prompt, then ``reset``, then the same prompt again and a different one after it: the
    second runs read nothing of the first."""
    host = Host(device, tiny.state)
    worst = 0.0
    for layer in range(LAYERS):
        attention = _attention(device, host, layer)
        inside, left = pairs[7][layer]
        first = _tokens_one_at_a_time(device, host, attention, inside.numpy())
        worst = max(worst, _diff(first, left.numpy()))
        attention.reset()
        again = _tokens_one_at_a_time(device, host, attention, inside.numpy())
        worst = max(worst, _diff(again, left.numpy()))
        attention.reset()
        inside, left = pairs[8][layer]
        second = _tokens_one_at_a_time(device, host, attention, inside.numpy())
        worst = max(worst, _diff(second, left.numpy()))
    assert worst <= TOLERANCE, f"the worst token after a reset, {worst}"
