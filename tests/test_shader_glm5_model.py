"""GLM-5.3-Flash whole, in the compute shaders: its residual in four streams through
hyper-connections, its mixture of experts beside one every token goes to, its dense layers, its
clamped gated activation and its head, held to transformers' `Glm5NextTextModel` on a tiny
checkpoint, on every Vulkan device.

What attends in a layer is its own block (`glm5_linear`, `glm5_sparse`), tested where it is written
and held to the whole model once both are here. So that everything around the attention is held on
its own, what attends here is nothing: a block that gives back the row it was given, in the shaders
as in the reference.

The archive is written as the released checkpoint names a model, which is not transformers' tree: a
hyper-connection's three by the underscore (`hc_attn_fn`), a linear attention's forget gate flat
under its attention, with a convolution a query, a key and a value, and each expert's matrices on
their own.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pytest
import torch
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

from test_shader import device, requires_vulkan  # noqa: F401  (the fixture, on every device)
from test_shader_models import MIXTURE_RESIDENCIES, NEW_TOKENS, PROMPTS, Tiny, _archived, _unstacked
from waeq.container import WaeqReader
from waeq.types import CodecConfig
from waeq.shader.glm5 import LINEAR_ATTENTION, SPARSE_ATTENTION, Glm5, read_glm5
from waeq.shader.model import SPARSE, Experts, ShaderCausalLM, read_shape

# The real model's numbers, in the small: four streams, 20 Sinkhorn steps, a clamped SwiGLU at 10, a
# linear attention in three layers of four and a latent one in the fourth, a dense MLP first and a
# mixture of four experts, two for a token, beside a shared one after it. Written with transformers'
# word for a sparse layer; the archive is patched to say the checkpoint's.
GLM5 = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "moe_intermediate_size": 16,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "pad_token_id": None,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "rms_norm_eps": 1e-5,
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_sinkhorn_iters": 20,
    "swiglu_limit": 10.0,
    "routed_scaling_factor": 2.5,
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "tie_word_embeddings": False,
    "hidden_act": "silu",
    "layer_types": ["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "indexer_types": ["full"] * 4,
    "q_lora_rank": 32,
    "kv_lora_rank": 32,
    "qk_nope_head_dim": 16,
    "qk_rope_head_dim": 0,
    "v_head_dim": 16,
    "index_n_heads": 16,
    "index_head_dim": 16,
    "index_topk": 8,
    "index_kpool": 4,
    "index_kpool_always_select_tail": True,
    "indexer_rope_interleave": True,
    "linear_num_heads": 2,
    "linear_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "linear_lower_bound": -5.0,
}
# The fields the reader fills in with the class's own where a config leaves them out, said
# outright in the tiny archive's config, as a checkpoint's does
SAID = (
    "hc_mult", "hc_eps", "hc_sinkhorn_iters", "swiglu_limit", "routed_scaling_factor", "norm_topk_prob", "n_group", "topk_group",
    "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "index_n_heads", "index_head_dim", "index_topk",
    "index_kpool", "index_kpool_always_select_tail", "indexer_rope_interleave", "linear_num_heads", "linear_head_dim", "linear_conv_kernel_dim",
    "linear_lower_bound", "rms_norm_eps", "hidden_act", "num_experts_per_tok",
)
KINDS = [LINEAR_ATTENTION, SPARSE_ATTENTION, LINEAR_ATTENTION, SPARSE_ATTENTION]
# The blocks are held to transformers at 1e-8 on their own; through four layers of streams it is
# the last bits of sums in another order that differ, 2e-6 at the widest
ATTENTION_TOLERANCE = 1e-5
# The release's own text config, as its archive keeps it, with what the reader takes and the keys
# about them: the linear attention in a dict of its own and no `linear_*` beside it, a pool of four
# positions, and lists the shaders read nothing of.
RELEASE = {
    "model_type": "glm5_next_text",
    "hidden_act": "silu",
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "moe_intermediate_size": 2048,
    "first_k_dense_replace": 3,
    "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 42,
    "n_routed_experts": 288,
    "n_shared_experts": 1,
    "num_experts_per_tok": 8,
    "norm_topk_prob": True,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "n_group": 1,
    "topk_group": 1,
    "routed_scaling_factor": 2.5,
    "num_hidden_layers": 45,
    "layer_types": ["deepseek_sparse_attention" if layer % 4 == 3 else "linear_attention" for layer in range(45)],
    "indexer_types": ["full"] * 45,
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_sinkhorn_iters": 20,
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-5,
    "linear_attn_config": {
        "num_heads": 64,
        "head_dim": 128,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "kda_layers": [layer for layer in range(45) if layer % 4 != 3],
        "full_attn_layers": [layer for layer in range(45) if layer % 4 == 3],
    },
    "num_attention_heads": 64,
    "num_key_value_heads": 64,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_head_dim": 256,
    "qk_rope_head_dim": 0,
    "qk_nope_head_dim": 256,
    "v_head_dim": 256,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "index_kpool": 4,
    "index_kpool_always_select_tail": True,
    "index_kpool_compress": True,
    "indexer_rope_interleave": True,
    "vocab_size": 154880,
}



def _checkpointed(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """transformers' tree of a text model, as the released checkpoint keeps it. A hyper-connection's
    gates are the size a trained one's are, where a fresh network's leave every stream nearly the
    same; the router has a margin between its experts, as `_unstacked` gives it."""
    kept: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        found = re.fullmatch(r"layers\.(?P<layer>\d+)\.(?P<rest>.+)", name)
        if found is None:
            kept[name] = tensor
        elif found["rest"].startswith(("attn_hc.", "ffn_hc.")):
            block, part = found["rest"].split(".")
            if part == "fn":
                tensor = tensor * 2.5
            elif part == "base":
                tensor = torch.randn_like(tensor) * 0.5
            else:
                tensor = tensor + 0.1 * torch.randn_like(tensor)
            kept[f"layers.{found['layer']}.hc_{block[:-3]}_{part}"] = tensor
        elif found["rest"] == "self_attn.conv1d.weight":
            # a query's channels, then a key's, then a value's
            for part, piece in zip("qkv", tensor.split(tensor.shape[0] // 3)):
                kept[f"layers.{found['layer']}.self_attn.{part}_conv1d.weight"] = piece
        elif found["rest"].startswith("self_attn.forget_gate."):
            kept[f"layers.{found['layer']}.self_attn.{found['rest'][len('self_attn.forget_gate.') :]}"] = tensor
        else:
            kept[name] = tensor
    return _unstacked(kept)


def _tree(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The checkpoint's names back to transformers' tree, each layer's experts stacked as it keeps
    them."""
    kept: dict[str, torch.Tensor] = {}
    convolutions: dict[str, dict[str, torch.Tensor]] = {}
    experts: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    for name, tensor in state.items():
        if name == "lm_head.weight":
            continue  # the head, which the text model has not
        found = re.fullmatch(r"layers\.(?P<layer>\d+)\.(?P<rest>.+)", name)
        if found is None:
            kept[name] = tensor
            continue
        layer, rest = found["layer"], found["rest"]
        if found := re.fullmatch(r"hc_(?P<block>attn|ffn)_(?P<part>fn|base|scale)", rest):
            kept[f"layers.{layer}.{found['block']}_hc.{found['part']}"] = tensor
        elif found := re.fullmatch(r"self_attn\.(?P<part>[qkv])_conv1d\.weight", rest):
            convolutions.setdefault(layer, {})[found["part"]] = tensor
        elif found := re.fullmatch(r"self_attn\.(?P<part>A_log|dt_bias|f_a_proj\.weight|f_b_proj\.weight)", rest):
            kept[f"layers.{layer}.self_attn.forget_gate.{found['part']}"] = tensor
        elif found := re.fullmatch(r"mlp\.experts\.(?P<expert>\d+)\.(?P<part>gate|up|down)_proj\.weight", rest):
            experts.setdefault(layer, {}).setdefault(int(found["expert"]), {})[found["part"]] = tensor
        else:
            kept[name] = tensor
    for layer, parts in convolutions.items():
        kept[f"layers.{layer}.self_attn.conv1d.weight"] = torch.cat([parts[part] for part in "qkv"])
    for layer, per in experts.items():
        order = sorted(per)
        kept[f"layers.{layer}.mlp.experts.gate_up_proj"] = torch.stack([torch.cat((per[e]["gate"], per[e]["up"])) for e in order])
        kept[f"layers.{layer}.mlp.experts.down_proj"] = torch.stack([per[e]["down"] for e in order])
    return kept


@pytest.fixture(scope="session")
def glm5(tmp_path_factory) -> tuple[Glm5NextTextConfig, Tiny]:
    """A tiny GLM-5.3-Flash as a checkpoint: random float16 weights under the released names, and an
    archive of it whose config says the checkpoint's words."""
    torch.manual_seed(42)
    config = Glm5NextTextConfig(**GLM5)
    state = {name: tensor.half() for name, tensor in Glm5NextTextModel(config).state_dict().items()}
    state["lm_head.weight"] = (torch.randn(GLM5["vocab_size"], GLM5["hidden_size"]) / GLM5["hidden_size"] ** 0.5).half()
    tiny = _archived(
        tmp_path_factory.mktemp("tiny_glm5"), config, _checkpointed(state),
        patch={**{key: GLM5[key] for key in SAID}, "layer_types": KINDS, "index_kpool_compress": True},
    )
    with WaeqReader(tiny.archive) as reader:
        names = set(reader.tensor_names)
    # a hyper-connection's three, the forget gate's, three convolutions and an expert's matrices, as the checkpoint keeps them
    assert {"layers.0.hc_attn_fn", "layers.0.hc_attn_base", "layers.0.hc_attn_scale", "layers.0.hc_ffn_fn"} <= names
    assert {"layers.0.self_attn.A_log", "layers.0.self_attn.dt_bias", "layers.0.self_attn.f_b_proj.weight"} <= names
    assert {"layers.0.self_attn.q_conv1d.weight", "layers.0.self_attn.k_conv1d.weight", "layers.0.self_attn.v_conv1d.weight"} <= names
    assert {"layers.1.mlp.experts.0.gate_proj.weight", "layers.1.mlp.shared_experts.gate_proj.weight", "layers.1.mlp.gate.e_score_correction_bias"} <= names
    assert not {"layers.0.attn_hc.fn", "layers.0.self_attn.conv1d.weight", "layers.0.self_attn.forget_gate.A_log", "layers.1.mlp.experts.gate_up_proj"} & names
    return config, tiny


@pytest.fixture(scope="session")
def glm5_tensor_an_entry(glm5, tmp_path_factory) -> Tiny:
    """The same tiny model where the archive keeps a tensor an entry, as the encode of the release
    was made: an expert's three matrices lie together in it, and are streamed in one read."""
    config, _ = glm5
    torch.manual_seed(7)
    state = {name: tensor.half() for name, tensor in Glm5NextTextModel(config).state_dict().items()}
    state["lm_head.weight"] = (torch.randn(GLM5["vocab_size"], GLM5["hidden_size"]) / GLM5["hidden_size"] ** 0.5).half()
    return _archived(
        tmp_path_factory.mktemp("tiny_glm5_alone"), config, _checkpointed(state),
        patch={**{key: GLM5[key] for key in SAID}, "layer_types": KINDS, "index_kpool_compress": True},
        codec=CodecConfig(codec="spline_quantile", bits=6, page_size=512),
    )


class _Nothing(torch.nn.Module):
    """An attention that attends with nothing: the row it is given is the row it gives back."""

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return hidden_states


class _NothingSparse(_Nothing):
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, None, None]:
        return hidden_states, None, None


def _reference(config: Glm5NextTextConfig, state: dict[str, torch.Tensor], attention: bool = False) -> tuple[list[np.ndarray], list[list[int]]]:
    """torch in float32 with the archive's weights: the logits of every prompt, and what follows it, a
    token chosen as the most likely each time. Without `attention`, nothing attends: a layer's own
    block is a module that gives its row back."""
    net = Glm5NextTextModel(config).float()
    if not attention:
        for layer in net.layers:
            layer.self_attn = _Nothing() if layer.block_type == LINEAR_ATTENTION else _NothingSparse()
    loaded = net.load_state_dict({name: tensor.float() for name, tensor in _tree(state).items()}, strict=False)
    assert not loaded.missing_keys, loaded.missing_keys
    assert attention or all(".self_attn." in name for name in loaded.unexpected_keys), loaded.unexpected_keys
    assert not attention or not loaded.unexpected_keys, loaded.unexpected_keys
    net.eval()
    head = state["lm_head.weight"].float()

    def follows(ids: list[int]) -> list[int]:
        out = []
        for _ in range(NEW_TOKENS):
            ids = [*ids, int((net(torch.tensor([ids])).last_hidden_state[0, -1] @ head.T).argmax())]
            out.append(ids[-1])
        return out

    with torch.no_grad():
        logits = [(net(torch.tensor([prompt])).last_hidden_state[0] @ head.T).numpy() for prompt in PROMPTS]
        greedy = [follows(list(prompt)) for prompt in PROMPTS]
    return logits, greedy


class _NothingBlock:
    """What attends in a layer of the shaders here: nothing. The row it is given is the row it
    gives back."""

    def __init__(self, host: ShaderCausalLM) -> None:
        self.host = host

    def step(self, kernel: str, rows: int) -> None:
        host = self.host
        host._slice(host.x, host.out, host.shape.hidden, host.shape.hidden, 0, rows)

    def reset(self) -> None:
        pass


@requires_vulkan
@pytest.mark.parametrize("residency", MIXTURE_RESIDENCIES)
def test_a_model_that_keeps_its_residual_in_streams_is_torch_around_what_attends(device, glm5, monkeypatch, residency: str):
    """The streams begin with the embedding's row; each block normalises them over the whole of
    itself, makes its hyper-connection's gates of them, reads the row they collapse to under a norm,
    and its row goes back into each under another, beside the streams mixed; the head is the mean.
    Held in float16 weights, or as pages."""
    config, tiny = glm5
    logits, greedy = _reference(config, tiny.state)
    monkeypatch.setattr(ShaderCausalLM, "_attention_block", lambda self, layer: _NothingBlock(self))
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency=residency) as lm:
        assert [type(block).__name__ for block in lm._attention] == ["_NothingBlock"] * 4
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5, err_msg=f"glm5: a prompt of {len(prompt)}")
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"glm5: a prompt of {len(prompt)}"


@requires_vulkan
@pytest.mark.parametrize("residency", MIXTURE_RESIDENCIES)
def test_a_model_in_streams_is_torch_with_its_own_attention(device, glm5, residency: str):
    """The whole of it: Kimi's delta attention in a layer, the latent attention over the positions
    its indexer picks in the next, each reading its row from the streams and writing back into
    them. Held to transformers, its cache and its chunked paths, prompt by prompt and token by
    token; a prompt of 50 goes past the positions the selection keeps whole."""
    config, tiny = glm5
    logits, greedy = _reference(config, tiny.state, attention=True)
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency=residency) as lm:
        assert [type(block).__name__ for block in lm._attention] == ["LinearAttention", "SparseAttention"] * 2
        worst = 0.0
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            got = lm.logits(prompt)
            worst = max(worst, float(np.abs(got - want).max()))
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"glm5: a prompt of {len(prompt)}"
        assert worst < ATTENTION_TOLERANCE, worst
        print(f"glm5 under {residency}: the widest a logit differs {worst:.2e}")


@requires_vulkan
def test_a_release_that_keeps_a_tensor_an_entry_streams_as_the_trajectory_does(device, glm5, glm5_tensor_an_entry):
    """Under `stream`, from an archive like the release's encode: every expert read as one, its
    three matrices together, and the whole model transformers' still."""
    tiny = glm5_tensor_an_entry
    config, _ = glm5
    logits, greedy = _reference(config, tiny.state, attention=True)
    with WaeqReader(tiny.archive) as reader:
        assert all(entry.kind == "tensor" for entry in reader.manifest.entries)
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency="stream") as lm:
        reads, where, room = lm._expert_layout(1, 0)
        assert len(reads) == 1 and reads[0][2] == 0 and room == (reads[0][1] + 255) // 256 * 256
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=ATTENTION_TOLERANCE, err_msg=f"a prompt of {len(prompt)}")
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"a prompt of {len(prompt)}"


def test_what_a_model_in_streams_is_is_read(glm5):
    """From the archive and the config, before any device: the streams, the steps and the epsilon
    of a hyper-connection, where the gated MLP is clamped, which layer attends how, and what each
    attention is; and the mixture, dense first."""
    from waeq.shader.glm5 import Kda, Latent

    _, tiny = glm5
    with WaeqReader(tiny.archive) as reader:
        shape = read_shape(reader)
    glm = shape.glm5
    assert (glm.streams, glm.sinkhorn, glm.hc_eps, glm.limit) == (4, 20, 1e-6, 10.0)
    assert glm.kinds == tuple(KINDS)
    assert [layer.attention for layer in shape.plan] == [LINEAR_ATTENTION, SPARSE, LINEAR_ATTENTION, SPARSE]  # the runtime's own word for a latent attention
    assert glm.kda == Kda(heads=2, dim=32, kernel=4, lower_bound=-5.0)
    assert glm.latent == Latent(
        heads=4, q_rank=32, kv_rank=32, qk_dim=16, v_dim=16, index_heads=16, index_dim=16, index_topk=8, pool=4, compress=True, tail=True, interleave=True
    )
    assert (shape.streams, shape.limit, shape.intermediate, shape.fused, shape.fused_feed, shape.ropes, shape.delta) == (4, 10.0, 96, False, False, (), None)
    assert shape.experts[0] is None
    assert shape.experts[1:] == (Experts(count=4, taken=2, intermediate=16, sigmoid=True, normalise=True, epsilon=True, scale=2.5, groups=1, keep=1, shared=16, gated=False),) * 3
    # the same config with transformers' words for a sparse layer
    said = read_glm5({**GLM5, "layer_types": ["linear_attention", "indexed_attention"] * 2}, 4)
    assert said.kinds == (LINEAR_ATTENTION, SPARSE_ATTENTION) * 2


def _as_the_class_makes_it(config: dict) -> tuple[Glm5, object]:
    """What the reader reads of a config, and `Glm5NextTextConfig` made of the same one."""
    from waeq.shader.glm5 import Kda, Latent

    made = Glm5NextTextConfig(**config)
    read = read_glm5(config, config["num_hidden_layers"])
    wanted = Glm5(
        streams=made.hc_mult,
        hc_eps=made.hc_eps,
        sinkhorn=made.hc_sinkhorn_iters,
        limit=made.swiglu_limit,
        kinds=read.kinds,  # the words of the layers are the reader's own to check
        kda=Kda(heads=made.linear_num_heads, dim=made.linear_head_dim, kernel=made.linear_conv_kernel_dim, lower_bound=made.linear_lower_bound),
        latent=Latent(
            heads=made.num_attention_heads,
            q_rank=made.q_lora_rank,
            kv_rank=made.kv_lora_rank,
            qk_dim=made.qk_nope_head_dim,
            v_dim=made.v_head_dim,
            index_heads=made.index_n_heads,
            index_dim=made.index_head_dim,
            index_topk=made.index_topk,
            pool=made.index_kpool,
            compress=config.get("index_kpool_compress", False),  # read by nothing in transformers: the pooling is unconditional there
            tail=made.index_kpool_always_select_tail,
            interleave=config.get("indexer_rope_interleave", False),
        ),
    )
    return read, wanted


def test_what_a_config_leaves_out_is_what_transformers_class_gives_it():
    """`SAID`: a value for each field the reader takes from a config, each the one transformers'
    `Glm5NextTextConfig` is made with, so that an archive reads the same from a config that
    leaves a field out as from one that says it."""
    from waeq.shader.glm5 import SAID

    own = Glm5NextTextConfig().to_dict()
    assert own.keys() >= SAID.keys(), sorted(SAID.keys() - own.keys())
    assert {key: own[key] for key in SAID} == SAID


def test_what_is_read_of_a_config_is_what_transformers_class_makes_of_it():
    """The reader and `Glm5NextTextConfig`, each given the same config, agree on the streams, the
    epsilon and the steps of a hyper-connection, where the gated MLP is clamped, and every number
    of each attention: on the release's own config, which says its linear attention in a dict of
    its own and leaves four fields out; on the tiny model's; and on the tiny model's without the
    fields whose value is the class's own."""
    from waeq.shader.glm5 import Glm5

    own = Glm5NextTextConfig().to_dict()
    thin = {key: value for key, value in GLM5.items() if own.get(key) != value}
    assert "hc_mult" not in thin and "linear_num_heads" in thin, sorted(GLM5.keys() - thin.keys())
    for config in (RELEASE, GLM5, thin):
        read, wanted = _as_the_class_makes_it(config)
        assert read == wanted, f"of {len(config)} fields"


def test_the_release_s_own_config_says_what_layers_it_has():
    """GLM-5.3-Flash's config: a linear attention in three layers of four and a latent one in the
    fourth, 45 of them; a mixture after three dense layers; and the numbers of each attention."""
    glm = read_glm5(RELEASE, 45)
    assert glm.kinds == tuple(SPARSE_ATTENTION if layer % 4 == 3 else LINEAR_ATTENTION for layer in range(45))
    assert (glm.kda.heads, glm.kda.dim, glm.kda.kernel, glm.kda.lower_bound) == (64, 128, 4, -5.0)
    assert (glm.latent.pool, glm.latent.index_topk, glm.latent.index_heads, glm.latent.index_dim) == (4, 2048, 32, 128)
    assert (glm.latent.heads, glm.latent.q_rank, glm.latent.kv_rank, glm.latent.qk_dim, glm.latent.v_dim) == (64, 1536, 512, 256, 256)
    assert [layer for layer, kind in enumerate(glm.kinds) if kind == LINEAR_ATTENTION] == RELEASE["linear_attn_config"]["kda_layers"]


LINEAR_SAID = [
    {"linear_lower_bound": None},
    {"linear_lower_bound": None, "linear_attn_config": {}},
    {"linear_lower_bound": None, "linear_attn_config": {"gate_lower_bound": None, "safe_gate": False}},
    {"linear_lower_bound": None, "linear_attn_config": {"gate_lower_bound": None, "safe_gate": True}},
    {"linear_lower_bound": -1.0, "linear_attn_config": {"gate_lower_bound": None}},
    {"linear_attn_config": {"num_heads": 3, "head_dim": 16, "short_conv_kernel_size": 3, "gate_lower_bound": -2.0}},
    {"linear_attn_config": {"gate_lower_bound": 0.0}},
    {"linear_lower_bound": -7.0, "linear_attn_config": None},
]


@pytest.mark.parametrize(
    "said",
    LINEAR_SAID,
    ids=["softplus", "safe-gate", "unbound-and-unsafe", "unbound-and-safe", "unbound-over-a-bound", "the-dict-says-all", "a-bound-of-zero", "no-dict"],
)
def test_the_linear_attention_is_read_as_transformers_class_reads_its_dict(said: dict):
    """The flat fields of a linear attention and the dict the release says them in, each way they
    can disagree: the reader's heads, their width, the convolution and the gate's bound are the
    class's."""
    read, wanted = _as_the_class_makes_it({**GLM5, **said})
    assert read.kda == wanted.kda


def test_a_config_transformers_saves_is_read_as_the_one_it_saved(tmp_path):
    """What `save_pretrained` writes, read back from its file: the model it was saved from, in
    transformers' word for a sparse layer, which the reader has for the release's."""
    Glm5NextTextConfig(**GLM5).save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert read_glm5(saved, 4) == read_glm5(dict(GLM5), 4)


def test_the_text_s_config_under_a_model_with_a_vision_tower_is_read():
    """The release's whole config, as its archive keeps it: the text's own under `text_config`
    with a vision tower's beside it, and nothing of the text at the top. It is the text's own that
    is read, in the word of the text's model."""
    from waeq.shader.model import _text

    whole = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "image_token_id": 154854,
        "text_config": {**RELEASE, "model_type": "glm5_next_text"},
        "vision_config": {"model_type": "glm5_next_vision", "hidden_size": 1536},
    }
    assert not {"hidden_size", "layer_types", "hc_mult"} & whole.keys()  # nothing of the text at the top
    assert _text(whole)["model_type"] == "glm5_next_text"  # the text's own word over the whole's
    assert read_glm5(_text(whole), 45) == read_glm5(RELEASE, 45)
    assert read_glm5(_text(dict(GLM5)), 4) == read_glm5(dict(GLM5), 4)


class _Saying:
    """A reader saying another config: everything else is the reader's own."""

    def __init__(self, reader: WaeqReader, config: dict) -> None:
        self._reader, self.manifest = reader, replace(reader.manifest, model_config=config)

    def __getattr__(self, name: str):
        return getattr(self._reader, name)


def test_an_archive_whose_config_leaves_out_the_class_s_own_is_read_as_the_model(glm5):
    """The tiny archive's config thinned to what differs from the class's own, its `model_type`
    kept as a saved config keeps it, and laid under `text_config` as the release's is: from the
    same tensors, the same shape."""
    own = Glm5NextTextConfig().to_dict()
    with WaeqReader(glm5[1].archive) as reader:
        said = read_shape(reader)
        whole = dict(reader.manifest.model_config)
        thin = {key: value for key, value in whole.items() if key == "model_type" or own.get(key) != value}
        assert not {"hc_mult", "rms_norm_eps", "linear_conv_kernel_dim"} & thin.keys() and {"num_experts_per_tok", "linear_num_heads"} <= thin.keys()
        # the same tensors read through a reader that says the thinned config, laid under `text_config` as the release's is
        read = read_shape(_Saying(reader, {"model_type": "glm5_next", "text_config": thin}))
    assert read == said


def test_what_the_shaders_do_not_run_of_a_model_in_streams_is_refused():
    """Before a device is touched: a layer the shaders know no attention of, a rotary width in the
    attention (nothing is turned in it), an indexer a layer shares with another's, more streams than
    the kernels have room for, and another activation than silu."""
    kinds = ["linear_attention", "deepseek_sparse_attention"] * 2
    with pytest.raises(ValueError, match="kinds 4 layers, of"):
        read_glm5({**GLM5, "layer_types": ["linear_attention", "sliding_attention"] * 2}, 4)
    with pytest.raises(ValueError, match="kinds 2 layers"):
        read_glm5({**GLM5, "layer_types": kinds[:2]}, 4)
    with pytest.raises(NotImplementedError, match="turn nothing in this model's attention"):
        read_glm5({**GLM5, "layer_types": kinds, "qk_rope_head_dim": 64}, 4)
    with pytest.raises(NotImplementedError, match="another layer's indexer picked"):
        read_glm5({**GLM5, "layer_types": kinds, "indexer_types": ["full", "shared", "full", "shared"]}, 4)
    with pytest.raises(NotImplementedError, match="room for 8 streams"):
        read_glm5({**GLM5, "layer_types": kinds, "hc_mult": 9}, 4)
    with pytest.raises(NotImplementedError, match="the shaders know silu"):
        read_glm5({**GLM5, "layer_types": kinds, "hidden_act": "gelu"}, 4)
