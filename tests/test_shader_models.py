"""Other families of model on a device, each held to transformers on the same tiny checkpoint.

A family is the Llama layer with something of its own. Qwen3 normalises its queries and its keys,
a head at a time, and keeps heads of their own width; Qwen2 adds biases and can slide a window
behind its first full layers; SmolLM3 leaves layers unturned; Phi fuses its projections and turns
three quarters of a head under LongRoPE; Llama scales its positions as Llama 3 does or as YaRN
does, and may carry biases on every matrix. Qwen2-MoE, Qwen3-MoE and GLM route a token among
experts, beside a shared one where they have it. Qwen3.5 keeps three layers in four from
attending at all, a linear attention that holds what it has read in a state, gates the output of
the fourth, turns a quarter of each head and adds one to every norm's gain; its mixture of experts
does all that around a router, and a checkpoint of it as released keeps its text under a vision
tower. Flint is built from its modelling file in
transformers, which the version installed here has not got, so a twin of it is held to a
reference written from that file. Each is written as a checkpoint of random weights, encoded to
an archive, run by the shaders, and held to the weights the Python decoders give it: the logits
of every prompt, and the tokens that follow.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    AutoModelForCausalLM,
    Glm4MoeConfig,
    LlamaConfig,
    MistralConfig,
    Phi3Config,
    PretrainedConfig,
    Qwen2Config,
    Qwen2MoeConfig,
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3MoeConfig,
    SmolLM3Config,
)
from transformers.models.phi3.modeling_phi3 import Phi3ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5_moe import Qwen3_5MoeTextConfig

from waeq.codecs import decode_tensor
from waeq.codecs.layer_trajectory import decode_trajectory_basis
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.shader.decode import PageData, read_as_pages
from waeq.shader.model import ROWS, Delta, Experts, Kept, Room, ShaderCausalLM, chosen_experts, placed, read_into, read_shape, spread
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
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    max_position_embeddings=256,
    pad_token_id=None,
    bos_token_id=1,
    eos_token_id=2,
)
# LongRoPE, in the shape Phi-4-mini keeps it: plain factors under the training length, stretched after it
LONGROPE = {"long_factor": [1.12, 1.2, 1.35, 1.5, 1.75, 2.0], "short_factor": [1.0] * 6, "rope_type": "longrope"}

# Qwen3.5's linear attention and its quarter-turned head, over the tiny model's rest
QWEN3_5 = {
    **TINY,
    "head_dim": 32,
    "partial_rotary_factor": 0.25,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
}

# the family's config class, and what makes a tiny model of it
FAMILIES: dict[str, tuple[type[PretrainedConfig], dict]] = {
    "mistral": (MistralConfig, {**TINY, "rope_theta": 100000.0}),
    "qwen2": (Qwen2Config, {**TINY, "rope_theta": 1000000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True}),
    "qwen2_behind_a_window": (
        Qwen2Config,
        {**TINY, "sliding_window": 7, "use_sliding_window": True, "max_window_layers": 2, "tie_word_embeddings": True},
    ),
    "qwen3": (Qwen3Config, {**TINY, "head_dim": 32, "rope_theta": 1000000.0, "tie_word_embeddings": True}),
    "smollm3": (SmolLM3Config, {**TINY, "no_rope_layers": [1, 0, 0, 1], "rope_theta": 5000000.0, "tie_word_embeddings": True}),
    "phi3": (
        Phi3Config,
        {
            **TINY,
            "partial_rotary_factor": 0.75,
            "original_max_position_embeddings": 32,
            "rope_scaling": LONGROPE,
            "tie_word_embeddings": True,
        },
    ),
    "llama_as_llama_3": (
        LlamaConfig,
        {**TINY, "rope_theta": 500000.0, "rope_scaling": {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 32, "rope_type": "llama3"}},
    ),
    "llama_under_yarn": (LlamaConfig, {**TINY, "rope_scaling": {"factor": 8.0, "original_max_position_embeddings": 32, "rope_type": "yarn"}}),
    "llama_with_biases": (LlamaConfig, {**TINY, "attention_bias": True, "mlp_bias": True}),
    # Qwen3.5: a linear attention in three layers of four, each keeping a state of what it has
    # read; an attention whose output goes under a gate, a quarter of a head turned, and every norm
    # adding one to its gain. Its layers in the order the family keeps them, the other way round,
    # and with as many key heads as value heads in its linear attention
    "qwen3_5": (Qwen3_5TextConfig, QWEN3_5),
    "qwen3_5_attention_first": (Qwen3_5TextConfig, {**QWEN3_5, "layer_types": ["full_attention"] + ["linear_attention"] * 3}),
    "qwen3_5_a_key_head_a_value_head": (Qwen3_5TextConfig, {**QWEN3_5, "linear_num_key_heads": 4}),
}


@dataclass(frozen=True)
class Tiny:
    """A tiny model of a family: its archive, its config, and the weights the Python decoders give it."""

    archive: Path
    config: PretrainedConfig
    state: dict[str, torch.Tensor]


def _encode(
    directory: Path,
    config: PretrainedConfig,
    *,
    rename: Callable[[str], str] | None = None,
    extra: dict[str, torch.Tensor] | None = None,
    make: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
    patch: dict | None = None,
    codec: CodecConfig | None = None,
) -> Tiny:
    """A checkpoint of random float16 weights as transformers writes one, with its tensors renamed,
    remade or added to as a real checkpoint might, and an archive of it. `patch` rewrites the
    config it is saved with, to make a checkpoint say what no family does, and `codec` is how the
    archive codes its pages where it is not the usual one."""
    torch.manual_seed(42)
    state = {name: tensor.half() for name, tensor in AutoModelForCausalLM.from_config(config).state_dict().items()}
    state = {rename(name) if rename else name: tensor for name, tensor in state.items()}
    state.update(extra or {})
    if make:
        state = make(state)
    return _archived(directory, config, state, patch=patch, codec=codec)


def _archived(
    directory: Path, config: PretrainedConfig, state: dict[str, torch.Tensor], *, patch: dict | None = None, codec: CodecConfig | None = None
) -> Tiny:
    """A checkpoint of tensors as transformers writes one, and an archive of it: the config as it is
    saved with, rewritten by `patch` to make a checkpoint say what no family does."""
    state = {name: tensor.contiguous() for name, tensor in state.items()}
    source = directory / "source"
    source.mkdir(parents=True)
    config.save_pretrained(source)
    if patch:
        (source / "config.json").write_text(json.dumps({**json.loads((source / "config.json").read_text()), **patch}))
    save_file(state, source / "model.safetensors")
    archive = directory / "tiny.waeq"
    encode_safetensors_model(
        source, archive, codec or CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=6, page_size=512), device="cpu"
    )
    decoded = {}
    with WaeqReader(archive) as reader:
        for name in reader.tensor_names:
            entry, k = reader.lookup_member(name)
            blob = reader.read_blob(entry)
            decoded[name] = decode_tensor(blob, dtype=torch.float16) if k is None else decode_trajectory_basis(blob, k).to(torch.float16)
    return Tiny(archive, type(config).from_pretrained(source), decoded)


# a mixture of experts: four of them, two for a token, of a narrower MLP than the dense layers'
MOE = {**TINY, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "head_dim": 32, "tie_word_embeddings": True}
GLM = {
    **MOE,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "first_k_dense_replace": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "n_group": 1,
    "topk_group": 1,
    "partial_rotary_factor": 0.5,
    "attention_bias": True,
}
MIXTURES: dict[str, tuple[type[PretrainedConfig], dict]] = {
    "qwen3_moe": (Qwen3MoeConfig, MOE),
    "qwen3_moe_dense_first": (Qwen3MoeConfig, {**MOE, "mlp_only_layers": [0]}),
    "qwen2_moe": (Qwen2MoeConfig, {**MOE, "shared_expert_intermediate_size": 16, "norm_topk_prob": False}),
    "qwen2_moe_dense_first": (Qwen2MoeConfig, {**MOE, "shared_expert_intermediate_size": 16, "norm_topk_prob": False, "mlp_only_layers": [1]}),
    "glm4_moe": (Glm4MoeConfig, GLM),
    "glm4_moe_in_groups": (Glm4MoeConfig, {**GLM, "n_group": 2, "topk_group": 1}),
    # Qwen3.5's mixture: the linear attention of the family around a softmax router and a shared
    # expert under a gate, Qwen2-MoE's way
    "qwen3_5_moe": (
        Qwen3_5MoeTextConfig,
        {
            **MOE,
            **{key: QWEN3_5[key] for key in ("partial_rotary_factor", "linear_conv_kernel_dim", "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads", "linear_num_value_heads", "layer_types")},
            "shared_expert_intermediate_size": 16,
        },
    ),
}

# Flint-1.1 as its config says it, in the small: a dense layer in the middle, full attention in
# two layers of four and a window in the others, with no rotation in the full ones, a sink a head
FLINT = {
    **{key: value for key, value in MOE.items() if key not in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "tie_word_embeddings")},
    "model_type": "flint",
    "architectures": ["FlintForCausalLM"],
    "head_dim": 32,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "mlp_only_layers": [1],
    "decoder_sparse_step": 1,
    "norm_topk_prob": True,
    "router_score_function": "sigmoid",
    "shared_expert_intermediate_size": 16,
    "sliding_window": 7,
    "use_sliding_window": True,
    "layer_types": ["sliding_attention", "full_attention", "full_attention", "sliding_attention"],
    "no_rope_layer_indices": [1, 2],
    "softmax_type": "learnable",
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
}


def _unstacked(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A checkpoint as Qwen3-MoE's and Flint's are kept: each expert's matrices on their own,
    where transformers stacks a layer's experts into two parameters. An archive stores what the
    checkpoint has."""
    kept = {}
    for name, tensor in state.items():
        # transformers names the two stacks without the `.weight` every other tensor has
        if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            at, kind = name.split(".mlp.experts.")[0], name.rsplit(".", 1)[-1]
            for expert in range(tensor.shape[0]):
                if kind == "gate_up_proj":
                    half = tensor.shape[1] // 2
                    kept[f"{at}.mlp.experts.{expert}.gate_proj.weight"] = tensor[expert, :half]
                    kept[f"{at}.mlp.experts.{expert}.up_proj.weight"] = tensor[expert, half:]
                else:
                    kept[f"{at}.mlp.experts.{expert}.down_proj.weight"] = tensor[expert]
        elif name.endswith(".mlp.gate.weight"):
            # a router with a margin between its experts, as a trained one has: the one transformers
            # initialises leaves them nearly tied, closer than the noise of float16 weights
            kept[name] = tensor * 8
        elif name.endswith(".mlp.gate.e_score_correction_bias"):
            kept[name] = (torch.randn_like(tensor) * 0.3).half()  # GLM chooses by a correction; zero, it never would
        else:
            kept[name] = tensor
    return kept


@pytest.fixture(scope="session")
def families(tmp_path_factory) -> dict[str, Tiny]:
    return {name: _encode(tmp_path_factory.mktemp(f"tiny_{name}"), cls(**raw)) for name, (cls, raw) in FAMILIES.items()}


@pytest.fixture(scope="session")
def glm_with_its_small_tensors_coded(tmp_path_factory) -> Tiny:
    """GLM's mixture where the archive codes its tensors of one dimension in pages too, as
    `waeq encode --quantize-1d` keeps them: every norm's gain, every bias, and the correction its
    router chooses by."""
    tiny = _encode(
        tmp_path_factory.mktemp("tiny_glm4_moe_coded"),
        Glm4MoeConfig(**GLM),
        make=_unstacked,
        codec=CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=6, page_size=512, keep_1d_fp16=False),
    )
    with WaeqReader(tiny.archive) as reader:
        for name in ("model.layers.0.input_layernorm.weight", "model.layers.1.mlp.gate.e_score_correction_bias", "model.layers.0.self_attn.q_proj.bias"):
            assert name in tiny.state and reader.lookup_member(name)[0].codec != "passthrough", name
    return tiny


@pytest.fixture(scope="session")
def mixtures(tmp_path_factory) -> dict[str, Tiny]:
    return {name: _encode(tmp_path_factory.mktemp(f"tiny_{name}"), cls(**raw), make=_unstacked) for name, (cls, raw) in MIXTURES.items()}


@pytest.fixture(scope="session")
def llama_under_another_tree(tmp_path_factory) -> Tiny:
    """A checkpoint that names its model under another tree, as a Qwen3.5 text checkpoint does,
    and that keeps a layer predicting a second token under a third, with an embedding of its own:
    none of that is where the model's layers are."""

    def zeros(*shape: int) -> torch.Tensor:
        return torch.zeros(*shape).half()

    return _encode(
        tmp_path_factory.mktemp("tiny_tree"),
        LlamaConfig(**FAMILIES["mistral"][1]),
        rename=lambda name: f"model.language_model.{name[6:]}" if name.startswith("model.") else name,
        extra={
            "model.mtp.layers.0.self_attn.o_proj.weight": zeros(64, 64),
            "model.mtp.layers.0.mlp.down_proj.weight": zeros(64, 128),
            "model.mtp.norm.weight": zeros(64),
            "model.mtp.embed_tokens.weight": zeros(128, 64),
        },
    )


# a token; a row short of a chunk; a chunk and one row; a training length and one past it; two chunks
PROMPTS = [[1], [2, 3], [1, 5, 7, 8, 9, 3, 12], [3] * 17, list(range(20, 52)), [4] * 33, (list(range(4, 30)) * 2)[:50]]
NEW_TOKENS = 12


def _fused(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The queries, keys and values of a layer in one matrix, and its gate and up in one: as
    Phi-3's checkpoint keeps them, here over a model that normalises what it fuses."""
    fused = {}
    for name, tensor in state.items():
        parts = {"q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj", "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}
        piece = name.rsplit(".", 2)[-2] if name.rsplit(".", 2)[-2] in parts else None
        if piece is None:
            fused[name] = tensor
            continue
        whole = name.replace(piece, parts[piece])
        if whole not in fused:
            order = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}[parts[piece]]
            at = name.rsplit(".", 2)[0]
            fused[whole] = torch.cat([state[f"{at}.{part}.weight"] for part in order], dim=0)
    return fused


def _built(config: PretrainedConfig):
    """A model of a config: the causal LM transformers gives it, or, where a vision tower stands
    before one, the family's own class."""
    if isinstance(config, Qwen3_5Config):
        return Qwen3_5ForConditionalGeneration(config)
    return AutoModelForCausalLM.from_config(config)


def _reference(tiny: Tiny) -> tuple[list[np.ndarray], list[list[int]]]:
    """torch in float32 with the archive's weights: the logits of every prompt, and what follows it."""
    net = _built(tiny.config).float()
    # torch names a model's tensors by its own tree, whatever tree the checkpoint keeps them
    # under, and keeps apart what the checkpoint fuses. Where a vision tower stands before the
    # text, torch's tree is the checkpoint's
    towered = isinstance(tiny.config, Qwen3_5Config)
    kept = net.state_dict()
    state = {}
    apart: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    for name, tensor in tiny.state.items():
        if name.startswith("model.visual."):
            continue  # the tower, which nothing here asks of
        if not towered:
            name = name.replace("model.language_model.", "model.")
        found = re.fullmatch(r"(?P<at>.+\.mlp\.experts)\.(?P<expert>\d+)\.(?P<part>gate|up|down)_proj\.weight", name)
        if found and f"{found['at']}.gate_up_proj" in kept and name not in kept:
            apart.setdefault(found["at"], {}).setdefault(int(found["expert"]), {})[found["part"]] = tensor
        elif name not in kept and name.rsplit(".", 2)[-2] in ("qkv_proj", "gate_up_proj"):
            at, piece = name.rsplit(".", 2)[0], name.rsplit(".", 2)[-2]
            order = ["q_proj", "k_proj", "v_proj"] if piece == "qkv_proj" else ["gate_proj", "up_proj"]
            state.update({f"{at}.{part}.weight": rows for part, rows in zip(order, tensor.split([kept[f"{at}.{part}.weight"].shape[0] for part in order]))})
        else:
            state[name] = tensor
    for at, experts in apart.items():
        order = sorted(experts)
        state[f"{at}.gate_up_proj"] = torch.stack([torch.cat((experts[e]["gate"], experts[e]["up"])) for e in order])
        state[f"{at}.down_proj"] = torch.stack([experts[e]["down"] for e in order])
    net.load_state_dict(state, strict=False)
    net.eval()
    # random weights end a generation at the first token: both run the twelve tokens asked for
    net.generation_config.eos_token_id = None
    with torch.no_grad():
        logits = [net(torch.tensor([prompt])).logits[0].numpy() for prompt in PROMPTS]
        greedy = [
            net.generate(torch.tensor([prompt]), max_new_tokens=NEW_TOKENS, do_sample=False)[0].tolist()[len(prompt) :]
            for prompt in PROMPTS
        ]
    return logits, greedy


@pytest.fixture(scope="session")
def qwen3_fused(tmp_path_factory) -> Tiny:
    """A Qwen3 with its matrices fused as Phi-3's are, which is a family none of transformers' own
    is: the queries and keys are normalised after the fused matrix has been cut into its three."""
    return _encode(tmp_path_factory.mktemp("tiny_qwen3_fused"), Qwen3Config(**FAMILIES["qwen3"][1]), make=_fused)


@pytest.fixture(scope="session")
def qwen3_5_under_a_vision_tower(tmp_path_factory) -> Tiny:
    """A Qwen3.5 as its released checkpoints are kept: a text under a vision tower, which
    transformers builds as one model and names `model.language_model...`, with the text's
    hyperparameters under `text_config` and none of them at the top."""
    config = Qwen3_5Config(text_config=QWEN3_5, vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64})
    torch.manual_seed(42)
    state = {name: tensor.half() for name, tensor in Qwen3_5ForConditionalGeneration(config).state_dict().items()}
    return _archived(tmp_path_factory.mktemp("tiny_qwen3_5_vision"), config, state)


@pytest.fixture(scope="session")
def references(families, mixtures, llama_under_another_tree, qwen3_fused, qwen3_5_under_a_vision_tower) -> dict[str, tuple[list[np.ndarray], list[list[int]]]]:
    every = {
        **families,
        **mixtures,
        "llama_under_another_tree": llama_under_another_tree,
        "qwen3_fused": qwen3_fused,
        "qwen3_5_under_a_vision_tower": qwen3_5_under_a_vision_tower,
    }
    return {name: _reference(tiny) for name, tiny in every.items()}


@pytest.fixture(scope="session")
def flint(tmp_path_factory) -> Tiny:
    """Flint as a checkpoint of random weights, under the names its own keeps, with the config
    of the model it is a twin of: transformers 5.15 has no class to build it from."""
    torch.manual_seed(5)
    hidden, head, heads, kv, layers = FLINT["hidden_size"], FLINT["head_dim"], FLINT["num_attention_heads"], FLINT["num_key_value_heads"], FLINT["num_hidden_layers"]

    def rows(out: int, inputs: int) -> torch.Tensor:
        return (torch.randn(out, inputs) / inputs**0.5).half()

    state = {"model.embed_tokens.weight": (torch.randn(FLINT["vocab_size"], hidden) * 0.02).half()}
    state["model.norm.weight"], state["lm_head.weight"] = torch.ones(hidden).half(), rows(FLINT["vocab_size"], hidden)
    for layer in range(layers):
        at = f"model.layers.{layer}"
        state[f"{at}.input_layernorm.weight"], state[f"{at}.post_attention_layernorm.weight"] = torch.ones(hidden).half(), torch.ones(hidden).half()
        for part, out in (("q", heads * head), ("k", kv * head), ("v", kv * head)):
            state[f"{at}.self_attn.{part}_proj.weight"] = rows(out, hidden)
        state[f"{at}.self_attn.o_proj.weight"] = rows(hidden, heads * head)
        state[f"{at}.self_attn.q_norm.weight"], state[f"{at}.self_attn.k_norm.weight"] = torch.ones(head).half(), torch.ones(head).half()
        state[f"{at}.self_attn.softmax_offset"] = torch.randn(heads).half()
        if layer in FLINT["mlp_only_layers"]:
            for part, out in (("gate", FLINT["intermediate_size"]), ("up", FLINT["intermediate_size"]), ("down", hidden)):
                state[f"{at}.mlp.{part}_proj.weight"] = rows(out, FLINT["intermediate_size"] if part == "down" else hidden)
        else:
            state[f"{at}.mlp.gate.weight"] = rows(FLINT["num_experts"], hidden)
            for expert in range(FLINT["num_experts"]):
                for part, out in (("gate", FLINT["moe_intermediate_size"]), ("up", FLINT["moe_intermediate_size"]), ("down", hidden)):
                    state[f"{at}.mlp.experts.{expert}.{part}_proj.weight"] = rows(out, FLINT["moe_intermediate_size"] if part == "down" else hidden)
            for part, out in (("gate", FLINT["shared_expert_intermediate_size"]), ("up", FLINT["shared_expert_intermediate_size"]), ("down", hidden)):
                state[f"{at}.mlp.shared_expert.{part}_proj.weight"] = rows(out, FLINT["shared_expert_intermediate_size"] if part == "down" else hidden)
    directory = tmp_path_factory.mktemp("tiny_flint")
    source = directory / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(FLINT))
    save_file(state, source / "model.safetensors")
    archive = directory / "tiny.waeq"
    encode_safetensors_model(source, archive, CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=6, page_size=512), device="cpu")
    decoded = {}
    with WaeqReader(archive) as reader:
        for name in reader.tensor_names:
            entry, k = reader.lookup_member(name)
            blob = reader.read_blob(entry)
            decoded[name] = decode_tensor(blob, dtype=torch.float16) if k is None else decode_trajectory_basis(blob, k).to(torch.float16)
    return Tiny(archive, FLINT, decoded)


def _flint(state: dict[str, torch.Tensor], config: dict, ids: list[int]) -> np.ndarray:
    """The logits Flint's modelling file gives, said in torch: its query and key norms, a
    rotation on its sliding layers alone, a sink a head in the softmax, a sigmoid router whose
    chosen scores are shared out, a shared expert, and the rest as Llama has it."""
    w = {name: tensor.float() for name, tensor in state.items()}
    eps, head, heads, kv = config["rms_norm_eps"], config["head_dim"], config["num_attention_heads"], config["num_key_value_heads"]

    def rms(x: torch.Tensor, gain: str) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w[gain]

    def mlp(x: torch.Tensor, at: str) -> torch.Tensor:
        return (torch.nn.functional.silu(x @ w[f"{at}.gate_proj.weight"].T) * (x @ w[f"{at}.up_proj.weight"].T)) @ w[f"{at}.down_proj.weight"].T

    length = len(ids)
    place = torch.arange(length)
    x = w["model.embed_tokens.weight"][torch.tensor(ids)]
    frequency = place.to(torch.float32)[:, None] / (config["rope_theta"] ** (torch.arange(0, head, 2, dtype=torch.float32) / head))
    angles = torch.cat((frequency, frequency), -1)[:, None]  # a token's, over every head: [tokens, 1, head]
    for layer in range(config["num_hidden_layers"]):
        at = f"model.layers.{layer}"
        h = rms(x, f"{at}.input_layernorm.weight")
        q = rms((h @ w[f"{at}.self_attn.q_proj.weight"].T).view(length, heads, head), f"{at}.self_attn.q_norm.weight")
        k = rms((h @ w[f"{at}.self_attn.k_proj.weight"].T).view(length, kv, head), f"{at}.self_attn.k_norm.weight")
        v = (h @ w[f"{at}.self_attn.v_proj.weight"].T).view(length, kv, head)
        sliding = config["layer_types"][layer] == "sliding_attention"
        if sliding:
            half = head // 2

            def turned(t: torch.Tensor) -> torch.Tensor:
                first, second = t[..., :half], t[..., half:]
                cos, sin = angles.cos(), angles.sin()
                return torch.cat((first * cos[..., :half] - second * sin[..., half:], second * cos[..., half:] + first * sin[..., :half]), -1)

            q, k = turned(q), turned(k)
        k, v = k.repeat_interleave(heads // kv, 1), v.repeat_interleave(heads // kv, 1)
        scores = torch.einsum("thd,shd->hts", q, k) * head**-0.5
        allowed = place[None, :] <= place[:, None]
        if sliding:
            allowed &= place[None, :] > place[:, None] - config["sliding_window"]
        scores = scores.masked_fill(~allowed[None], float("-inf"))
        sinks = w[f"{at}.self_attn.softmax_offset"].view(heads, 1, 1).expand(heads, length, 1)
        shares = torch.softmax(torch.cat((scores, sinks), -1), -1)[..., :-1]
        x = x + torch.einsum("hts,shd->thd", shares, v).reshape(length, -1) @ w[f"{at}.self_attn.o_proj.weight"].T
        h = rms(x, f"{at}.post_attention_layernorm.weight")
        if layer in config["mlp_only_layers"]:
            y = mlp(h, f"{at}.mlp")
        else:
            score = torch.sigmoid(h @ w[f"{at}.mlp.gate.weight"].T)
            best = score.topk(config["num_experts_per_tok"], -1)
            under = best.values / best.values.sum(-1, keepdim=True)
            y = torch.zeros_like(h)
            for token in range(length):  # each token its own experts, as the modelling file has it
                y[token] = sum(under[token, j] * mlp(h[token], f"{at}.mlp.experts.{expert}") for j, expert in enumerate(best.indices[token])) + mlp(h[token], f"{at}.mlp.shared_expert")
        x = x + y
    return (rms(x, "model.norm.weight") @ w["lm_head.weight"].T).numpy()


def _flint_follows(state: dict[str, torch.Tensor], config: dict, ids: list[int], count: int) -> list[int]:
    out = list(ids)
    for _ in range(count):
        out.append(int(_flint(state, config, out)[-1].argmax()))
    return out[len(ids) :]


RESIDENCIES = ["weights", "equations", "pages"]
# a mixture is held in float16 or as pages, or read from the archive as a step goes: under
# `equations` every expert would be evaluated
MIXTURE_RESIDENCIES = ["weights", "pages", "stream"]


@requires_vulkan
@pytest.mark.parametrize("residency", RESIDENCIES)
@pytest.mark.parametrize("name", list(FAMILIES))
def test_a_family_is_torch_with_its_decoded_weights(device, families, references, name: str, residency: str):
    tiny = families[name]
    logits, greedy = references[name]
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency=residency) as lm:
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5, err_msg=f"{name}: a prompt of {len(prompt)}")
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"{name}: a prompt of {len(prompt)}"


@requires_vulkan
@pytest.mark.parametrize("residency", RESIDENCIES)
def test_fused_matrices_are_cut_and_what_they_hold_is_normalised(device, qwen3_fused, references, residency):
    """A family that fuses its query, key and value matrix and normalises the first two of them."""
    tiny = qwen3_fused
    with WaeqReader(tiny.archive) as reader:
        assert "model.layers.0.self_attn.qkv_proj.weight" in reader.tensor_names
        assert "model.layers.0.self_attn.q_norm.weight" in reader.tensor_names
    logits, greedy = references["qwen3_fused"]
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency=residency) as lm:
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5, err_msg=f"a prompt of {len(prompt)}")
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"a prompt of {len(prompt)}"


@requires_vulkan
def test_a_checkpoint_that_names_its_layers_under_another_tree_runs(device, llama_under_another_tree, references):
    tiny = llama_under_another_tree
    logits, _ = references["llama_under_another_tree"]
    with WaeqReader(tiny.archive) as reader:
        assert "model.language_model.layers.0.self_attn.o_proj.weight" in reader.tensor_names
        assert "model.mtp.layers.0.self_attn.o_proj.weight" in reader.tensor_names
        shape = read_shape(reader)
    assert shape.layers == 4, "the layer that predicts a second token is not one of the model's"
    with ShaderCausalLM.from_waeq(tiny.archive, device=device) as lm:
        for prompt, want in zip(PROMPTS, logits):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5)


def test_what_a_layer_is_is_read_from_the_config(families):
    """The plan of a model, before any device: how each layer attends, and where it turns."""
    with WaeqReader(families["qwen2_behind_a_window"].archive) as reader:
        plan = read_shape(reader).plan
    assert [layer.attention for layer in plan] == ["full_attention", "full_attention", "sliding_attention", "sliding_attention"]
    assert [layer.window for layer in plan] == [0, 0, 7, 7]
    with WaeqReader(families["smollm3"].archive) as reader:
        shape = read_shape(reader)
    assert [layer.rope for layer in shape.plan] == [0, -1, -1, 0] and len(shape.ropes) == 1
    with WaeqReader(families["phi3"].archive) as reader:
        shape = read_shape(reader)
    assert (shape.fused, shape.fused_feed, shape.qk_norm) == (True, True, False)
    assert shape.ropes[0].width == 12 and shape.ropes[0].has_long and shape.ropes[0].original == 32
    with WaeqReader(families["qwen3"].archive) as reader:
        shape = read_shape(reader)
    assert (shape.fused, shape.fused_feed, shape.qk_norm) == (False, False, True)
    assert (shape.head_dim, shape.q_width, shape.hidden) == (32, 128, 64)
    # Qwen3.5: which layers keep a linear attention and turn nothing, a quarter of a head turned in
    # the other, the gate beside the queries making the query matrix twice their width, and what
    # its linear attention is, read from the tensors and the config
    with WaeqReader(families["qwen3_5"].archive) as reader:
        shape = read_shape(reader)
    assert [layer.attention for layer in shape.plan] == ["linear_attention"] * 3 + ["full_attention"]
    assert [layer.rope for layer in shape.plan] == [-1, -1, -1, 0] and len(shape.ropes) == 1
    assert (shape.gated, shape.plus_one, shape.q_width, shape.head_dim, shape.ropes[0].width) == (True, True, 128, 32, 8)
    assert shape.delta == Delta(key_heads=2, key_dim=16, value_heads=4, value_dim=16, kernel=4)
    with WaeqReader(families["qwen3_5_a_key_head_a_value_head"].archive) as reader:
        assert read_shape(reader).delta.key_heads == 4
    with WaeqReader(families["mistral"].archive) as reader:
        plain = read_shape(reader)
    assert (plain.gated, plain.plus_one, plain.delta) == (False, False, None)


def test_a_phi_checkpoint_fuses_its_projections(families):
    """Phi keeps one matrix for the queries, keys and values and one for the gate and the up, which
    is what the runtime reads: the family's own module, so the names are not guessed."""
    net = Phi3ForCausalLM(families["phi3"].config)
    names = set(net.state_dict())
    assert {"model.layers.0.self_attn.qkv_proj.weight", "model.layers.0.mlp.gate_up_proj.weight"} <= names
    assert "model.layers.0.self_attn.q_proj.weight" not in names


@requires_vulkan
@pytest.mark.parametrize("residency", MIXTURE_RESIDENCIES)
@pytest.mark.parametrize("name", list(MIXTURES))
def test_a_mixture_of_experts_is_torch_with_its_decoded_weights(device, mixtures, references, name: str, residency: str):
    """A layer that routes each token among experts: Qwen2's, with a shared expert under a gate;
    Qwen3's, with its queries and keys normalised; GLM's, with a sigmoid router, a scale, a
    half-turned head and a dense layer first, its experts in one group or two. A dense layer among
    them where the family keeps one. Held in float16 weights, or as pages, where a slot reads the
    pages of the expert it chose and no other."""
    tiny = mixtures[name]
    logits, greedy = references[name]
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency=residency) as lm:
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5, err_msg=f"{name}: a prompt of {len(prompt)}")
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"{name}: a prompt of {len(prompt)}"


@requires_vulkan
@pytest.mark.parametrize("residency", MIXTURE_RESIDENCIES)
def test_small_tensors_coded_in_pages_are_read_as_the_float16_they_are_expanded_to(device, glm_with_its_small_tensors_coded, residency: str):
    """Only a matrix is read from its pages. A norm's gain, a bias and a router's correction are
    read as float16 wherever they are read, the last coming back off the device to be held in
    float: where an archive codes them in pages they are expanded all the same, under `pages` as
    under `weights`, and the experts a token goes to are torch's."""
    tiny = glm_with_its_small_tensors_coded
    logits, greedy = _reference(tiny)
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency=residency) as lm:
        for name, tensor in lm._tensors.items():
            # under pages and stream a matrix and only a matrix is read from its pages; under the others none is
            assert (tensor.pages is not None) == (residency != "weights" and read_as_pages(name, tensor.data)), name
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5, err_msg=f"glm4_moe, its small tensors coded: a prompt of {len(prompt)}")
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"glm4_moe, its small tensors coded: a prompt of {len(prompt)}"


@requires_vulkan
@pytest.mark.parametrize("residency", MIXTURE_RESIDENCIES)
def test_flint_s_layers_are_as_its_modelling_file_says(device, flint, residency: str):
    """A twin of Flint-1.1: a sigmoid router whose chosen scores are shared out, a shared expert,
    a dense layer among the mixtures, a window on some layers and no rotation on the others, and a
    learned logit a head in the softmax. Held to a reference written from its modelling file in
    transformers 5.25, since the 5.15 installed here has no Flint to run."""
    logits = [_flint(flint.state, flint.config, prompt) for prompt in PROMPTS]
    greedy = [_flint_follows(flint.state, flint.config, prompt, NEW_TOKENS) for prompt in PROMPTS]
    with WaeqReader(flint.archive) as reader:
        assert read_shape(reader).experts[1] is None and all(e is not None for e in read_shape(reader).experts[2:])
    with ShaderCausalLM.from_waeq(flint.archive, device=device, residency=residency) as lm:
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5, err_msg=f"flint: a prompt of {len(prompt)}")
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"flint: a prompt of {len(prompt)}"


@requires_vulkan
def test_a_mixture_is_never_held_under_equations(device, mixtures):
    """Under `equations` every expert of a layer would be evaluated at every token, where a token
    goes to a few of them: that is refused. Under `pages` nothing is evaluated, and what a token
    reads is the pages of the experts it chose."""
    with pytest.raises(NotImplementedError, match="float16 weights or as pages"):
        ShaderCausalLM.from_waeq(mixtures["qwen3_moe"].archive, device=device, residency="equations")
    with ShaderCausalLM.from_waeq(mixtures["qwen3_moe"].archive, device=device, residency="pages") as lm:
        assert all(held is None and pages is not None for held, pages in zip(lm._expert_weights, lm._expert_pages) if pages is not None or held is not None)


def test_what_a_layer_s_experts_are_is_read(tmp_path_factory, families, mixtures):
    """From the archive and the config, before any device: how many, how a token is routed, and
    what stands beside them."""
    with WaeqReader(mixtures["qwen2_moe"].archive) as reader:
        shape = read_shape(reader)
    qwen2 = Experts(count=4, taken=2, intermediate=32, sigmoid=False, normalise=False, epsilon=False, scale=1.0, groups=1, keep=1, shared=16, gated=True)
    assert shape.experts == (qwen2,) * 4 and shape.intermediate == 0  # no dense layer: every MLP is a mixture's
    with WaeqReader(mixtures["glm4_moe"].archive) as reader:
        shape = read_shape(reader)
    glm = shape.experts[1]
    # transformers gives GLM's shared expert the width of one expert for each shared expert: what
    # the checkpoint keeps is what is read, whichever way a version sizes it
    kept = mixtures["glm4_moe"].state["model.layers.1.mlp.shared_experts.gate_proj.weight"].shape[0]
    assert shape.experts[0] is None and (glm.count, glm.taken, glm.intermediate, glm.shared, glm.gated) == (4, 2, 32, kept, False)
    assert kept == 32 and glm.sigmoid and glm.normalise and glm.epsilon and glm.scale == 2.5 and (glm.groups, glm.keep) == (1, 1)
    with WaeqReader(mixtures["glm4_moe_in_groups"].archive) as reader:
        groups = read_shape(reader).experts[1]
    assert (groups.groups, groups.keep) == (2, 1)
    with WaeqReader(mixtures["qwen3_moe_dense_first"].archive) as reader:
        dense_first = read_shape(reader).experts
    assert dense_first[0] is None and all(e is not None for e in dense_first[1:])
    with WaeqReader(families["mistral"].archive) as reader:
        assert read_shape(reader).experts == (None,) * 4


def test_a_router_the_shaders_do_not_know_is_refused(tmp_path_factory):
    """A checkpoint whose experts are named as Qwen's but whose config says a family the shaders
    have no router for: refused from its config, before a device is touched."""
    unknown = _encode(tmp_path_factory.mktemp("tiny_unknown_router"), Qwen3MoeConfig(**MOE), make=_unstacked, patch={"model_type": "llama"})
    with WaeqReader(unknown.archive) as reader, pytest.raises(NotImplementedError, match="routers of Qwen2, Qwen3, Qwen3.5's, GLM and Flint"):
        read_shape(reader)


@requires_vulkan
@pytest.mark.parametrize("residency", RESIDENCIES)
def test_a_qwen3_5_under_a_vision_tower_runs_its_text(device, qwen3_5_under_a_vision_tower, references, residency: str):
    """The checkpoint a released Qwen3.5 is: its text under a vision tower, named
    `model.language_model...`, its hyperparameters under `text_config` and none at the top. The
    tower is left where it lies, and the text is torch's, as the text-only checkpoint's is."""
    tiny = qwen3_5_under_a_vision_tower
    with WaeqReader(tiny.archive) as reader:
        assert "model.language_model.layers.0.linear_attn.A_log" in reader.tensor_names and "model.visual.blocks.0.attn.qkv.weight" in reader.tensor_names
        assert reader.manifest.model_config["model_type"] == "qwen3_5" and "head_dim" not in reader.manifest.model_config
        shape = read_shape(reader)
    assert [layer.attention for layer in shape.plan] == ["linear_attention"] * 3 + ["full_attention"] and shape.ropes[0].width == 8
    logits, greedy = references["qwen3_5_under_a_vision_tower"]
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency=residency) as lm:
        for prompt, want, tokens in zip(PROMPTS, logits, greedy):
            np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5, err_msg=f"qwen3_5 under a vision tower: a prompt of {len(prompt)}")
            assert lm.generate(prompt, NEW_TOKENS)[len(prompt) :] == tokens, f"a prompt of {len(prompt)}"


def test_what_the_shaders_do_not_run_of_qwen3_5_is_refused(tmp_path_factory):
    """Before a device is touched: a linear attention whose convolution keeps a bias, which the
    kernels do not read; and a model whose every layer is a linear attention, where no attention
    over a cache says how long the sequence is."""
    config = Qwen3_5TextConfig(**QWEN3_5)
    conv_dim = 2 * QWEN3_5["linear_num_key_heads"] * QWEN3_5["linear_key_head_dim"] + QWEN3_5["linear_num_value_heads"] * QWEN3_5["linear_value_head_dim"]
    biased = _encode(
        tmp_path_factory.mktemp("tiny_qwen3_5_conv_bias"),
        config,
        extra={f"model.layers.{layer}.linear_attn.conv1d.bias": torch.zeros(conv_dim).half() for layer in range(3)},
    )
    with WaeqReader(biased.archive) as reader, pytest.raises(NotImplementedError, match="convolution without a bias"):
        read_shape(reader)
    linear = _encode(tmp_path_factory.mktemp("tiny_qwen3_5_all_linear"), Qwen3_5TextConfig(**{**QWEN3_5, "layer_types": ["linear_attention"] * 4}))
    with WaeqReader(linear.archive) as reader, pytest.raises(NotImplementedError, match="every layer is a linear attention"):
        read_shape(reader)


def test_the_experts_a_step_s_rows_chose_are_read_once_each_in_order():
    """Under `stream`, what a cut reads: every pick once, in the order of the first row that chose
    it, and nothing outside the layer's experts."""
    assert chosen_experts(np.array([[3, 1, 3], [1, 0, 3]]), 4) == [3, 1, 0]
    assert chosen_experts(np.array([[2], [2], [2]]), 4) == [2]
    assert chosen_experts(np.empty((0, 2), np.uint32), 4) == []
    with pytest.raises(ValueError, match="chose expert 4 of the layer's 4"):
        chosen_experts(np.array([[4, 0]]), 4)
    with pytest.raises(ValueError, match="chose expert -1 of"):
        chosen_experts(np.array([[-1, 0]]), 4)


def test_what_a_layer_keeps_of_its_experts_from_step_to_step():
    """`Kept.plan`: an expert the layer keeps is read by nothing; one it does not keep is read into
    a kept room, a free one first and then that of the least recently chosen expert the cut does not
    hold itself; a cut that chooses more than half the layer's rooms could spare keeps what the
    layer has and puts nothing out, and every expert it chose goes to a room of the step's own.
    A layer's kept experts are its own."""
    kept = Kept([1, 2], size=4)
    # two read into free rooms, in the order of the cut
    assert kept.plan(1, [3, 1], rooms=6) == [Room(3, 0, True, True), Room(1, 1, True, True)]
    assert kept.held[1] == [3, 1] and kept.slots[1] == [3, 1, None, None]
    # both kept: read by nothing, and now the more recently chosen
    assert kept.plan(1, [1, 3], rooms=6) == [Room(1, 1, True, False), Room(3, 0, True, False)]
    assert kept.held[1] == [1, 3]
    # three chosen that are not kept, more than the layer could spare: rooms of the step's own, and nothing put out
    assert kept.plan(1, [0, 2, 5], rooms=6) == [Room(0, 0, False, True), Room(2, 1, False, True), Room(5, 2, False, True)]
    assert kept.held[1] == [1, 3] and kept.slots[1] == [3, 1, None, None]
    # the last free rooms
    assert kept.plan(1, [0], rooms=6) == [Room(0, 2, True, True)]
    assert kept.plan(1, [7], rooms=6) == [Room(7, 3, True, True)]
    assert kept.held[1] == [1, 3, 0, 7] and kept.slots[1] == [3, 1, 0, 7]
    # the layer is full: the one chosen first of those the cut does not hold, 1, gives up its room
    assert kept.plan(1, [7, 9], rooms=6) == [Room(7, 3, True, False), Room(9, 1, True, True)]
    assert kept.held[1] == [3, 0, 7, 9] and kept.slots[1] == [3, 9, 0, 7]
    # every kept room held by an expert of the cut: the one more goes to a room of the step's own
    assert kept.plan(1, [9, 0, 7, 3, 5], rooms=6) == [
        Room(9, 1, True, False), Room(0, 2, True, False), Room(7, 3, True, False), Room(3, 0, True, False), Room(5, 0, False, True)
    ]
    assert kept.held[1] == [9, 0, 7, 3] and kept.slots[1] == [3, 9, 0, 7]
    # another layer keeps its own
    assert kept.plan(2, [8], rooms=6) == [Room(8, 0, True, True)] and kept.held[1] == [9, 0, 7, 3] and kept.slots[2] == [8, None, None, None]
    with pytest.raises(ValueError, match="keep 0 experts"):
        Kept([1], size=0)


def test_the_reads_of_a_cut_are_spread_over_the_workers():
    """`spread`: a cut whose reads are fewer than the pool's workers has each read cut into its
    share of pieces, the pieces of a read tiling it, in the room as in the archive; a read whose
    pieces would fall under the least is left whole and its spare workers go to a read that has
    room for them; reads as many as the workers, or one worker, are as they were."""
    MIB = 1 << 20
    expert = (10 << 30, 8 * MIB, 100 << 30)  # an expert's read: where it begins, its bytes, its room

    def tiled(pieces: list[tuple[int, int, int]], read: tuple[int, int, int]) -> bool:
        """Whether `pieces` are `read`, cut: the same bytes, side by side, nothing twice."""
        first, size, at = read
        here = 0
        for begin, long, room in pieces:
            if begin != first + here or room != at + here or not 0 < long <= size - here:
                return False
            here += long
        return here == size

    def of(pieces: list[tuple[int, int, int]], read: tuple[int, int, int]) -> list[tuple[int, int, int]]:
        """The pieces of `pieces` that lie in `read`."""
        first, size, _ = read
        return [piece for piece in pieces if first <= piece[0] < first + size]

    # one read, eight workers: eight pieces, a megabyte a piece
    pieces = spread([expert], 8)
    assert len(pieces) == 8 and tiled(pieces, expert)
    assert [piece[1] for piece in pieces] == [MIB] * 8
    # four reads, eight workers: a piece a half, and each read's pieces together in its room
    reads = [(at, 8 * MIB, room) for at, room in ((10 << 30, 100 << 30), (20 << 30, 200 << 30), (30 << 30, 300 << 30), (40 << 30, 400 << 30), (50 << 30, 500 << 30), (60 << 30, 600 << 30), (70 << 30, 700 << 30), (80 << 30, 800 << 30))]
    pieces = spread(reads[:4], 8)
    assert len(pieces) == 8 and all(tiled(of(pieces, read), read) for read in reads[:4])
    # seven reads, eight workers: the first read a piece the more, four megabytes each of it
    pieces = spread(reads[:7], 8)
    assert len(pieces) == 8 and sum(tiled(of(pieces, read), read) for read in reads[:7]) == 7
    assert sum(piece[1] == 4 * MIB for piece in pieces) == 2
    # reads as many as the workers, or the more, or one worker, or none at all: as they were
    assert spread(reads, 8) == reads
    assert spread(reads + reads[:2], 8) == reads + reads[:2]
    assert spread([expert], 1) == [expert]
    assert spread([], 8) == []
    # a read under the least a piece has: whole, whatever the workers, beside the big one's seven
    small = (50 << 30, MIB // 2, 500 << 30)
    assert spread([small, expert], 8) == [small, *spread([expert], 7)]
    # the spare workers of the small read go to the big one: five pieces of it, the small one whole
    pieces = spread([expert, small], 6)
    assert len(pieces) == 6 and tiled(of(pieces, expert), expert) and of(pieces, small) == [small]


def test_a_tensor_s_page_data_moves_by_one_step():
    """`placed` moves every array of a tensor by the same bytes and leaves the rest of its page data."""
    data = PageData("spline_quantile", (8, 8), {"bits": 4}, {"x_knots": 1000, "packed_idx": 1100, "y_knots": 1200}, None, {"packed_idx": 256}, {"packed_idx": (256,)}, "a")
    moved = placed(data, -1000)
    assert moved.arrays == {"x_knots": 0, "packed_idx": 100, "y_knots": 200}
    assert (moved.sizes, moved.shapes, moved.meta, moved.name, moved.shape) == (data.sizes, data.shapes, data.meta, data.name, data.shape)


@pytest.fixture(scope="session")
def glm4_moe_tensor_an_entry(tmp_path_factory) -> Tiny:
    """The same mixture where the archive keeps a tensor an entry, as `waeq encode` does without the
    trajectory codec: an expert's three matrices lie together in it."""
    return _encode(
        tmp_path_factory.mktemp("tiny_glm4_moe_alone"), Glm4MoeConfig(**GLM), make=_unstacked,
        codec=CodecConfig(codec="spline_quantile", bits=6, page_size=512),
    )


@requires_vulkan
@pytest.mark.parametrize("name, reads_an_expert", [("glm4_moe", 3), ("glm4_moe_tensor_an_entry", 1)])
def test_under_stream_the_device_holds_no_expert_and_a_step_reads_what_its_rows_chose(device, mixtures, glm4_moe_tensor_an_entry, monkeypatch, name, reads_an_expert):
    """A mixture under `stream`: nothing of the experts is held, the payload on the device is the
    archive's without them, and there is a room for every pick a chunk's rows could make. A cut
    reads the experts its rows chose: a token's its `taken`, a chunk's as many as its rows chose
    between them; each matrix a read where the archive keeps them apart, as a trajectory does, and
    one for the three where they lie together. The logits are torch's, as under the others."""
    import waeq.shader.model as module

    tiny = mixtures[name] if name in mixtures else glm4_moe_tensor_an_entry
    logits, _ = _reference(tiny)
    prompt, want = PROMPTS[2], logits[2]  # seven rows, one chunk
    with WaeqReader(tiny.archive) as reader:
        whole = reader.manifest.payload_bytes
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency="stream") as lm:
        assert lm._staged is not None and lm.payload.size < whole
        assert all(held is None and pages is None for held, pages in zip(lm._expert_weights, lm._expert_pages))
        e = lm.shape.experts[1]
        _, where, room = lm._expert_layout(1, 0)
        assert (lm._rooms, lm._room_bytes) == (ROWS * e.taken, room) and set(where) == {"gate", "up", "down"}
        cuts: list[tuple[int, int]] = []  # a cut: the rows that chose, and the experts read
        reads: list[int] = []  # the reads of the archive since, a matrix each
        chosen, into, span_of = module.chosen_experts, module.read_into, WaeqReader.read_span

        def recording(picks, count):
            experts = chosen(picks, count)
            cuts.append((len(picks), len(experts)))
            return experts

        def read(target, fd, offset):
            reads.append(offset)
            return into(target, fd, offset)

        def reading(self, first, size):
            reads.append(first)
            return span_of(self, first, size)

        monkeypatch.setattr(module, "chosen_experts", recording)
        monkeypatch.setattr(module, "read_into", read)
        monkeypatch.setattr(WaeqReader, "read_span", reading)
        np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5)
        assert len(cuts) == 3 and all(rows == len(prompt) and 1 <= n <= min(rows * e.taken, e.count) for rows, n in cuts)  # the three layers with experts, a cut each
        lm.generate([2, 3], 4)
        assert cuts[3:] == [(1, e.taken)] * 15  # the last prompt token's chunk, then four steps; a row's taken, each
        assert len(reads) == reads_an_expert * sum(n for _, n in cuts)


@requires_vulkan
@pytest.mark.parametrize("name, reads_an_expert", [("glm4_moe", 3), ("glm4_moe_tensor_an_entry", 1)])
def test_under_stream_a_layer_keeps_the_experts_it_chose_before_and_reads_them_by_nothing(device, mixtures, glm4_moe_tensor_an_entry, monkeypatch, name, reads_an_expert):
    """Under `stream` with `kept`: a cut reads the experts its rows chose that the layer does not
    keep, into a kept room; one it keeps costs no read. What the steps read is what their plans
    say, an expert at most once while the layer keeps it; the tokens are torch's greedy ones all
    the same, from rooms the layer kept as from rooms of a step's own, which come after every
    layer's kept ones in the buffer."""
    import waeq.shader.model as module

    tiny = mixtures[name] if name in mixtures else glm4_moe_tensor_an_entry
    logits, greedy = _reference(tiny)
    prompt, want = PROMPTS[2], logits[2]  # seven rows, one chunk
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency="stream", kept=4) as lm:
        e = lm.shape.experts[1]
        layers = sum(experts is not None for experts in lm.shape.experts)
        assert lm._kept is not None and lm._kept.size == 4 and lm._kept_total == 4 * layers
        assert lm._staging.size == (lm._kept_total + lm._rooms) * (lm._room_bytes + lm._parts_bytes)  # a block: its rooms, then their levels
        plans: list[tuple[int, list[int], list[Room]]] = []
        reads: list[int] = []  # the reads of the archive since, a matrix each
        into, span_of, plan = module.read_into, WaeqReader.read_span, lm._kept.plan

        def planning(layer, chosen, rooms):
            made = plan(layer, chosen, rooms)
            plans.append((layer, list(chosen), made))
            return made

        def read(target, fd, offset):
            reads.append(offset)
            return into(target, fd, offset)

        def reading(self, first, size):
            reads.append(first)
            return span_of(self, first, size)

        monkeypatch.setattr(lm._kept, "plan", planning)
        monkeypatch.setattr(module, "read_into", read)
        monkeypatch.setattr(WaeqReader, "read_span", reading)
        np.testing.assert_allclose(lm.logits(prompt), want, rtol=0, atol=1e-5)
        reads.clear()
        first = len(plans)
        assert lm.generate([2, 3], 4) == [2, 3, *greedy[1][:4]]
        # the last prompt token's chunk, then four steps; a cut a layer with experts
        steps = plans[first:]
        assert len(steps) == 5 * layers
        # a room apiece, the kept ones among the layer's and the others among the step's own, in their order
        for layer, chosen, made in steps:
            assert [room.expert for room in made] == chosen and len({room.at for room in made if room.kept}) == sum(room.kept for room in made)
            assert sorted(room.at for room in made if not room.kept) == list(range(sum(not room.kept for room in made)))
            assert all(room.at < 4 for room in made if room.kept)
        # an expert is not read again while the layer keeps it, from the prompt's cuts on
        for layer in {layer for layer, _, _ in plans}:
            kept: set[int] = set()
            for here, _, made in (step for step in plans if step[0] == layer):
                for room in made:
                    assert room.read == (room.expert not in kept)
                    kept.add(room.expert) if room.kept else None
        assert len(reads) == reads_an_expert * sum(room.read for _, _, made in steps for room in made)
        assert any(not room.read for _, _, made in steps for room in made)  # the tokens chose experts a cut before had kept
    with pytest.raises(ValueError, match="under stream, not under 'weights'"):
        ShaderCausalLM.from_waeq(tiny.archive, device=device, residency="weights", kept=4)


@requires_vulkan
def test_under_stream_a_layer_puts_out_the_expert_chosen_least_recently_for_one_it_reads(device, tmp_path, monkeypatch) -> None:
    """Under `stream` with fewer kept rooms than a layer has experts, the cuts driven by hand with
    the experts named: an expert the layer does not keep is read into a kept room, a free one first
    and then that of the least recently chosen the cut does not hold; a kept room holds the
    archive's bytes of the expert the layer says it keeps, whoever was there before; and the model
    goes on from there, its tokens torch's greedy ones."""
    import waeq.shader.model as module

    tiny = _encode(tmp_path, Glm4MoeConfig(**{**GLM, "n_routed_experts": 8}), make=_unstacked)
    _, greedy = _reference(tiny)
    layer = 1
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency="stream", kept=2) as lm:
        kept, e = lm._kept, lm.shape.experts[layer]
        assert kept is not None and kept.size == 2 < e.count and kept.held[layer] == []
        plans: list[list[Room]] = []
        plan = kept.plan

        def planning(at: int, chosen, rooms: int) -> list[Room]:
            plans.append(plan(at, chosen, rooms))
            return plans[-1]

        monkeypatch.setattr(kept, "plan", planning)
        view, room = lm._staging.view(), lm._room_bytes
        base = lm._kept_staged[layer].coords[1]

        def cut(*experts: int) -> list[Room]:
            """A cut of one row that chose `experts`, by hand: what the router would have written is written for it."""
            params = lm.params.read(np.empty(8, np.uint32))
            params[1] = 1
            lm.params.write(params)
            picks = np.zeros((1, e.taken), np.uint32)
            picks[0, : len(experts)] = experts
            picks[0, len(experts) :] = experts[-1]  # a row gives its taken picks: the last named again, which is one choice
            lm.chosen.write(picks)
            lm._cut(layer, 1)
            lm._settled()  # the reads are the pool's from the cut, and waited for where a step has computed what lay already
            return plans[-1]

        def holds() -> None:
            """Every room the layer keeps holds the archive's bytes of its expert."""
            for expert in kept.held[layer]:
                first, size, _ = lm._expert_layout(layer, expert)[0][0]
                at = base + kept.slots[layer].index(expert) * room
                assert bytes(view[at : at + size]) == lm.reader.read_span(first, size), (expert, kept.held[layer], kept.slots[layer])

        lm.device.begin(module.STREAM)  # a cut ends the batch being recorded and begins one
        assert cut(0) == [Room(0, 0, True, True)] and kept.held[layer] == [0]  # a free room
        holds()
        assert cut(1) == [Room(1, 1, True, True)] and kept.held[layer] == [0, 1]  # the other free room
        holds()
        assert cut(1, 0) == [Room(1, 1, True, False), Room(0, 0, True, False)]  # both kept: read by nothing
        assert kept.held[layer] == [1, 0]
        holds()
        assert cut(1, 2) == [Room(1, 1, True, False), Room(2, 0, True, True)]  # the layer is full: 0, chosen before 1, gives up its room
        assert kept.held[layer] == [1, 2] and kept.slots[layer] == [2, 1]
        holds()
        assert cut(3, 4) == [Room(3, 0, False, True), Room(4, 1, False, True)]  # more than the layer could spare: rooms of the step's own
        assert kept.held[layer] == [1, 2] and kept.slots[layer] == [2, 1]
        holds()
        lm.device.submit()
        assert lm.generate(PROMPTS[2], NEW_TOKENS) == [*PROMPTS[2], *greedy[2]]


@requires_vulkan
def test_under_stream_the_experts_that_lie_already_are_computed_while_the_rest_are_read(device, tmp_path, monkeypatch) -> None:
    """Under `stream` with experts kept, a cut hands its reads to the pool and returns; the pass that
    goes on from it computes the experts that lie already, with the expert every token goes to, and
    queues that stretch without a wait, so the device runs it while the reads are made; the levels
    of what was read and the pass over it are recorded behind it while the reads are the pool's
    still, and queued once the host has waited for them. A cut with nothing to read has the one,
    and the model goes on from there, its tokens torch's greedy ones."""
    import waeq.shader.model as module

    tiny = _encode(tmp_path, Glm4MoeConfig(**{**GLM, "n_routed_experts": 8}), make=_unstacked)
    _, greedy = _reference(tiny)
    layer = 1
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency="stream", kept=2) as lm:
        kept, e = lm._kept, lm.shape.experts[layer]
        assert kept is not None and kept.size == 2 < e.count
        seen: list[tuple] = []
        cut, settle, submit, levels = lm._cut, lm._settled, lm.device.submit, lm._levels

        def a_cut(at: int, rows: int) -> None:
            cut(at, rows)
            if at == layer:
                seen.append(("cut", bool(lm._reading), len(lm._cut_groups), lm._cut_open))

        def a_settle() -> None:
            seen.append(("settling", bool(lm._reading), lm._cut_open))
            settle()
            seen.append(("settled", bool(lm._reading), lm._cut_groups))

        def a_levels() -> None:
            seen.append(("levels", bool(lm._reading)))  # recorded while the reads are the pool's still
            levels()

        def a_submit(wait: bool = True) -> None:
            submit(wait)
            seen.append(("submit", wait, bool(lm._reading), lm._cut_open))

        monkeypatch.setattr(lm, "_cut", a_cut)
        monkeypatch.setattr(lm, "_settled", a_settle)
        monkeypatch.setattr(lm, "_levels", a_levels)
        monkeypatch.setattr(lm.device, "submit", a_submit)

        def by_hand(*experts: int) -> None:
            """A cut of one row that chose `experts`, by hand, and the rest of it: the rooms the layer keeps then hold them."""
            params = lm.params.read(np.empty(8, np.uint32))
            params[1] = 1
            lm.params.write(params)
            picks = np.zeros((1, e.taken), np.uint32)
            picks[0, : len(experts)] = experts
            picks[0, len(experts) :] = experts[-1]
            lm.chosen.write(picks)
            lm._cut(layer, 1)
            lm._settled()

        lm.device.begin(module.STREAM)
        by_hand(0)
        by_hand(0, 1)
        assert kept.held[layer] == [0, 1]
        seen.clear()
        # the pass over a cut of which one expert lies already and one is read
        monkeypatch.setattr(module, "chosen_experts", lambda picks, count: [1, 5])
        lm._experts(layer, "linear", 1)
        assert seen == [
            ("submit", True, False, False),  # the router's batch, waited for: its choice is read
            ("cut", True, 1, True),  # a read is the pool's, and a block's experts lie already
            ("submit", False, True, True),  # what lies already, queued: nothing has waited for the read
            ("levels", True),  # of what is read, recorded behind it, the read still the pool's
            ("settling", True, True),
            ("settled", False, [lm._kept_staged[layer]]),
            ("submit", False, False, False),  # what was read, queued behind it
        ]
        # a kept block has a table for either pass, and neither is the other's
        block = lm._kept_staged[layer]
        assert block.lying is not None and block.lying["gate"] is not block.tables["gate"]
        assert lm._cut_narrow[id(block.lying)] and lm._cut_narrow[id(block.tables)]
        # and over one of which both lie already: the one stretch, and nothing to follow the reads
        seen.clear()
        monkeypatch.setattr(module, "chosen_experts", lambda picks, count: [5, 1])
        try:
            lm._experts(layer, "linear", 1)
            assert seen == [
                ("submit", True, False, False),
                ("cut", False, 1, True),
                ("submit", False, False, True),  # what lies already, queued, there being no read
                ("levels", False),
                ("settling", False, True),
                ("settled", False, []),
            ]
        finally:
            monkeypatch.undo()
            lm.device.submit()  # the slot is left recording nothing, whatever came of the passes
        assert lm.generate(PROMPTS[2], NEW_TOKENS) == [*PROMPTS[2], *greedy[2]]

    # with no expert kept: every expert of a cut is read into the step's own rooms, and the two
    # stretches are queued the same way, the first holding the expert every token goes to alone
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency="stream") as lm:
        seen: list[tuple] = []
        cut, settle, submit, levels = lm._cut, lm._settled, lm.device.submit, lm._levels
        monkeypatch.setattr(module, "chosen_experts", lambda picks, count: [1, 5])

        def a_cut(at: int, rows: int) -> None:
            cut(at, rows)
            seen.append(("cut", bool(lm._reading), lm._cut_groups))

        def a_settle() -> None:
            settle()
            seen.append(("settled", lm._cut_groups))

        def a_levels() -> None:
            seen.append(("levels", bool(lm._reading)))
            levels()

        def a_submit(wait: bool = True) -> None:
            submit(wait)
            seen.append(("submit", wait))

        monkeypatch.setattr(lm, "_cut", a_cut)
        monkeypatch.setattr(lm, "_settled", a_settle)
        monkeypatch.setattr(lm, "_levels", a_levels)
        monkeypatch.setattr(lm.device, "submit", a_submit)
        lm.device.begin(module.STREAM)
        try:
            lm._experts(layer, "linear", 1)
            assert [name for name, *_ in seen] == ["submit", "cut", "submit", "levels", "settled", "submit"]
            assert seen[1][1:] == (True, []) and seen[3][1:] == (True,) and seen[4][1:] == ([lm._staged],)  # a read, of nothing kept
        finally:
            monkeypatch.undo()
            lm.device.submit()
        assert lm.generate(PROMPTS[2], NEW_TOKENS) == [*PROMPTS[2], *greedy[2]]


@requires_vulkan
@pytest.mark.parametrize("bits", [4, 6], ids=["four-bits", "six-bits"])
def test_under_stream_a_pass_reads_pages_of_four_bits_and_512_through_the_kernel_built_for_them(device, tmp_path, monkeypatch, bits: int) -> None:
    """Under `stream`, a token's kernels are given a tensor's pages of four bits and 512 weights, and
    a pass's experts where every one of them has such pages, through the kernel built for them, and
    pages of another width through the general one. What was dispatched says which, and the tokens
    are torch's greedy ones either way."""
    tiny = _encode(
        tmp_path / str(bits),
        Glm4MoeConfig(**{**GLM, "n_routed_experts": 8}),
        make=_unstacked,
        codec=CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=bits, page_size=512),
    )
    _, greedy = _reference(tiny)
    with ShaderCausalLM.from_waeq(tiny.archive, device=device, residency="stream", kept=2) as lm:
        seen: set[tuple[str, int]] = set()  # a matrix kernel over pages, and whether each slot selects
        dispatch = lm.device.dispatch

        def watching(kernel, buffers=(), push=None, **what) -> None:
            name = kernel if isinstance(kernel, str) else kernel.name
            if name.startswith("linear_pages"):
                seen.add((name, int(push.get("select", 0))))
            dispatch(kernel, buffers, push, **what)

        monkeypatch.setattr(lm.device, "dispatch", watching)
        assert lm.generate(PROMPTS[2], NEW_TOKENS) == [*PROMPTS[2], *greedy[2]]
        built = "linear_pages4" if bits == 4 else "linear_pages"
        assert seen == {(built, 0), (built, 1)}, seen
