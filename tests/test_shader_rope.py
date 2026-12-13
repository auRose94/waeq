"""``waeq.shader.rope`` against transformers, which makes the same tables from the same configs.

Rotary position is where one family of model differs from the next: a table by another formula,
another base period for the layers that slide, the first part of a head alone. The shaders read
one table the host made, so all of that is in these functions, and each is held to the module of
the family it came from, to the bit. No device and no build: these are functions of a config.
"""
from __future__ import annotations

import inspect

import pytest
import torch
from transformers import AutoConfig
from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeRotaryEmbedding
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding
from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
from transformers.models.smollm3.modeling_smollm3 import SmolLM3RotaryEmbedding

from waeq.shader import rope

POSITIONS = 96

LLAMA = {"model_type": "llama", "hidden_size": 256, "num_attention_heads": 4, "num_hidden_layers": 2}
# Llama 3.2's: the slow angles scaled by 32 around a training length of 8192
LLAMA3 = {"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 8192, "rope_type": "llama3"}
# Phi-4-mini's LongRoPE factors, as its config keeps them: plain under 4096 tokens, stretched after
LONG = [1, 1.118320672, 1.250641126, 1.398617824, 1.564103225, 1.74916897, 1.956131817, 2.187582649, 2.446418898, 2.735880826, 3.059592084, 3.421605075, 3.826451687, 4.279200023, 4.785517845, 5.351743533, 5.984965424, 6.693110555, 7.485043894, 8.370679318, 9.36110372, 10.4687158, 11.70738129, 13.09260651, 14.64173252, 16.37415215, 18.31155283, 20.47818807, 22.90118105, 25.61086418, 28.64115884, 32.03, 32.1, 32.13, 32.23, 32.6, 32.61, 32.64, 32.66, 32.7, 32.71, 32.93, 32.97, 33.28, 33.49, 33.5, 44.16, 47.77]

# (name, the config as an archive keeps it, the kind of layer where they are kept apart)
CASES = [
    ("llama", {**LLAMA, "rope_theta": 500000.0, "max_position_embeddings": 2048}, None),
    ("llama_llama3", {**LLAMA, "rope_theta": 500000.0, "max_position_embeddings": 131072, "rope_scaling": LLAMA3}, None),
    ("llama_linear", {**LLAMA, "rope_theta": 10000.0, "max_position_embeddings": 4096, "rope_scaling": {"factor": 4.0, "rope_type": "linear"}}, None),
    ("llama_yarn", {**LLAMA, "rope_theta": 10000.0, "max_position_embeddings": 131072, "rope_scaling": {"factor": 4.0, "original_max_position_embeddings": 32768, "rope_type": "yarn"}}, None),
    ("llama_yarn_mscales", {**LLAMA, "rope_theta": 1000000.0, "max_position_embeddings": 131072, "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 4.0, "mscale": 0.0707, "mscale_all_dim": 1.0, "original_max_position_embeddings": 32768, "rope_type": "yarn"}}, None),
    ("llama_by_its_old_key", {**LLAMA, "rope_theta": 10000.0, "max_position_embeddings": 4096, "rope_scaling": {"factor": 4.0, "type": "linear"}}, None),
    ("phi3_longrope", {"model_type": "phi3", "hidden_size": 512, "num_attention_heads": 4, "num_key_value_heads": 2, "partial_rotary_factor": 0.75, "rope_theta": 10000.0, "original_max_position_embeddings": 64, "max_position_embeddings": 256, "rope_scaling": {"long_factor": LONG, "short_factor": [1.0] * 48, "type": "longrope"}}, None),
    ("smollm3", {"model_type": "smollm3", "hidden_size": 512, "num_attention_heads": 4, "num_hidden_layers": 4, "rope_theta": 5000000.0, "max_position_embeddings": 2048}, None),
    ("qwen3_with_its_own_head_dim", {"model_type": "qwen3", "hidden_size": 1024, "num_attention_heads": 16, "head_dim": 128, "rope_theta": 1000000.0, "max_position_embeddings": 2048}, None),
    ("glm_with_half_a_head_rotated", {"model_type": "glm4_moe", "hidden_size": 512, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128, "partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "max_position_embeddings": 2048}, None),
    ("gemma3_sliding", {"model_type": "gemma3_text", "hidden_size": 512, "num_attention_heads": 4, "head_dim": 128, "num_hidden_layers": 8, "rope_local_base_freq": 10000.0, "rope_scaling": {"factor": 8.0, "rope_type": "linear"}, "rope_theta": 1000000.0, "sliding_window": 512, "sliding_window_pattern": 6, "max_position_embeddings": 4096}, "sliding_attention"),
    ("gemma3_full", {"model_type": "gemma3_text", "hidden_size": 512, "num_attention_heads": 4, "head_dim": 128, "num_hidden_layers": 8, "rope_local_base_freq": 10000.0, "rope_scaling": {"factor": 8.0, "rope_type": "linear"}, "rope_theta": 1000000.0, "sliding_window": 512, "sliding_window_pattern": 6, "max_position_embeddings": 4096}, "full_attention"),
    ("olmo3_sliding", {"model_type": "olmo3", "hidden_size": 512, "num_attention_heads": 4, "num_hidden_layers": 8, "rope_theta": 150000.0, "max_position_embeddings": 2048, "sliding_window": 64}, "sliding_attention"),
    ("olmo3_full", {"model_type": "olmo3", "hidden_size": 512, "num_attention_heads": 4, "num_hidden_layers": 8, "rope_theta": 150000.0, "max_position_embeddings": 2048, "sliding_window": 64}, "full_attention"),
    # Qwen3.5's: a head 256 wide with a quarter of it turned, and the places of text, height and width interleaved, which for text alone is the ordinary table
    ("qwen3_5", {"model_type": "qwen3_5_text", "hidden_size": 256, "num_attention_heads": 4, "head_dim": 256, "partial_rotary_factor": 0.25, "rope_theta": 10000000.0, "max_position_embeddings": 2048}, None),
]

ROTARY = {
    "llama": LlamaRotaryEmbedding,
    "phi3": Phi3RotaryEmbedding,
    "smollm3": SmolLM3RotaryEmbedding,
    "qwen3": Qwen3RotaryEmbedding,
    "glm4_moe": Glm4MoeRotaryEmbedding,
    "gemma3_text": Gemma3RotaryEmbedding,
    "olmo3": Olmo3RotaryEmbedding,
    "qwen3_5_text": Qwen3_5TextRotaryEmbedding,
}


def _config(raw: dict):
    """The config as transformers reads it from what an archive keeps."""
    return AutoConfig.for_model(raw["model_type"], **{key: value for key, value in raw.items() if key != "model_type"})


def _turns(module, first: int) -> tuple[torch.Tensor, torch.Tensor]:
    """What the module gives the positions from `first` on: a module that has a long table turns
    to it on a position past the training length. A module of a multimodal family takes the
    positions of its text, height and width apart, and one place for each is text."""
    positions = torch.arange(first, first + POSITIONS)[None]
    takes = inspect.signature(module.forward).parameters
    return module(torch.zeros(1, 1, 8), positions, **({"layer_type": module.layer_type} if "layer_type" in takes else {}))


@pytest.mark.parametrize("raw, layer_type", [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES])
def test_the_parameters_are_the_config_class_own(raw: dict, layer_type: str | None) -> None:
    config = _config(raw)
    theirs = config.rope_parameters[layer_type] if layer_type else config.rope_parameters
    mine = rope.parameters(raw, layer_type)
    assert mine == {key: value for key, value in theirs.items() if key != "type"}


@pytest.mark.parametrize("raw, layer_type", [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES])
def test_the_table_is_the_family_module_own(raw: dict, layer_type: str | None) -> None:
    config = _config(raw)
    module = ROTARY[raw["model_type"]](config)
    module.layer_type = layer_type
    cos, sin = _turns(module, 0)
    params = rope.parameters(raw, layer_type)
    # the module takes its long table where the longest position of the batch passes the training length
    long = params["rope_type"] == "longrope" and POSITIONS > params["original_max_position_embeddings"]
    mine = rope.table(params, raw, POSITIONS, long=long)
    half = mine.shape[1] // 2
    assert mine.dtype == torch.float32 and mine.shape == (POSITIONS, cos.shape[-1])
    assert torch.equal(mine[:, :half], cos[0, :, :half]), "the cosines"  # a cosine is given twice, a half a head apart
    assert torch.equal(mine[:, half:], sin[0, :, :half]), "the sines"


def test_a_long_table_begins_where_the_training_length_ends() -> None:
    """LongRoPE turns by its short factors under the training length and by its long ones after
    it, with every cosine and sine scaled by a factor of its own."""
    raw = dict(CASES[6][1])
    config = _config(raw)
    module = Phi3RotaryEmbedding(config)
    params = rope.parameters(raw)
    original = raw["original_max_position_embeddings"]
    assert module(torch.zeros(1, 1, 8), torch.arange(original + 1)[None])[0].shape[-1] == 96
    cos, sin = _turns(module, 0)  # the module has turned to its long table
    assert rope.width(params, raw) == 96 and rope.head_dim(raw) == 128
    mine = rope.table(params, raw, POSITIONS, long=True)
    assert torch.equal(mine[:, :48], cos[0, :, :48]) and torch.equal(mine[:, 48:], sin[0, :, :48])
    assert not torch.equal(mine, rope.table(params, raw, POSITIONS))
    tables = rope.rotary(params, raw, 128)
    assert tables.has_long and tables.original == original and tables.buffer_bytes() == 4 * 96 * 128 * 2
    assert not torch.equal(torch.from_numpy(tables.short), torch.from_numpy(tables.long))


def test_the_frequencies_are_transformers_own() -> None:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    for name, raw, layer_type in CASES:
        config = _config(raw)
        params = rope.parameters(raw, layer_type)
        if params["rope_type"] == "default":
            continue
        theirs, their_factor = ROPE_INIT_FUNCTIONS[params["rope_type"]](config, "cpu", seq_len=None, layer_type=layer_type)
        mine, my_factor = rope.frequencies(params, raw)
        assert torch.equal(mine, theirs) and my_factor == their_factor, name


def test_what_is_not_made_is_refused_by_the_config_alone() -> None:
    for scaling in ({"rope_type": "dynamic", "factor": 4.0}, {"rope_type": "proportional"}, {"type": "dynamic"}):
        raw = {**LLAMA, "max_position_embeddings": 4096, "rope_scaling": scaling}
        with pytest.raises(NotImplementedError, match="rotary"):
            rope.frequencies(rope.parameters(raw), raw)
    # a family that rotates positions and says no base period takes the one transformers gives it
    silent = {"model_type": "phi3", "hidden_size": 80, "num_attention_heads": 8, "partial_rotary_factor": 0.75, "max_position_embeddings": 16}
    assert rope.parameters(silent) == {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.75}
    bare = {"model_type": "llama", "hidden_size": 64, "num_attention_heads": 4, "max_position_embeddings": 16}
    assert rope.parameters({**bare, "rope_theta": 500000.0}) == {"rope_theta": 500000.0, "rope_type": "default"}


def test_a_head_that_rotates_an_odd_part_has_a_whole_number_of_frequencies() -> None:
    raw = {"model_type": "phi3", "hidden_size": 80, "num_attention_heads": 8, "partial_rotary_factor": 0.75, "rope_theta": 10000.0, "max_position_embeddings": 16}
    assert rope.head_dim(raw) == 10 and rope.width(rope.parameters(raw), raw) == 8
    assert rope.table(rope.parameters(raw), raw, 3).shape == (3, 8)
