"""Loading archives whose checkpoint names differ from the module tree, and refusing archives with tensors missing."""
from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from waeq.encoder import encode_safetensors_model
from waeq.eval import compare_source_vs_waeq
from waeq.runtime import EquationCausalLM, _legacy_checkpoint_key_renamer, stored_name_map
from waeq.types import CodecConfig

# The control configuration of the full-model benchmark: near lossless at 8 bits
NEAR_LOSSLESS = CodecConfig(
    codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
    bits=8, num_knots=8, page_size=512,
)


def _tiny_qwen3_5_checkpoint(model_dir: Path) -> Path:
    """Save a tiny Qwen3.5 text model the way its checkpoints are saved.

    The tensors are named `model.language_model.layers...` while the module tree of the
    transformers version that reads them says `model.layers...`.
    """
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers import Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, tie_word_embeddings=False,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    if not hasattr(getattr(model, "model", None), "layers"):
        pytest.skip("this transformers version has no text-only Qwen3.5 causal LM")
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    checkpoint = {
        f"model.language_model.{key[len('model.'):]}" if key.startswith("model.") else key: value
        for key, value in state.items()
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json_file(model_dir / "config.json")
    save_file(checkpoint, str(model_dir / "model.safetensors"))
    return model_dir


def test_checkpoint_names_are_mapped_the_way_transformers_maps_them(tmp_path: Path) -> None:
    src_dir = _tiny_qwen3_5_checkpoint(tmp_path / "qwen3_5")
    waeq_path = tmp_path / "qwen3_5.waeq"
    encode_safetensors_model(src_dir, waeq_path, NEAR_LOSSLESS, device="cpu")

    parity = compare_source_vs_waeq(src_dir, waeq_path, [torch.arange(1, 49).reshape(4, 12)], device="cpu")
    # before the mapping every Linear was skipped and zero-filled: cosine 0, perplexity 248319
    assert parity.mean_logit_cos > 0.999
    assert abs(parity.waeq_ppl.perplexity / parity.source_ppl.perplexity - 1.0) < 0.01


def test_stored_name_map_covers_the_model_and_drops_what_it_does_not_use(tmp_path: Path) -> None:
    src_dir = _tiny_qwen3_5_checkpoint(tmp_path / "qwen3_5")
    model = AutoModelForCausalLM.from_pretrained(src_dir)
    stored = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "lm_head.weight",
        "model.mtp.fc.weight",  # the multi-token prediction head is in real checkpoints, not in the model
    ]
    stored_map = stored_name_map(model, stored)
    assert stored_map == {
        "model.embed_tokens.weight": "model.language_model.embed_tokens.weight",
        "model.layers.0.linear_attn.out_proj.weight": "model.language_model.layers.0.linear_attn.out_proj.weight",
        "lm_head.weight": "lm_head.weight",
    }


def test_legacy_checkpoint_key_renamer_applies_the_class_mapping() -> None:
    # transformers 4.x carries the renaming as a {pattern: replacement} dict on the model class
    rename = _legacy_checkpoint_key_renamer(SimpleNamespace(_checkpoint_conversion_mapping={"^model\\.language_model": "model"}))
    assert rename("model.language_model.layers.0.self_attn.q_proj.weight") == "model.layers.0.self_attn.q_proj.weight"
    assert rename("lm_head.weight") == "lm_head.weight"
    assert _legacy_checkpoint_key_renamer(SimpleNamespace())("model.embed_tokens.weight") == "model.embed_tokens.weight"


def _checkpoint_without(src_dir: Path, out_dir: Path, tensor: str) -> Path:
    """Copy a single-shard checkpoint directory, minus one tensor."""
    out_dir.mkdir(parents=True)
    for path in src_dir.iterdir():
        if path.name != "model.safetensors":
            shutil.copy(path, out_dir / path.name)
    state = load_file(str(src_dir / "model.safetensors"))
    del state[tensor]
    save_file(state, str(out_dir / "model.safetensors"))
    return out_dir


@pytest.mark.parametrize("tensor", ["model.layers.2.mlp.down_proj.weight", "model.layers.1.input_layernorm.weight"])
def test_loader_refuses_an_archive_that_leaves_a_weight_at_zero(tmp_path: Path, tensor: str, tiny_hf_llama_factory) -> None:
    src_dir = _checkpoint_without(
        tiny_hf_llama_factory(tmp_path / "src", tied=False), tmp_path / "without", tensor
    )
    waeq_path = tmp_path / "incomplete.waeq"
    encode_safetensors_model(src_dir, waeq_path, CodecConfig(codec="passthrough"), device="cpu")

    with pytest.raises(ValueError, match=tensor.split(".", 2)[-1]):
        EquationCausalLM.from_waeq(waeq_path, device="cpu")
