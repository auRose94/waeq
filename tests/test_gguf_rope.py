"""RoPE row layout between HuggingFace (rotate halves) and llama.cpp (adjacent pairs)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from waeq.encoder import encode_safetensors_model
from waeq.gguf import (
    SPLIT_HALF_ROPE_ARCHS,
    GGMLType,
    GgufModelSource,
    GgufReader,
    permute_qk_rows,
    permuted_projection,
)
from waeq.gguf_writer import export_waeq_to_gguf
from waeq.safetensors_io import SafeTensorsModelSource
from waeq.types import CodecConfig
from tests.test_gguf import _build_tiny_gguf_from_hf


def test_permutation_puts_halves_in_adjacent_pairs() -> None:
    # one head of four channels: HuggingFace rows [0, 1 | 2, 3] -> llama.cpp rows [0, 2, 1, 3]
    weight = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    assert permute_qk_rows(weight, 1, to_gguf=True).flatten().tolist() == [0.0, 2.0, 1.0, 3.0]
    # two heads are permuted independently
    weight = torch.arange(8.0).reshape(8, 1)
    assert permute_qk_rows(weight, 2, to_gguf=True).flatten().tolist() == [0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]


def test_permutation_round_trips_and_keeps_columns() -> None:
    torch.manual_seed(0)
    for heads in (1, 5, 15):
        weight = torch.randn(heads * 64, 960)
        assert torch.equal(permute_qk_rows(permute_qk_rows(weight, heads, to_gguf=True), heads, to_gguf=False), weight)
        permuted = permute_qk_rows(weight, heads, to_gguf=True)
        assert torch.equal(permuted.sort(dim=0).values, weight.sort(dim=0).values)  # the same rows, reordered
        assert not torch.equal(permuted, weight)


def test_permutation_rejects_what_it_cannot_do() -> None:
    with pytest.raises(NotImplementedError):
        permute_qk_rows(torch.randn(64), 4, to_gguf=True)
    with pytest.raises(ValueError):
        permute_qk_rows(torch.randn(60, 8), 4, to_gguf=True)  # 60 rows do not split into 4 heads
    with pytest.raises(ValueError):
        permute_qk_rows(torch.randn(12, 8), 4, to_gguf=True)  # head dimension 3 is odd


def test_which_tensors_and_architectures_are_affected() -> None:
    assert permuted_projection("model.layers.3.self_attn.q_proj.weight") == "q"
    assert permuted_projection("model.layers.3.self_attn.k_proj.weight") == "k"
    for untouched in ("model.layers.3.self_attn.v_proj.weight", "model.layers.3.self_attn.o_proj.weight",
                      "model.layers.3.self_attn.q_proj.bias", "model.embed_tokens.weight"):
        assert permuted_projection(untouched) is None
    assert "llama" in SPLIT_HALF_ROPE_ARCHS and "mistral" in SPLIT_HALF_ROPE_ARCHS
    assert not {"qwen2", "qwen3", "glm4", "glm4moe", "gemma", "deepseek2"} & SPLIT_HALF_ROPE_ARCHS


def test_llama_q_and_k_survive_a_gguf_round_trip_exactly(tmp_path: Path, tiny_hf_llama_factory) -> None:
    """HF -> GGUF (llama.cpp layout) -> .waeq -> GGUF must hand back the same Q/K rows in each layout."""
    hf_dir = tiny_hf_llama_factory(tmp_path / "hf", tied=True)
    gguf_path = tmp_path / "tiny_f16.gguf"
    _build_tiny_gguf_from_hf(hf_dir, gguf_path, default_type=GGMLType.F16)

    hf = SafeTensorsModelSource(hf_dir)
    heads = int(hf.model_config["num_attention_heads"])
    kv_heads = int(hf.model_config["num_key_value_heads"])
    with GgufModelSource(gguf_path) as source:  # the import un-permutes
        for layer in range(4):
            for which, n in (("q", heads), ("k", kv_heads)):
                name = f"model.layers.{layer}.self_attn.{which}_proj.weight"
                assert torch.equal(source.get_tensor(name), hf.get_tensor(name)), (layer, which)

    archive = tmp_path / "tiny.waeq"
    encode_safetensors_model(gguf_path, archive, CodecConfig(codec="passthrough"), device="cpu", compute_metrics=False,
                             bundle_tokenizer=False)
    out = tmp_path / "tiny_out.gguf"
    export_waeq_to_gguf(archive, out, like_path=gguf_path, tensor_type="F16")
    with GgufReader(gguf_path) as written, GgufReader(out) as exported:
        for layer in range(4):
            for which, n in (("q", heads), ("k", kv_heads)):
                name = f"blk.{layer}.attn_{which}.weight"
                expected = permute_qk_rows(hf.get_tensor(f"model.layers.{layer}.self_attn.{which}_proj.weight"),
                                           n, to_gguf=True)
                assert torch.equal(exported.read_tensor(name), expected), (layer, which)  # the export re-permutes
                assert torch.equal(exported.read_tensor(name), written.read_tensor(name))
