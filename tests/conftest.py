"""Shared pytest fixtures for waeq tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from waeq.gguf import GGMLType, GGUFValueType, GgufKV, hf_to_gguf_name, permute_qk_rows, permuted_projection
from waeq.gguf_writer import write_gguf_from_tensors
from waeq.safetensors_io import SafeTensorsModelSource


def build_tiny_hf_llama_checkpoint(
    model_dir: Path,
    *,
    tied: bool = True,
    sharded: bool = False,
) -> Path:
    """Create a real FP16 HuggingFace Llama checkpoint + tokenizer in model_dir."""
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    vocab = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "once": 3,
        "upon": 4,
        "a": 5,
        "time": 6,
        "the": 7,
        "fox": 8,
        "ran": 9,
        "fast": 10,
        "through": 11,
        "forest": 12,
        "and": 13,
        "found": 14,
        "magic": 15,
    }
    for i in range(len(vocab), 128):
        vocab[f"tok{i}"] = i

    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    fast_tok.save_pretrained(str(model_dir))

    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=tied,
    )
    model = LlamaForCausalLM(cfg).half()
    cfg.save_pretrained(str(model_dir))

    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if tied and "lm_head.weight" in sd:
        del sd["lm_head.weight"]

    if sharded:
        keys = sorted(sd.keys())
        mid = len(keys) // 2
        s1 = {k: sd[k] for k in keys[:mid]}
        s2 = {k: sd[k] for k in keys[mid:]}
        save_file(s1, str(model_dir / "model-00001-of-00002.safetensors"))
        save_file(s2, str(model_dir / "model-00002-of-00002.safetensors"))
        weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
        weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}),
            encoding="utf-8",
        )
    else:
        save_file(sd, str(model_dir / "model.safetensors"))

    return model_dir


@pytest.fixture
def tiny_hf_llama_factory():
    return build_tiny_hf_llama_checkpoint


def build_tiny_gguf_from_hf(src_dir: Path, gguf_path: Path, *, default_type: GGMLType = GGMLType.Q8_0) -> None:
    src = SafeTensorsModelSource(src_dir)
    cfg = src.model_config
    kvs = [
        GgufKV("general.architecture", GGUFValueType.STRING, "llama"),
        GgufKV("general.name", GGUFValueType.STRING, "tiny-llama-test"),
        GgufKV("llama.context_length", GGUFValueType.UINT32, int(cfg["max_position_embeddings"])),
        GgufKV("llama.embedding_length", GGUFValueType.UINT32, int(cfg["hidden_size"])),
        GgufKV("llama.block_count", GGUFValueType.UINT32, int(cfg["num_hidden_layers"])),
        GgufKV("llama.feed_forward_length", GGUFValueType.UINT32, int(cfg["intermediate_size"])),
        GgufKV("llama.attention.head_count", GGUFValueType.UINT32, int(cfg["num_attention_heads"])),
        GgufKV("llama.attention.head_count_kv", GGUFValueType.UINT32, int(cfg["num_key_value_heads"])),
        GgufKV("llama.attention.layer_norm_rms_epsilon", GGUFValueType.FLOAT32, float(cfg.get("rms_norm_eps", 1e-6))),
        GgufKV("llama.vocab_size", GGUFValueType.UINT32, int(cfg["vocab_size"])),
    ]
    tensors = {}
    for name in src.tensor_names:
        weight = src.get_tensor(name)
        which = permuted_projection(name)
        if which is not None:  # llama.cpp stores Q and K rows in its RoPE pair layout
            heads = int(cfg["num_key_value_heads" if which == "k" else "num_attention_heads"])
            weight = permute_qk_rows(weight, heads, to_gguf=True)
        tensors[hf_to_gguf_name(name)] = weight
    write_gguf_from_tensors(gguf_path, tensors, kvs, default_type=default_type)


@pytest.fixture
def tiny_gguf_builder():
    """Write the tiny checkpoint as a GGUF with llama.cpp's tensor layout and metadata."""
    return build_tiny_gguf_from_hf
