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
