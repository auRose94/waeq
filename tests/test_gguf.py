"""Unit and integration tests for pure-Python GGUF reader, writer, quantizers, and CLI."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from waeq.cli import main as cli_main
from waeq.gguf import (
    GGMLType,
    GGUFValueType,
    GgufKV,
    GgufModelSource,
    GgufReader,
    dequantize_tensor,
    gguf_to_hf_name,
    hf_to_gguf_name,
    permute_qk_rows,
    permuted_projection,
)
from waeq.codecs.passthrough import encode_passthrough
from waeq.container import WaeqWriter
from waeq.gguf_writer import (
    GgufWriter,
    export_waeq_to_gguf,
    quantize_tensor,
    write_gguf_from_tensors,
)
from waeq.types import CodecConfig
from waeq.math_ops import compute_error_metrics
from waeq.safetensors_io import SafeTensorsModelSource, group_layer_tensors
from waeq.sources import open_model_source


# ---------------------------------------------------------------------------
# Hand-computed toy-block dequantization tests (expected values hardcoded)
# ---------------------------------------------------------------------------


def test_dequantize_toy_f32_f16_bf16() -> None:
    raw_f32 = struct.pack("<4f", 1.5, -2.25, 0.0, 4.0)
    np.testing.assert_allclose(
        dequantize_tensor(raw_f32, GGMLType.F32, (2, 2)),
        np.array([[1.5, -2.25], [0.0, 4.0]], dtype=np.float32),
        atol=0.0,
    )

    raw_f16 = struct.pack("<4e", 1.0, -0.5, 2.5, 0.0)
    np.testing.assert_allclose(
        dequantize_tensor(raw_f16, GGMLType.F16, (4,)),
        np.array([1.0, -0.5, 2.5, 0.0], dtype=np.float32),
        atol=0.0,
    )

    # BF16 bit patterns: 1.0=0x3F80, -2.0=0xC000, 0.5=0x3F00, 0.0=0x0000
    raw_bf16 = struct.pack("<4H", 0x3F80, 0xC000, 0x3F00, 0x0000)
    np.testing.assert_allclose(
        dequantize_tensor(raw_bf16, GGMLType.BF16, (4,)),
        np.array([1.0, -2.0, 0.5, 0.0], dtype=np.float32),
        atol=0.0,
    )


def test_dequantize_toy_q8_0() -> None:
    qs = [0] * 32
    qs[0], qs[1], qs[31] = 2, -4, 10
    raw = struct.pack("<e", 0.5) + struct.pack("<32b", *qs)
    out = dequantize_tensor(raw, GGMLType.Q8_0, (32,))
    expected = np.zeros(32, dtype=np.float32)
    expected[0], expected[1], expected[31] = 1.0, -2.0, 5.0
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q4_0() -> None:
    qs = bytearray([0x88] * 16)
    qs[0] = 0xA9  # lo=9 -> +1, hi=10 -> +2
    qs[1] = 0x57  # lo=7 -> -1, hi=5 -> -3
    raw = struct.pack("<e", 0.5) + bytes(qs)
    out = dequantize_tensor(raw, GGMLType.Q4_0, (32,))
    expected = np.zeros(32, dtype=np.float32)
    expected[0], expected[16] = 0.5, 1.0
    expected[1], expected[17] = -0.5, -1.5
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q4_1() -> None:
    qs = bytearray([0x00] * 16)
    qs[0] = 0xC4  # lo=4 -> 4*0.25 - 1 = 0.0, hi=12 -> 12*0.25 - 1 = 2.0
    raw = struct.pack("<2e", 0.25, -1.0) + bytes(qs)
    out = dequantize_tensor(raw, GGMLType.Q4_1, (32,))
    expected = np.full(32, -1.0, dtype=np.float32)
    expected[0], expected[16] = 0.0, 2.0
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q5_0() -> None:
    qh = (1 << 0) | (1 << 17)
    qs = bytearray([0x00] * 16)
    qs[0] = 0x23  # elem 0: (3|16)-16=+3 -> 1.5; elem 16: (2|0)-16=-14 -> -7.0
    qs[1] = 0x14  # elem 1: (4|0)-16=-12 -> -6.0; elem 17: (1|16)-16=+1 -> 0.5
    raw = struct.pack("<eI", 0.5, qh) + bytes(qs)
    out = dequantize_tensor(raw, GGMLType.Q5_0, (32,))
    expected = np.full(32, -8.0, dtype=np.float32)
    expected[0], expected[16] = 1.5, -7.0
    expected[1], expected[17] = -6.0, 0.5
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q5_1() -> None:
    qh = (1 << 0) | (1 << 16)
    qs = bytearray([0x00] * 16)
    qs[0] = 0x24  # elem 0: (4+16)*0.25 + 1 = 6.0; elem 16: (2+16)*0.25 + 1 = 5.5
    raw = struct.pack("<2eI", 0.25, 1.0, qh) + bytes(qs)
    out = dequantize_tensor(raw, GGMLType.Q5_1, (32,))
    expected = np.full(32, 1.0, dtype=np.float32)
    expected[0], expected[16] = 6.0, 5.5
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_iq4_nl() -> None:
    qs = bytearray([0x88] * 16)  # idx 8 -> kvalues[8] = +1
    qs[0] = 0xF0  # elem 0: kvalues[0]=-127 -> -63.5; elem 16: kvalues[15]=113 -> 56.5
    qs[1] = 0x98  # elem 1: kvalues[8]=1 -> 0.5; elem 17: kvalues[9]=13 -> 6.5
    raw = struct.pack("<e", 0.5) + bytes(qs)
    out = dequantize_tensor(raw, GGMLType.IQ4_NL, (32,))
    expected = np.full(32, 0.5, dtype=np.float32)
    expected[0], expected[16] = -63.5, 56.5
    expected[1], expected[17] = 0.5, 6.5
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_iq4_xs() -> None:
    # d=0.25; ib=0 -> ls=34 (dl=+0.5), ib=1 -> ls=30 (dl=-0.5), ib=2..7 -> ls=32 (dl=0.0)
    scales_h = 0xAAA6
    scales_l = bytes([0xE2, 0x00, 0x00, 0x00])
    qs = bytearray([0x88] * 128)
    qs[0] = 0xF0   # ib=0: elem 0 -> -127*0.5=-63.5, elem 16 -> 113*0.5=56.5
    qs[16] = 0x79  # ib=1: elem 32 -> 13*(-0.5)=-6.5, elem 48 -> (-10)*(-0.5)=5.0
    raw = struct.pack("<eH", 0.25, scales_h) + scales_l + bytes(qs)
    out = dequantize_tensor(raw, GGMLType.IQ4_XS, (256,))
    expected = np.zeros(256, dtype=np.float32)
    expected[0:32] = 0.5
    expected[0], expected[16] = -63.5, 56.5
    expected[32:64] = -0.5
    expected[32], expected[48] = -6.5, 5.0
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q4_k() -> None:
    # d=0.5, dmin=0.25; sub-block 0: sc=2, m=4; sub-block 4: sc=18, m=35; others 0
    scales = bytearray(12)
    scales[0] = 2 | (1 << 6)   # sc[0]=2, hi bits of sc[4]=1
    scales[4] = 4 | (2 << 6)   # m[0]=4, hi bits of m[4]=2
    scales[8] = 2 | (3 << 4)   # lo bits of sc[4]=2 -> 18; lo bits of m[4]=3 -> 35
    qs = bytearray(128)
    qs[0] = 0x53   # sub-block 0 elem 0: q=3 -> 1.0*3 - 1.0 = 2.0
    qs[64] = 0x24  # sub-block 4 elem 0 (idx 128): q=4 -> 9.0*4 - 8.75 = 27.25
    raw = struct.pack("<2e", 0.5, 0.25) + bytes(scales) + bytes(qs)
    out = dequantize_tensor(raw, GGMLType.Q4_K, (256,))
    expected = np.zeros(256, dtype=np.float32)
    expected[0:32] = -1.0
    expected[0] = 2.0
    expected[128:160] = -8.75
    expected[128] = 27.25
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q5_k() -> None:
    # d=0.5, dmin=0.25; sub-block 0: sc=2, m=4; sub-block 1: sc=4, m=0
    scales = bytearray(12)
    scales[0] = 2
    scales[4] = 4
    scales[1] = 4
    qh = bytearray(32)
    qh[0] = 0x03  # +16 for sub-block 0 elem 0 and sub-block 1 elem 0
    ql = bytearray(128)
    ql[0] = 0x23  # sb0 elem 0: (3+16)*1 - 1 = 18.0; sb1 elem 0: (2+16)*2 - 0 = 36.0
    raw = struct.pack("<2e", 0.5, 0.25) + bytes(scales) + bytes(qh) + bytes(ql)
    out = dequantize_tensor(raw, GGMLType.Q5_K, (256,))
    expected = np.zeros(256, dtype=np.float32)
    expected[0:32] = -1.0
    expected[0] = 18.0
    expected[32] = 36.0
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q6_k() -> None:
    ql = bytearray(128)
    ql[0] = 0x05   # q1 lo = 5
    ql[32] = 0x03  # q2 lo = 3
    qh = bytearray(64)
    qh[0] = 0x06   # q1 hi = 2 (32), q2 hi = 1 (16)
    scales = [0] * 16
    scales[0] = 2
    scales[2] = -1
    raw = bytes(ql) + bytes(qh) + struct.pack("<16b", *scales) + struct.pack("<e", 0.5)
    out = dequantize_tensor(raw, GGMLType.Q6_K, (256,))
    expected = np.zeros(256, dtype=np.float32)
    expected[0:16] = -32.0
    expected[0] = 5.0
    expected[32:48] = 16.0
    expected[32] = 6.5
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q2_k() -> None:
    scales = bytearray(16)
    scales[0] = 0x42  # sc=2, m=4 -> dl=1.0, ml=1.0
    scales[1] = 0x04  # sc=4, m=0 -> dl=2.0, ml=0.0
    scales[2] = 0x26  # sc=6, m=2 -> dl=3.0, ml=0.5
    qs = bytearray(64)
    qs[0] = 0x0E   # shift 0 -> 2 (idx 0); shift 2 -> 3 (idx 32)
    qs[16] = 0x01  # shift 0 -> 1 (idx 16)
    raw = bytes(scales) + bytes(qs) + struct.pack("<2e", 0.5, 0.25)
    out = dequantize_tensor(raw, GGMLType.Q2_K, (256,))
    expected = np.zeros(256, dtype=np.float32)
    expected[0:16] = -1.0
    expected[0] = 1.0
    expected[16] = 2.0
    expected[32:48] = -0.5
    expected[32] = 8.5
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_toy_q3_k() -> None:
    hmask = bytearray([0xFF] * 32)
    hmask[0] = 0xFE  # clear bit 0 -> subtract 4 on idx 0
    hmask[1] = 0xEF  # clear bit 4 -> subtract 4 on idx 129
    qs = bytearray(64)
    qs[0] = 0x01   # idx 0: (1 - 4) * 1.0 = -3.0
    qs[32] = 0x03  # idx 128: (3 - 0) * (-0.5) = -1.5
    qs[33] = 0x02  # idx 129: (2 - 4) * (-0.5) = +1.0
    scales = bytearray([0xF2, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x9A, 0xAA, 0xAA, 0xAA])
    raw = bytes(hmask) + bytes(qs) + bytes(scales) + struct.pack("<e", 0.5)
    out = dequantize_tensor(raw, GGMLType.Q3_K, (256,))
    expected = np.zeros(256, dtype=np.float32)
    expected[0] = -3.0
    expected[128] = -1.5
    expected[129] = 1.0
    np.testing.assert_allclose(out, expected, atol=0.0)


def test_dequantize_unsupported_type_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="IQ2_XXS"):
        dequantize_tensor(bytes(66), GGMLType.IQ2_XXS, (256,))


# ---------------------------------------------------------------------------
# Writer -> reader round trip for every writable type + invalid shape error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gtype", "min_snr_db"),
    [
        (GGMLType.F32, 120.0),
        (GGMLType.F16, 65.0),
        (GGMLType.BF16, 45.0),
        (GGMLType.Q8_0, 45.0),
        (GGMLType.Q4_0, 17.0),
        (GGMLType.Q4_1, 18.0),
        (GGMLType.IQ4_NL, 19.0),
    ],
)
def test_writer_reader_roundtrip_all_writable_types(
    tmp_path: Path, gtype: GGMLType, min_snr_db: float
) -> None:
    rng = np.random.default_rng(1234 + int(gtype))
    w = rng.standard_normal((16, 64), dtype=np.float32)
    # Include an all-zero row to exercise zero-scale edge cases.
    w[0, :] = 0.0

    out_path = tmp_path / f"rt_{gtype.name}.gguf"
    writer = GgufWriter()
    writer.add_kv("general.architecture", "llama", GGUFValueType.STRING)
    writer.add_tensor("blk.0.attn_q.weight", w, gtype)
    writer.write(out_path)

    with GgufReader(out_path) as reader:
        info = reader.tensors["blk.0.attn_q.weight"]
        assert info.ggml_type == gtype
        assert info.gguf_dims == (64, 16)
        assert info.torch_shape == (16, 64)
        recon = reader.read_tensor_numpy("blk.0.attn_q.weight")
        assert recon.shape == (16, 64)
        assert recon.dtype == np.float32
        np.testing.assert_allclose(recon[0], 0.0, atol=0.0)
        if gtype == GGMLType.F32:
            np.testing.assert_array_equal(recon, w)
        else:
            _, _, _, cos, snr = compute_error_metrics(torch.from_numpy(w), torch.from_numpy(recon))
            assert snr >= min_snr_db, f"{gtype.name} SNR {snr:.2f} dB < {min_snr_db} dB"
            assert cos > 0.99


@pytest.mark.parametrize("gtype", [GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.IQ4_NL])
def test_quantize_rejects_non_multiple_of_block_size(gtype: GGMLType) -> None:
    bad = np.ones((4, 30), dtype=np.float32)
    with pytest.raises(ValueError, match="block size 32"):
        quantize_tensor(bad, gtype)


# ---------------------------------------------------------------------------
# Header / KV metadata round trip across all 13 GGUF value types
# ---------------------------------------------------------------------------


def test_header_and_all_kv_types_roundtrip(tmp_path: Path) -> None:
    out_path = tmp_path / "all_kvs.gguf"
    writer = GgufWriter(alignment=64)
    writer.add_kv("general.alignment", 64, GGUFValueType.UINT32)
    writer.add_kv("general.architecture", "llama", GGUFValueType.STRING)
    writer.add_kv("test.u8", 250, GGUFValueType.UINT8)
    writer.add_kv("test.i8", -42, GGUFValueType.INT8)
    writer.add_kv("test.u16", 65000, GGUFValueType.UINT16)
    writer.add_kv("test.i16", -12345, GGUFValueType.INT16)
    writer.add_kv("test.u32", 3_000_000_000, GGUFValueType.UINT32)
    writer.add_kv("test.i32", -1_000_000, GGUFValueType.INT32)
    writer.add_kv("test.f32", 3.5, GGUFValueType.FLOAT32)
    writer.add_kv("test.bool_true", True, GGUFValueType.BOOL)
    writer.add_kv("test.bool_false", False, GGUFValueType.BOOL)
    writer.add_kv("test.str", "hello world", GGUFValueType.STRING)
    writer.add_kv("test.u64", 1 << 50, GGUFValueType.UINT64)
    writer.add_kv("test.i64", -(1 << 48), GGUFValueType.INT64)
    writer.add_kv("test.f64", 1.234567890123, GGUFValueType.FLOAT64)
    writer.add_kv("test.arr_i32", [-1, 0, 7, 99], GGUFValueType.ARRAY, array_type=GGUFValueType.INT32)
    writer.add_kv("test.arr_f32", [0.25, -0.5, 1.0], GGUFValueType.ARRAY, array_type=GGUFValueType.FLOAT32)
    writer.add_kv("test.arr_str", ["<s>", "</s>", "hello"], GGUFValueType.ARRAY, array_type=GGUFValueType.STRING)
    writer.add_kv("test.arr_bool", [True, False, True], GGUFValueType.ARRAY, array_type=GGUFValueType.BOOL)
    writer.add_kv("test.arr_empty", [], GGUFValueType.ARRAY, array_type=GGUFValueType.UINT32)
    writer.add_tensor("output_norm.weight", np.ones((8,), dtype=np.float32), GGMLType.F32)
    writer.write(out_path)

    with GgufReader(out_path) as reader:
        assert reader.version == 3
        assert reader.alignment == 64
        assert reader.data_offset % 64 == 0
        m = reader.metadata
        assert m["test.u8"] == 250
        assert m["test.i8"] == -42
        assert m["test.u16"] == 65000
        assert m["test.i16"] == -12345
        assert m["test.u32"] == 3_000_000_000
        assert m["test.i32"] == -1_000_000
        assert m["test.f32"] == pytest.approx(3.5)
        assert m["test.bool_true"] is True
        assert m["test.bool_false"] is False
        assert m["test.str"] == "hello world"
        assert m["test.u64"] == (1 << 50)
        assert m["test.i64"] == -(1 << 48)
        assert m["test.f64"] == pytest.approx(1.234567890123)
        assert m["test.arr_i32"] == [-1, 0, 7, 99]
        assert m["test.arr_f32"] == pytest.approx([0.25, -0.5, 1.0])
        assert m["test.arr_str"] == ["<s>", "</s>", "hello"]
        assert m["test.arr_bool"] == [True, False, True]
        assert m["test.arr_empty"] == []
        assert reader.kv_entries["test.arr_empty"].array_type == GGUFValueType.UINT32
        assert len(reader.raw_tensor_bytes("output_norm.weight")) == 32


# ---------------------------------------------------------------------------
# Bidirectional HF <-> GGUF tensor name mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gguf_name", "hf_name"),
    [
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("output_norm.weight", "model.norm.weight"),
        ("output.weight", "lm_head.weight"),
        ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"),
        ("blk.3.attn_q.bias", "model.layers.3.self_attn.q_proj.bias"),
        ("blk.1.attn_k.weight", "model.layers.1.self_attn.k_proj.weight"),
        ("blk.1.attn_v.weight", "model.layers.1.self_attn.v_proj.weight"),
        ("blk.1.attn_output.weight", "model.layers.1.self_attn.o_proj.weight"),
        ("blk.2.attn_norm.weight", "model.layers.2.input_layernorm.weight"),
        ("blk.2.ffn_norm.weight", "model.layers.2.post_attention_layernorm.weight"),
        ("blk.4.ffn_gate.weight", "model.layers.4.mlp.gate_proj.weight"),
        ("blk.4.ffn_up.weight", "model.layers.4.mlp.up_proj.weight"),
        ("blk.4.ffn_down.weight", "model.layers.4.mlp.down_proj.weight"),
        ("blk.5.ffn_gate_inp.weight", "model.layers.5.mlp.gate.weight"),
        ("blk.5.ffn_gate_shexp.weight", "model.layers.5.mlp.shared_experts.gate_proj.weight"),
        ("blk.5.ffn_gate_exps.weight", "model.layers.5.mlp.experts.gate_proj.weight"),
        ("blk.5.ffn_up_exps.weight", "model.layers.5.mlp.experts.up_proj.weight"),
        ("blk.5.ffn_down_exps.weight", "model.layers.5.mlp.experts.down_proj.weight"),
    ],
)
def test_hf_gguf_name_map_bidirectional(gguf_name: str, hf_name: str) -> None:
    assert gguf_to_hf_name(gguf_name) == hf_name
    assert hf_to_gguf_name(hf_name) == gguf_name


def test_hf_gguf_name_map_passthrough_and_variants() -> None:
    assert gguf_to_hf_name("blk.0.post_attention_norm.weight") == "model.layers.0.post_attention_layernorm.weight"
    assert hf_to_gguf_name("model.layers.0.post_attention_layernorm.weight", arch="glm4moe") == (
        "blk.0.post_attention_norm.weight"
    )
    assert hf_to_gguf_name("model.language_model.layers.2.mlp.gate_proj.weight") == "blk.2.ffn_gate.weight"
    assert gguf_to_hf_name("blk.0.ssm_a") == "blk.0.ssm_a"
    assert hf_to_gguf_name("custom.unmapped.tensor") == "custom.unmapped.tensor"


# ---------------------------------------------------------------------------
# open_model_source dispatch + encode-from-GGUF + export-to-GGUF smoke test
# ---------------------------------------------------------------------------


def _build_tiny_gguf_from_hf(src_dir: Path, gguf_path: Path, *, default_type: GGMLType = GGMLType.Q8_0) -> None:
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


def test_open_model_source_dispatch(tmp_path: Path, tiny_hf_llama_factory) -> None:
    hf_dir = tiny_hf_llama_factory(tmp_path / "hf_model", tied=True)
    gguf_path = tmp_path / "tiny.gguf"
    _build_tiny_gguf_from_hf(hf_dir, gguf_path)

    s_dir = open_model_source(hf_dir)
    assert isinstance(s_dir, SafeTensorsModelSource)

    s_file = open_model_source(hf_dir / "model.safetensors")
    assert isinstance(s_file, SafeTensorsModelSource)

    s_gguf = open_model_source(gguf_path)
    assert isinstance(s_gguf, GgufModelSource)
    assert s_gguf.model_config["model_type"] == "llama"
    assert s_gguf.model_config["num_hidden_layers"] == 4
    assert s_gguf.model_config["tie_word_embeddings"] is True
    assert s_gguf.tied_weights == {"lm_head.weight": "model.embed_tokens.weight"}
    groups, _ = group_layer_tensors(s_gguf.tensor_shapes, min_dim=2)
    assert len(groups) == 7
    s_gguf.close()

    with pytest.raises(FileNotFoundError):
        open_model_source(tmp_path / "does_not_exist.gguf")


def test_gguf_encode_inspect_export_and_info_cli(
    tmp_path: Path, capsys, tiny_hf_llama_factory
) -> None:
    hf_dir = tiny_hf_llama_factory(tmp_path / "hf_model", tied=True)
    src_gguf = tmp_path / "tiny_src.gguf"
    _build_tiny_gguf_from_hf(hf_dir, src_gguf, default_type=GGMLType.Q8_0)

    # 1. gguf-info CLI (--json and text)
    assert cli_main(["gguf-info", str(src_gguf), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["architecture"] == "llama"
    assert info["type_histogram"]["Q8_0"] > 0
    assert info["type_histogram"]["F32"] > 0
    assert any(s["hf_name"].startswith("model.layers.") for s in info["sample_tensors"])

    # 2. encode from GGUF source
    waeq_path = tmp_path / "from_gguf.waeq"
    rc = cli_main([
        "encode",
        str(src_gguf),
        str(waeq_path),
        "--codec", "hybrid",
        "--bits", "6",
        "--hybrid-sub-codec", "spline_quantile",
        "--page-size", "256",
        "--device", "cpu",
        "--quiet",
        "--json",
    ])
    assert rc == 0
    enc = json.loads(capsys.readouterr().out)
    assert enc["total_params"] > 0
    assert enc["summary_metrics"]["weighted_cosine_sim"] > 0.99

    # 3. inspect the archive produced from GGUF
    assert cli_main(["inspect", str(waeq_path), "--verify", "--json"]) == 0
    ins = json.loads(capsys.readouterr().out)
    assert ins["checksum_verified"] is True
    assert ins["model_type"] == "llama"
    assert ins["trajectory_groups"] == 7
    assert ins["tied_weights"] == {"lm_head.weight": "model.embed_tokens.weight"}

    # 4. export-gguf back out with IQ4_NL + per-tensor Q8_0 override on token_embd
    exported_gguf = tmp_path / "exported_iq4nl.gguf"
    rc = cli_main([
        "export-gguf",
        str(waeq_path),
        str(exported_gguf),
        "--like", str(src_gguf),
        "--type", "IQ4_NL",
        "--type-per", "token_embd=Q8_0",
        "--device", "cpu",
        "--quiet",
        "--json",
    ])
    assert rc == 0
    exp = json.loads(capsys.readouterr().out)
    assert exp["type_counts"]["IQ4_NL"] == 28
    assert exp["type_counts"]["Q8_0"] == 1
    assert exp["type_counts"]["F32"] == 9  # 8 layer norms + output_norm

    with GgufReader(src_gguf) as ref_r, GgufReader(exported_gguf) as exp_r:
        assert exp_r.metadata["general.architecture"] == "llama"
        assert exp_r.metadata["llama.block_count"] == 4
        assert set(exp_r.tensors.keys()) == set(ref_r.tensors.keys())
        assert exp_r.tensors["token_embd.weight"].ggml_type == GGMLType.Q8_0
        assert exp_r.tensors["blk.0.attn_q.weight"].ggml_type == GGMLType.IQ4_NL
        assert exp_r.tensors["blk.0.attn_norm.weight"].ggml_type == GGMLType.F32

        ref_q = ref_r.read_tensor("blk.0.attn_q.weight")
        exp_q = exp_r.read_tensor("blk.0.attn_q.weight")
        _, _, _, cos, snr = compute_error_metrics(ref_q, exp_q)
        assert snr > 18.0
        assert cos > 0.99


def test_gguf_info_multi_file_and_text(tmp_path: Path, capsys) -> None:
    p1 = tmp_path / "a.gguf"
    p2 = tmp_path / "b.gguf"
    kvs = [GgufKV("general.architecture", GGUFValueType.STRING, "llama")]
    write_gguf_from_tensors(p1, {"output_norm.weight": np.ones(16, dtype=np.float32)}, kvs)
    write_gguf_from_tensors(p2, {"output_norm.weight": np.ones(32, dtype=np.float32)}, kvs)

    assert cli_main(["gguf-info", str(p1), str(p2), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert isinstance(rows, list) and len(rows) == 2
    assert rows[0]["total_params"] == 16 and rows[1]["total_params"] == 32

    assert cli_main(["gguf-info", str(p1), str(p2)]) == 0
    txt = capsys.readouterr().out
    assert "GGUF File:" in txt and "output_norm.weight -> model.norm.weight" in txt


def test_export_rejects_bad_row_length_but_allows_1d(tmp_path: Path) -> None:
    ref_path = tmp_path / "ref.gguf"
    kvs = [GgufKV("general.architecture", GGUFValueType.STRING, "llama")]
    write_gguf_from_tensors(ref_path, {"output_norm.weight": np.ones(13, dtype=np.float32)}, kvs)

    cfg = CodecConfig(codec="passthrough")
    # 1. Non-multiple 1D tensor succeeds (written as F32)
    waeq_1d = tmp_path / "only_1d.waeq"
    w1 = WaeqWriter(codec_config=cfg, model_config={"model_type": "llama"})
    w1.add_blob(encode_passthrough("model.norm.weight", torch.ones(13), cfg))
    w1.finalize(waeq_1d)
    out_1d = tmp_path / "out_1d.gguf"
    rep = export_waeq_to_gguf(waeq_1d, out_1d, like_path=ref_path, tensor_type="Q4_0")
    assert rep.type_counts == {"F32": 1}

    # 2. Non-multiple 2D tensor is rejected with a clear block-size error
    waeq_bad = tmp_path / "bad_2d.waeq"
    w2 = WaeqWriter(codec_config=cfg, model_config={"model_type": "llama"})
    w2.add_blob(encode_passthrough("model.layers.0.self_attn.q_proj.weight", torch.ones((4, 30)), cfg))
    w2.finalize(waeq_bad)
    with pytest.raises(ValueError, match="block size 32"):
        export_waeq_to_gguf(waeq_bad, tmp_path / "bad.gguf", like_path=ref_path, tensor_type="Q4_0")


def test_moe_3d_expert_mapping_and_skip(tmp_path: Path) -> None:
    gguf_path = tmp_path / "moe.gguf"
    kvs = [
        GgufKV("general.architecture", GGUFValueType.STRING, "glm4moe"),
        GgufKV("glm4moe.expert_count", GGUFValueType.UINT32, 4),
        GgufKV("glm4moe.expert_used_count", GGUFValueType.UINT32, 2),
    ]
    tensors = {
        "blk.0.ffn_gate_exps.weight": np.ones((4, 16, 32), dtype=np.float32),
        "blk.0.attn_norm.weight": np.ones((32,), dtype=np.float32),
    }
    write_gguf_from_tensors(gguf_path, tensors, kvs, default_type=GGMLType.Q8_0)

    with GgufModelSource(gguf_path, skip_moe_experts=False) as src:
        assert "model.layers.0.mlp.experts.gate_proj.weight" in src.tensor_shapes
        assert src.tensor_shapes["model.layers.0.mlp.experts.gate_proj.weight"] == (4, 16, 32)
        assert src.model_config["num_local_experts"] == 4
        t = src.get_tensor("model.layers.0.mlp.experts.gate_proj.weight")
        assert tuple(t.shape) == (4, 16, 32)

    with GgufModelSource(gguf_path, skip_moe_experts=True) as src_skip:
        assert "model.layers.0.mlp.experts.gate_proj.weight" not in src_skip.tensor_shapes
        assert "model.layers.0.input_layernorm.weight" in src_skip.tensor_shapes

