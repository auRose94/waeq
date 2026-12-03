"""Unit tests for the standalone .waeq binary container format."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from waeq.codecs import decode_tensor, decode_trajectory_at, encode_tensor, encode_trajectory
from waeq.container import MAGIC, WaeqReader, WaeqWriter, extract_tokenizer_files
from waeq.types import CodecConfig


def test_waeq_container_roundtrip_and_checksum(tmp_path: Path) -> None:
    torch.manual_seed(1)
    cfg = CodecConfig(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0, bits=4, page_size=128)
    layers = [torch.randn(32, 64, dtype=torch.float16) * 0.05 for _ in range(4)]
    emb = torch.randn(64, 32, dtype=torch.float16) * 0.05

    traj_blob = encode_trajectory("model.layers.*.self_attn.q_proj.weight", layers, cfg)
    emb_blob = encode_tensor("model.embed_tokens.weight", emb, cfg)

    out_path = tmp_path / "model.waeq"
    writer = WaeqWriter(
        codec_config=cfg,
        model_config={"model_type": "llama", "hidden_size": 32},
        tokenizer_files={"tokenizer.json": "e30="},
        tied_weights={"lm_head.weight": "model.embed_tokens.weight"},
    )
    writer.add_blob(
        traj_blob,
        kind="trajectory",
        member_names=tuple(f"model.layers.{i}.self_attn.q_proj.weight" for i in range(4)),
    )
    writer.add_blob(emb_blob, kind="tensor")
    manifest = writer.finalize(out_path, summary_metrics={"global_rmse": 0.001})

    assert out_path.is_file()
    assert out_path.read_bytes()[: len(MAGIC)] == MAGIC
    assert manifest.compression_ratio > 3.0

    with WaeqReader(out_path) as reader:
        assert reader.verify_checksum() is True
        assert reader.manifest.tied_weights["lm_head.weight"] == "model.embed_tokens.weight"

        # Member lookup resolves individual layer names to their trajectory group
        entry, layer_idx = reader.lookup_member("model.layers.2.self_attn.q_proj.weight")
        assert entry.kind == "trajectory"
        assert layer_idx == 2

        # Selective array read only loads basis_2 arrays
        partial_blob = reader.read_blob(entry, array_filter={"basis_2.coeffs", "basis_2.packed_idx"})
        assert set(partial_blob.arrays.keys()) == {"basis_2.coeffs", "basis_2.packed_idx"}
        w2_partial = decode_trajectory_at(partial_blob, 2.0, device="cpu", dtype=torch.float32)
        w2_full = decode_trajectory_at(traj_blob, 2.0, device="cpu", dtype=torch.float32)
        assert torch.allclose(w2_partial, w2_full, atol=0.0)

        # Standalone tensor round-trip
        emb_read = reader.read_blob("model.embed_tokens.weight")
        assert torch.allclose(
            decode_tensor(emb_read, device="cpu", dtype=torch.float32),
            decode_tensor(emb_blob, device="cpu", dtype=torch.float32),
            atol=0.0,
        )

        # Bundled tokenizer extraction
        tok_dir = extract_tokenizer_files(reader.manifest.tokenizer_files, tmp_path / "tok")
        assert (tok_dir / "tokenizer.json").read_text(encoding="utf-8") == "{}"

    # Flip one byte in the payload -> SHA-256 verification must fail
    raw = bytearray(out_path.read_bytes())
    raw[-1] ^= 0xFF
    corrupt_path = tmp_path / "corrupt.waeq"
    corrupt_path.write_bytes(bytes(raw))
    with WaeqReader(corrupt_path) as bad_reader:
        assert bad_reader.verify_checksum() is False


def test_waeq_invalid_magic_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "not_waeq.bin"
    bad.write_bytes(b"BADMAGIC" + b"\x00" * 64)
    with pytest.raises(ValueError, match="Invalid .waeq magic"):
        WaeqReader(bad)
