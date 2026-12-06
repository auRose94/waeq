"""Unit tests for the standalone .waeq binary container format."""
from __future__ import annotations

import base64
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from waeq.codecs import decode_tensor, decode_trajectory_at, encode_tensor, encode_trajectory
from waeq.container import MAGIC, WaeqReader, WaeqWriter, encode_tokenizer_files, extract_tokenizer_files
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


def test_the_manifest_never_says_infinity(tmp_path: Path) -> None:
    cfg = CodecConfig(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0, bits=4, page_size=128)
    out_path = tmp_path / "metrics.waeq"
    writer = WaeqWriter(codec_config=cfg, model_config={"model_type": "llama"})
    writer.add_blob(encode_tensor("model.norm.weight", torch.randn(64, dtype=torch.float16), cfg), kind="tensor")
    infinite = {"global_rmse": float("inf"), "per_tensor": [{"snr_db": float("-inf"), "cosine_sim": float("nan"), "rmse": 0.25}]}
    writer.finalize(out_path, summary_metrics=infinite)

    raw = out_path.read_bytes()
    assert b"Infinity" not in raw and b"NaN" not in raw
    with WaeqReader(out_path) as reader:
        assert reader.manifest.summary_metrics == {"global_rmse": None, "per_tensor": [{"snr_db": None, "cosine_sim": None, "rmse": 0.25}]}


def test_pages_of_a_tensor_decode_as_they_do_in_the_whole(tmp_path: Path) -> None:
    torch.manual_seed(3)
    for bits in (3, 4, 6):
        cfg = CodecConfig(codec="spline_quantile", bits=bits, num_knots=8, page_size=128)
        weight = torch.randn(10, 600, dtype=torch.float16)  # rows run over pages of 128 elements
        out_path = tmp_path / f"pages{bits}.waeq"
        writer = WaeqWriter(codec_config=cfg, model_config={"model_type": "llama"})
        writer.add_blob(encode_tensor("w", weight, cfg), kind="tensor")
        writer.finalize(out_path)

        with WaeqReader(out_path) as reader:
            whole = decode_tensor(reader.read_blob("w"), device="cpu", dtype=torch.float32).reshape(-1)
            # 6000 elements are 47 pages of 128, the last one short
            for first, last in ((0, 1), (3, 7), (46, 47)):
                pages = decode_tensor(reader.read_pages("w", first, last), device="cpu", dtype=torch.float32)
                held = whole[first * 128 : last * 128]  # the last page's tail is padding, past the tensor
                assert torch.equal(pages[: held.numel()], held), (bits, first, last)
            with pytest.raises(ValueError, match="not pages of a page-coded tensor"):
                reader.read_pages("w", 46, 48)


@pytest.mark.parametrize("positional_reads", [True, False])
def test_reader_serves_many_threads_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, positional_reads: bool) -> None:
    """Threads share one reader, so a read may not depend on where another thread left the file offset.

    The second run takes the path of a platform without positional reads (Windows): seek and read under a lock.
    """
    if not positional_reads:
        monkeypatch.delattr(os, "pread")
    torch.manual_seed(1)
    cfg = CodecConfig(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0, bits=4, page_size=128)
    names = [f"model.layers.{i}.mlp.down_proj.weight" for i in range(24)]
    writer = WaeqWriter(codec_config=cfg, model_config={"model_type": "llama", "hidden_size": 128})
    for index, name in enumerate(names):
        # different sizes, so a thread that reads another's arrays cannot decode it by accident
        writer.add_blob(encode_tensor(name, torch.randn(64 + 8 * index, 128, dtype=torch.float16) * 0.05, cfg), kind="tensor")
    out_path = tmp_path / "many.waeq"
    writer.finalize(out_path)

    with WaeqReader(out_path) as reader:
        expected = {name: decode_tensor(reader.read_blob(name), device="cpu", dtype=torch.float32) for name in names}
        start = threading.Barrier(9)

        def hammer(order: list[str]) -> None:
            start.wait()
            for name in order * 4:
                decoded = decode_tensor(reader.read_blob(name), device="cpu", dtype=torch.float32)
                assert decoded.shape == expected[name].shape and torch.equal(decoded, expected[name]), name

        with ThreadPoolExecutor(8) as executor:
            futures = []
            for seed in range(8):
                order = list(names)
                random.Random(seed).shuffle(order)
                futures.append(executor.submit(hammer, order))
            # hand threads to each other as often as possible: the old seek-then-read failed about
            # once per few hundred reads at the default interval, which a green run could hide
            switch_interval = sys.getswitchinterval()
            sys.setswitchinterval(1e-6)
            try:
                start.wait()
                for future in futures:
                    future.result()
            finally:
                sys.setswitchinterval(switch_interval)


def test_tokenizer_files_bundled_include_a_separate_chat_template(tmp_path: Path) -> None:
    """transformers 5 ships chat templates as their own file; an archive should carry it with the tokenizer."""
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    (tmp_path / "unrelated.txt").write_text("not tokenizer material")
    bundled = encode_tokenizer_files(tmp_path)
    assert set(bundled) == {"tokenizer.json", "chat_template.jinja"}
    assert base64.b64decode(bundled["chat_template.jinja"]) == b"{{ messages }}"


def test_waeq_invalid_magic_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "not_waeq.bin"
    bad.write_bytes(b"BADMAGIC" + b"\x00" * 64)
    with pytest.raises(ValueError, match="Invalid .waeq magic"):
        WaeqReader(bad)
