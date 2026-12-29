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
from waeq.types import CodecConfig, ModelManifest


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


@pytest.mark.parametrize("positional_reads", [True, False])
def test_reader_serves_many_threads_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, positional_reads: bool) -> None:
    """Threads share one reader, so a read may not depend on where another thread left the file offset.

    The second run takes the path of a platform without positional reads (Windows): seek and read under a lock.
    """
    if not positional_reads:
        # nothing to take away where the platform has none: it already takes that path
        monkeypatch.delattr(os, "pread", raising=False)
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


def test_container_round_trips_a_trajectory_with_false_knots_and_pinned_ends(tmp_path: Path) -> None:
    # The decoders build the spline from whatever knots the manifest lists, so the false knots ask
    # nothing of the format: K + 2 basis tensors and a knot list that runs past both ends of the pages.
    torch.manual_seed(2)
    cfg = CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", trajectory_ratio=0.5, ghost_knots=1,
                      pin_ends=True, bits=4, page_size=128)
    layers = [torch.randn(32, 64, dtype=torch.float16) * 0.05 for _ in range(16)]
    blob = encode_trajectory("model.layers.*.self_attn.q_proj.weight", layers, cfg)
    writer = WaeqWriter(codec_config=cfg, model_config={"model_type": "llama", "hidden_size": 32})
    writer.add_blob(blob, kind="trajectory",
                    member_names=tuple(f"model.layers.{i}.self_attn.q_proj.weight" for i in range(16)))
    out_path = tmp_path / "ends.waeq"
    writer.finalize(out_path)

    with WaeqReader(out_path) as reader:
        assert reader.verify_checksum() is True
        assert reader.manifest.codec_config == cfg
        entry, layer_idx = reader.lookup_member("model.layers.15.self_attn.q_proj.weight")
        assert (entry.kind, layer_idx) == ("trajectory", 15)
        read = reader.read_blob(entry)
        assert read.meta["x_knots"][0] == -1.0 and read.meta["x_knots"][-1] == 16.0
        assert read.meta["num_basis"] == 10 and read.meta["pin_ends"] is True
        for x in (-0.5, 0.0, 1.0, 8.0, 15.0, 15.5):
            assert torch.equal(decode_trajectory_at(read, x, device="cpu", dtype=torch.float32),
                               decode_trajectory_at(blob, x, device="cpu", dtype=torch.float32)), x


def test_container_round_trips_the_entropy_levels_codec(tmp_path: Path) -> None:
    # The codec's arrays are typed byte blobs the container already carries, so it asks nothing of the format.
    torch.manual_seed(3)
    cfg = CodecConfig(codec="entropy_levels", bits=4, code_bits=4.219, page_size=128)
    blob = encode_tensor("model.layers.0.mlp.down_proj.weight", torch.randn(40, 192, dtype=torch.float32) * 0.05, cfg)
    writer = WaeqWriter(codec_config=cfg, model_config={"model_type": "llama", "hidden_size": 40})
    writer.add_blob(blob, kind="tensor")
    out_path = tmp_path / "entropy.waeq"
    writer.finalize(out_path)

    with WaeqReader(out_path) as reader:
        assert reader.verify_checksum() is True
        assert reader.manifest.codec_config == cfg  # code_bits included, as it was set
        read = reader.read_blob(reader.manifest.entries[0])
        assert read.arrays == blob.arrays and read.meta == blob.meta and read.array_dtypes == blob.array_dtypes
        assert torch.equal(decode_tensor(read, dtype=torch.float32), decode_tensor(blob, dtype=torch.float32))


def test_container_round_trips_the_curve_record_config_both_ways(tmp_path: Path) -> None:
    # the record's meta travels in the blob and the width in the manifest; an archive that does
    # not ask for a record keeps the manifest text it always had
    torch.manual_seed(5)
    cfg = CodecConfig(codec="spline_quantile", bits=4, num_knots=8, page_size=128, curve_record=67)
    # 200 pages, past the 103 where a 67-bit record and its tables are smaller than the knots
    w = (torch.randn(200 * 128, dtype=torch.float16) * 0.05)
    blob = encode_tensor("model.layers.0.mlp.down_proj.weight", w, cfg)
    writer = WaeqWriter(codec_config=cfg, model_config={"model_type": "llama", "hidden_size": 128})
    writer.add_blob(blob, kind="tensor")
    out_path = tmp_path / "record.waeq"
    writer.finalize(out_path)

    with WaeqReader(out_path) as reader:
        assert reader.verify_checksum() is True
        assert reader.manifest.codec_config == cfg
        assert reader.manifest.codec_config.to_dict()["curve_record"] == 67
        read = reader.read_blob(reader.manifest.entries[0])
        assert read.meta["curve_record"] == 67 and read.arrays == blob.arrays
        assert torch.equal(decode_tensor(read, dtype=torch.float32), decode_tensor(blob, dtype=torch.float32))

    plain_cfg = CodecConfig(codec="spline_quantile", bits=4, num_knots=8, page_size=128)
    plain_blob = encode_tensor("model.layers.0.mlp.down_proj.weight", w, plain_cfg)
    plain_writer = WaeqWriter(codec_config=plain_cfg, model_config={"model_type": "llama", "hidden_size": 128})
    plain_writer.add_blob(plain_blob, kind="tensor")
    plain_path = tmp_path / "plain.waeq"
    plain_writer.finalize(plain_path)
    with WaeqReader(plain_path) as reader:
        assert reader.manifest.codec_config == plain_cfg
        assert "curve_record" not in reader.manifest.codec_config.to_dict()


def test_a_payload_written_to_a_file_as_it_is_makes_the_same_archive(tmp_path: Path) -> None:
    """`payload_to`: for an archive too large to hold in memory, the payload goes to a file as it
    is made and is copied after the header at `finalize`, which removes it; the archive is the one
    the writer in memory makes, to the byte."""
    torch.manual_seed(5)
    cfg = CodecConfig(codec="spline_quantile", bits=6, page_size=512)
    blobs = [encode_tensor(f"model.layers.{i}.mlp.gate_proj.weight", torch.randn(96, 64, dtype=torch.float16) * 0.05, cfg) for i in range(3)]

    def fill(writer: WaeqWriter, out: Path) -> ModelManifest:
        for blob in blobs:
            writer.add_blob(blob)
        return writer.finalize(out)

    held = fill(WaeqWriter(codec_config=cfg, model_config={"model_type": "llama"}), tmp_path / "held.waeq")
    payload = tmp_path / "part" / "payload.bin"
    streamed = fill(WaeqWriter(codec_config=cfg, model_config={"model_type": "llama"}, payload_to=payload), tmp_path / "streamed.waeq")
    assert held.sha256 == streamed.sha256
    assert not payload.exists()
    assert (tmp_path / "held.waeq").read_bytes() == (tmp_path / "streamed.waeq").read_bytes()
    with WaeqReader(tmp_path / "streamed.waeq") as reader:
        assert reader.verify_checksum() is True
