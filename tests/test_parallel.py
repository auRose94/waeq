"""Unit tests for chunked page-codec primitives and configurable worker threading.

The acceptance criterion throughout: chunked execution must produce byte-identical
blobs, archives, and synthesized weights to the sequential whole-tensor path, for any
worker count, with torch's intra-op thread count restored afterwards.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

from waeq.codecs.base import (
    chunk_page_ranges,
    float_page_block,
    pad_to_pages,
    page_geometry,
    resolve_workers,
    run_chunk_jobs,
    torch_thread_pool,
)
from waeq.codecs.dct_block import decode_dct_block, encode_dct_block
from waeq.codecs.quantile_curve import decode_quantile_curve, encode_quantile_curve
from waeq.codecs.spline_quantile import decode_spline_quantile, encode_spline_quantile
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.math_ops import pack_bits, unpack_bits, unpack_bits_range
from waeq.runtime import EquationCausalLM, EquationWeightStore
from waeq.types import CodecConfig

# Deterministic weights with heavy outliers and a constant stretch, so the assignment
# method reconciliation (monotone vs non-monotone pages) is exercised on every shape.
def _test_weights(numel: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    w = torch.randn(numel, generator=g) * 0.03
    w[0] = 5.0
    w[1] = -7.0
    if numel > 600:
        w[600:800] = 0.0
    return w.to(torch.float16)


_SHAPES = [
    (2048, 512),   # exact multiple of the page size
    (1000, 333),   # not a multiple of page or block size
    (17,),         # 1D: a single shrunken page
    (6420,),       # 1D: many pages plus padding
    (4, 7, 33),    # 3D
    (48, 1000),    # awkward for the block DCT (legacy shape)
]

_CASES = [
    ("quantile_curve", encode_quantile_curve, decode_quantile_curve,
     CodecConfig(codec="quantile_curve", degree=7, page_size=512)),
    ("spline_quantile", encode_spline_quantile, decode_spline_quantile,
     CodecConfig(codec="spline_quantile", num_knots=8, page_size=512)),
    ("spline_quantile_rec", encode_spline_quantile, decode_spline_quantile,
     CodecConfig(codec="spline_quantile", num_knots=8, page_size=512, curve_record=67)),
    ("dct_block_cheb", encode_dct_block, decode_dct_block,
     CodecConfig(codec="dct_block", degree=7, dct_curve="chebyshev", page_size=512)),
    ("dct_block_pchip", encode_dct_block, decode_dct_block,
     CodecConfig(codec="dct_block", num_knots=8, dct_curve="pchip", page_size=512)),
    ("dct_block_pchip_rec", encode_dct_block, decode_dct_block,
     CodecConfig(codec="dct_block", num_knots=8, dct_curve="pchip", page_size=512, curve_record=73)),
    ("dct_block_role_rec", encode_dct_block, decode_dct_block,
     CodecConfig(codec="dct_block", num_knots=8, dct_curve="pchip",
                 dct_page_layout="role_major", page_size=512, curve_record=67)),
]


def _assert_blobs_identical(ref, got: object, tag: str) -> None:
    assert ref.meta == got.meta, tag
    assert ref.arrays == got.arrays, tag
    assert ref.array_shapes == got.array_shapes, tag
    assert ref.array_dtypes == got.array_dtypes, tag


@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize(("label", "encode", "decode", "cfg"), _CASES)
def test_chunked_encode_decode_matches_whole_tensor(
    bits: int,
    label: str,
    encode: object,
    decode: object,
    cfg: CodecConfig,
) -> None:
    torch.manual_seed(0)
    full_cfg = CodecConfig(**{**cfg.__dict__, "bits": bits})
    with ThreadPoolExecutor(max_workers=3) as executor:
        for shape in _SHAPES:
            w = _test_weights(int(np.prod(shape))).reshape(shape)
            ref = encode("w", w, full_cfg)
            got = encode("w", w, full_cfg, executor=executor)
            _assert_blobs_identical(ref, got, f"{label} b={bits} {shape}")
            assert torch.equal(
                decode(ref, dtype=torch.float32),
                decode(got, dtype=torch.float32, executor=executor),
            )
            # Tiny chunks force many small jobs, padding, and re-alignment paths.
            got_tiny = encode("w", w, full_cfg, executor=executor, chunk_pages=3)
            _assert_blobs_identical(ref, got_tiny, f"{label} b={bits} {shape} tiny-chunks")
            assert torch.equal(
                decode(ref, dtype=torch.float32),
                decode(got_tiny, dtype=torch.float32, executor=executor),
            )


def test_unpack_bits_range_matches_whole_unpack_for_all_widths() -> None:
    rng = np.random.default_rng(3)
    for bits in range(1, 9):
        indices = rng.integers(0, 1 << bits, size=517).astype(np.uint8)
        data = pack_bits(indices, bits)
        whole = unpack_bits(data, 517, bits)
        assert np.array_equal(whole, indices)
        for start in (0, 1, 16, 516):
            count = min(7, 517 - start)
            if count <= 0:
                continue
            part = unpack_bits_range(data, start, count, bits)
            assert np.array_equal(part, indices[start : start + count]), (bits, start)


def test_page_geometry_matches_pad_to_pages() -> None:
    for numel, page_size in ((0, 512), (17, 512), (512, 512), (333000, 512), (513, 7)):
        g, num_pages, pad = page_geometry(numel, page_size)
        flat = torch.arange(max(numel, 1), dtype=torch.float32)[:numel]
        pages, pad2 = pad_to_pages(flat, page_size)
        assert pad2 == pad
        if numel == 0:
            assert pages.shape[0] == 0
            continue
        assert pages.shape == (num_pages, g)
        # Chunk slicing reproduces the padded pages exactly.
        got = torch.cat(
            [float_page_block(flat, a, b, g, num_pages, pad)
             for a, b in chunk_page_ranges(num_pages, 2)],
            dim=0,
        )
        assert torch.equal(got.reshape(-1), pages.reshape(-1))
        assert got.shape == pages.shape


def test_resolve_workers_validation_and_auto() -> None:
    assert resolve_workers(1) == 1
    assert resolve_workers(12) == 12
    assert resolve_workers(0) >= 1
    assert resolve_workers(None) >= 1
    with pytest.raises(ValueError, match="workers must be >= 0"):
        resolve_workers(-1)
    with pytest.raises(ValueError, match="workers must be an int"):
        resolve_workers(2.5)


def test_torch_thread_pool_restores_thread_count_and_propagates_errors() -> None:
    prev = torch.get_num_threads()
    with torch_thread_pool(2) as executor:
        assert executor is not None
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == prev
    with torch_thread_pool(1) as executor:
        assert executor is None
        assert torch.get_num_threads() == prev
    with pytest.raises(RuntimeError, match="boom"):
        with torch_thread_pool(3) as executor:
            def _fail() -> None:
                raise RuntimeError("boom")

            run_chunk_jobs([_fail, _fail], executor)
    assert torch.get_num_threads() == prev


def test_fit_page_blocks_parallel_reconciles_non_monotone_pages() -> None:
    # A page with an extreme outlier is non-monotone after the Chebyshev fit; the whole
    # tensor then brute-force assigns every page, and the chunked path must match even
    # for chunks that only contain monotone pages.
    torch.manual_seed(2)
    pages = torch.randn(24, 512) * 0.02
    pages[0, 0] = 100.0
    pages[5, :] = 0.0  # degenerate constant page: searchsorted and argmin can disagree
    cfg = CodecConfig(codec="quantile_curve", bits=4, degree=7, page_size=512)
    flat = pages.reshape(-1)
    ref = encode_quantile_curve("w", flat, cfg)
    with ThreadPoolExecutor(max_workers=4) as executor:
        got = encode_quantile_curve("w", flat, cfg, executor=executor, chunk_pages=4)
    _assert_blobs_identical(ref, got, "non-monotone reconciliation")


def test_encode_model_archive_sha256_identical_across_workers(
    tmp_path: Path,
    tiny_hf_llama_factory,
) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    cfg = CodecConfig(
        codec="hybrid",
        hybrid_sub_codec="dct_block",
        bits=4,
        dct_block_size=16,
        page_size=256,
    )
    shas: dict[int, str] = {}
    prev = torch.get_num_threads()
    for workers in (1, 2, 4):
        path = tmp_path / f"out{workers}.waeq"
        report = encode_safetensors_model(src_dir, path, cfg, device="cpu", workers=workers)
        assert torch.get_num_threads() == prev
        shas[workers] = report.manifest.sha256
        with WaeqReader(path) as reader:
            assert reader.verify_checksum()
    assert shas[1] == shas[2] == shas[4]


def test_record_archive_sha256_identical_across_workers(
    tmp_path: Path,
    tiny_hf_llama_factory,
) -> None:
    # the record needs every page's knots before its tables exist, so the two-pass chunked
    # path must give the blob the whole-tensor path writes, at any worker count. page_size 64:
    # the model's wide matrices hold the 128 pages that clear the 103 where a 67-bit record
    # starts to pay, so the archive really is a record archive.
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    cfg = CodecConfig(
        codec="hybrid",
        hybrid_sub_codec="spline_quantile",
        bits=4,
        num_knots=8,
        page_size=64,
        curve_record=67,
    )
    shas: dict[int, str] = {}
    for workers in (1, 2, 4):
        path = tmp_path / f"record{workers}.waeq"
        report = encode_safetensors_model(src_dir, path, cfg, device="cpu", workers=workers)
        shas[workers] = report.manifest.sha256
        with WaeqReader(path) as reader:
            assert reader.verify_checksum()
            carried = [
                entry
                for entry in reader.manifest.entries
                if "curve_record" in entry.meta
                or any("curve_record" in meta for meta in entry.meta.get("sub_metas") or [])
            ]
            assert carried, "the archive this test is about stores no curve records"
    assert shas[1] == shas[2] == shas[4]


def test_parallel_synthesis_matches_sequential(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    archive = tmp_path / "out.waeq"
    encode_safetensors_model(
        src_dir,
        archive,
        CodecConfig(codec="hybrid", hybrid_sub_codec="spline_quantile", bits=6, page_size=256),
        device="cpu",
        workers=1,
    )
    names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.2.mlp.down_proj.weight",
        "model.embed_tokens.weight",
        "model.layers.1.input_layernorm.weight",
    ]
    runs: dict[object, dict[str, torch.Tensor]] = {}
    prev = torch.get_num_threads()
    for workers in (1, 2, 4):
        with WaeqReader(archive) as reader:
            store = EquationWeightStore(reader, workers=workers)
            got = {n: store.synthesize_tensor(n, device="cpu", dtype=torch.float32) for n in names}
            for x in (0.0, 1.5, 3.0, 3.5):
                got[f"traj@{x}"] = store.synthesize_trajectory_at(
                    "model.layers.*.self_attn.q_proj.weight", x, device="cpu", dtype=torch.float32
                )
            assert torch.get_num_threads() == prev
            runs[workers] = got
            # The decoded-basis cache must decode identically under parallelism too.
            store.cache_decoded_basis = True
            runs[(workers, "cached")] = {
                n: store.synthesize_tensor(n, device="cpu", dtype=torch.float32) for n in names
            }
    base = runs[1]
    for key, got in runs.items():
        if key == 1:
            continue
        for name, tensor in got.items():
            assert torch.equal(base[name], tensor), f"{name} differs for {key}"

    # End-to-end: generation text identical under parallel synthesis.
    with EquationCausalLM.from_waeq(archive, device="cpu", workers=1) as lm1, \
            EquationCausalLM.from_waeq(archive, device="cpu", workers=4) as lm4:
        assert lm1.generate("once upon a time", max_new_tokens=5, do_sample=False).generated_text \
            == lm4.generate("once upon a time", max_new_tokens=5, do_sample=False).generated_text


def test_workers_validation_on_encoder_and_store(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    cfg = CodecConfig(codec="hybrid", bits=4, page_size=256)
    with pytest.raises(ValueError, match="workers"):
        encode_safetensors_model(src_dir, tmp_path / "bad.waeq", cfg, device="cpu", workers=-2)
    archive = tmp_path / "out.waeq"
    encode_safetensors_model(src_dir, archive, cfg, device="cpu")
    with WaeqReader(archive) as reader:
        with pytest.raises(ValueError, match="workers"):
            EquationWeightStore(reader, workers=-1)
        store = EquationWeightStore(reader)
        with pytest.raises(ValueError, match="workers"):
            store.set_workers(-3)
    with pytest.raises(ValueError, match="workers"):
        EquationCausalLM.from_waeq(archive, device="cpu", workers=-1)


def test_auto_workers_resolution_on_store(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src_model", tied=True)
    archive = tmp_path / "out.waeq"
    encode_safetensors_model(
        src_dir, archive, CodecConfig(codec="hybrid", bits=4, page_size=256), device="cpu"
    )
    with WaeqReader(archive) as reader:
        assert EquationWeightStore(reader, workers=0).workers >= 1
        assert EquationWeightStore(reader, workers=None).workers >= 1
        assert EquationWeightStore(reader).workers == 1
