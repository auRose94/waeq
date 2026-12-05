"""Unit tests for the entropy_levels page codec, and for what carries it: trajectories, archives, the runtime."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from waeq.codecs import (
    decode_tensor,
    decode_trajectory_all,
    decode_trajectory_at,
    encode_tensor,
    encode_trajectory,
)
from waeq.codecs.base import pad_to_pages
from waeq.codecs.entropy_levels import (
    PAGES_PER_SEGMENT,
    decode_entropy_levels,
    encode_entropy_levels,
    page_scales,
    unit_values,
)
from waeq.codecs.layer_trajectory import decode_trajectory_basis
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.entropy import cell_indices, find_step, fit_levels, huffman_lengths
from waeq.eval import compare_source_vs_waeq
from waeq.native import native_module
from waeq.runtime import EquationCausalLM
from waeq.types import CodecConfig

needs_native = pytest.mark.skipif(native_module() is None, reason="WoEQ's Python module (woeq_native) is not installed")
GROUP = "model.layers.*.self_attn.q_proj.weight"


def _gaussian(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    """Weights with nothing special about them: independent, of one scale."""
    return torch.from_numpy((np.random.default_rng(seed).standard_normal(shape) * 0.03).astype(np.float32))


def _array(blob, name: str, dtype: str) -> np.ndarray:
    return np.frombuffer(blob.arrays[name], dtype=dtype)


def _cells_by_hand(blob) -> np.ndarray:
    """The cells of a blob, read from its arrays by the definition in docs/entropy-levels.md alone.

    The codes are assigned from the stored lengths as the format says, shortest first and then by
    cell number, and each segment's stream is matched one code word at a time.
    """
    lengths = _array(blob, "code_lengths", "u1").astype(np.int64)
    used = sorted((cell for cell in range(lengths.size) if lengths[cell]), key=lambda cell: (lengths[cell], cell))
    words: dict[str, int] = {}
    code, previous = 0, 0
    for at, cell in enumerate(used):
        code = (code + 1) << int(lengths[cell] - previous) if at else 0
        previous = int(lengths[cell])
        words[format(code, f"0{previous}b")] = cell
    offsets = _array(blob, "segment_offsets", "<u4").tolist()
    stream = blob.arrays["stream"]
    pages, page = int(blob.meta["num_pages"]), int(blob.meta["page_size"])
    cells: list[int] = []
    for segment, start in enumerate(offsets):
        stop = offsets[segment + 1] if segment + 1 < len(offsets) else len(stream)
        bits = "".join(f"{byte:08b}" for byte in stream[start:stop])
        wanted = min(PAGES_PER_SEGMENT, pages - segment * PAGES_PER_SEGMENT) * page
        at, made = 0, 0
        while made < wanted:
            for length in range(1, int(lengths.max()) + 1):
                if bits[at:at + length] in words:
                    cells.append(words[bits[at:at + length]])
                    at += length
                    made += 1
                    break
            else:
                raise AssertionError("bits that are no code")
    return np.array(cells, dtype=np.int64)


def _as_defined(blob, dtype: torch.dtype) -> torch.Tensor:
    """What the definition gives: each weight is its cell's mean times its page's scale."""
    cells = _cells_by_hand(blob)
    pages, page = int(blob.meta["num_pages"]), int(blob.meta["page_size"])
    means = _array(blob, "centroids", "<f4")
    scales = _array(blob, "scale", "<f2").astype(np.float32)
    values = (means[cells].reshape(pages, page) * scales[:, None]).reshape(-1)
    numel = int(np.prod(blob.shape))
    return torch.from_numpy(values[:numel].reshape(blob.shape).copy()).to(dtype)


def _snr_db(truth: torch.Tensor, back: torch.Tensor) -> float:
    return float(10 * torch.log10(truth.double().pow(2).sum() / (truth.double() - back.double()).pow(2).sum()))


def test_the_blob_holds_what_the_definition_says() -> None:
    w = _gaussian(0, (12, 96))
    blob = encode_tensor("w", w, CodecConfig(codec="entropy_levels", bits=4, page_size=128))
    pages, page = int(blob.meta["num_pages"]), int(blob.meta["page_size"])
    assert (pages, page, blob.meta["pad"]) == (9, 128, 0)  # 1152 weights: nine pages of 128
    assert set(blob.arrays) == {"scale", "centroids", "code_lengths", "stream", "segment_offsets"}
    # a page stores its RMS, in float16, as the decoder will read it
    flat = w.numpy().reshape(pages, page)
    rms = np.sqrt(np.square(flat.astype(np.float64)).mean(axis=1)).astype(np.float16)
    assert blob.array_shapes["scale"] == (pages, 1) and blob.array_dtypes["scale"] == "float16"
    np.testing.assert_array_equal(_array(blob, "scale", "<f2").reshape(-1), rms)
    # every weight's cell, read by hand, and the mean of the weights that fall in each cell
    cells = _cells_by_hand(blob)
    lengths = _array(blob, "code_lengths", "u1").astype(np.int64)
    counts = np.bincount(cells, minlength=lengths.size)
    assert cells.size == w.numel() and cells.min() == 0 and cells.max() == lengths.size - 1
    assert np.array_equal(lengths > 0, counts > 0)  # a cell has a code exactly when a weight falls in it
    unit = flat / np.where(rms > 0, rms, 1).astype(np.float32)[:, None]
    means = _array(blob, "centroids", "<f4")
    for cell in range(lengths.size):
        if counts[cell]:
            in_cell = unit.reshape(-1)[cells == cell].astype(np.float64).mean()
            np.testing.assert_allclose(means[cell], in_cell, rtol=1e-6)
    ordered = np.argsort(unit.reshape(-1), kind="stable")
    assert np.all(np.diff(cells[ordered]) >= 0)  # a larger weight never gets a smaller cell
    # the rate: the mean length of the cells' codes, within the target
    assert blob.meta["mean_code_bits"] == pytest.approx(float((lengths * counts).sum() / cells.size))
    assert blob.meta["target_bits"] == 4.0 and blob.meta["mean_code_bits"] <= 4.0
    # the stream is cut into byte-aligned segments of 64 pages
    assert blob.meta["pages_per_segment"] == PAGES_PER_SEGMENT and blob.meta["first_cell"] < 0
    offsets = _array(blob, "segment_offsets", "<u4")
    assert offsets[0] == 0 and offsets.size == -(-pages // PAGES_PER_SEGMENT)
    assert blob.array_dtypes["segment_offsets"] == "uint32"
    assert blob.meta["num_pages"] == pages


def test_a_cell_nothing_falls_in_takes_its_own_midpoint() -> None:
    def levels_and_empties(w: torch.Tensor, bits: int) -> tuple[np.ndarray, np.ndarray, float, int]:
        blob = encode_tensor("w", w, CodecConfig(codec="entropy_levels", bits=bits, page_size=256))
        cells = _cells_by_hand(blob)
        lengths = _array(blob, "code_lengths", "u1").astype(np.int64)
        counts = np.bincount(cells, minlength=lengths.size)
        # the grid is the codec's: the finest whose cells take the rate asked for
        pages, page = int(blob.meta["num_pages"]), int(blob.meta["page_size"])
        scale = _array(blob, "scale", "<f2").astype(np.float32)
        unit = w.numpy().reshape(pages, page) / np.where(scale > 0, scale, 1)[:, None]
        step, first = find_step(unit.reshape(-1), float(bits)), int(blob.meta["first_cell"])
        return _array(blob, "centroids", "<f4"), np.bincount(cells, minlength=lengths.size), step, first

    # the sparse tails of a fine grid
    means, counts, step, first = levels_and_empties(_gaussian(11, (64, 512)), 6)
    empty = np.flatnonzero(counts == 0)
    assert counts[0] > 0 and counts[-1] > 0 and 4 <= empty.size < counts.size // 4
    assert first < 0 < first + counts.size  # the grid starts below zero, so its cells are numbered from below it
    np.testing.assert_allclose(means[empty], (empty + first + 0.5) * step, rtol=1e-6)
    assert np.all(np.diff(means) > 0)  # a table of levels is finite and monotone, used cells and unused alike

    # a wide gap between two clusters: the levels step evenly across it
    rng = np.random.default_rng(12)
    clusters = np.where(rng.random((16, 512)) < 0.5, 1.0, -1.0) + 0.02 * rng.standard_normal((16, 512))
    means, counts, step, first = levels_and_empties(torch.from_numpy(clusters.astype(np.float32)), 4)
    empty = np.flatnonzero(counts == 0)
    used = np.flatnonzero(counts > 0)
    assert empty.size > 50 and empty[0] > used[used < empty[0]].max() and empty[-1] < used[used > empty[-1]].min()
    np.testing.assert_allclose(means[empty], (empty + first + 0.5) * step, rtol=1e-6)
    assert np.all(np.diff(means) > 0)


def test_the_codec_takes_cells_chosen_for_it_with_the_grid_they_came_from() -> None:
    w = _gaussian(13, (37, 300))  # 11,100 weights: 43 pages of 256 and 68 of padding
    config = CodecConfig(codec="entropy_levels", bits=4, page_size=256)
    plain = encode_tensor("w", w, config)
    pages, pad = pad_to_pages(w.reshape(-1), config.page_size)
    scale = page_scales(pages.numpy())
    grid = fit_levels(unit_values(pages.numpy(), scale).reshape(-1), 4.0)
    nearest = torch.from_numpy(cell_indices(unit_values(pages.numpy(), scale), grid.step)[0][: w.numel()])

    # the nearest cells handed back, with the grid or without it: the blob the codec would have made
    assert encode_entropy_levels("w", w, config, indices=nearest, grid=grid) == plain
    assert encode_entropy_levels("w", w, config, indices=nearest) == plain

    # cells chosen another way are stored as given, on the grid's levels, and coded by what is stored
    moved = torch.where(nearest < grid.centroids.size - 1, nearest + 1, nearest - 1)
    other = encode_entropy_levels("w", w, config, indices=moved, grid=grid)
    stored = _cells_by_hand(other)
    assert np.array_equal(stored[: w.numel()], moved.numpy())
    assert stored[w.numel():].tolist() == [int(moved[-1])] * pad  # the padding repeats the last, as the weights do
    assert other.arrays["centroids"] == plain.arrays["centroids"] and other.arrays["scale"] == plain.arrays["scale"]
    counts = np.bincount(stored, minlength=grid.centroids.size)
    lengths = huffman_lengths(counts)
    assert other.meta["mean_code_bits"] == pytest.approx(float((lengths * counts).sum() / stored.size))
    assert abs(other.meta["mean_code_bits"] - 4.0) < 0.05  # the rate moved with the cells, and not by much
    # so a weight comes back at the level its cell was chosen against: the grid's, times its page's scale
    levels = grid.centroids[stored].reshape(pages.shape[0], pages.shape[1]) * scale.astype(np.float32)
    expected = torch.from_numpy(levels.reshape(-1)[: w.numel()].reshape(w.shape).copy())
    assert torch.equal(decode_entropy_levels(other, dtype=torch.float32), expected)

    # cells off the grid, or the wrong number of them, are refused
    for bad in (grid.centroids.size, -1):
        off = moved.clone()
        off[3] = bad
        with pytest.raises(ValueError, match="between 0 and"):
            encode_entropy_levels("w", w, config, indices=off)
    with pytest.raises(ValueError, match="weights of the tensor"):
        encode_entropy_levels("w", w, config, indices=nearest[:-1])
    with pytest.raises(ValueError, match="weights of the tensor"):  # more than the weights and their padding
        encode_entropy_levels("w", w, config, indices=torch.cat([nearest, nearest[: pad + 1]]))
    # cells for the padding too are taken as they come: given the codec's own, the blob is the codec's
    padded = encode_entropy_levels("w", w, config, indices=torch.cat([nearest, nearest[-1:].expand(pad)]), grid=grid)
    assert padded == plain


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_decode_gives_each_weight_its_cells_mean_times_its_pages_scale(dtype: torch.dtype) -> None:
    w = _gaussian(1, (130, 257))  # 33,410 weights: 65 pages and a bit of one
    blob = encode_tensor("w", w, CodecConfig(codec="entropy_levels", bits=4, page_size=512))
    expected = _as_defined(blob, dtype)
    assert torch.equal(decode_entropy_levels(blob, dtype=dtype), expected)
    assert torch.equal(decode_tensor(blob, dtype=dtype), expected)
    assert torch.equal(decode_entropy_levels(blob, dtype=dtype, executor=ThreadPoolExecutor(2)), expected)


@pytest.mark.parametrize("bits", [3, 4, 5, 6])
def test_bits_is_the_mean_code_length_a_weight_is_asked_for(bits: int) -> None:
    w = _gaussian(2, (256, 1024))
    blob = encode_tensor("w", w, CodecConfig(codec="entropy_levels", bits=bits, page_size=512))
    assert blob.meta["mean_code_bits"] == pytest.approx(float(bits), abs=1e-3)
    assert blob.meta["mean_code_bits"] <= bits
    # the payload is the stream, a float16 scale a page, a float32 mean and a code length a cell, and a
    # uint32 offset a segment: nothing else. The stream is the cells' codes and under a byte of padding a segment.
    pages = blob.meta["num_pages"]
    cells, segments = blob.array_shapes["code_lengths"][0], blob.array_shapes["segment_offsets"][0]
    stream = blob.array_shapes["stream"][0]
    assert blob.payload_bytes == stream + 2 * pages + 5 * cells + 4 * segments
    coded = pages * blob.meta["page_size"] * blob.meta["mean_code_bits"]
    assert coded <= 8 * stream <= coded + 8 * segments
    # the scales are 0.031 bits a weight; the rest is the tables, a large share of a tensor this small
    assert bits + 0.031 <= blob.payload_bytes * 8 / w.numel() <= bits + 0.06
    assert _snr_db(w, decode_tensor(blob, dtype=torch.float32)) > {3: 13, 4: 20, 5: 26, 6: 32}[bits]


def test_at_the_size_of_a_four_bit_archive_it_reconstructs_better_than_the_fixed_width_codec() -> None:
    w = _gaussian(3, (256, 1024))
    fixed = encode_tensor("w", w, CodecConfig(codec="spline_quantile", bits=4, page_size=512))
    size = fixed.payload_bytes * 8 / w.numel()  # 4.25 bits a weight, page curves included
    first = encode_tensor("w", w, CodecConfig(codec="entropy_levels", bits=4, code_bits=size, page_size=512))
    beyond_code = first.payload_bytes * 8 / w.numel() - size  # scales, tables, padding
    config = CodecConfig(codec="entropy_levels", bits=4, code_bits=size - beyond_code, page_size=512)
    coded = encode_tensor("w", w, config)
    assert abs(coded.payload_bytes - fixed.payload_bytes) <= fixed.payload_bytes * 0.002
    gained = _snr_db(w, decode_tensor(coded, dtype=torch.float32))
    assert gained - _snr_db(w, decode_tensor(fixed, dtype=torch.float32)) > 2.0
    # 3.7 dB on this data, where the fixed-width code is at its ceiling for scalar quantization


def test_a_page_of_zeros_comes_back_as_zeros_and_a_tensor_of_them_takes_one_bit_a_weight() -> None:
    w = _gaussian(4, (4, 512))
    w[2] = 0.0  # one whole page
    blob = encode_tensor("w", w, CodecConfig(codec="entropy_levels", bits=4, page_size=512))
    back = decode_tensor(blob, dtype=torch.float32)
    assert _array(blob, "scale", "<f2")[2] == 0 and torch.isfinite(back).all()
    assert torch.count_nonzero(back[2]) == 0
    # a tensor that is one value has one used cell, which takes a one-bit code: nothing can cost less
    zeros = encode_tensor("z", torch.zeros(3, 512), CodecConfig(codec="entropy_levels", bits=4, page_size=512))
    means, lengths = _array(zeros, "centroids", "<f4"), _array(zeros, "code_lengths", "u1")
    assert means.size == 1 and lengths.tolist() == [1]
    assert zeros.payload_bytes == 192 + 2 * 3 + 4 + 1 + 4  # the stream, the scales, the mean, the code, one offset
    assert torch.count_nonzero(decode_tensor(zeros, dtype=torch.float32)) == 0


def test_a_tensor_that_is_not_a_whole_number_of_pages_keeps_its_shape() -> None:
    w = _gaussian(5, (7, 100))  # 700 weights: a page of 512 and 188 of the next
    blob = encode_tensor("w", w, CodecConfig(codec="entropy_levels", bits=4, page_size=512))
    assert (blob.meta["num_pages"], blob.meta["pad"]) == (2, 1024 - 700)
    back = decode_tensor(blob, dtype=torch.float32)
    assert back.shape == (7, 100) and torch.equal(back, _as_defined(blob, torch.float32))
    # the padding repeats the last weight, as every page codec's does
    assert torch.equal(decode_entropy_levels(blob, dtype=torch.float32).reshape(-1), back.reshape(-1))


def test_an_empty_tensor_makes_an_empty_blob() -> None:
    blob = encode_tensor("w", torch.zeros(0, 16), CodecConfig(codec="entropy_levels", bits=4, page_size=512))
    assert blob.payload_bytes == 0 and blob.meta["num_pages"] == 0
    assert decode_tensor(blob, dtype=torch.float32).shape == (0, 16)


def test_the_bytes_do_not_depend_on_the_pool() -> None:
    w = _gaussian(6, (32, 256))
    config = CodecConfig(codec="entropy_levels", bits=4, page_size=256)
    plain = encode_entropy_levels("w", w, config)
    with ThreadPoolExecutor(4) as pool:
        pooled = encode_entropy_levels("w", w, config, executor=pool, chunk_pages=3)
    assert plain == pooled


def test_code_bits_sets_a_rate_between_the_widths_and_is_recorded_only_when_set() -> None:
    w = _gaussian(7, (64, 512))
    config = CodecConfig(codec="entropy_levels", bits=4, code_bits=4.5, page_size=512)
    blob = encode_tensor("w", w, config)
    assert blob.meta["target_bits"] == 4.5 and 4.49 < blob.meta["mean_code_bits"] <= 4.5
    assert config.to_dict()["code_bits"] == 4.5 and CodecConfig.from_dict(config.to_dict()) == config
    assert "code_bits" not in CodecConfig().to_dict()
    assert "code_bits" not in CodecConfig(code_bits=0.0).to_dict()
    with pytest.raises(ValueError, match="positive code length"):
        encode_tensor("w", w, CodecConfig(codec="entropy_levels", bits=0, code_bits=-1.0, page_size=512))


def test_an_identity_trajectory_over_the_codec_is_the_tensors_page_coded_one_by_one() -> None:
    rng = np.random.default_rng(8)
    tensors = [torch.from_numpy((rng.standard_normal((8, 96)) * 0.05).astype(np.float32)) for _ in range(6)]
    page = CodecConfig(codec="entropy_levels", bits=4, page_size=128)
    trajectory = CodecConfig(codec="hybrid", hybrid_sub_codec="entropy_levels", trajectory_mode="spline",
                             trajectory_ratio=1.0, bits=4, page_size=128)
    blob = encode_trajectory(GROUP, tensors, trajectory)
    assert blob.meta["sub_codec"] == "entropy_levels"
    assert {"basis_0.scale", "basis_0.stream", "basis_5.code_lengths"} <= set(blob.arrays)
    for k, tensor in enumerate(tensors):
        alone = decode_tensor(encode_tensor(f"{GROUP}.{k}", tensor, page), dtype=torch.float32)
        assert torch.equal(decode_trajectory_basis(blob, k), alone)
        assert torch.equal(decode_trajectory_at(blob, float(k), dtype=torch.float32), alone)
    for k, (whole, one) in enumerate(zip(decode_trajectory_all(blob, dtype=torch.float32), tensors)):
        assert whole.shape == one.shape and _snr_db(one, whole) > 12.0


def _per_layer_snr(tensors: list[torch.Tensor], blob) -> list[float]:
    back = decode_trajectory_all(blob, dtype=torch.float32)
    assert all(torch.isfinite(layer).all() for layer in back)
    return [_snr_db(truth, layer) for truth, layer in zip(tensors, back)]


def test_a_fitted_trajectory_carries_the_codec_and_its_end_options_still_free_the_end_layers() -> None:
    rng = np.random.default_rng(9)
    # a trend across depth, so that a trajectory through eight pages has something to follow
    tensors = [torch.from_numpy((rng.standard_normal((8, 96)) * 0.05 + 0.01 * k).astype(np.float32)) for k in range(8)]

    def trajectory(**options) -> CodecConfig:
        return CodecConfig(codec="hybrid", hybrid_sub_codec="entropy_levels", trajectory_mode="spline",
                           trajectory_ratio=0.5, bits=4, page_size=128, **options)

    plain_blob = encode_trajectory(GROUP, tensors, trajectory())
    freed_blob = encode_trajectory(GROUP, tensors, trajectory(ghost_knots=1, pin_ends=True))
    assert plain_blob.meta["sub_codec"] == freed_blob.meta["sub_codec"] == "entropy_levels"
    assert (plain_blob.meta["num_basis"], freed_blob.meta["num_basis"]) == (4, 6)
    plain, freed = _per_layer_snr(tensors, plain_blob), _per_layer_snr(tensors, freed_blob)
    assert min(plain) > 1.5 and min(freed) > 3.5  # eight pages through four keyframes: the middle keeps its floor
    # the false pages and the pinned ends are page-coded like any keyframe, and the end layers come back at the
    # page codec's precision: 22 and 27 dB here, where they are 8 and 12 without them
    assert freed[0] > plain[0] + 5 and freed[-1] > plain[-1] + 5


def test_a_model_round_trips_through_an_archive_and_generates(tmp_path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "llama_src", tied=True)
    path = tmp_path / "entropy.waeq"
    config = CodecConfig(codec="hybrid", hybrid_sub_codec="entropy_levels", trajectory_mode="spline",
                         trajectory_ratio=1.0, bits=4, code_bits=4.25, page_size=64)
    report = encode_safetensors_model(src_dir, path, config, device="cpu")
    assert report.manifest.codec_config == config
    # 4.28 bits a weight in the pages. The 1D norms are float16 and a 64 by 64 weight carries a code table of
    # its own, so on a model this small the average is a little higher.
    assert report.manifest.bits_per_param < 5.0
    parity = compare_source_vs_waeq(src_dir, path, [torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9, 10]])], device="cpu")
    assert parity.mean_logit_cos > 0.9

    options = dict(device="cpu", residency="compact", verify_checksum=True, decoder="python")
    with EquationCausalLM.from_waeq(path, **options) as lm:
        assert lm.generate("once upon a time", max_new_tokens=4, do_sample=False).generated_tokens > 0
        # the weight the runtime gives a layer is the codec's own, to the bit
        with WaeqReader(path) as reader:
            blob = reader.read_blob(reader.lookup_member("model.layers.0.self_attn.q_proj.weight")[0])
        for k in range(int(blob.meta["num_basis"])):
            from_runtime = lm.eval_layer_trajectory(GROUP, float(k))
            assert torch.equal(from_runtime, decode_trajectory_at(blob, float(k), dtype=from_runtime.dtype))


@needs_native
def test_a_woeq_that_does_not_know_the_codec_leaves_its_tensors_to_python(tmp_path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "llama_src", tied=True)
    path = tmp_path / "entropy.waeq"
    config = CodecConfig(codec="hybrid", hybrid_sub_codec="entropy_levels", trajectory_ratio=1.0, bits=4, page_size=64)
    encode_safetensors_model(src_dir, path, config, device="cpu")
    archive = native_module().Archive(str(path))
    with WaeqReader(path) as reader:
        entries = reader.manifest.entries
    coded = [entry.name for entry in entries if entry.kind == "trajectory" or entry.codec == "entropy_levels"]
    assert len(coded) == 8  # seven trajectories and the embedding
    # the module opens the archive and names exactly its entropy-coded tensors: the 1D norms stay its own
    assert archive.unsupported([entry.name for entry in entries]) == coded
    with EquationCausalLM.from_waeq(path, device="cpu", decoder="auto") as lm:
        assert lm.generate("once upon a time", max_new_tokens=2, do_sample=False).generated_tokens > 0
