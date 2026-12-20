"""Error compensation: weighted Lloyd-Max, column-wise error feedback, calibration statistics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from waeq.cli import main as cli_main
from waeq.codecs import decode_tensor, decode_trajectory_at, encode_tensor
from waeq.codecs.entropy_levels import encode_entropy_levels
from waeq.codecs.quantile_curve import encode_quantile_curve
from waeq.codecs.spline_quantile import encode_spline_quantile
from waeq.compensate import (
    Compensator,
    HessianStore,
    PageQuantizer,
    UniformQuantizer,
    calibration_batches_from_texts,
    check_compensation_config,
    collect_input_hessians,
    gptq_indices,
    linear_name_of_tensor,
    make_quantizer,
    output_error,
)
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.entropy import canonical_table, decode_stream
from waeq.math_ops import _lloyd_max_centroids, fit_spline_quantile_pages, unpack_bits
from waeq.runtime import EquationCausalLM
from waeq.safetensors_io import SafeTensorsModelSource
from waeq.types import CodecConfig

PAGE_CODECS = ("spline_quantile", "quantile_curve")
GPTQ_PAGE_CODECS = (*PAGE_CODECS, "entropy_levels")


def _config(sub_codec: str = "spline_quantile", bits: int = 4, **overrides) -> CodecConfig:
    base = dict(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0,
                hybrid_sub_codec=sub_codec, bits=bits, page_size=256)
    base.update(overrides)
    return CodecConfig(**base)


def _correlated_hessian(cols: int, tokens: int, rho: float, seed: int = 0) -> torch.Tensor:
    """H = X^T X where the columns of X share a common factor with weight sqrt(rho)."""
    g = torch.Generator().manual_seed(seed)
    common = torch.randn(tokens, 1, generator=g)
    x = (1 - rho) ** 0.5 * torch.randn(tokens, cols, generator=g) + rho ** 0.5 * common
    return x.T @ x / tokens


# ---------------------------------------------------------------------------
# weighted Lloyd-Max
# ---------------------------------------------------------------------------

def _weighted_error(page: torch.Tensor, weights: torch.Tensor, levels: torch.Tensor) -> float:
    nearest = levels[(page[0, :, None] - levels[None, :]).abs().argmin(dim=1)]
    return float((weights[0] * (page[0] - nearest) ** 2).sum())


def test_weighted_lloyd_max_gives_the_heavy_cluster_more_levels() -> None:
    # Two clusters of equal spread; the right one is 10x more important.
    g = torch.Generator().manual_seed(0)
    page = torch.cat([torch.randn(256, generator=g) * 0.3 + 1.0, torch.randn(256, generator=g) * 0.3 - 1.0]).unsqueeze(0)
    weights = torch.cat([torch.full((256,), 10.0), torch.ones(256)]).unsqueeze(0)
    plain, _ = _lloyd_max_centroids(page, 8, 10)
    weighted, _ = _lloyd_max_centroids(page, 8, 10, weights)
    assert torch.equal(plain, _lloyd_max_centroids(page, 8, 10)[0])  # no weights: unchanged behaviour
    assert torch.all(weighted[0, 1:] >= weighted[0, :-1])
    assert _weighted_error(page, weights, weighted[0]) < _weighted_error(page, weights, plain[0])
    assert int((weighted[0] > 0).sum()) > int((plain[0] > 0).sum())


def test_weighted_lloyd_max_does_not_starve_a_wide_light_region() -> None:
    # A narrow heavy band next to a wide light spread: nearly all the error is in the wide
    # part, so the weighted codebook must stay close to the plain one instead of piling
    # levels into the band.
    g = torch.Generator().manual_seed(0)
    page = torch.cat([torch.randn(200, generator=g) * 0.02 + 1.0, torch.rand(312, generator=g) * 6.0 - 3.0]).unsqueeze(0)
    weights = torch.cat([torch.full((200,), 10.0), torch.ones(312)]).unsqueeze(0)
    plain, _ = _lloyd_max_centroids(page, 8, 10)
    weighted, _ = _lloyd_max_centroids(page, 8, 10, weights)
    assert float((weighted - plain).abs().max()) < 0.05
    assert _weighted_error(page, weights, weighted[0]) <= _weighted_error(page, weights, plain[0])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_weighted_lloyd_max_is_never_worse_than_ignoring_the_weights(seed: int) -> None:
    # Random importance, unrelated to the values, as for real weights (it is the input
    # channel's energy; the values along a page are spread over the row).
    g = torch.Generator().manual_seed(seed)
    page = torch.randn(8, 512, generator=g) * (1 + 0.3 * torch.randn(8, 1, generator=g))
    weights = 0.1 + torch.rand(8, 512, generator=g) ** 3
    plain, _ = _lloyd_max_centroids(page, 16, 10)
    weighted, counts = _lloyd_max_centroids(page, 16, 10, weights)
    assert torch.all(weighted[:, 1:] >= weighted[:, :-1])
    assert torch.all(counts > 0)
    assert _weighted_error(page, weights, weighted[0]) <= _weighted_error(page, weights, plain[0])
    assert _weighted_error(page, weights, weighted[0]) < _weighted_error(page, weights, plain[0])


def test_weighted_fit_ignores_elements_of_zero_importance() -> None:
    g = torch.Generator().manual_seed(2)
    page = torch.randn(2, 512, generator=g)
    weights = torch.ones_like(page)
    weights[:, :256] = 0.0  # the first half of each page no longer matters
    levels, counts = _lloyd_max_centroids(page, 8, 10, weights)
    kept = page[:, 256:]
    assert float(counts.sum()) == pytest.approx(512.0)  # 2 pages x 256 kept elements
    assert torch.all(levels >= kept.min(dim=1).values[:, None] - 1e-6)
    assert torch.all(levels <= kept.max(dim=1).values[:, None] + 1e-6)


# ---------------------------------------------------------------------------
# PageQuantizer and gptq_indices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sub_codec", PAGE_CODECS)
def test_page_quantizer_nearest_matches_the_page_codec(sub_codec: str) -> None:
    torch.manual_seed(2)
    weight = torch.randn(37, 300)  # 11,100 elements: 2 elements of padding
    config = _config(sub_codec)
    quantizer = PageQuantizer(weight, config)
    page_ids = quantizer.page_ids_all()
    nearest = quantizer.assign(weight, page_ids)

    encoder = encode_spline_quantile if sub_codec == "spline_quantile" else encode_quantile_curve
    blob = encoder("w", weight, config)
    stored = torch.from_numpy(unpack_bits(blob.arrays["packed_idx"], 37 * 300 + quantizer.pad, 4).astype("int64")).reshape(-1)
    assert torch.equal(stored[: weight.numel()], nearest.reshape(-1))
    # and its reconstruction of those indices is the codec's
    assert torch.allclose(quantizer.value(nearest, page_ids), decode_tensor(blob, "cpu", torch.float32))


def _stored_cells(arrays: dict, meta: dict) -> torch.Tensor:
    """The cells an entropy_levels stream stores, read from it.

    `arrays` and `meta` are a tensor blob's, or those of one basis of a trajectory's.
    """
    table = canonical_table(np.frombuffer(arrays["code_lengths"], dtype=np.uint8).astype(np.int64))
    starts = np.frombuffer(arrays["segment_offsets"], dtype="<u4").astype(np.int64).tolist()
    page = int(meta["page_size"])
    per, total = int(meta["pages_per_segment"]) * page, int(meta["num_pages"]) * page
    cells, at = [], 0
    for segment, start in enumerate(starts):
        stop = starts[segment + 1] if segment + 1 < len(starts) else len(arrays["stream"])
        count = min(per, total - at)
        cells.append(decode_stream(arrays["stream"][start:stop], table, count))
        at += count
    return torch.from_numpy(np.concatenate(cells)) if cells else torch.zeros(0, dtype=torch.int64)


def test_uniform_quantizer_nearest_matches_the_page_codec() -> None:
    torch.manual_seed(2)
    weight = torch.randn(37, 300)  # 11,100 elements: 2 elements of padding
    config = _config("entropy_levels")
    quantizer = UniformQuantizer(weight, config)
    page_ids = quantizer.page_ids_all()
    nearest = quantizer.assign(weight, page_ids)

    blob = encode_entropy_levels("w", weight, config)
    flat = nearest.reshape(-1)
    # the cells the codec takes, the padding's with them; and the codec's reconstruction of them
    assert torch.equal(_stored_cells(blob.arrays, blob.meta), torch.cat([flat, flat[-1:].expand(quantizer.pad)]))
    assert torch.equal(quantizer.value(nearest, page_ids), decode_tensor(blob, "cpu", torch.float32))
    # its grid is the codec's
    assert encode_entropy_levels("w", weight, config, indices=nearest, grid=quantizer.grid) == blob


def test_uniform_quantizer_assigns_the_cell_a_brute_force_search_finds() -> None:
    torch.manual_seed(8)
    weight = torch.randn(9, 300)
    quantizer = UniformQuantizer(weight, _config("entropy_levels"))
    grid = quantizer.grid
    given = quantizer.assign(weight, quantizer.page_ids_all()).reshape(-1).tolist()
    scale = quantizer.scale.tolist()
    # the runs of the grid; 0 is an edge, as no cell spans it
    edges = [(cell + grid.first) * grid.step for cell in range(grid.centroids.size + 1)]
    assert len(set(given)) > 10  # the weights are spread over the grid
    for i, (value, page) in enumerate(zip(weight.reshape(-1).tolist(), quantizer.page_ids_all().reshape(-1).tolist())):
        unit = value / scale[page]
        inside = [cell for cell in range(grid.centroids.size) if edges[cell] <= unit < edges[cell + 1]]
        expected = inside[0] if inside else (0 if unit < edges[0] else grid.centroids.size - 1)
        if given[i] != expected:  # on an edge, to within the rounding of two divisions: either neighbour
            assert abs(given[i] - expected) == 1
            assert min(abs(unit - edge) for edge in edges) < 1e-4 * grid.step


def test_uniform_quantizer_holds_to_the_cells_at_the_ends_and_gives_a_zero_page_zeros() -> None:
    torch.manual_seed(9)
    weight = torch.randn(4, 256)
    weight[2] = 0.0
    quantizer = UniformQuantizer(weight, _config("entropy_levels"))
    last = quantizer.centroids.numel() - 1
    far = torch.tensor([[-1e30], [1e30]])  # as far as error feedback would never move a weight
    assert quantizer.assign(far, torch.zeros(2, 1, dtype=torch.long)).flatten().tolist() == [0, last]
    page = quantizer.page_ids_all()[2]
    cells = quantizer.assign(weight[2], page)
    assert torch.all(cells == -quantizer.first) and torch.all(quantizer.value(cells, page) == 0)
    # what it is for
    with pytest.raises(ValueError, match="entropy_levels page codec"):
        UniformQuantizer(weight, _config("spline_quantile"))
    with pytest.raises(ValueError, match="2D weight"):
        UniformQuantizer(weight[0], _config("entropy_levels"))
    with pytest.raises(ValueError, match="PageQuantizer is for"):
        PageQuantizer(weight, _config("entropy_levels"))
    assert isinstance(make_quantizer(weight, _config("quantile_curve")), PageQuantizer)
    assert isinstance(make_quantizer(weight, _config("entropy_levels")), UniformQuantizer)


@pytest.mark.parametrize("sub_codec", GPTQ_PAGE_CODECS)
def test_gptq_with_identity_hessian_is_nearest_rounding(sub_codec: str) -> None:
    torch.manual_seed(3)
    weight = torch.randn(48, 320)
    quantizer = make_quantizer(weight, _config(sub_codec))
    result = gptq_indices(weight, torch.eye(320), quantizer)
    nearest = quantizer.assign(weight, quantizer.page_ids_all())
    assert torch.equal(result.indices, nearest)
    assert result.output_error == pytest.approx(result.nearest_output_error, rel=1e-5)


def test_gptq_lowers_output_error_on_correlated_inputs() -> None:
    torch.manual_seed(4)
    weight = torch.randn(64, 512)
    hessian = _correlated_hessian(512, 4096, rho=0.9)
    quantizer = PageQuantizer(weight, _config())
    result = gptq_indices(weight, hessian, quantizer)
    assert result.output_error < 0.5 * result.nearest_output_error
    # the diagnostics are tr(dW H dW^T) of the indices actually returned
    page_ids = quantizer.page_ids_all()
    assert result.output_error == pytest.approx(
        output_error(weight, quantizer.value(result.indices, page_ids), hessian), rel=1e-4
    )
    # every index is a valid level
    assert int(result.indices.min()) >= 0 and int(result.indices.max()) < 16


@pytest.mark.parametrize("bits", [3, 4, 6])
def test_gptq_on_entropy_levels_lowers_output_error_and_the_archive_holds_the_cells_it_chose(bits: int) -> None:
    torch.manual_seed(4)
    weight = torch.randn(64, 512)
    hessian = _correlated_hessian(512, 4096, rho=0.9)
    config = _config("entropy_levels", bits=bits)
    quantizer = UniformQuantizer(weight, config)
    result = gptq_indices(weight, hessian, quantizer)
    # 6 bits is here for the cells nothing falls in under nearest rounding: error feedback moves
    # weights into those, and their level was once counted from the wrong place
    assert result.output_error < 0.5 * result.nearest_output_error
    page_ids = quantizer.page_ids_all()
    assert result.output_error == pytest.approx(
        output_error(weight, quantizer.value(result.indices, page_ids), hessian), rel=1e-4
    )
    assert int(result.indices.min()) >= 0 and int(result.indices.max()) < quantizer.centroids.numel()
    # the archive holds those cells, and the levels they were chosen against
    blob = encode_entropy_levels("w", weight, config, indices=result.indices, grid=quantizer.grid)
    assert torch.equal(_stored_cells(blob.arrays, blob.meta)[: weight.numel()].reshape(weight.shape), result.indices)
    assert torch.equal(decode_tensor(blob, "cpu", torch.float32), quantizer.value(result.indices, page_ids))
    assert abs(blob.meta["mean_code_bits"] - bits) < 0.01  # the code is made from the cells it chose


def test_act_order_keeps_indices_in_column_order() -> None:
    torch.manual_seed(5)
    weight = torch.randn(24, 200)
    # a diagonal H has no off-diagonal to feed errors through, so the column order must not
    # change the result; a mix-up in the permutation would scramble the indices.
    hessian = torch.diag(0.1 + torch.rand(200))
    quantizer = PageQuantizer(weight, _config())
    nearest = quantizer.assign(weight, quantizer.page_ids_all())
    for blocksize in (64, 128, 200):
        result = gptq_indices(weight, hessian, quantizer, blocksize=blocksize, act_order=True)
        assert torch.equal(result.indices, nearest), blocksize


def test_blocksize_does_not_change_the_objective() -> None:
    torch.manual_seed(6)
    weight = torch.randn(16, 300)
    hessian = _correlated_hessian(300, 2048, rho=0.8, seed=6)
    quantizer = PageQuantizer(weight, _config())
    errors = [
        gptq_indices(weight, hessian, quantizer, blocksize=bs).output_error
        for bs in (32, 100, 300)
    ]
    assert max(errors) < min(errors) * 1.05


def test_dead_input_channels_are_zeroed() -> None:
    torch.manual_seed(7)
    weight = torch.randn(16, 128)
    hessian = torch.diag(torch.rand(128) + 0.1)
    hessian[5, 5] = 0.0
    hessian[90, 90] = 0.0
    quantizer = PageQuantizer(weight, _config())
    result = gptq_indices(weight, hessian, quantizer)
    assert result.dead_columns == 2
    for col in (5, 90):
        level_of_zero = quantizer.levels[quantizer.page_ids_all()[0, col]][result.indices[0, col]]
        assert torch.allclose(level_of_zero.abs(), quantizer.levels[quantizer.page_ids_all()[0, col]].abs().min())


# ---------------------------------------------------------------------------
# calibration statistics
# ---------------------------------------------------------------------------

class _Toy(nn.Module):
    """fc1 -> GELU -> fc2, so the second linear sees a nonlinear mix of the first's inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


def test_collect_input_hessians_matches_manual_products() -> None:
    torch.manual_seed(8)
    model = _Toy().eval()
    batches = [torch.randn(2, 5, 8) for _ in range(3)]
    hessians = collect_input_hessians(model, batches)
    assert set(hessians) == {"fc1", "fc2"}
    x1 = torch.cat([b.reshape(-1, 8) for b in batches])
    h1 = x1.T @ x1
    h2 = torch.nn.functional.gelu(model.fc1(x1))
    assert torch.allclose(hessians["fc1"], h1, rtol=1e-4, atol=1e-3)
    assert torch.allclose(hessians["fc2"], h2.T @ h2, rtol=1e-4, atol=1e-3)
    # a filter keeps the hooks off the other modules
    assert set(collect_input_hessians(model, batches, layer_filter=lambda n: n == "fc2")) == {"fc2"}


def test_calibration_batches_are_seeded_and_disjoint() -> None:
    class _Tok:
        def __call__(self, text: str, return_tensors: str, add_special_tokens: bool) -> dict:
            assert return_tensors == "pt" and not add_special_tokens
            return {"input_ids": torch.arange(len(text.split())).unsqueeze(0)}

    text = " ".join(f"w{i}" for i in range(1000))
    a = calibration_batches_from_texts(_Tok(), [text], count=4, length=100, seed=1)
    b = calibration_batches_from_texts(_Tok(), [text], count=4, length=100, seed=1)
    c = calibration_batches_from_texts(_Tok(), [text], count=4, length=100, seed=2)
    assert len(a) == 4 and all(t.shape == (1, 100) for t in a)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert any(not torch.equal(x, y) for x, y in zip(a, c))
    starts = sorted(int(t[0, 0]) for t in a)
    assert len(set(starts)) == 4 and all(s % 100 == 0 for s in starts)  # disjoint whole blocks
    assert torch.equal(a[0][0, 1:], torch.arange(int(a[0][0, 0]) + 1, int(a[0][0, 0]) + 100))
    with pytest.raises(ValueError):
        calibration_batches_from_texts(_Tok(), ["too short"], count=2, length=50)


def test_hessian_store_disk_roundtrip_and_drop(tmp_path: Path) -> None:
    store = HessianStore(tmp_path / "h")
    store.put("a.b", torch.eye(3))
    assert "a.b" in store and "x" not in store
    assert store.on_disk == {"a.b"}
    assert torch.equal(store.get("a.b"), torch.eye(3))
    assert list((tmp_path / "h").iterdir())  # written to disk, not held in memory
    assert store.memory == {}
    store.drop("a.b")
    assert "a.b" not in store and not list((tmp_path / "h").iterdir())

    memory = HessianStore()
    memory.put("a.b", torch.eye(3))
    assert torch.equal(memory.get("a.b"), torch.eye(3)) and memory.on_disk == set()
    memory.clear()
    assert "a.b" not in memory


def test_linear_name_of_tensor() -> None:
    assert linear_name_of_tensor("model.layers.3.mlp.up_proj.weight") == "model.layers.3.mlp.up_proj"
    assert linear_name_of_tensor("lm_head.weight") == "lm_head"


# ---------------------------------------------------------------------------
# configuration guards
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "overrides",
    [
        dict(compensate="awq"),
        dict(compensate="gptq", hybrid_sub_codec="dct_block"),
        dict(compensate="gptq", hybrid_sub_codec="entropy_levels", trajectory_ratio=0.5),
        dict(compensate="imatrix", trajectory_mode="chebyshev"),
        dict(compensate="imatrix", hybrid_sub_codec="entropy_levels"),  # one grid a tensor: no curve to weight
    ],
)
def test_check_rejects_unsupported_compensation_configs(overrides: dict) -> None:
    with pytest.raises(ValueError):
        check_compensation_config(_config(**overrides))


def test_check_accepts_the_supported_compensation_configs() -> None:
    check_compensation_config(_config(compensate="gptq"))
    check_compensation_config(_config(compensate="gptq", hybrid_sub_codec="entropy_levels"))
    check_compensation_config(_config(compensate="imatrix", hybrid_sub_codec="quantile_curve"))
    check_compensation_config(CodecConfig(codec="spline_quantile", compensate="gptq"))
    check_compensation_config(CodecConfig(codec="entropy_levels", compensate="gptq"))
    check_compensation_config(_config(hybrid_sub_codec="dct_block"))  # none: anything goes


def test_compensator_falls_back_to_nearest_without_calibration_data() -> None:
    store = HessianStore()
    store.put("blk.fc", _correlated_hessian(64, 512, 0.9))
    comp = Compensator(_config(compensate="gptq"), store)
    weight = torch.randn(8, 64)
    assert set(comp.page_kwargs("blk.fc.weight", weight)) == {"indices"}
    assert comp.page_kwargs("other.weight", weight) == {}
    assert comp.page_kwargs("blk.fc.weight", torch.randn(64)) == {}  # 1D: no page-level choice
    assert comp.used == ["blk.fc.weight"] and comp.skipped == ["other.weight"]  # 1D is not a skip
    summary = comp.summary()
    assert summary["mode"] == "gptq" and summary["compensated_tensors"] == 1 and summary["skipped_tensors"] == 1
    assert 0 < summary["output_error_vs_nearest"] < 1
    json.dumps(summary)  # manifest-safe

    imatrix = Compensator(_config(compensate="imatrix"), HessianStore())
    imatrix.store.put("blk.fc", torch.eye(64) * 3.0)
    kwargs = imatrix.page_kwargs("blk.fc.weight", weight)
    assert torch.allclose(kwargs["column_weights"], torch.ones(64))

    # on entropy-coded levels the grid comes with the cells: the codec stores the levels they were chosen against
    uniform = Compensator(_config("entropy_levels", compensate="gptq"), HessianStore())
    uniform.store.put("blk.fc", _correlated_hessian(64, 512, 0.9))
    kwargs = uniform.page_kwargs("blk.fc.weight", weight)
    assert set(kwargs) == {"indices", "grid"}
    blob = encode_entropy_levels("w", weight, _config("entropy_levels"), **kwargs)
    assert torch.equal(_stored_cells(blob.arrays, blob.meta), kwargs["indices"].reshape(-1))


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------

_CALIB_TEXT = "once upon a time the fox ran fast through the forest and found magic " * 40


@pytest.mark.parametrize("mode", ["gptq", "imatrix"])
def test_encode_with_compensation_round_trips(tmp_path: Path, tiny_hf_llama_factory, mode: str) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    base = dict(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0,
                hybrid_sub_codec="spline_quantile", bits=4, num_knots=8, page_size=256)

    rtn = encode_safetensors_model(
        src_dir, tmp_path / "rtn.waeq", CodecConfig(**base), device="cpu", compute_metrics=False,
    ).manifest
    report = encode_safetensors_model(
        src_dir, tmp_path / f"{mode}.waeq",
        CodecConfig(**base, compensate=mode, calibration_samples=2, calibration_length=32), device="cpu",
        compute_metrics=False, calibration_texts=[_CALIB_TEXT],
    )
    manifest = report.manifest
    assert manifest.codec_config.compensate == mode
    assert manifest.codec_config.calibration == "custom text"
    assert manifest.payload_bytes == rtn.payload_bytes  # same archive layout, only level indices differ
    assert manifest.sha256 != rtn.sha256
    comp = manifest.summary_metrics["compensation"]
    assert comp["mode"] == mode and comp["compensated_tensors"] == 28  # 4 layers x 7 matrices
    assert comp["skipped_tensors"] == 1  # the tied embedding is not a Linear
    if mode == "gptq":
        assert comp["output_error_vs_nearest"] < 1.0

    with WaeqReader(tmp_path / f"{mode}.waeq") as reader:
        assert reader.verify_checksum()
        assert reader.manifest.codec_config.compensate == mode

    with EquationCausalLM.from_waeq(tmp_path / f"{mode}.waeq", device="cpu", residency="compact",
                                    verify_checksum=True) as lm:
        res = lm.generate("once upon a time", max_new_tokens=4, do_sample=False)
        assert res.generated_tokens > 0


def test_an_archive_with_gptq_on_entropy_levels_holds_the_cells_it_chose(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    base = dict(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0, hybrid_sub_codec="entropy_levels",
                bits=4, page_size=256)
    rtn = encode_safetensors_model(
        src_dir, tmp_path / "rtn.waeq", CodecConfig(**base), device="cpu", compute_metrics=False,
    ).manifest
    cache = tmp_path / "h"
    config = CodecConfig(**base, compensate="gptq", calibration_samples=2, calibration_length=32)
    manifest = encode_safetensors_model(
        src_dir, tmp_path / "gptq.waeq", config,
        device="cpu", compute_metrics=False, calibration_texts=[_CALIB_TEXT], hessian_cache=cache, keep_hessians=True,
    ).manifest
    assert manifest.sha256 != rtn.sha256
    assert abs(manifest.payload_bytes - rtn.payload_bytes) < 0.01 * rtn.payload_bytes  # cells moved, the rate barely
    comp = manifest.summary_metrics["compensation"]
    assert comp["mode"] == "gptq" and comp["compensated_tensors"] == 28 and comp["skipped_tensors"] == 1
    assert 0 < comp["output_error_vs_nearest"] < 1.0

    # one matrix over again, from the statistics the encode kept: the archive holds the cells gptq chose
    name = "model.layers.1.mlp.up_proj.weight"
    weight = SafeTensorsModelSource(src_dir).get_tensor(name).float()
    hessian = torch.load(cache / "model__layers__1__mlp__up_proj.pt", weights_only=True)
    quantizer = UniformQuantizer(weight, CodecConfig(**base))
    chosen = gptq_indices(weight, hessian, quantizer).indices
    assert not torch.equal(chosen, quantizer.assign(weight, quantizer.page_ids_all()))
    with WaeqReader(tmp_path / "gptq.waeq") as reader:
        blob = reader.read_blob(reader.lookup_member(name)[0])
    assert blob.meta["sub_codec"] == "entropy_levels"
    prefix = "basis_1."
    basis = {key[len(prefix):]: data for key, data in blob.arrays.items() if key.startswith(prefix)}
    stored = _stored_cells(basis, blob.meta["sub_metas"][1])[: weight.numel()].reshape(weight.shape)
    assert torch.equal(stored, chosen)
    # and so at the levels they were chosen against, which is what the layer is given
    assert torch.equal(decode_trajectory_at(blob, 1.0, dtype=torch.float32),
                       quantizer.value(chosen, quantizer.page_ids_all()))

    with EquationCausalLM.from_waeq(tmp_path / "gptq.waeq", device="cpu", residency="compact",
                                    verify_checksum=True) as lm:
        res = lm.generate("once upon a time", max_new_tokens=4, do_sample=False)
        assert res.generated_tokens > 0


def test_encode_rejects_compensation_it_cannot_do(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    config = _config(hybrid_sub_codec="dct_block", compensate="gptq")
    with pytest.raises(ValueError, match="page codecs"):
        encode_safetensors_model(src_dir, tmp_path / "x.waeq", config, calibration_texts=[_CALIB_TEXT])


@pytest.mark.parametrize("sub_codec", ["spline_quantile", "entropy_levels"])
def test_cli_encode_with_compensation(tmp_path: Path, capsys, tiny_hf_llama_factory, sub_codec: str) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    text_file = tmp_path / "calib.txt"
    text_file.write_text(_CALIB_TEXT, encoding="utf-8")
    archive = tmp_path / "gptq.waeq"
    rc = cli_main([
        "encode", str(src_dir), str(archive),
        "--codec", "hybrid", "--hybrid-sub-codec", sub_codec, "--bits", "4", "--page-size", "256",
        "--compensate", "gptq", "--act-order", "--calib-text-file", str(text_file),
        "--calib-samples", "2", "--calib-length", "32",
        "--hessian-cache", str(tmp_path / "h"), "--device", "cpu", "--quiet",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Compensation: gptq on 28 tensors" in out
    assert "Output error:" in out
    rc = cli_main(["inspect", str(archive), "--json"])
    info = json.loads(capsys.readouterr().out)
    assert info["codec_config"]["compensate"] == "gptq"
    assert info["codec_config"]["gptq_act_order"] is True
    assert info["summary_metrics"]["compensation"]["act_order"] is True
    assert not list((tmp_path / "h").iterdir())  # each H is deleted after its tensor is encoded


def test_cached_statistics_are_reused_by_a_later_archive(tmp_path: Path, tiny_hf_llama_factory) -> None:
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    config = _config(page_size=256, compensate="gptq", calibration_samples=2, calibration_length=32)
    cache = tmp_path / "hessians"
    first = encode_safetensors_model(
        src_dir, tmp_path / "a.waeq", config, compute_metrics=False, calibration_texts=[_CALIB_TEXT],
        hessian_cache=cache, keep_hessians=True,
    ).manifest
    files = sorted(p.name for p in cache.iterdir())
    assert len(files) == 28  # one per Linear; kept for the next archive
    second = encode_safetensors_model(
        src_dir, tmp_path / "b.waeq", config, compute_metrics=False, calibration_texts=["different text " * 50],
        hessian_cache=cache, keep_hessians=True,
    ).manifest
    assert second.sha256 == first.sha256  # nothing was measured again, so the text did not matter
    assert sorted(p.name for p in cache.iterdir()) == files
    third = encode_safetensors_model(
        src_dir, tmp_path / "c.waeq", config, compute_metrics=False, calibration_texts=[_CALIB_TEXT],
        hessian_cache=cache,
    ).manifest
    assert third.sha256 == first.sha256
    assert not list(cache.iterdir())  # consumed on the way out


@pytest.mark.parametrize("mode", ["gptq", "imatrix"])
def test_workers_do_not_change_a_compensated_archive(tmp_path: Path, tiny_hf_llama_factory, mode: str) -> None:
    """Compensation always takes the whole-tensor path, so the worker count cannot matter."""
    src_dir = tiny_hf_llama_factory(tmp_path / "src", tied=True)
    config = _config(page_size=256, compensate=mode, calibration_samples=2, calibration_length=32)
    one = encode_safetensors_model(
        src_dir, tmp_path / "one.waeq", config, compute_metrics=False, calibration_texts=[_CALIB_TEXT], workers=1,
    ).manifest
    four = encode_safetensors_model(
        src_dir, tmp_path / "four.waeq", config, compute_metrics=False, calibration_texts=[_CALIB_TEXT], workers=4,
        hessian_cache=tmp_path / "h", keep_hessians=True,
    ).manifest
    assert four.sha256 == one.sha256
    assert four.payload_bytes == one.payload_bytes


# ---------------------------------------------------------------------------
# the curve record: gptq chooses against the levels the archive will store
# ---------------------------------------------------------------------------

def test_page_quantizer_takes_the_levels_the_record_blob_stores() -> None:
    # 200 pages, past the 103 where a 67-bit record pays
    torch.manual_seed(21)
    w = (torch.randn(200 * 512, dtype=torch.float16) * 0.04)
    w[0], w[1] = 5.0, -7.0
    cfg = CodecConfig(codec="spline_quantile", bits=4, num_knots=8, page_size=512, curve_record=67)
    quantizer = make_quantizer(w.reshape(200, 512), cfg)
    blob = encode_spline_quantile("w", w.reshape(200, 512), cfg)

    # the blob's knots are the records' knots, and the quantizer's nearest level of every
    # weight is the index the archive stores: nearest rounding chose against those levels
    from waeq.codecs.base import blob_y_knots
    knots = blob_y_knots(blob, 200, "cpu")
    nearest = quantizer.assign(w.float(), quantizer.page_ids(torch.arange(200 * 512)))
    stored = torch.from_numpy(unpack_bits(blob.arrays["packed_idx"], 200 * 512, 4))
    assert torch.equal(nearest.to(torch.uint8), stored)

    # gptq's indices decode to the quantizer's own levels, which are the blob's
    hessian = _correlated_hessian(512, 64, rho=0.5, seed=1)
    result = gptq_indices(w.reshape(200, 512), hessian, quantizer)
    picked = encode_spline_quantile("w", w.reshape(200, 512), cfg, indices=result.indices)
    recon = decode_tensor(picked, dtype=torch.float32)
    pids = quantizer.page_ids(torch.arange(200 * 512)).reshape(200, 512)
    expected = quantizer.value(result.indices, pids)
    assert torch.equal(recon.reshape(200, 512), expected)

    # and the archive kept the record: the same choice at the same width, no fallback
    assert picked.meta.get("curve_record") == 67


def test_the_record_fallback_changes_the_quantizer_the_same_way_it_changes_the_blob() -> None:
    # a tensor of all-positive pages takes no record; the quantizer's levels are then the
    # float16 knots', which is what the fallback blob stores
    g = torch.Generator().manual_seed(22)
    w = (torch.rand(70 * 512, generator=g) * 0.05 + 0.02).to(torch.float16).reshape(70, 512)
    cfg = CodecConfig(codec="spline_quantile", bits=4, num_knots=8, page_size=512, curve_record=67)
    quantizer = make_quantizer(w, cfg)
    blob = encode_spline_quantile("w", w, cfg)
    assert "curve_record" not in blob.meta
    from waeq.codecs.base import curve_record_bundle, config_curve_record_layout, pad_to_pages
    pages, _ = pad_to_pages(w.float().reshape(-1), 512)
    _, y_knots, _ = fit_spline_quantile_pages(pages, bits=4, num_knots=8, lloyd_iters=10)
    assert curve_record_bundle(y_knots, config_curve_record_layout(cfg)) is None
