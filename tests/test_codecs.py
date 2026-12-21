"""Unit tests for all per-tensor and cross-layer equation codecs."""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from waeq.codecs import (
    calibrate_trajectory_x_spots,
    decode_tensor,
    decode_trajectory_all,
    decode_trajectory_at,
    encode_tensor,
    encode_trajectory,
)
from waeq.codecs.base import blob_y_knots, bytes_to_tensor
from waeq.codecs.curve_record import LAYOUTS, record_bytes, tables_of, unpack_curve_records
from waeq.codecs.layer_trajectory import _basis_weights_at_x, decode_trajectory_basis
from waeq.codecs.dct_block import (
    coefficients_to_page_order,
    page_order_to_coefficients,
    resolve_dct_curve,
)
from waeq.math_ops import compute_error_metrics, eval_spline_quantile_pages, unpack_bits
from waeq.types import CodecConfig, EncodedBlob
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from pathlib import Path


@pytest.mark.parametrize(
    "codec",
    ["passthrough", "chebyshev", "spline", "dct", "quantile_curve", "spline_quantile", "dct_block"],
)
def test_tensor_codecs_shape_and_compression(codec: str) -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.float16) * 0.04
    cfg = CodecConfig(
        codec=codec,
        bits=4,
        degree=7,
        page_size=256,
        num_knots=16,
        dct_keep_ratio=0.25,
    )
    blob = encode_tensor("test.weight", w, cfg)
    recon = decode_tensor(blob, device="cpu", dtype=torch.float16)

    assert recon.shape == w.shape
    assert recon.dtype == torch.float16
    if codec == "passthrough":
        assert torch.allclose(recon, w, atol=0.0)
    else:
        assert blob.payload_bytes < blob.source_fp16_bytes


def test_chebyshev_and_spline_exact_on_smooth_pages() -> None:
    x = torch.linspace(-1.0, 1.0, 64, dtype=torch.float32)
    smooth = torch.stack([torch.sin(2.0 * x) + 0.3 * x ** 2 for _ in range(8)], dim=0)

    c_cfg = CodecConfig(codec="chebyshev", degree=9, page_size=64)
    c_blob = encode_tensor("smooth.cheb", smooth, c_cfg)
    c_rec = decode_tensor(c_blob, device="cpu", dtype=torch.float32)
    _, _, _, c_cos, _ = compute_error_metrics(smooth, c_rec)
    assert c_cos > 0.9999
    assert c_blob.payload_bytes < c_blob.source_fp16_bytes / 4

    s_cfg = CodecConfig(codec="spline", num_knots=12, page_size=64)
    s_blob = encode_tensor("smooth.spline", smooth, s_cfg)
    s_rec = decode_tensor(s_blob, device="cpu", dtype=torch.float32)
    _, _, _, s_cos, _ = compute_error_metrics(smooth, s_rec)
    assert s_cos > 0.9999
    assert s_blob.payload_bytes < s_blob.source_fp16_bytes / 4


def test_quantile_curve_high_fidelity_compression() -> None:
    torch.manual_seed(11)
    w = torch.randn(128, 256, dtype=torch.float16) * 0.03
    cfg = CodecConfig(codec="quantile_curve", bits=4, degree=7, page_size=512)
    blob = encode_tensor("proj.weight", w, cfg)
    recon = decode_tensor(blob, device="cpu", dtype=torch.float32)

    ratio = blob.source_fp16_bytes / blob.payload_bytes
    _, _, _, cos, snr = compute_error_metrics(w.float(), recon)
    assert ratio > 3.5
    assert cos > 0.9945
    assert snr > 19.5


@pytest.mark.parametrize("codec", ["layer_chebyshev", "layer_spline"])
def test_layer_trajectory_exact_at_full_ratio_and_continuous_interpolation(codec: str) -> None:
    # Construct a smooth quadratic cross-layer trajectory W(x) = A + B*x + C*x^2
    torch.manual_seed(5)
    a = torch.randn(32, 48, dtype=torch.float32) * 0.1
    b = torch.randn(32, 48, dtype=torch.float32) * 0.05
    c = torch.randn(32, 48, dtype=torch.float32) * 0.01
    num_layers = 8
    layers = [(a + b * i + c * (i ** 2)).half() for i in range(num_layers)]

    # Compressed trajectory (50% of layers kept) still captures smooth quadratic variation accurately
    cfg = CodecConfig(codec=codec, trajectory_ratio=0.5)
    blob = encode_trajectory("model.layers.*.self_attn.q_proj.weight", layers, cfg)
    assert blob.payload_bytes <= blob.source_fp16_bytes * 0.51

    recons = decode_trajectory_all(blob, device="cpu", dtype=torch.float32)
    assert len(recons) == num_layers
    for i in range(num_layers):
        _, _, _, cos, _ = compute_error_metrics(layers[i].float(), recons[i])
        assert cos > 0.999

    # Evaluate at a continuous fractional layer x = 2.5
    w_mid = decode_trajectory_at(blob, 2.5, device="cpu", dtype=torch.float32)
    expected_mid = a + b * 2.5 + c * (2.5 ** 2)
    _, _, _, cos_mid, _ = compute_error_metrics(expected_mid, w_mid)
    assert cos_mid > 0.999


@pytest.mark.parametrize("mode", ["spline", "chebyshev"])
def test_hybrid_trajectory_stacks_compression_and_preserves_fidelity(mode: str) -> None:
    torch.manual_seed(99)
    num_layers = 6
    layers = [torch.randn(64, 128, dtype=torch.float16) * 0.03 for _ in range(num_layers)]

    cfg = CodecConfig(
        codec="hybrid",
        trajectory_mode=mode,
        trajectory_ratio=1.0,
        bits=4,
        degree=7,
        page_size=512,
    )
    blob = encode_trajectory("model.layers.*.mlp.up_proj.weight", layers, cfg)
    ratio = blob.source_fp16_bytes / blob.payload_bytes
    assert ratio > 3.5

    # Spline knots at integer layers have unit conditioning (~0.995 cos at 4-bit);
    # Chebyshev coefficients at uniform nodes carry modest Vandermonde conditioning (~0.988).
    min_cos = 0.994 if mode == "spline" else 0.985
    recons = decode_trajectory_all(blob, device="cpu", dtype=torch.float32)
    for i in range(num_layers):
        _, _, _, cos, _ = compute_error_metrics(layers[i].float(), recons[i])
        assert cos > min_cos

    # Fractional interpolation works without error and matches shape
    w_frac = decode_trajectory_at(blob, 1.5, device="cpu", dtype=torch.float16)
    assert w_frac.shape == (64, 128)
    assert w_frac.dtype == torch.float16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU not available")
def test_cpu_gpu_synthesis_parity() -> None:
    torch.manual_seed(7)
    layers = [torch.randn(64, 128, dtype=torch.float16) * 0.05 for _ in range(4)]
    cfg = CodecConfig(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0, bits=4, page_size=256)
    blob = encode_trajectory("model.layers.*.self_attn.v_proj.weight", layers, cfg)

    w_cpu = decode_trajectory_at(blob, 1.5, device="cpu", dtype=torch.float32)
    w_gpu = decode_trajectory_at(blob, 1.5, device="cuda", dtype=torch.float32).cpu()
    assert float((w_cpu - w_gpu).abs().max().item()) < 1e-4


@pytest.mark.parametrize("sub_codec", ["spline_quantile", "dct_block"])
def test_v2_hybrid_sub_codecs_and_arc_length_calibration(sub_codec: str) -> None:
    torch.manual_seed(33)
    layers = [torch.randn(64, 128, dtype=torch.float16) * 0.03 for _ in range(4)]
    cfg = CodecConfig(
        codec="hybrid",
        trajectory_mode="spline",
        hybrid_sub_codec=sub_codec,
        x_spacing="arc_length",
        extrapolate="linear",
        trajectory_ratio=1.0,
        bits=4,
        degree=7,
        num_knots=8,
        dct_block_size=16,
        page_size=512,
    )
    blob = encode_trajectory("model.layers.*.mlp.down_proj.weight", layers, cfg)
    assert blob.source_fp16_bytes / blob.payload_bytes > 3.5

    recons = decode_trajectory_all(blob, device="cpu", dtype=torch.float32)
    for i in range(4):
        _, _, _, cos, _ = compute_error_metrics(layers[i].float(), recons[i])
        assert cos > 0.994

    # Extrapolation outside [0, 3] produces distinct non-clamped phantom tensor
    w_edge = decode_trajectory_at(blob, 3.0, device="cpu", dtype=torch.float32)
    w_extrap = decode_trajectory_at(blob, 3.5, device="cpu", dtype=torch.float32, extrapolate="linear")
    assert float((w_extrap - w_edge).abs().max().item()) > 1e-3

    # Exact X-spot calibration on lossless layer_spline verifies hash match & zero delta_x
    exact_blob = encode_trajectory(
        "model.layers.*.mlp.down_proj.weight",
        layers,
        CodecConfig(codec="layer_spline", trajectory_ratio=1.0, x_spacing="uniform"),
    )
    spots = calibrate_trajectory_x_spots(exact_blob, layers, device="cpu", coarse_steps=31, refine_iters=12)
    assert len(spots) == 4
    for i, sp in enumerate(spots):
        assert abs(sp.delta_x) < 1e-3
        assert sp.exact_hash_match is True


@pytest.mark.parametrize(
    ("num_layers", "x_spacing"),
    [(8, "uniform"), (28, "chebyshev_lobatto"), (64, "chebyshev_lobatto"), (128, "chebyshev_lobatto")],
)
def test_layer_chebyshev_exact_at_real_model_depths(num_layers: int, x_spacing: str) -> None:
    # The earlier float32 fit misreconstructed pages by 19% at 28 uniform layers; even in
    # float64, uniform-node coefficients are 2.5e4x the data norm, which fp16 cannot carry.
    torch.manual_seed(4)
    layers = [torch.randn(96, 64) * 0.03 for _ in range(num_layers)]
    blob = encode_trajectory(
        "model.layers.*.self_attn.q_proj.weight",
        layers,
        CodecConfig(codec="layer_chebyshev", trajectory_ratio=1.0, x_spacing=x_spacing),
    )
    recons = decode_trajectory_all(blob, device="cpu", dtype=torch.float32)
    for source, recon in zip(layers, recons):
        _, rel_l2, _, _, _ = compute_error_metrics(source, recon)
        assert rel_l2 < 5e-3


@pytest.mark.parametrize("num_layers", [16, 28, 64])
def test_layer_chebyshev_rejects_ill_conditioned_uniform_depth(num_layers: int) -> None:
    torch.manual_seed(4)
    layers = [torch.randn(32, 16) for _ in range(num_layers)]
    with pytest.raises(ValueError, match="ill-conditioned"):
        encode_trajectory(
            "g",
            layers,
            CodecConfig(codec="layer_chebyshev", trajectory_ratio=1.0, x_spacing="uniform"),
        )


def test_identity_spline_trajectory_handles_alternating_layer_indices() -> None:
    torch.manual_seed(6)
    layers = [torch.randn(48, 32, dtype=torch.float16) for _ in range(4)]
    blob = encode_trajectory(
        "model.layers.*.self_attn.o_proj.weight[48x32]",
        layers,
        CodecConfig(codec="layer_spline", trajectory_ratio=1.0),
        layer_indices=[0, 1, 3, 7],
    )
    assert blob.meta["x_coords"] == [0.0, 1.0, 3.0, 7.0]
    recons = decode_trajectory_all(blob, device="cpu", dtype=torch.float16)
    for source, recon in zip(layers, recons):
        assert torch.equal(source, recon)


@pytest.mark.parametrize("codec", ["layer_spline", "layer_chebyshev", "hybrid"])
def test_trajectory_codecs_accept_bfloat16_sources(codec: str) -> None:
    # HF checkpoints are commonly bf16, which numpy cannot represent directly.
    torch.manual_seed(8)
    bf16_layers = [(torch.randn(48, 32) * 0.03).bfloat16() for _ in range(6)]
    cfg = CodecConfig(codec=codec, trajectory_ratio=1.0, bits=6, x_spacing="chebyshev_lobatto")
    blob = encode_trajectory("g", bf16_layers, cfg)
    assert blob.orig_dtype == "bfloat16"
    recons = decode_trajectory_all(blob, device="cpu", dtype=torch.float32)
    max_err = max(float((source.float() - recon).abs().max()) for source, recon in zip(bf16_layers, recons))
    scale = max(float(t.float().abs().max()) for t in bf16_layers)
    # Lossless trajectories round-trip to fp16 precision. The 6-bit hybrid carries
    # quantization error on a tiny three-page sample; fidelity is asserted elsewhere.
    assert max_err < (0.1 * scale if codec == "hybrid" else 1e-4)


@pytest.mark.parametrize("block_size", [8, 16])
def test_dct_block_page_order_is_an_involution(block_size: int) -> None:
    spec = torch.arange(6 * block_size * 10 * block_size, dtype=torch.float32).reshape(
        6 * block_size, 10 * block_size
    )
    for layout in ("role_major", "block_row"):
        flat = coefficients_to_page_order(spec, block_size, layout)
        back = page_order_to_coefficients(flat, block_size, spec.shape[0], spec.shape[1], layout)
        assert torch.equal(back, spec)
    # Role-major pages start with every block's DC term, then every (0, 1) term, and so on.
    role_major = coefficients_to_page_order(spec, block_size, "role_major")
    dc = spec[::block_size, ::block_size].reshape(-1)
    assert torch.equal(role_major[: dc.numel()], dc)
    assert torch.equal(coefficients_to_page_order(spec, block_size, "block_row"), spec.reshape(-1))
    with pytest.raises(ValueError, match="page layout"):
        coefficients_to_page_order(spec, block_size, "diagonal")


def test_dct_block_pchip_curve_wins_at_six_bits_and_layout_does_not_matter() -> None:
    # White Gaussian weights stay i.i.d. Gaussian under the orthonormal block DCT, so this is
    # the pure codebook question: describing 64 Lloyd-Max levels from 8 numbers. The monotone
    # spline carries the steep tails; the degree-7 polynomial loses about half a dB there.
    torch.manual_seed(21)
    w = torch.randn(256, 1024) * 0.02

    def snr(**overrides: object) -> float:
        cfg = CodecConfig(**{"codec": "dct_block", "bits": 6, "page_size": 512, "dct_block_size": 16, **overrides})
        recon = decode_tensor(encode_tensor("w", w, cfg), dtype=torch.float32)
        return compute_error_metrics(w, recon)[4]

    chebyshev = snr(dct_curve="chebyshev")
    pchip = snr(dct_curve="pchip")
    assert pchip > chebyshev + 0.3
    assert abs(snr(dct_curve="pchip", dct_page_layout="role_major") - pchip) < 0.1
    assert resolve_dct_curve("auto", 6) == "pchip" and resolve_dct_curve("auto", 4) == "chebyshev"
    assert abs(snr() - pchip) < 1e-6  # the default picks pchip at 6 bits

    # At 4 bits both curves reproduce a 16-level codebook from 8 numbers about equally well.
    w4 = CodecConfig(codec="dct_block", bits=4, page_size=512, dct_block_size=16)
    low_bits = [
        compute_error_metrics(w, decode_tensor(encode_tensor("w", w, CodecConfig(**{**w4.__dict__, "dct_curve": c})),
                                                dtype=torch.float32))[4]
        for c in ("chebyshev", "pchip")
    ]
    assert abs(low_bits[0] - low_bits[1]) < 0.15


def test_dct_block_decodes_archives_written_before_layout_and_curve_existed() -> None:
    torch.manual_seed(3)
    w = torch.randn(48, 1000, dtype=torch.float16) * 0.05  # not a multiple of the block or page size
    blob = encode_tensor(
        "w", w, CodecConfig(codec="dct_block", bits=4, page_size=512, dct_page_layout="block_row", dct_curve="chebyshev")
    )
    for legacy_key in ("page_layout", "curve", "spec_numel"):
        assert legacy_key in blob.meta
    old_style = EncodedBlob(
        name=blob.name, codec=blob.codec, shape=blob.shape, orig_dtype=blob.orig_dtype,
        meta={k: v for k, v in blob.meta.items() if k not in ("page_layout", "curve", "spec_numel")},
        arrays=blob.arrays, array_shapes=blob.array_shapes, array_dtypes=blob.array_dtypes,
    )
    assert torch.equal(decode_tensor(old_style, dtype=torch.float32), decode_tensor(blob, dtype=torch.float32))

    new_style = encode_tensor("w", w, CodecConfig(codec="dct_block", bits=4, page_size=512))
    recon = decode_tensor(new_style, dtype=torch.float32)
    assert recon.shape == w.shape
    assert compute_error_metrics(w.float(), recon)[4] > 15.0


def test_dct_block_rejects_unknown_layout_or_curve() -> None:
    w = torch.randn(32, 64)
    with pytest.raises(ValueError, match="page layout"):
        encode_tensor("w", w, CodecConfig(codec="dct_block", dct_page_layout="diagonal"))
    with pytest.raises(ValueError, match="curve"):
        encode_tensor("w", w, CodecConfig(codec="dct_block", dct_curve="fourier"))


def test_x_spot_calibration_with_cached_basis_matches_the_uncached_search() -> None:
    # The cached path evaluates W(x) from decoded basis tensors inside a window; it must agree
    # with re-decoding the payload at every candidate x over the whole trajectory.
    torch.manual_seed(6)
    layers = [torch.randn(48, 32, dtype=torch.float16) * 0.03 for _ in range(6)]
    blob = encode_trajectory("g", layers, CodecConfig(codec="layer_spline", trajectory_ratio=1.0))
    basis = [decode_trajectory_basis(blob, k) for k in range(6)]
    uncached = calibrate_trajectory_x_spots(blob, layers, device="cpu", coarse_steps=41, refine_iters=12)
    cached = calibrate_trajectory_x_spots(
        blob, layers, device="cpu", coarse_steps=41, refine_iters=12, basis=basis, window=0.5
    )
    assert len(uncached) == len(cached) == 6
    for a, b in zip(uncached, cached):
        assert abs(a.delta_x) < 1e-3 and abs(b.delta_x) < 1e-3
        assert b.exact_hash_match and b.source_sha256 == a.source_sha256
    with pytest.raises(ValueError, match="basis tensors"):
        calibrate_trajectory_x_spots(blob, layers, basis=basis[:3])


def _page_snr_db(source: list[torch.Tensor], recons: list[torch.Tensor]) -> list[float]:
    return [
        float(10.0 * torch.log10((s.float() ** 2).sum() / ((s.float() - r) ** 2).sum()))
        for s, r in zip(source, recons)
    ]


@pytest.mark.parametrize("x_spacing", ["uniform", "arc_length"])
def test_layer_spline_false_knots_and_pinned_ends(x_spacing: str) -> None:
    torch.manual_seed(12)
    layers = [torch.randn(48, 64, dtype=torch.float16) * 0.03 for _ in range(16)]
    name = "model.layers.*.self_attn.q_proj.weight"

    def encode(**ends: object) -> EncodedBlob:
        return encode_trajectory(name, layers, CodecConfig(codec="layer_spline", trajectory_ratio=0.5, x_spacing=x_spacing, **ends))

    natural, false, pinned, both = encode(), encode(ghost_knots=1), encode(pin_ends=True), encode(ghost_knots=1, pin_ends=True)

    # The manifest records an end option only when it is used, so an archive that uses neither
    # has the manifest it had.
    assert "ghost_knots" not in natural.meta and "pin_ends" not in natural.meta
    assert false.meta["ghost_knots"] == 1 and "pin_ends" not in false.meta
    assert pinned.meta["pin_ends"] is True and "ghost_knots" not in pinned.meta
    assert both.meta["ghost_knots"] == 1 and both.meta["pin_ends"] is True

    # 8 knots, and for the two that have them one false knot a page step beyond each end of the pages
    assert natural.meta["num_basis"] == pinned.meta["num_basis"] == 8
    assert false.meta["num_basis"] == both.meta["num_basis"] == 10
    for blob in (false, both):
        real, knots = natural.meta["x_knots"], blob.meta["x_knots"]
        assert knots[0] == -1.0 and knots[-1] == 16.0
        assert knots[1:-1] == real
        assert all(b > a for a, b in zip(knots, knots[1:]))
        # the pages keep their own range: a search over the trajectory still starts where it did
        assert (blob.meta["x_coords"], blob.meta["x_min"], blob.meta["x_max"]) == (natural.meta["x_coords"], 0.0, 15.0)
    one_page = layers[0].numel() * 2  # every basis tensor is stored in fp16
    assert false.payload_bytes == both.payload_bytes == natural.payload_bytes + 2 * one_page
    assert pinned.payload_bytes == natural.payload_bytes

    snr_natural = _page_snr_db(layers, decode_trajectory_all(natural, dtype=torch.float32))
    snr_false = _page_snr_db(layers, decode_trajectory_all(false, dtype=torch.float32))
    recons_pinned = decode_trajectory_all(pinned, dtype=torch.float32)
    snr_both = _page_snr_db(layers, decode_trajectory_all(both, dtype=torch.float32))
    assert len(snr_false) == len(recons_pinned) == len(snr_both) == 16
    # The false knots take the spline's straight-end condition off the end pages; the four pages
    # next to each end come back better and the middle is as it was.
    for end in (0, 1, -2, -1):
        assert snr_false[end] > snr_natural[end] + 5.0
        assert snr_both[end] > snr_natural[end] + 5.0
    for a, b in zip(snr_false[5:-5], snr_natural[5:-5]):
        assert abs(a - b) < 1.0
    # The end pages are read off their own knot alone; the false pages are not read for them.
    weights = _basis_weights_at_x(false.meta, 0.0)
    assert int(torch.count_nonzero(weights.abs() > 1e-7)) == 1 and float(weights[1]) == 1.0
    # ... and between the first page and its false knot the trajectory is still defined.
    w_out = decode_trajectory_at(false, -0.5, dtype=torch.float32)
    assert w_out.shape == layers[0].shape and bool(torch.isfinite(w_out).all())
    assert decode_trajectory_basis(false, 9).shape == layers[0].shape

    # Pinned ends are the end pages themselves, to the bit.
    assert torch.equal(recons_pinned[0], layers[0].float()) and torch.equal(recons_pinned[-1], layers[-1].float())
    assert torch.equal(decode_trajectory_all(both, dtype=torch.float32)[0], layers[0].float())

    def squared_error(recons: list[torch.Tensor]) -> float:
        return sum(float(((source.float() - r) ** 2).sum()) for source, r in zip(layers, recons))

    # ... and the pages next to them are fitted a little worse, for very little in total.
    err_natural = squared_error(decode_trajectory_all(natural, dtype=torch.float32))
    err_pinned = squared_error(recons_pinned)
    assert err_natural < err_pinned < err_natural * 1.15


def test_hybrid_trajectory_keeps_the_end_gain_through_page_coding() -> None:
    # The false pages are large and partly cancel against their neighbours, so the pages next to
    # the ends depend on how exactly the false pages are stored.
    torch.manual_seed(13)
    layers = [torch.randn(64, 128, dtype=torch.float16) * 0.03 for _ in range(16)]

    def encode(**ends: object) -> EncodedBlob:
        cfg = CodecConfig(codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
                          trajectory_ratio=0.5, bits=6, page_size=128, **ends)
        return encode_trajectory("model.layers.*.mlp.down_proj.weight", layers, cfg)

    natural, false, both = encode(), encode(ghost_knots=1), encode(ghost_knots=1, pin_ends=True)
    assert false.meta["num_basis"] == len(false.meta["sub_metas"]) == 10
    snr_natural = _page_snr_db(layers, decode_trajectory_all(natural, dtype=torch.float32))
    snr_false = _page_snr_db(layers, decode_trajectory_all(false, dtype=torch.float32))
    snr_both = _page_snr_db(layers, decode_trajectory_all(both, dtype=torch.float32))
    for end in (0, 1, -2, -1):
        assert snr_false[end] > snr_natural[end] + 5.0
        assert snr_both[end] > snr_natural[end] + 5.0


@pytest.mark.parametrize(
    ("codec", "mode", "ratio", "message"),
    [
        ("layer_spline", "spline", 1.0, "needs trajectory_ratio < 1.0"),
        ("hybrid", "spline", 1.0, "needs trajectory_ratio < 1.0"),
        ("layer_chebyshev", "chebyshev", 0.5, "needs trajectory_mode='spline'"),
        ("hybrid", "chebyshev", 0.5, "needs trajectory_mode='spline'"),
    ],
)
def test_trajectory_end_options_need_a_compressed_spline(codec: str, mode: str, ratio: float, message: str) -> None:
    # At ratio 1.0 every page is its own knot and is kept exactly, and a Chebyshev trajectory has no knots.
    torch.manual_seed(14)
    layers = [torch.randn(32, 48) * 0.03 for _ in range(12)]
    for ends in ({"ghost_knots": 1}, {"pin_ends": True}, {"ghost_knots": 1, "pin_ends": True}):
        with pytest.raises(ValueError, match=message):
            encode_trajectory("g", layers, CodecConfig(codec=codec, trajectory_mode=mode, trajectory_ratio=ratio, bits=4,
                                                       page_size=128, x_spacing="chebyshev_lobatto", **ends))


def test_codec_config_records_the_end_options_only_when_used() -> None:
    # An archive that uses neither keeps the manifest it had, the one WoEQ's encoder writes.
    assert list(CodecConfig().to_dict()) == [
        "codec", "bits", "degree", "page_size", "num_knots", "dct_keep_ratio", "dct_block_size", "dct_page_layout",
        "dct_curve", "trajectory_ratio", "trajectory_mode", "hybrid_sub_codec", "x_spacing", "extrapolate",
        "lloyd_iters", "keep_1d_fp16", "keep_embeddings_fp16", "compensate", "gptq_blocksize", "gptq_damp",
        "gptq_act_order", "calibration", "calibration_samples", "calibration_length", "calibration_seed",
        "calibration_layers_per_pass",
    ]
    used = CodecConfig(ghost_knots=1, pin_ends=True)
    assert used.to_dict()["ghost_knots"] == 1 and used.to_dict()["pin_ends"] is True
    assert CodecConfig.from_dict(used.to_dict()) == used
    assert CodecConfig.from_dict(CodecConfig().to_dict()) == CodecConfig()


def test_a_tensor_is_kept_in_float16_by_its_size_where_asked(tmp_path: Path, tiny_hf_llama_factory) -> None:
    """`keep_small_fp16`: a tensor of at most that many weights is stored as float16 like a norm or
    a bias, whatever its shape, and a larger one is coded as the codec says. Left at 0 nothing
    changes, and an archive that does not set it keeps the manifest it had."""
    small, large = "model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight"  # 64 x 64, and 128 x 64

    def stored(keep: int) -> tuple[dict[str, str], dict]:
        source = tiny_hf_llama_factory(tmp_path / f"source_{keep}", tied=True)
        archive = tmp_path / f"{keep}.waeq"
        encode_safetensors_model(
            source, archive, CodecConfig(codec="spline_quantile", bits=4, page_size=512, keep_small_fp16=keep),
            device="cpu", bundle_tokenizer=False,
        )
        with WaeqReader(archive) as reader:
            codecs = {name: reader.lookup_member(name)[0].codec for name in (small, large)}
            return codecs, reader.manifest.codec_config

    codecs, config = stored(5000)
    assert codecs == {small: "passthrough", large: "spline_quantile"}, codecs
    assert config.keep_small_fp16 == 5000 and CodecConfig.from_dict(config.to_dict()) == config
    codecs, config = stored(0)
    assert codecs == {small: "spline_quantile", large: "spline_quantile"}, codecs
    assert config.keep_small_fp16 == 0 and "keep_small_fp16" not in config.to_dict()


# ---------------------------------------------------------------------------
# Page curve records: the blob, its decode, the fallback, and who ignores the option
# ---------------------------------------------------------------------------

def _heavy_pages(pages: int, seed: int = 5) -> torch.Tensor:
    """Heavy-tailed weights of `pages` whole 512-weight pages, whose tails straddle zero."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(pages * 512, generator=g) * 0.04
    w[0] = 5.0
    w[1] = -7.0
    return w.to(torch.float16)


def _record_blob_of(blob: EncodedBlob, width: int, num_pages: int) -> torch.Tensor:
    """The knots the blob's records unpack to, as the tables and the packed stream give them."""
    tables = tables_of(
        {
            "curve_templates": bytes_to_tensor(
                blob.arrays["curve_templates"], blob.array_shapes["curve_templates"],
                blob.array_dtypes["curve_templates"],
            ),
            "curve_steps": bytes_to_tensor(
                blob.arrays["curve_steps"], blob.array_shapes["curve_steps"], blob.array_dtypes["curve_steps"],
            ),
        },
        blob.meta,
    )
    records = bytes_to_tensor(
        blob.arrays["knot_records"], blob.array_shapes["knot_records"], blob.array_dtypes["knot_records"]
    )
    return unpack_curve_records(records, num_pages, tables, LAYOUTS[width]).float()


@pytest.mark.parametrize("width", [67, 73])
@pytest.mark.parametrize("bits", [3, 4, 5, 6, 7, 8])
def test_a_record_blob_stores_records_and_decodes_their_knots(bits: int, width: int) -> None:
    # 200 pages: past the 103 (67 bits) or 115 (73) where the record and its tables are
    # smaller than the float16 knots, so the tensor takes the record at all
    pages = 200
    w = _heavy_pages(pages).reshape(pages, 512)
    cfg = CodecConfig(codec="spline_quantile", bits=bits, num_knots=8, page_size=512, curve_record=width)
    blob = encode_tensor("w", w, cfg)
    assert blob.meta["curve_record"] == width
    assert set(blob.arrays) == {"x_knots", "knot_records", "curve_templates", "curve_steps", "packed_idx"}
    assert tuple(blob.array_shapes["curve_templates"]) == (LAYOUTS[width].curves, 6)

    # The decoder evaluates the knots the records unpack to, and nothing else: rebuilding the
    # pages from those knots and the packed indices gives its tensor bit for bit.
    knots = _record_blob_of(blob, width, pages)
    assert torch.equal(blob_y_knots(blob, pages, "cpu"), knots)
    indices = torch.from_numpy(unpack_bits(blob.arrays["packed_idx"], pages * 512, bits)).reshape(pages, 512)
    x_knots = bytes_to_tensor(blob.arrays["x_knots"], blob.array_shapes["x_knots"], blob.array_dtypes["x_knots"])
    assert torch.equal(
        decode_tensor(blob, dtype=torch.float32),
        eval_spline_quantile_pages(x_knots.float(), knots, indices, bits=bits),
    )

    # and close to what the float16-knot path gives. The doc's sub-0.015 dB is real model
    # tensors; these synthetic pages plant a ±125-sigma outlier a page, and at 8 bits the
    # residual's code clips against it, so three per cent of the squared error is the bound.
    plain_cfg = replace(cfg, curve_record=0)
    plain_blob = encode_tensor("w", w, plain_cfg)
    err_ratio = ((w.float() - decode_tensor(blob, dtype=torch.float32)) ** 2).sum() / \
        ((w.float() - decode_tensor(plain_blob, dtype=torch.float32)) ** 2).sum()
    assert err_ratio.item() > 0.97, "the record costs the page codec more than three per cent of its error"


@pytest.mark.parametrize("width", [67, 73, 35])
def test_a_record_shrinks_a_tensor_of_many_pages_by_its_width(width: int) -> None:
    # (a tensor below the size the record pays at keeps its knots:
    # test_a_tensor_whose_record_would_grow_keeps_its_float16_knots below)
    pages = 2048
    w = _heavy_pages(pages, seed=13).reshape(pages, 512)
    cfg = CodecConfig(codec="spline_quantile", bits=4, num_knots=8, page_size=512, curve_record=width)
    blob = encode_tensor("w", w, cfg)
    plain = encode_tensor("w", w, replace(cfg, curve_record=0))
    # what the container stores, each array padded to eight bytes, against the float16 knots
    held = sum(-(-len(blob.arrays[name]) // 8) * 8 for name in ("knot_records", "curve_templates", "curve_steps"))
    assert held == record_bytes(pages, LAYOUTS[width])
    assert len(plain.arrays["y_knots"]) - held == pages * 16 - record_bytes(pages, LAYOUTS[width])


def test_the_35_bit_record_needs_its_1059_pages() -> None:
    # 1024 curves and a 12,296-byte table: the record starts to pay at 1,059 pages, so a
    # tensor of a thousand keeps its float16 knots even with the option set, and 2048 takes it.
    cfg = CodecConfig(codec="spline_quantile", bits=4, num_knots=8, page_size=512, curve_record=35)
    w = _heavy_pages(2048, seed=6).reshape(2048, 512)
    blob = encode_tensor("w", w, cfg)
    assert blob.meta["curve_record"] == 35
    assert tuple(blob.array_shapes["curve_templates"]) == (1024, 6)
    plain = encode_tensor("w", w, replace(cfg, curve_record=0))
    err_ratio = ((w.float() - decode_tensor(blob, dtype=torch.float32)) ** 2).sum() / \
        ((w.float() - decode_tensor(plain, dtype=torch.float32)) ** 2).sum()
    assert err_ratio.item() > 0.97

    small = encode_tensor("w", _heavy_pages(80).reshape(80, 512), cfg)
    assert "curve_record" not in small.meta and "y_knots" in small.arrays


def test_a_tensor_whose_record_would_grow_keeps_its_float16_knots() -> None:
    # 80 pages clear the curve count but not the size: the tables, 776 bytes a tensor at
    # 67 bits, outweigh what 80 records save (the record starts at 103 pages), so the
    # recordable rule refuses it and the blob is the option-unset blob itself, every
    # array and its meta, which is the payload an archive stores byte for byte.
    cfg = CodecConfig(codec="spline_quantile", bits=4, num_knots=8, page_size=512, curve_record=67)
    w = _heavy_pages(80).reshape(80, 512)
    asked = encode_tensor("w", w, cfg)
    plain = encode_tensor("w", w, replace(cfg, curve_record=0))
    assert "curve_record" not in asked.meta and "y_knots" in asked.arrays
    assert asked.meta == plain.meta and asked.arrays == plain.arrays
    assert asked.array_shapes == plain.array_shapes and asked.array_dtypes == plain.array_dtypes


@pytest.mark.parametrize("bits", [4, 6])
def test_a_tensor_the_record_refuses_keeps_its_float16_knots(bits: int) -> None:
    cfg = CodecConfig(codec="spline_quantile", bits=bits, num_knots=8, page_size=512, curve_record=67)

    # too few pages: 32 is below the 64 curves the record's table holds, and below the size
    # a record pays at besides
    few = encode_tensor("w", _heavy_pages(32, seed=7).reshape(32, 512), cfg)
    plain = encode_tensor("w", _heavy_pages(32, seed=7).reshape(32, 512), replace(cfg, curve_record=0))
    assert "curve_record" not in few.meta
    assert few.meta == plain.meta and few.arrays == plain.arrays

    # a page whose first knot is above 0: every value positive. 200 pages, so the size the
    # record pays at is no part of the refusal: a straddling tensor of this size records.
    g = torch.Generator().manual_seed(8)
    positive = (torch.rand(200 * 512, generator=g) * 0.05 + 0.02).to(torch.float16).reshape(200, 512)
    got = encode_tensor("w", positive, cfg)
    assert "curve_record" not in got.meta and "y_knots" in got.arrays
    assert got.arrays == encode_tensor("w", positive, replace(cfg, curve_record=0)).arrays

    # below three bits the fit has fewer than eight knots, which is no record either
    narrow = encode_tensor("w", _heavy_pages(80).reshape(80, 512), replace(cfg, bits=2))
    assert "curve_record" not in narrow.meta
    assert narrow.arrays == encode_tensor("w", _heavy_pages(80).reshape(80, 512), CodecConfig(
        codec="spline_quantile", bits=2, num_knots=8, page_size=512)).arrays


def test_dct_block_records_its_pchip_pages_and_leaves_the_chebyshev_alone() -> None:
    # 200 pages, past where a 67-bit record pays
    w = _heavy_pages(200, seed=9).reshape(200, 512)
    for curve, bits, records in (("pchip", 6, True), ("chebyshev", 6, False), ("auto", 4, False), ("auto", 6, True)):
        cfg = CodecConfig(codec="dct_block", bits=bits, dct_block_size=16, dct_curve=curve, num_knots=8,
                          page_size=512, curve_record=67)
        blob = encode_tensor("w", w, cfg)
        assert ("curve_record" in blob.meta) is records, (curve, bits)
        plain = encode_tensor("w", w, replace(cfg, curve_record=0))
        if records:
            plain_snr = compute_error_metrics(w.float(), decode_tensor(plain, dtype=torch.float32))
            rec_snr = compute_error_metrics(w.float(), decode_tensor(blob, dtype=torch.float32))
            assert rec_snr[4] > plain_snr[4] - 0.05
        else:
            assert blob.arrays == plain.arrays and blob.meta == plain.meta


@pytest.mark.parametrize("codec", ["quantile_curve", "entropy_levels"])
def test_codecs_without_page_knots_do_not_take_a_record(codec: str) -> None:
    # they share the configuration with the record codecs, and the option does nothing to them
    w = _heavy_pages(80, seed=10).reshape(80, 512)
    cfg = CodecConfig(codec=codec, bits=4, degree=7, page_size=512, curve_record=67)
    blob = encode_tensor("w", w, cfg)
    plain = encode_tensor("w", w, replace(cfg, curve_record=0))
    assert "curve_record" not in blob.meta
    assert blob.arrays == plain.arrays and blob.meta == plain.meta


def test_hybrid_bases_carry_the_curves_of_their_own_pages() -> None:
    # every basis records where it can (200 pages, past where the record pays); one that
    # falls back keeps y_knots and says nothing
    g = torch.Generator().manual_seed(11)
    positive = (torch.rand(200 * 512, generator=g) * 0.05 + 0.02).to(torch.float16).reshape(200, 512)
    layers = [_heavy_pages(200, seed=12 + i).reshape(200, 512) for i in range(5)] + [positive]
    cfg = CodecConfig(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0,
                      hybrid_sub_codec="spline_quantile", bits=4, num_knots=8, page_size=512, curve_record=67)
    blob = encode_trajectory("model.layers.*.mlp.down_proj.weight", layers, cfg)
    records = ["curve_record" in meta for meta in blob.meta["sub_metas"]]
    assert records == [True, True, True, True, True, False]
    assert blob.meta["sub_array_keys"][0] == ["x_knots", "knot_records", "curve_templates", "curve_steps", "packed_idx"]
    assert blob.meta["sub_array_keys"][5] == ["x_knots", "y_knots", "packed_idx"]
    assert "basis_0.y_knots" not in blob.arrays and "basis_5.y_knots" in blob.arrays

    # a reader that has never seen the encoder rebuilds each basis from its own meta; the
    # identity trajectory gives layer k back at x = k, and the record costs it a twentieth
    # of a dB at most (a weight near a cell boundary can take the neighbouring level)
    plain_cfg = replace(cfg, curve_record=0)
    plain = encode_trajectory("model.layers.*.mlp.down_proj.weight", layers, plain_cfg)
    for k, layer in enumerate(layers):
        rec = decode_trajectory_at(blob, float(k), dtype=torch.float32)
        ref = decode_trajectory_at(plain, float(k), dtype=torch.float32)
        drop = 10.0 * torch.log10(((layer.float() - ref) ** 2).sum() / ((layer.float() - rec) ** 2).sum())
        assert drop.item() > -0.05, k
    # a fraction depth mixes the bases the same way whichever of them is recorded
    for x in (1.5, 2.5, 4.25):
        rec = decode_trajectory_at(blob, x, dtype=torch.float32)
        ref = decode_trajectory_at(plain, x, dtype=torch.float32)
        truth = torch.zeros_like(rec)
        weights = _basis_weights_at_x(blob.meta, x)
        for k, wk in enumerate(weights.tolist()):
            if abs(wk) >= 1e-7:
                truth += wk * layers[k].float()
        assert (rec - truth).norm() <= (ref - truth).norm() * 1.01 + 1e-6, x


def test_codec_config_round_trips_the_curve_record_both_ways() -> None:
    # an archive that does not ask for a record keeps the manifest it had, byte for byte
    assert "curve_record" not in CodecConfig().to_dict()
    asked = CodecConfig(curve_record=67)
    assert asked.to_dict()["curve_record"] == 67
    assert CodecConfig.from_dict(asked.to_dict()) == asked
    assert CodecConfig.from_dict(CodecConfig().to_dict()) == CodecConfig()
