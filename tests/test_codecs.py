"""Unit tests for all per-tensor and cross-layer equation codecs."""
from __future__ import annotations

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
from waeq.codecs.layer_trajectory import decode_trajectory_basis
from waeq.codecs.dct_block import (
    coefficients_to_page_order,
    page_order_to_coefficients,
    resolve_dct_curve,
)
from waeq.math_ops import compute_error_metrics
from waeq.types import CodecConfig, EncodedBlob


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
