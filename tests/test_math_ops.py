"""Unit tests for pure mathematical primitives in waeq.math_ops."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from waeq.math_ops import (
    block_dct2,
    block_idct2,
    chebyshev_eval_clenshaw,
    chebyshev_fit_lsq,
    chebyshev_vandermonde,
    compute_arc_length_coords,
    compute_error_metrics,
    cubic_spline_eval,
    cubic_spline_fit_knots,
    dct2,
    eval_quantile_curve_pages,
    eval_spline_quantile_pages,
    find_best_x_for_target,
    fit_quantile_curve_pages,
    fit_spline_quantile_pages,
    idct2,
    normalize_coords,
    normalize_x,
    pack_bits,
    pchip_eval,
    tensor_fp16_sha256,
    unpack_bits,
)


def test_normalize_coords_endpoints() -> None:
    c1 = normalize_coords(1)
    assert torch.allclose(c1, torch.tensor([0.0]))
    c5 = normalize_coords(5)
    assert torch.allclose(c5, torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]))
    nx = normalize_x(torch.tensor([0.0, 2.0, 4.0]), 0.0, 4.0)
    assert torch.allclose(nx, torch.tensor([-1.0, 0.0, 1.0]))


def test_chebyshev_vandermonde_identities() -> None:
    x = torch.linspace(-1.0, 1.0, 17, dtype=torch.float64)
    v = chebyshev_vandermonde(x, 3)
    assert torch.allclose(v[:, 0], torch.ones_like(x))
    assert torch.allclose(v[:, 1], x)
    assert torch.allclose(v[:, 2], 2 * x ** 2 - 1)
    assert torch.allclose(v[:, 3], 4 * x ** 3 - 3 * x)


def test_chebyshev_fit_and_clenshaw_exact_polynomial() -> None:
    x = normalize_coords(32, dtype=torch.float64)
    # Exact degree-4 polynomial curves (batch of 3)
    y = torch.stack(
        [
            0.3 - 0.7 * x + 1.2 * (2 * x ** 2 - 1) - 0.4 * (4 * x ** 3 - 3 * x),
            torch.full_like(x, 2.5),
            x ** 4 - 0.5 * x ** 2 + 0.1,
        ],
        dim=0,
    )
    coeffs = chebyshev_fit_lsq(y, degree=4, x=x)
    recon = chebyshev_eval_clenshaw(coeffs, x)
    assert torch.allclose(recon, y, atol=1e-10)

    # Scalar query evaluation
    val_mid = chebyshev_eval_clenshaw(coeffs, torch.tensor(0.0, dtype=torch.float64))
    assert val_mid.shape == (3,)
    assert abs(float(val_mid[1].item()) - 2.5) < 1e-10


def test_cubic_spline_exact_knots_and_smooth_interpolation() -> None:
    xk = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    # Linear function must be reproduced identically everywhere
    yk_lin = torch.stack([2.0 * xk - 1.0, -0.5 * xk + 3.0], dim=0)
    xq = torch.linspace(0.0, 4.0, 41, dtype=torch.float64)
    eval_lin = cubic_spline_eval(xk, yk_lin, xq)
    expected = torch.stack([2.0 * xq - 1.0, -0.5 * xq + 3.0], dim=0)
    assert torch.allclose(eval_lin, expected, atol=1e-10)

    # Arbitrary knot values must be interpolated EXACTLY at knot positions
    torch.manual_seed(7)
    yk_rand = torch.randn(5, 5, dtype=torch.float64)
    at_knots = cubic_spline_eval(xk, yk_rand, xk)
    assert torch.allclose(at_knots, yk_rand, atol=1e-10)

    # Fitting with K == N recovers exact values
    xk_fit, yk_fit = cubic_spline_fit_knots(yk_rand, num_knots=5)
    assert torch.allclose(cubic_spline_eval(xk_fit, yk_fit, xk_fit), yk_rand, atol=1e-10)


def test_dct2_idct2_orthonormal_roundtrip() -> None:
    torch.manual_seed(42)
    w = torch.randn(24, 36, dtype=torch.float64)
    spec = dct2(w)
    recon = idct2(spec)
    assert torch.allclose(recon, w, atol=1e-10)
    # Parseval energy conservation
    assert math.isclose(float(w.norm()), float(spec.norm()), rel_tol=1e-10)


def test_quantile_curve_pages_beats_uniform_on_gaussian() -> None:
    torch.manual_seed(123)
    pages = torch.randn(16, 512, dtype=torch.float32) * 0.05
    coeffs, idx = fit_quantile_curve_pages(pages, bits=4, degree=7, lloyd_iters=10)
    recon = eval_quantile_curve_pages(coeffs, idx, bits=4)
    rmse_qc, _, _, cos_qc, snr_qc = compute_error_metrics(pages, recon)

    # Compare against naive per-page 4-bit symmetric uniform quantization
    qmax = 7.0
    scale = pages.abs().amax(dim=-1, keepdim=True) / qmax
    unif = torch.round(pages / scale).clamp(-qmax, qmax) * scale
    rmse_u, _, _, _, snr_u = compute_error_metrics(pages, unif)

    # Theoretical 4-bit Gaussian Lloyd-Max optimum is cos ~ 0.9952, SNR ~ 20.2 dB
    assert cos_qc > 0.9945
    assert snr_qc > 19.5
    assert snr_qc > snr_u + 2.0
    assert rmse_qc < rmse_u


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("length", [0, 1, 3, 7, 13, 128, 513])
def test_bit_packing_roundtrip(bits: int, length: int) -> None:
    rng = np.random.default_rng(bits * 1000 + length)
    arr = rng.integers(0, 1 << bits, size=length, dtype=np.uint8)
    packed = pack_bits(arr, bits)
    expected_bytes = (length * bits + 7) // 8
    assert len(packed) == expected_bytes
    unpacked = unpack_bits(packed, length, bits)
    assert unpacked.dtype == np.uint8
    np.testing.assert_array_equal(unpacked, arr)


@pytest.mark.parametrize("bits", [3, 5, 6, 7])
def test_unpack_bits_matches_a_bit_by_bit_reference(bits: int) -> None:
    # random byte streams, not only what pack_bits writes, so the partial group at the end
    # and lengths that straddle groups are exercised
    rng = np.random.default_rng(bits)
    for length in (0, 1, 2, 7, 8, 9, 15, 16, 17, 23, 24, 25, 61, 63, 65, 1000, 4099):
        data = rng.integers(0, 256, (length * bits + 7) // 8 + int(rng.integers(0, bits)), dtype=np.uint8).tobytes()
        stream = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[: length * bits]
        expected = (stream.reshape(length, bits) * (1 << np.arange(bits))).sum(1).astype(np.uint8)
        np.testing.assert_array_equal(unpack_bits(data, length, bits), expected)


def test_compute_error_metrics_zero_error() -> None:
    t = torch.tensor([1.0, -2.0, 3.0])
    rmse, rel_l2, max_abs, cos, snr = compute_error_metrics(t, t.clone())
    assert rmse == 0.0
    assert rel_l2 == 0.0
    assert max_abs == 0.0
    assert math.isclose(cos, 1.0, rel_tol=1e-6)
    assert math.isinf(snr)


def test_cubic_spline_extrapolation_modes() -> None:
    xk = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    # Exact line y = 2*x + 1
    yk = (2.0 * xk + 1.0).unsqueeze(0)
    xq = torch.tensor([-1.0, -0.5, 3.5, 4.0], dtype=torch.float64)

    clamped = cubic_spline_eval(xk, yk, xq, extrapolate="clamp")[0]
    assert torch.allclose(clamped, torch.tensor([1.0, 1.0, 7.0, 7.0], dtype=torch.float64), atol=1e-10)

    expected_extrap = 2.0 * xq + 1.0
    lin_ext = cubic_spline_eval(xk, yk, xq, extrapolate="linear")[0]
    cub_ext = cubic_spline_eval(xk, yk, xq, extrapolate="cubic")[0]
    assert torch.allclose(lin_ext, expected_extrap, atol=1e-10)
    assert torch.allclose(cub_ext, expected_extrap, atol=1e-10)


def test_pchip_monotonicity_and_spline_quantile_fidelity() -> None:
    xk = torch.linspace(-1.0, 1.0, 8, dtype=torch.float32)
    # Steep heavy-tailed monotonic curve
    yk = torch.tensor([[-5.0, -0.8, -0.3, -0.1, 0.1, 0.3, 0.8, 5.0]], dtype=torch.float32)
    xq = torch.linspace(-1.0, 1.0, 129, dtype=torch.float32)
    vals = pchip_eval(xk, yk, xq)[0]
    assert torch.all(vals[1:] >= vals[:-1] - 1e-6)

    torch.manual_seed(123)
    pages = torch.randn(16, 512, dtype=torch.float32) * 0.05
    xk_q, yk_q, idx = fit_spline_quantile_pages(pages, bits=6, num_knots=8, lloyd_iters=10)
    rec = eval_spline_quantile_pages(xk_q, yk_q, idx, bits=6)
    _, _, _, cos, snr = compute_error_metrics(pages, rec)
    assert cos > 0.9995
    assert snr > 31.0


def test_block_dct2_roundtrip_arbitrary_shape() -> None:
    torch.manual_seed(9)
    w = torch.randn(37, 53, dtype=torch.float32)
    spec, pr, pc = block_dct2(w, block_size=16)
    assert spec.shape == (48, 64)
    assert pr == 11 and pc == 11
    rec = block_idct2(spec, 16, 37, 53)
    assert torch.allclose(rec, w, atol=1e-4)


def test_arc_length_coords_and_x_spot_calibration() -> None:
    # Steps of sizes 1, 1, 3 -> cumulative [0, 1, 2, 5] -> scaled to [0, 3]: [0, 0.6, 1.2, 3.0]
    a = torch.tensor([0.0])
    b = torch.tensor([1.0])
    c = torch.tensor([2.0])
    d = torch.tensor([5.0])
    coords = compute_arc_length_coords([a, b, c, d], x_min=0.0, x_max=3.0)
    assert torch.allclose(coords, torch.tensor([0.0, 0.6, 1.2, 3.0]), atol=1e-5)

    # Exact spot finder
    target = torch.tensor([1.75, -0.5])
    bx, err, cos, rec = find_best_x_for_target(
        lambda xv: torch.tensor([xv, -0.5]),
        target,
        0.0,
        3.0,
    )
    assert abs(bx - 1.75) < 1e-3
    assert err < 1e-3
    assert cos > 0.9999
    assert tensor_fp16_sha256(target) == tensor_fp16_sha256(target.clone())
