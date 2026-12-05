"""Pure mathematical primitives for analytic curve and trajectory quantization.

All functions in this module are pure (no side effects, no global mutable state)
and preserve input tensor devices so CPU and GPU synthesis produce matching values.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Callable

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Coordinate grids & arc-length parameterization
# ---------------------------------------------------------------------------

def normalize_coords(
    n: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Map integer positions 0..n-1 onto [-1, 1] (returns [0.0] if n == 1)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if n == 1:
        return torch.zeros(1, device=device, dtype=dtype)
    return torch.linspace(-1.0, 1.0, n, device=device, dtype=dtype)


def normalize_x(x: torch.Tensor, x_min: float, x_max: float) -> torch.Tensor:
    """Map continuous coordinates x in [x_min, x_max] onto [-1, 1]."""
    span = x_max - x_min
    if abs(span) < 1e-12:
        return torch.zeros_like(x)
    return 2.0 * (x - x_min) / span - 1.0


def compute_arc_length_coords(
    tensors: list[torch.Tensor],
    *,
    x_min: float = 0.0,
    x_max: float | None = None,
) -> torch.Tensor:
    """Compute cumulative inter-layer L2 arc-length X coordinates mapped to [x_min, x_max].

    When adjacent layers have equal L2 step distances, this matches uniform spacing;
    when early/late layers move faster than middle layers, arc-length spacing allocates
    curve resolution proportionally to actual weight change.
    """
    n = len(tensors)
    if n == 0:
        raise ValueError("tensors cannot be empty")
    hi = float(n - 1) if x_max is None else float(x_max)
    if n == 1:
        return torch.tensor([float(x_min)], dtype=torch.float32)

    dists = [0.0]
    for i in range(1, n):
        d = float(torch.linalg.norm(tensors[i].detach().double() - tensors[i - 1].detach().double()).item())
        dists.append(dists[-1] + max(d, 1e-9))
    total = dists[-1]
    if total <= 1e-12:
        return torch.linspace(float(x_min), hi, n, dtype=torch.float32)
    coords = [float(x_min) + (c / total) * (hi - float(x_min)) for c in dists]
    return torch.tensor(coords, dtype=torch.float32)


def tensor_fp16_sha256(tensor: torch.Tensor) -> str:
    """Compute canonical little-endian float16 SHA-256 fingerprint of a tensor."""
    arr = np.ascontiguousarray(tensor.detach().cpu().float().numpy().astype("<f2"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Chebyshev polynomials T_k(x)
# ---------------------------------------------------------------------------

def chebyshev_vandermonde(x: torch.Tensor, degree: int) -> torch.Tensor:
    """Build Vandermonde matrix V[i, k] = T_k(x[i]) for k = 0..degree."""
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    if x.ndim != 1:
        raise ValueError(f"x must be 1D, got shape {tuple(x.shape)}")
    cols = [torch.ones_like(x)]
    if degree >= 1:
        cols.append(x)
    for _ in range(2, degree + 1):
        cols.append(2.0 * x * cols[-1] - cols[-2])
    return torch.stack(cols, dim=-1)


def chebyshev_fit_lsq(
    y: torch.Tensor,
    degree: int,
    x: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fit Chebyshev polynomial coefficients along the last dimension of y.

    Args:
        y: Target values of shape (..., N).
        degree: Polynomial degree D (clamped to <= N - 1).
        x: Optional 1D coordinates of shape (N,) in [-1, 1].

    Returns:
        Coefficients of shape (..., effective_degree + 1).
    """
    n = y.shape[-1]
    if n == 0:
        raise ValueError("Cannot fit empty curve (N=0)")
    eff_deg = min(max(0, int(degree)), n - 1)
    work_dtype = torch.float64 if y.dtype == torch.float64 else torch.float32
    y_work = y.to(work_dtype)
    if x is None:
        x_work = normalize_coords(n, device=y.device, dtype=work_dtype)
    else:
        x_work = x.to(device=y.device, dtype=work_dtype)
    v = chebyshev_vandermonde(x_work, eff_deg)  # (N, D+1)
    pinv_v = torch.linalg.pinv(v)  # (D+1, N)
    return y_work @ pinv_v.T


def chebyshev_eval_clenshaw(coeffs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Evaluate sum_{k=0}^D c_k T_k(x) via Clenshaw's recurrence (supports extrapolation outside [-1,1])."""
    scalar_x = x.ndim == 0
    x_1d = x.reshape(1) if scalar_x else x
    if x_1d.ndim != 1:
        raise ValueError(f"x must be 0D or 1D, got shape {tuple(x.shape)}")

    work_dtype = torch.float64 if coeffs.dtype == torch.float64 else torch.float32
    c = coeffs.to(work_dtype)
    xq = x_1d.to(device=c.device, dtype=work_dtype)

    d_plus_1 = c.shape[-1]
    out_shape = c.shape[:-1] + (xq.shape[0],)
    if d_plus_1 == 0:
        res = torch.zeros(out_shape, device=c.device, dtype=work_dtype)
        return res.squeeze(-1) if scalar_x else res
    if d_plus_1 == 1:
        res = c[..., 0:1].expand(out_shape).clone()
        return res.squeeze(-1) if scalar_x else res

    view_shape = (1,) * (c.ndim - 1) + (xq.shape[0],)
    xv = xq.view(view_shape)
    two_x = 2.0 * xv

    b_k1 = torch.zeros(out_shape, device=c.device, dtype=work_dtype)
    b_k2 = torch.zeros(out_shape, device=c.device, dtype=work_dtype)
    for k in range(d_plus_1 - 1, 0, -1):
        b_k = c[..., k : k + 1] + two_x * b_k1 - b_k2
        b_k2 = b_k1
        b_k1 = b_k
    res = c[..., 0:1] + xv * b_k1 - b_k2
    return res.squeeze(-1) if scalar_x else res


# ---------------------------------------------------------------------------
# Natural Cubic Spline Interpolation, Extrapolation & Optimal Knot Fitting
# ---------------------------------------------------------------------------

# Condition number of the spline basis beyond which false knots are refused (see
# cubic_spline_fit_knots). It depends on the knot gap alone, and this is a gap of about 1.14
# pages: closer than that the false knots come out past a hundred times a page in norm, and a
# 4-bit page-coded archive cannot carry them (RESEARCH_LOG, Session 31).
GHOST_KNOT_MAX_COND = 100.0


def _natural_cubic_spline_second_deriv_operator(
    x_knots: torch.Tensor,
) -> torch.Tensor:
    """Compute linear operator M (K x K) mapping knot values y -> second derivatives m."""
    k = x_knots.shape[0]
    dtype = x_knots.dtype
    device = x_knots.device
    if k <= 2:
        return torch.zeros((k, k), device=device, dtype=dtype)

    h = x_knots[1:] - x_knots[:-1]  # (K-1,)
    if torch.any(h <= 0):
        raise ValueError("x_knots must be strictly increasing")

    n_int = k - 2
    a_mat = torch.zeros((n_int, n_int), device=device, dtype=dtype)
    rhs_op = torch.zeros((n_int, k), device=device, dtype=dtype)

    for i in range(n_int):
        hi = h[i]
        hi1 = h[i + 1]
        a_mat[i, i] = 2.0 * (hi + hi1)
        if i > 0:
            a_mat[i, i - 1] = hi
        if i < n_int - 1:
            a_mat[i, i + 1] = hi1
        rhs_op[i, i] = 6.0 / hi
        rhs_op[i, i + 1] = -6.0 * (1.0 / hi + 1.0 / hi1)
        rhs_op[i, i + 2] = 6.0 / hi1

    m_int = torch.linalg.solve(a_mat, rhs_op)  # (K-2, K)
    m_full = torch.zeros((k, k), device=device, dtype=dtype)
    m_full[1:-1] = m_int
    return m_full


def cubic_spline_basis_matrix(
    x_knots: torch.Tensor,
    x_query: torch.Tensor,
    *,
    extrapolate: str = "clamp",
) -> torch.Tensor:
    """Build exact linear evaluation matrix B (M x K) such that S(x_query) = y_knots @ B^T.

    Args:
        x_knots: Strictly increasing knot positions (K,).
        x_query: Query coordinates (M,).
        extrapolate: Out-of-domain behavior for x_query outside [x_knots[0], x_knots[-1]]:
            - "clamp": clamp to boundary knot values
            - "linear": C^2-continuous tangent-line continuation from boundary knots
            - "cubic": continue the first/last cubic polynomial segment outside domain
    """
    if extrapolate not in ("clamp", "linear", "cubic"):
        raise ValueError(f"extrapolate must be 'clamp', 'linear', or 'cubic', got {extrapolate!r}")

    work_dtype = torch.float64 if x_knots.dtype == torch.float64 else torch.float32
    xk = x_knots.to(work_dtype)
    xq = x_query.to(device=xk.device, dtype=work_dtype)
    k = xk.shape[0]
    m = xq.shape[0]

    if k == 0:
        raise ValueError("x_knots cannot be empty")
    if k == 1:
        return torch.ones((m, 1), device=xk.device, dtype=work_dtype)

    m_op = _natural_cubic_spline_second_deriv_operator(xk) if k >= 3 else None

    if extrapolate == "clamp":
        xq_eff = xq.clamp(min=xk[0], max=xk[-1])
        idx = (torch.searchsorted(xk, xq_eff, right=True) - 1).clamp(0, k - 2)
    else:
        xq_eff = xq
        idx = (torch.searchsorted(xk, xq_eff, right=True) - 1).clamp(0, k - 2)

    x0 = xk[idx]
    x1 = xk[idx + 1]
    h = x1 - x0
    a = (x1 - xq_eff) / h
    b = (xq_eff - x0) / h

    basis = torch.zeros((m, k), device=xk.device, dtype=work_dtype)
    row_idx = torch.arange(m, device=xk.device)
    basis[row_idx, idx] += a
    basis[row_idx, idx + 1] += b

    if m_op is not None:
        c_coeff = ((a ** 3 - a) * (h ** 2)) / 6.0
        d_coeff = ((b ** 3 - b) * (h ** 2)) / 6.0
        basis = basis + c_coeff[:, None] * m_op[idx] + d_coeff[:, None] * m_op[idx + 1]

    if extrapolate == "linear":
        # Replace out-of-range rows with exact C^2 boundary tangent line:
        # S'(x_0) = (y_1 - y_0)/h_0 - h_0/6 * (2*m_0 + m_1)  (with m_0 = 0)
        # S'(x_{K-1}) = (y_{K-1} - y_{K-2})/h_{K-2} + h_{K-2}/6 * (m_{K-2} + 2*m_{K-1})
        below = xq < xk[0]
        if torch.any(below):
            h0 = xk[1] - xk[0]
            slope_op = torch.zeros(k, device=xk.device, dtype=work_dtype)
            slope_op[0] = -1.0 / h0
            slope_op[1] = 1.0 / h0
            if m_op is not None:
                slope_op = slope_op - (h0 / 6.0) * (2.0 * m_op[0] + m_op[1])
            dx = xq[below] - xk[0]
            rows = torch.zeros((int(below.sum().item()), k), device=xk.device, dtype=work_dtype)
            rows[:, 0] = 1.0
            rows = rows + dx[:, None] * slope_op[None, :]
            basis[below] = rows

        above = xq > xk[-1]
        if torch.any(above):
            hn = xk[-1] - xk[-2]
            slope_op = torch.zeros(k, device=xk.device, dtype=work_dtype)
            slope_op[-2] = -1.0 / hn
            slope_op[-1] = 1.0 / hn
            if m_op is not None:
                slope_op = slope_op + (hn / 6.0) * (m_op[-2] + 2.0 * m_op[-1])
            dx = xq[above] - xk[-1]
            rows = torch.zeros((int(above.sum().item()), k), device=xk.device, dtype=work_dtype)
            rows[:, -1] = 1.0
            rows = rows + dx[:, None] * slope_op[None, :]
            basis[above] = rows

    return basis


def cubic_spline_eval(
    x_knots: torch.Tensor,
    y_knots: torch.Tensor,
    x_query: torch.Tensor,
    *,
    extrapolate: str = "clamp",
) -> torch.Tensor:
    """Evaluate natural cubic spline(s) defined by (x_knots, y_knots) at x_query."""
    scalar_q = x_query.ndim == 0
    xq = x_query.reshape(1) if scalar_q else x_query
    work_dtype = torch.float64 if y_knots.dtype == torch.float64 else torch.float32
    basis = cubic_spline_basis_matrix(
        x_knots.to(device=y_knots.device, dtype=work_dtype),
        xq.to(device=y_knots.device, dtype=work_dtype),
        extrapolate=extrapolate,
    )  # (M, K)
    res = y_knots.to(work_dtype) @ basis.T  # (..., M)
    return res.squeeze(-1) if scalar_q else res


def cubic_spline_fit_knots(
    y: torch.Tensor,
    num_knots: int,
    x: torch.Tensor | None = None,
    *,
    ghost_knots: int = 0,
    pin_ends: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit L2-optimal natural cubic spline knot values along the last dimension of y.

    With `ghost_knots` = 1, a fitted false knot sits one page step beyond each end knot
    (at x[0] - 1 and x[-1] + 1, so at -1 and N when x is not given) and the returned
    knots are the K + 2 of them. A natural spline is straight (zero second derivative)
    at its outer knots, and samples that do not end that way pay for it in their end
    samples: the false knots take the condition instead, so on the samples the fit is
    the least-squares spline with free end conditions, for two more basis tensors.

    Where the false knots sit changes nothing on the samples, because every C^2 cubic
    spline on the real knots extends to a natural spline on wider ones, and a second
    false knot on a side adds nothing, so only 0 and 1 are accepted. A page step is
    the closest a knot gap ever is here, and on real weights the closer they sit, the
    smaller the false values.

    The false values grow fast as the knot gap closes on the page step, so the gap has
    to stay about a seventh wider than it (K/N up to about 0.87): past
    `GHOST_KNOT_MAX_COND` the fit is refused.

    With `pin_ends`, the first and last knots hold the first and last samples
    themselves instead of fitted compromises, and only the other knots are fitted.

    Both need fewer knots than samples, `ghost_knots` at least three fewer, so that
    the false knots still leave a fit to do.
    """
    if ghost_knots not in (0, 1):
        raise ValueError(f"ghost_knots must be 0 or 1, got {ghost_knots!r}")
    n = y.shape[-1]
    if n == 0:
        raise ValueError("Cannot fit empty curve (N=0)")
    k = max(1, min(int(num_knots), n))
    work_dtype = torch.float64 if y.dtype == torch.float64 else torch.float32
    y_work = y.to(work_dtype)
    if x is None:
        x_work = torch.arange(n, device=y.device, dtype=work_dtype)
    else:
        x_work = x.to(device=y.device, dtype=work_dtype)

    if k == n:
        if ghost_knots or pin_ends:
            raise ValueError(
                f"{'ghost_knots' if ghost_knots else 'pin_ends'} needs fewer knots than samples, got {k} for {n}: "
                "every sample is its own knot and is kept exactly"
            )
        return x_work.clone(), y_work.clone()
    if k == 1:
        if ghost_knots or pin_ends:
            raise ValueError(
                f"{'ghost_knots' if ghost_knots else 'pin_ends'} needs at least two knots: "
                "the mean of the samples has no ends"
            )
        xk = x_work.mean().reshape(1)
        yk = y_work.mean(dim=-1, keepdim=True)
        return xk, yk
    if ghost_knots and k + 2 >= n:
        raise ValueError(
            f"ghost_knots needs at most three fewer knots than samples, got {k} for {n}: "
            "with the two false knots there would be at least as many knots as samples to fit"
        )

    x_knots = torch.linspace(
        float(x_work[0].item()),
        float(x_work[-1].item()),
        k,
        device=y.device,
        dtype=work_dtype,
    )
    if ghost_knots:
        x_knots = torch.cat([x_knots[:1] - 1.0, x_knots, x_knots[-1:] + 1.0])
    basis = cubic_spline_basis_matrix(x_knots, x_work)  # (N, K) or (N, K + 2)
    if ghost_knots:
        # The false knots are levers: the spline bends the end by pushing on them, harder the
        # closer the knot gap comes to the page step. Past this they are more than a hundred
        # pages in norm, and the 4-bit page coding of a hybrid archive cannot carry them: the
        # pages beside the ends then come back worse than without false knots. The condition
        # number does not depend on the data.
        cond = float(torch.linalg.cond(basis))
        if not math.isfinite(cond) or cond > GHOST_KNOT_MAX_COND:
            raise ValueError(
                f"ghost_knots makes the spline ill-conditioned (cond {cond:.2e} over "
                f"{GHOST_KNOT_MAX_COND:.0e} for {k} knots on {n} samples): the knot gap is too "
                "close to the page step; lower trajectory_ratio or leave ghost_knots off"
            )
    if not pin_ends:
        y_knots = y_work @ torch.linalg.pinv(basis).T  # (..., K) or (..., K + 2)
        return x_knots, y_knots

    # Hold the end knots at the end samples and fit the rest to what they leave over.
    total = int(x_knots.numel())
    ends = (1, total - 2) if ghost_knots else (0, total - 1)
    free = [j for j in range(total) if j not in ends]
    held = y_work[..., 0:1] * basis[:, ends[0]] + y_work[..., -1:] * basis[:, ends[1]]  # (..., N)
    y_knots = torch.empty(y_work.shape[:-1] + (total,), device=y.device, dtype=work_dtype)
    y_knots[..., ends[0]] = y_work[..., 0]
    y_knots[..., ends[1]] = y_work[..., -1]
    y_knots[..., free] = (y_work - held) @ torch.linalg.pinv(basis[:, free]).T
    return x_knots, y_knots


# ---------------------------------------------------------------------------
# Monotone PCHIP Cubic Hermite Spline (for Spline Quantile Curves)
# ---------------------------------------------------------------------------

def pchip_slopes(x_knots: torch.Tensor, y_knots: torch.Tensor) -> torch.Tensor:
    """Compute Fritsch-Carlson monotone piecewise cubic Hermite tangents for batched curves.

    Args:
        x_knots: Strictly increasing 1D knot positions (K,).
        y_knots: Batched knot values of shape (..., K).

    Returns:
        Tangents m of shape (..., K) guaranteeing monotonicity without overshoot.
    """
    k = x_knots.shape[0]
    if k == 1:
        return torch.zeros_like(y_knots)
    h = x_knots[1:] - x_knots[:-1]  # (K-1,)
    # Broadcast h across batch dims
    h_view = h.view((1,) * (y_knots.ndim - 1) + (k - 1,))
    delta = (y_knots[..., 1:] - y_knots[..., :-1]) / h_view  # (..., K-1)
    if k == 2:
        return torch.cat([delta, delta], dim=-1)

    m = torch.zeros_like(y_knots)
    # Interior knots: weighted harmonic mean where adjacent secants share sign
    d0 = delta[..., :-1]
    d1 = delta[..., 1:]
    same_sign = (d0 * d1) > 0
    h0 = h_view[..., :-1]
    h1 = h_view[..., 1:]
    w1 = 2.0 * h1 + h0
    w2 = h1 + 2.0 * h0
    # Safe denominators where same_sign is False
    safe_d0 = torch.where(same_sign, d0, torch.ones_like(d0))
    safe_d1 = torch.where(same_sign, d1, torch.ones_like(d1))
    harm = (w1 + w2) / (w1 / safe_d0 + w2 / safe_d1)
    m[..., 1:-1] = torch.where(same_sign, harm, torch.zeros_like(harm))

    # One-sided shape-preserving endpoint slopes (Fritsch-Butland)
    def _endpoint(h_a: torch.Tensor, h_b: torch.Tensor, del_a: torch.Tensor, del_b: torch.Tensor) -> torch.Tensor:
        d = ((2.0 * h_a + h_b) * del_a - h_a * del_b) / (h_a + h_b)
        d = torch.where((d * del_a) <= 0, torch.zeros_like(d), d)
        opp = (del_a * del_b) <= 0
        too_big = d.abs() > 3.0 * del_a.abs()
        d = torch.where(opp & too_big, 3.0 * del_a, d)
        return d

    m[..., 0] = _endpoint(h_view[..., 0], h_view[..., 1], delta[..., 0], delta[..., 1])
    m[..., -1] = _endpoint(h_view[..., -1], h_view[..., -2], delta[..., -1], delta[..., -2])
    return m


def pchip_eval(
    x_knots: torch.Tensor,
    y_knots: torch.Tensor,
    x_query: torch.Tensor,
) -> torch.Tensor:
    """Evaluate monotone PCHIP cubic Hermite spline(s) at x_query."""
    work_dtype = torch.float64 if y_knots.dtype == torch.float64 else torch.float32
    xk = x_knots.to(device=y_knots.device, dtype=work_dtype)
    yk = y_knots.to(work_dtype)
    xq = x_query.to(device=y_knots.device, dtype=work_dtype).clamp(min=xk[0], max=xk[-1])
    k = xk.shape[0]
    if k == 1:
        return yk[..., 0:1].expand(*yk.shape[:-1], xq.shape[0]).clone()

    slopes = pchip_slopes(xk, yk)  # (..., K)
    idx = (torch.searchsorted(xk, xq, right=True) - 1).clamp(0, k - 2)  # (M,)
    x0 = xk[idx]
    x1 = xk[idx + 1]
    h = x1 - x0  # (M,)
    t = (xq - x0) / h  # (M,) in [0, 1]
    t2 = t * t
    t3 = t2 * t

    h00 = (2.0 * t3 - 3.0 * t2 + 1.0).view((1,) * (yk.ndim - 1) + (-1,))
    h10 = ((t3 - 2.0 * t2 + t) * h).view((1,) * (yk.ndim - 1) + (-1,))
    h01 = (-2.0 * t3 + 3.0 * t2).view((1,) * (yk.ndim - 1) + (-1,))
    h11 = ((t3 - t2) * h).view((1,) * (yk.ndim - 1) + (-1,))

    y0 = yk[..., idx]
    y1 = yk[..., idx + 1]
    m0 = slopes[..., idx]
    m1 = slopes[..., idx + 1]
    return h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1


# ---------------------------------------------------------------------------
# DCT-II / IDCT-II & Blockwise 2D DCT-II
# ---------------------------------------------------------------------------

def dct_matrix(
    n: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Orthonormal DCT-II basis matrix (N x N) built from the analytic cosine formula."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    idx = torch.arange(n, device=device, dtype=dtype)
    c = torch.cos(math.pi / n * (idx[None, :] + 0.5) * idx[:, None]) * math.sqrt(2.0 / n)
    c[0] = c[0] / math.sqrt(2.0)
    return c


def dct2(w: torch.Tensor) -> torch.Tensor:
    """2D orthonormal DCT-II of a 2D tensor."""
    if w.ndim != 2:
        raise ValueError(f"dct2 expects a 2D tensor, got shape {tuple(w.shape)}")
    cn = dct_matrix(w.shape[0], device=w.device, dtype=w.dtype)
    cm = dct_matrix(w.shape[1], device=w.device, dtype=w.dtype)
    return cn @ w @ cm.T


def idct2(x: torch.Tensor) -> torch.Tensor:
    """2D orthonormal inverse DCT-II of a 2D tensor."""
    if x.ndim != 2:
        raise ValueError(f"idct2 expects a 2D tensor, got shape {tuple(x.shape)}")
    cn = dct_matrix(x.shape[0], device=x.device, dtype=x.dtype)
    cm = dct_matrix(x.shape[1], device=x.device, dtype=x.dtype)
    return cn.T @ x @ cm


def resolve_block_size(rows: int, cols: int, block_size: int) -> int:
    """Effective block size for a (rows, cols) matrix: block_size clamped to the larger side."""
    return max(1, min(int(block_size), max(int(rows), int(cols))))


def block_dct2_padded(w2d: torch.Tensor, b: int) -> tuple[torch.Tensor, int, int]:
    """Blockwise 2D DCT-II with an explicitly given block size (see block_dct2).

    Callers that process row strips of a larger matrix pass the block size resolved on
    the whole matrix so strip results are bit-identical to the whole-tensor transform.
    """
    if w2d.ndim != 2:
        raise ValueError(f"block_dct2 expects 2D tensor, got {tuple(w2d.shape)}")
    rows, cols = w2d.shape
    b = max(1, min(int(b), max(rows, cols)))
    pad_r = (b - (rows % b)) % b
    pad_c = (b - (cols % b)) % b
    work = w2d.float()
    if pad_r > 0:
        work = torch.cat([work, work[-1:, :].expand(pad_r, cols)], dim=0)
    if pad_c > 0:
        work = torch.cat([work, work[:, -1:].expand(rows + pad_r, pad_c)], dim=1)

    nr = (rows + pad_r) // b
    nc = (cols + pad_c) // b
    tiles = work.reshape(nr, b, nc, b).permute(0, 2, 1, 3).reshape(nr * nc, b, b)
    cb = dct_matrix(b, device=work.device, dtype=torch.float32)
    # Batched C @ tile @ C^T
    spec = torch.matmul(torch.matmul(cb[None, :, :], tiles), cb.T[None, :, :])
    return spec.reshape(nr, nc, b, b).permute(0, 2, 1, 3).reshape(rows + pad_r, cols + pad_c), pad_r, pad_c


def block_dct2(w2d: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int, int]:
    """Apply orthonormal B x B blockwise 2D DCT-II to a 2D tensor (edge-padded to multiples of B)."""
    if w2d.ndim != 2:
        raise ValueError(f"block_dct2 expects 2D tensor, got {tuple(w2d.shape)}")
    rows, cols = w2d.shape
    return block_dct2_padded(w2d, resolve_block_size(rows, cols, block_size))


def block_idct2(spec: torch.Tensor, block_size: int, orig_rows: int, orig_cols: int) -> torch.Tensor:
    """Invert block_dct2 back to (orig_rows, orig_cols)."""
    pr, pc = spec.shape
    b = max(1, min(int(block_size), max(orig_rows, orig_cols)))
    nr = pr // b
    nc = pc // b
    tiles = spec.float().reshape(nr, b, nc, b).permute(0, 2, 1, 3).reshape(nr * nc, b, b)
    cb = dct_matrix(b, device=spec.device, dtype=torch.float32)
    spatial = torch.matmul(torch.matmul(cb.T[None, :, :], tiles), cb[None, :, :])
    full = spatial.reshape(nr, nc, b, b).permute(0, 2, 1, 3).reshape(pr, pc)
    return full[:orig_rows, :orig_cols]


# ---------------------------------------------------------------------------
# Quantile-Curve Fitting (Chebyshev & Monotone PCHIP Spline)
# ---------------------------------------------------------------------------

def _lloyd_max_centroids(
    work: torch.Tensor,
    m_levels: int,
    lloyd_iters: int,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute tail-preserving Lloyd-Max centroids (P, M) and bin counts (P, M).

    `weights` (P, G), when given, is the importance of each element (e.g. its input channel's
    share of the calibration energy) and centroids become weighted means. Two starting points
    are refined and the better one is kept per page: the unweighted codebook (a Lloyd iteration
    never raises the distortion it is measured on, so this one is never worse than ignoring
    the weights), and mid-quantiles under importance^(1/3), which moves whole levels to where
    the important values are (the optimal level density for squared error goes as the cube
    root of density).
    """
    p_count, g_size = work.shape
    sorted_vals, sort_order = torch.sort(work, dim=-1)
    lo_idx = max(0, int(0.002 * g_size))
    hi_idx = min(g_size - 1, int(0.998 * g_size))
    lo = sorted_vals[:, lo_idx : lo_idx + 1]
    hi = sorted_vals[:, hi_idx : hi_idx + 1]

    if m_levels == 1:
        return work.mean(dim=-1, keepdim=True), torch.full((p_count, 1), float(g_size), device=work.device)

    grid = torch.linspace(0.0, 1.0, m_levels, device=work.device, dtype=torch.float32)[None, :]
    centroids = lo + (hi - lo) * grid
    counts = torch.ones((p_count, m_levels), device=work.device, dtype=torch.float32)
    if lloyd_iters <= 0:
        return centroids, counts

    def refine(start: torch.Tensor, mass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run `lloyd_iters` steps under `mass`; return levels, bin mass and weighted distortion."""
        cents = start
        for _ in range(lloyd_iters):
            mids = (0.5 * (cents[:, :-1] + cents[:, 1:])).contiguous()
            idx = torch.searchsorted(mids, work)
            sums = torch.zeros((p_count, m_levels), device=work.device, dtype=torch.float32)
            bins = torch.zeros((p_count, m_levels), device=work.device, dtype=torch.float32)
            sums.scatter_add_(1, idx, work * mass)
            bins.scatter_add_(1, idx, mass)
            non_empty = bins > 0
            cents = torch.where(non_empty, sums / bins.clamp(min=1.0), cents)
            cents, order = torch.sort(cents, dim=-1)
            bins = torch.gather(bins, 1, order)
        mids = (0.5 * (cents[:, :-1] + cents[:, 1:])).contiguous()
        idx = torch.searchsorted(mids, work)
        distortion = (mass * (work - torch.gather(cents, 1, idx)) ** 2).sum(dim=1)
        return cents, bins, distortion

    ones = torch.ones_like(work)
    if weights is None:
        centroids, counts, _ = refine(centroids, ones)
        return centroids, counts

    mass = weights.to(device=work.device, dtype=torch.float32).clamp(min=0.0)
    plain, _, _ = refine(centroids, ones)
    cand_plain, counts_plain, dist_plain = refine(plain, mass)
    cdf = torch.cumsum(torch.gather(mass ** (1.0 / 3.0), 1, sort_order), dim=-1)
    total = cdf[:, -1:]
    quantiles = torch.arange(1, 2 * m_levels, 2, device=work.device, dtype=torch.float32) / (2 * m_levels)
    quantile_idx = torch.searchsorted(cdf, quantiles[None, :] * total).clamp_(max=g_size - 1)
    from_density = torch.where(total > 0, torch.gather(sorted_vals, 1, quantile_idx), plain)
    cand_density, counts_density, dist_density = refine(from_density, mass)
    use_density = (dist_density < dist_plain)[:, None]
    return torch.where(use_density, cand_density, cand_plain), torch.where(use_density, counts_density, counts_plain)


def _assign_to_curve(work: torch.Tensor, curve_vals: torch.Tensor) -> torch.Tensor:
    """Assign each element in work (P, G) to nearest value in curve_vals (P, M)."""
    p_count, g_size = work.shape
    m_levels = curve_vals.shape[1]
    if m_levels == 1:
        return torch.zeros((p_count, g_size), device=work.device, dtype=torch.uint8)
    is_mono = bool(torch.all(curve_vals[:, 1:] >= curve_vals[:, :-1]).item())
    if is_mono:
        mids = (0.5 * (curve_vals[:, :-1] + curve_vals[:, 1:])).contiguous()
        return torch.searchsorted(mids, work).to(torch.uint8)
    q_idx = torch.empty((p_count, g_size), device=work.device, dtype=torch.uint8)
    chunk = max(1, 2048 // m_levels)
    for start in range(0, p_count, chunk):
        end = min(p_count, start + chunk)
        diff = (work[start:end, :, None] - curve_vals[start:end, None, :]).abs()
        q_idx[start:end] = diff.argmin(dim=-1).to(torch.uint8)
    return q_idx


def fit_quantile_curve_pages(
    pages: torch.Tensor,
    bits: int,
    degree: int,
    lloyd_iters: int = 10,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a smooth Chebyshev inverse-CDF curve Q_p(u) to each 1D page and quantize.

    `weights` (P, G) optionally makes the Lloyd-Max refinement importance-weighted.
    """
    if pages.ndim != 2:
        raise ValueError(f"pages must be 2D (P, G), got shape {tuple(pages.shape)}")
    if not (1 <= bits <= 8):
        raise ValueError(f"bits must be in [1, 8], got {bits}")

    m_levels = 1 << bits
    eff_deg = min(max(0, int(degree)), m_levels - 1)
    work = pages.float().contiguous()

    centroids, _ = _lloyd_max_centroids(work, m_levels, lloyd_iters, weights)
    u_grid = normalize_coords(m_levels, device=work.device, dtype=torch.float32)
    coeffs = chebyshev_fit_lsq(centroids, eff_deg, x=u_grid)

    coeffs_fp16 = coeffs.to(torch.float16).float()
    curve_vals = chebyshev_eval_clenshaw(coeffs_fp16, u_grid)
    q_idx = _assign_to_curve(work, curve_vals)
    return coeffs_fp16, q_idx


def eval_quantile_curve_pages(
    coeffs: torch.Tensor,
    indices: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    """Reconstruct pages (P, G) by evaluating Chebyshev curves Q_p(u_q) at packed indices."""
    m_levels = 1 << bits
    u_grid = normalize_coords(m_levels, device=coeffs.device, dtype=torch.float32)
    curve_vals = chebyshev_eval_clenshaw(coeffs.float(), u_grid)  # (P, M)
    return torch.gather(curve_vals, 1, indices.to(device=coeffs.device, dtype=torch.long))


def fit_spline_quantile_pages(
    pages: torch.Tensor,
    bits: int,
    num_knots: int,
    lloyd_iters: int = 10,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a monotone PCHIP cubic Hermite spline Q_p(u) to each page's quantile curve.

    Uses K <= 2^bits knots spanning [-1, 1], guaranteed strictly monotonic with zero
    Runge overshoot at extreme outlier tails. `weights` (P, G) optionally makes the
    Lloyd-Max refinement importance-weighted.
    """
    if pages.ndim != 2:
        raise ValueError(f"pages must be 2D (P, G), got shape {tuple(pages.shape)}")
    if not (1 <= bits <= 8):
        raise ValueError(f"bits must be in [1, 8], got {bits}")

    m_levels = 1 << bits
    k_knots = max(2, min(int(num_knots), m_levels))
    work = pages.float().contiguous()

    centroids, _ = _lloyd_max_centroids(work, m_levels, lloyd_iters, weights)
    u_grid = normalize_coords(m_levels, device=work.device, dtype=torch.float32)

    if k_knots == m_levels:
        x_knots = u_grid
        y_knots = centroids
    else:
        # Sample knots smoothly along centroid index space (pinning both endpoints!)
        x_knots = normalize_coords(k_knots, device=work.device, dtype=torch.float32)
        pos = torch.linspace(0.0, float(m_levels - 1), k_knots, device=work.device, dtype=torch.float32)
        lo = pos.floor().long().clamp(0, m_levels - 1)
        hi = pos.ceil().long().clamp(0, m_levels - 1)
        frac = (pos - lo.float())[None, :]
        y_knots = centroids[:, lo] * (1.0 - frac) + centroids[:, hi] * frac

    y_knots_fp16 = y_knots.to(torch.float16).float()
    curve_vals = pchip_eval(x_knots, y_knots_fp16, u_grid)  # (P, M)
    q_idx = _assign_to_curve(work, curve_vals)
    return x_knots, y_knots_fp16, q_idx


def eval_fitted_curve_levels(curve: str, arrays: dict[str, torch.Tensor], bits: int) -> torch.Tensor:
    """Evaluate a fitted quantile curve at its 2^bits uniform levels u in [-1, 1].

    Reproduces exactly the curve values computed inside fit_quantile_curve_pages
    (curve="chebyshev", needs "coeffs") and fit_spline_quantile_pages (curve="pchip",
    needs "x_knots"/"y_knots") from the arrays those functions return, so callers can
    re-derive their assignment decisions without re-fitting.
    """
    if curve not in ("chebyshev", "pchip"):
        raise ValueError(f"unknown quantile curve {curve!r}; expected 'chebyshev' or 'pchip'")
    m_levels = 1 << int(bits)
    ref = arrays["coeffs"] if curve == "chebyshev" else arrays["y_knots"]
    u_grid = normalize_coords(m_levels, device=ref.device, dtype=torch.float32)
    if curve == "pchip":
        return pchip_eval(arrays["x_knots"], arrays["y_knots"].float(), u_grid)
    return chebyshev_eval_clenshaw(arrays["coeffs"], u_grid)


def assign_nearest_levels(work: torch.Tensor, curve_vals: torch.Tensor) -> torch.Tensor:
    """Assign each element of work (P, G) to its nearest level in curve_vals (P, M).

    This is the brute-force nearest-level assignment, used even for monotone curves
    where the binary-search shortcut in _assign_to_curve would be faster, so callers
    that must match a whole-tensor non-monotone assignment bit-for-bit can do so.
    """
    if work.ndim != 2 or curve_vals.ndim != 2 or work.shape[0] != curve_vals.shape[0]:
        raise ValueError(
            f"assign_nearest_levels expects (P, G) work and (P, M) curve_vals, got "
            f"{tuple(work.shape)} and {tuple(curve_vals.shape)}"
        )
    p_count, g_size = work.shape
    m_levels = curve_vals.shape[1]
    q_idx = torch.empty((p_count, g_size), device=work.device, dtype=torch.uint8)
    chunk = max(1, 2048 // m_levels)
    for start in range(0, p_count, chunk):
        end = min(p_count, start + chunk)
        diff = (work[start:end, :, None] - curve_vals[start:end, None, :]).abs()
        q_idx[start:end] = diff.argmin(dim=-1).to(torch.uint8)
    return q_idx


def eval_spline_quantile_pages(
    x_knots: torch.Tensor,
    y_knots: torch.Tensor,
    indices: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    """Reconstruct pages (P, G) by evaluating monotone PCHIP splines at packed indices."""
    m_levels = 1 << bits
    u_grid = normalize_coords(m_levels, device=y_knots.device, dtype=torch.float32)
    curve_vals = pchip_eval(x_knots.to(y_knots.device).float(), y_knots.float(), u_grid)
    return torch.gather(curve_vals, 1, indices.to(device=y_knots.device, dtype=torch.long))


# ---------------------------------------------------------------------------
# Tight Bit-Packing / Unpacking (1..8 bits per unsigned integer)
# ---------------------------------------------------------------------------

def pack_bits(indices: np.ndarray, bits: int) -> bytes:
    """Pack unsigned integers in [0, 2^bits - 1] tightly into bytes (little-endian bitstream)."""
    if not (1 <= bits <= 8):
        raise ValueError(f"bits must be in [1, 8], got {bits}")
    flat = np.asarray(indices, dtype=np.uint8).reshape(-1)
    n = flat.size
    if n == 0:
        return b""
    if bits == 8:
        return flat.tobytes()
    if bits == 4:
        if n % 2 == 1:
            flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
        packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
        return packed.tobytes()
    if bits == 2:
        rem = (-n) % 4
        if rem:
            flat = np.concatenate([flat, np.zeros(rem, dtype=np.uint8)])
        packed = (
            (flat[0::4] & 0x03)
            | ((flat[1::4] & 0x03) << 2)
            | ((flat[2::4] & 0x03) << 4)
            | ((flat[3::4] & 0x03) << 6)
        )
        return packed.tobytes()
    if bits == 1:
        return np.packbits(flat & 0x01, bitorder="little").tobytes()

    bit_positions = np.arange(bits, dtype=np.uint8)
    bit_matrix = ((flat[:, None] >> bit_positions[None, :]) & 1).reshape(-1)
    return np.packbits(bit_matrix, bitorder="little").tobytes()


def unpack_bits(data: bytes, num_elements: int, bits: int) -> np.ndarray:
    """Unpack tightly packed unsigned integers back into a 1D uint8 array of length num_elements."""
    if not (1 <= bits <= 8):
        raise ValueError(f"bits must be in [1, 8], got {bits}")
    if num_elements == 0:
        return np.empty(0, dtype=np.uint8)
    raw = np.frombuffer(data, dtype=np.uint8)
    if bits == 8:
        return raw[:num_elements].copy()
    if bits == 4:
        lo = raw & 0x0F
        hi = (raw >> 4) & 0x0F
        out = np.empty(raw.size * 2, dtype=np.uint8)
        out[0::2] = lo
        out[1::2] = hi
        return out[:num_elements]
    if bits == 2:
        out = np.empty(raw.size * 4, dtype=np.uint8)
        out[0::4] = raw & 0x03
        out[1::4] = (raw >> 2) & 0x03
        out[2::4] = (raw >> 4) & 0x03
        out[3::4] = (raw >> 6) & 0x03
        return out[:num_elements]
    if bits == 1:
        return np.unpackbits(raw, bitorder="little")[:num_elements]

    # General path for bits in {3, 5, 6, 7}: one group of `bits` bytes holds 8*bits bits,
    # i.e. exactly eight fields, so field j starts at bit bits*j of the group. Each field is
    # read from two neighbouring bytes with 8-bit shifts, on the bytes of one position laid
    # out contiguously: about four times faster than assembling 64-bit words per group, and
    # synthesis spends most of its time here.
    groups, rem = divmod(raw.size, bits)
    out = np.empty(num_elements, dtype=np.uint8)
    if groups:
        columns = np.ascontiguousarray(raw[: groups * bits].reshape(groups, bits).T)
        mask = np.uint8((1 << bits) - 1)
        fields = np.empty((8, groups), dtype=np.uint8)
        zero = np.zeros(groups, dtype=np.uint8)
        for j in range(8):
            byte, shift = divmod(bits * j, 8)
            field = fields[j]
            np.right_shift(columns[byte], np.uint8(shift), out=field)
            if shift:  # a field that starts mid-byte continues in the next byte; the last field of a group never does
                following = columns[byte + 1] if byte + 1 < bits else zero
                np.bitwise_or(field, np.left_shift(following, np.uint8(8 - shift)), out=field)
            np.bitwise_and(field, mask, out=field)
        n_full = min(num_elements, groups * 8)
        out[:n_full] = fields.T.reshape(-1)[:n_full]
    if rem and groups * 8 < num_elements:
        tail_bits = np.unpackbits(raw[groups * bits :], bitorder="little")
        for e in range(rem * 8 // bits):
            idx = groups * 8 + e
            if idx >= num_elements:
                break
            out[idx] = int(tail_bits[e * bits : (e + 1) * bits].dot(1 << np.arange(bits)) % 256)
    return out


def unpack_bits_range(data: bytes, start: int, num_elements: int, bits: int) -> np.ndarray:
    """Unpack elements [start, start + num_elements) of the packed bitstream.

    Every pack_bits width writes contiguous little-endian bit fields of exactly `bits`
    bits, so an arbitrary element range can be recovered from a sliding bit window over
    the covered bytes. This lets decoders materialize only a chunk's worth of indices
    instead of unpacking the whole stream; the values match unpack_bits(data, ...)[start:...].
    """
    if not (1 <= bits <= 8):
        raise ValueError(f"bits must be in [1, 8], got {bits}")
    if num_elements < 0 or start < 0:
        raise ValueError("start and num_elements must be non-negative")
    if num_elements == 0:
        return np.empty(0, dtype=np.uint8)
    first_bit = start * bits
    last_bit = first_bit + num_elements * bits
    byte_lo = first_bit // 8
    byte_hi = min(len(data), (last_bit + 7) // 8)
    raw = np.frombuffer(data, dtype=np.uint8)[byte_lo:byte_hi]
    bitstream = np.unpackbits(raw, bitorder="little")
    offset = first_bit - byte_lo * 8
    idx = offset + np.arange(num_elements, dtype=np.int64) * bits
    out = np.zeros(num_elements, dtype=np.uint8)
    for j in range(bits):
        out |= (bitstream[idx + j] & 1).astype(np.uint8) << np.uint8(j)
    return out


# ---------------------------------------------------------------------------
# Pure Reconstruction Metrics (float64 reductions for 50M+ tensor accuracy)
# ---------------------------------------------------------------------------

def compute_error_metrics(
    target: torch.Tensor,
    recon: torch.Tensor,
) -> tuple[float, float, float, float, float]:
    """Return (rmse, rel_l2, max_abs_err, cosine_sim, snr_db) using float64 reductions."""
    t = target.detach().to(torch.float64).reshape(-1)
    r = recon.detach().to(device=t.device, dtype=torch.float64).reshape(-1)
    diff = r - t
    mse = float(torch.mean(diff * diff).item())
    rmse = math.sqrt(max(0.0, mse))
    t_norm = float(torch.linalg.norm(t).item())
    d_norm = float(torch.linalg.norm(diff).item())
    r_norm = float(torch.linalg.norm(r).item())
    rel_l2 = d_norm / t_norm if t_norm > 0 else (0.0 if d_norm == 0 else float("inf"))
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    denom = t_norm * r_norm
    if denom > 0:
        cos = max(-1.0, min(1.0, float(torch.dot(t, r).item() / denom)))
    else:
        cos = 1.0 if d_norm == 0 else 0.0
    if d_norm == 0.0:
        snr_db = float("inf")
    elif t_norm == 0.0:
        snr_db = float("-inf")
    else:
        snr_db = 20.0 * math.log10(t_norm / d_norm)
    return rmse, rel_l2, max_abs, cos, snr_db


# ---------------------------------------------------------------------------
# X-Spot Calibration Search (matching physical page Y against curve W(x))
# ---------------------------------------------------------------------------

def find_best_x_for_target(
    eval_fn: Callable[[float], torch.Tensor],
    target: torch.Tensor,
    x_min: float,
    x_max: float,
    *,
    coarse_steps: int = 41,
    refine_iters: int = 16,
) -> tuple[float, float, float, torch.Tensor]:
    """Locate x* = argmin_x ||eval_fn(x) - target||_2 via coarse scan + golden-section search.

    Returns:
        (best_x, best_l2_err, best_cosine_sim, best_recon_tensor)
    """
    t64 = target.detach().to(torch.float64)

    def _loss(xv: float) -> tuple[float, torch.Tensor]:
        pred = eval_fn(xv)
        err = float(torch.linalg.norm(pred.detach().to(device=t64.device, dtype=torch.float64) - t64).item())
        return err, pred

    xs = [x_min + (x_max - x_min) * i / max(1, coarse_steps - 1) for i in range(coarse_steps)]
    best_idx = 0
    best_err = float("inf")
    best_pred = None
    for idx, xv in enumerate(xs):
        err, pred = _loss(xv)
        if err < best_err:
            best_err = err
            best_idx = idx
            best_pred = pred

    # Bracket around coarse minimum and refine via golden-section search
    lo = xs[max(0, best_idx - 1)]
    hi = xs[min(len(xs) - 1, best_idx + 1)]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    if hi > lo and refine_iters > 0:
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc, pc = _loss(c)
        fd, pd = _loss(d)
        for _ in range(refine_iters):
            if fc < fd:
                hi = d
                d, fd, pd = c, fc, pc
                c = hi - phi * (hi - lo)
                fc, pc = _loss(c)
            else:
                lo = c
                c, fc, pc = d, fd, pd
                d = lo + phi * (hi - lo)
                fd, pd = _loss(d)
        cand_x, cand_err, cand_pred = (c, fc, pc) if fc < fd else (d, fd, pd)
        if cand_err < best_err:
            best_x, best_err, best_pred = cand_x, cand_err, cand_pred
        else:
            best_x = xs[best_idx]
    else:
        best_x = xs[best_idx]

    assert best_pred is not None
    _, _, _, cos, _ = compute_error_metrics(target, best_pred)
    return float(best_x), float(best_err), float(cos), best_pred
