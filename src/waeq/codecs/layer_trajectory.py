"""Cross-layer trajectory codecs: plot Y = W(X) across layer pages X.

Given a stack of L identically-shaped tensors [W_0, W_1, ..., W_{L-1}] sharing a
transformer role (contiguous or non-contiguous hybrid layers like GLM-5.3-Flash /
Qwen3.5 linear vs full attention), these codecs fit a continuous equation W(x)
across the layer axis X:

  1. layer_chebyshev: W(x) = sum_{k=0}^D C_k * T_k(x_norm)
  2. layer_spline: Natural C^2 cubic spline through K <= L optimal keyframe tensors
     with selectable extrapolation ("clamp", "linear", "cubic") and X spacing
     ("uniform" or "arc_length"). With ghost_knots=1 a fitted false keyframe sits one
     page step beyond each end, so the spline is straight there instead of at the first
     and last page; the false pages are stored like the others (K + 2 basis tensors).
     With pin_ends the first and last keyframes are the first and last pages themselves,
     not fitted compromises, and only the other keyframes are fitted.
  3. hybrid: Fits a cross-layer trajectory (spline or chebyshev), then encodes each
     keyframe/coefficient tensor with a per-page equation sub-codec:
     "quantile_curve" (Chebyshev inverse-CDF), "spline_quantile" (monotone PCHIP),
     "dct_block" (blockwise 2D DCT-II + quantile curve), or "entropy_levels" (a uniform
     grid of cells and their Huffman-coded indices).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import Executor

import torch

from waeq.codecs.base import array_to_bytes, bytes_to_tensor, make_blob, torch_dtype_name
from waeq.codecs.dct_block import decode_dct_block, encode_dct_block
from waeq.codecs.entropy_levels import decode_entropy_levels, encode_entropy_levels
from waeq.codecs.quantile_curve import decode_quantile_curve, encode_quantile_curve
from waeq.codecs.spline_quantile import decode_spline_quantile, encode_spline_quantile
from waeq.math_ops import (
    chebyshev_vandermonde,
    compute_arc_length_coords,
    cubic_spline_basis_matrix,
    cubic_spline_fit_knots,
    find_best_x_for_target,
    normalize_x,
    tensor_fp16_sha256,
)
from waeq.types import CodecConfig, EncodedBlob, XCalibrationSpot

_HYBRID_SUB_CODECS = {
    "quantile_curve": (encode_quantile_curve, decode_quantile_curve),
    "spline_quantile": (encode_spline_quantile, decode_spline_quantile),
    "dct_block": (encode_dct_block, decode_dct_block),
    "entropy_levels": (encode_entropy_levels, decode_entropy_levels),
}


def _validate_stack(tensors: list[torch.Tensor]) -> tuple[int, tuple[int, ...], str]:
    if not tensors:
        raise ValueError("Trajectory requires at least one tensor")
    shape = tuple(int(d) for d in tensors[0].shape)
    for i, t in enumerate(tensors):
        if tuple(int(d) for d in t.shape) != shape:
            raise ValueError(
                f"All tensors in trajectory must have identical shape; "
                f"layer 0 has {shape}, layer {i} has {tuple(t.shape)}"
            )
    return len(tensors), shape, torch_dtype_name(tensors[0].dtype)


def _trajectory_count(num_layers: int, ratio: float) -> int:
    r = min(1.0, max(1e-6, float(ratio)))
    return max(1, min(num_layers, round(num_layers * r)))


def _compute_layer_x_coords(
    tensors: list[torch.Tensor],
    x_spacing: str,
    layer_indices: list[int] | None,
) -> torch.Tensor:
    """Page coordinates along X for each stored layer, per the spacing model.

    uniform            x_l = l                     (evenly spaced pages)
    arc_length         x_l = cumulative ||W_l - W_{l-1}|| rescaled to [0, L-1]
    chebyshev_lobatto  x_l = (L-1)/2 * (1 - cos(pi*l/(L-1)))   (dense near both ends)
    """
    n = len(tensors)
    lo = float(layer_indices[0]) if layer_indices else 0.0
    hi = float(layer_indices[-1]) if layer_indices else float(max(0, n - 1))
    if x_spacing == "uniform":
        if layer_indices is not None:
            return torch.tensor([float(i) for i in layer_indices], dtype=torch.float32)
        return torch.arange(n, dtype=torch.float32)
    if x_spacing == "arc_length":
        return compute_arc_length_coords(tensors, x_min=lo, x_max=hi)
    if x_spacing == "chebyshev_lobatto":
        # Chebyshev-Gauss-Lobatto nodes keep the degree-(L-1) Vandermonde condition number
        # near 1.5 at any depth; uniform nodes blow up past float64 precision by L=64.
        t = torch.arange(n, dtype=torch.float64)
        frac = 0.5 * (1.0 - torch.cos(math.pi * t / max(1, n - 1)))
        return (lo + (hi - lo) * frac).float()
    raise ValueError(
        f"Unsupported x_spacing: {x_spacing!r} "
        "(expected 'uniform', 'arc_length', or 'chebyshev_lobatto')"
    )


_CHEB_FIT_CHUNK_ELEMS = 1 << 23  # rows per chunk; peak ~ chunk * L * 8 bytes in float64


def _fit_chebyshev_basis(
    tensors: list[torch.Tensor],
    layer_shape: tuple[int, ...],
    x_coords: torch.Tensor,
    x_min: float,
    x_max: float,
    eff_deg: int,
    x_spacing: str,
) -> list[torch.Tensor]:
    """Fit degree-`eff_deg` Chebyshev coefficients along depth in float64, chunked over rows.

    Uniform depth nodes make the Vandermonde matrix ill-conditioned (about 1e6 at L=28,
    which misreconstructed the pages by 19% in the earlier float32 fit), so the solve is
    float64 and guarded by an explicit condition-number check.
    """
    x_norm = normalize_x(x_coords.double(), x_min, x_max)
    v64 = chebyshev_vandermonde(x_norm, eff_deg)  # (L, D+1)
    cond = float(torch.linalg.cond(v64))
    if not math.isfinite(cond) or cond > 1e12:
        raise ValueError(
            f"Chebyshev depth trajectory is ill-conditioned (degree {eff_deg}, "
            f"x_spacing={x_spacing!r}, cond(V)={cond:.2e}); use "
            "x_spacing='chebyshev_lobatto' or a lower trajectory_ratio."
        )
    pinv_t = torch.linalg.pinv(v64).T  # (L, D+1)

    numel = 1
    for d in layer_shape:
        numel *= d
    flat = [t.detach().reshape(-1) for t in tensors]
    coeff_cols = [torch.empty(numel, dtype=torch.float32) for _ in range(eff_deg + 1)]
    data_sq = 0.0
    coeff_sq = 0.0
    for start in range(0, numel, _CHEB_FIT_CHUNK_ELEMS):
        end = min(numel, start + _CHEB_FIT_CHUNK_ELEMS)
        chunk = torch.stack([f[start:end].double() for f in flat], dim=-1)  # (c, L)
        coeffs = chunk @ pinv_t  # (c, D+1)
        data_sq += float(chunk.pow(2).sum())
        coeff_sq += float(coeffs.pow(2).sum())
        for k in range(eff_deg + 1):
            coeff_cols[k][start:end] = coeffs[:, k].float()

    # Uniformly spaced pages make the interpolant's coefficients explode (2.5e4x the data
    # norm at L=28, 2.7e10x at L=64), so fp16 or quantized coefficient storage destroys the
    # reconstruction no matter how precisely the solve was done. Lobatto nodes stay below 0.5x.
    dynamic_range = math.sqrt(coeff_sq / max(data_sq, 1e-30))
    if dynamic_range > 4.0:
        raise ValueError(
            "Chebyshev depth trajectory is ill-conditioned for compact storage: coefficients "
            f"are {dynamic_range:.3g}x larger than the layer data (degree {eff_deg}, "
            f"x_spacing={x_spacing!r}). Use x_spacing='chebyshev_lobatto'."
        )
    return [col.reshape(layer_shape) for col in coeff_cols]


def _fit_basis_tensors(
    tensors: list[torch.Tensor],
    mode: str,
    ratio: float,
    *,
    x_spacing: str = "uniform",
    extrapolate: str = "linear",
    layer_indices: list[int] | None = None,
    ghost_knots: int = 0,
    pin_ends: bool = False,
) -> tuple[list[torch.Tensor], dict]:
    """Fit cross-layer trajectory basis tensors along layer axis X."""
    num_layers = len(tensors)
    layer_shape = tuple(int(d) for d in tensors[0].shape)
    x_coords = _compute_layer_x_coords(tensors, x_spacing, layer_indices)
    x_min = float(x_coords[0].item())
    x_max = float(x_coords[-1].item())

    k_keep = _trajectory_count(num_layers, ratio)
    asked = ", ".join(n for n, on in (("ghost_knots", ghost_knots), ("pin_ends", pin_ends)) if on)
    if asked:
        if mode != "spline":
            raise ValueError(f"{asked} needs trajectory_mode='spline': only a spline trajectory has knots")
        if k_keep >= num_layers:
            raise ValueError(
                f"{asked} needs trajectory_ratio < 1.0, got {k_keep} knots for {num_layers} pages: "
                "at 1.0 every page is its own knot and is kept exactly"
            )

    common_meta = {
        "num_layers": num_layers,
        "layer_shape": list(layer_shape),
        "x_spacing": x_spacing,
        "x_coords": [float(v) for v in x_coords.tolist()],
        "x_min": x_min,
        "x_max": x_max,
        "extrapolate": extrapolate,
        "layer_indices": list(layer_indices) if layer_indices is not None else list(range(num_layers)),
    }

    if mode == "chebyshev":
        eff_deg = k_keep - 1
        basis_tensors = _fit_chebyshev_basis(
            tensors, layer_shape, x_coords, x_min, x_max, eff_deg, x_spacing
        )
        meta = {
            **common_meta,
            "trajectory_mode": "chebyshev",
            "degree": eff_deg,
            "num_basis": eff_deg + 1,
        }
        return basis_tensors, meta

    if mode == "spline":
        if k_keep >= num_layers:
            # Knots sit on the stored layers, so the trajectory is the exact interpolant.
            # The basis tensors alias the source tensors in their source dtype: each
            # sub-encoder converts one tensor at a time, so a 64-layer 5120x27648 group
            # never materializes a 36 GB float32 copy of the whole stack.
            basis_tensors = [t.detach() for t in tensors]
            x_knots = x_coords.clone()
        else:
            flat_stack = torch.stack([t.detach().float().reshape(-1) for t in tensors], dim=-1)
            x_knots, y_knots = cubic_spline_fit_knots(
                flat_stack,
                k_keep,
                x=x_coords.to(flat_stack.device),
                ghost_knots=ghost_knots,
                pin_ends=pin_ends,
            )
            basis_tensors = [y_knots[:, k].reshape(layer_shape) for k in range(y_knots.shape[1])]
        meta = {
            **common_meta,
            "trajectory_mode": "spline",
            "num_knots": int(x_knots.numel()),
            "num_basis": int(x_knots.numel()),
            "x_knots": [float(v) for v in x_knots.cpu().tolist()],
        }
        # Left out when off, so an archive that does not use them keeps the manifest it had.
        for key, on in (("ghost_knots", ghost_knots), ("pin_ends", pin_ends)):
            if on:
                meta[key] = on
        return basis_tensors, meta

    raise ValueError(f"Unsupported trajectory_mode: {mode!r} (expected 'spline' or 'chebyshev')")


def _basis_weights_at_x(
    meta: dict,
    x: float,
    device: torch.device | str = "cpu",
    *,
    extrapolate: str | None = None,
) -> torch.Tensor:
    """Compute linear combination weights w[0..K-1] to evaluate W(x) = sum_k w[k] * B_k.

    Always computed on CPU (length K <= num_layers is tiny, typically 4..128) so callers
    can skip zero-weight basis tensors without device synchronization overhead.
    """
    mode = meta["trajectory_mode"]
    num_layers = int(meta["num_layers"])
    xq = torch.tensor([float(x)], device="cpu", dtype=torch.float32)

    if mode == "chebyshev":
        deg = int(meta["degree"])
        x_min = float(meta.get("x_min", 0.0))
        x_max = float(meta.get("x_max", float(max(0, num_layers - 1))))
        if num_layers <= 1 or abs(x_max - x_min) < 1e-12:
            x_norm = torch.zeros_like(xq)
        else:
            x_norm = normalize_x(xq, x_min, x_max)
        return chebyshev_vandermonde(x_norm, deg)[0]

    if mode == "spline":
        x_knots = torch.tensor(meta["x_knots"], device="cpu", dtype=torch.float32)
        eff_extrap = extrapolate if extrapolate is not None else str(meta.get("extrapolate", "clamp"))
        basis = cubic_spline_basis_matrix(x_knots, xq, extrapolate=eff_extrap)
        return basis[0]

    raise ValueError(f"Unknown trajectory_mode: {mode!r}")


# ---------------------------------------------------------------------------
# Pure Layer-Chebyshev and Layer-Spline Codecs
# ---------------------------------------------------------------------------

def encode_layer_chebyshev(
    group_name: str,
    tensors: list[torch.Tensor],
    config: CodecConfig,
    *,
    layer_indices: list[int] | None = None,
) -> EncodedBlob:
    """Encode L layer tensors into D+1 Chebyshev trajectory coefficient tensors."""
    num_layers, layer_shape, orig_dtype = _validate_stack(tensors)
    basis_tensors, meta = _fit_basis_tensors(
        tensors,
        "chebyshev",
        config.trajectory_ratio,
        x_spacing=config.x_spacing,
        extrapolate=config.extrapolate,
        layer_indices=layer_indices,
        ghost_knots=config.ghost_knots,
        pin_ends=config.pin_ends,
    )
    arrays = {
        f"basis_{k}": array_to_bytes(bt, "float16")
        for k, bt in enumerate(basis_tensors)
    }
    return make_blob(
        name=group_name,
        codec="layer_chebyshev",
        shape=(num_layers, *layer_shape),
        orig_dtype=orig_dtype,
        meta=meta,
        arrays=arrays,
    )


def encode_layer_spline(
    group_name: str,
    tensors: list[torch.Tensor],
    config: CodecConfig,
    *,
    layer_indices: list[int] | None = None,
) -> EncodedBlob:
    """Encode L layer tensors into K natural cubic spline keyframe tensors."""
    num_layers, layer_shape, orig_dtype = _validate_stack(tensors)
    basis_tensors, meta = _fit_basis_tensors(
        tensors,
        "spline",
        config.trajectory_ratio,
        x_spacing=config.x_spacing,
        extrapolate=config.extrapolate,
        layer_indices=layer_indices,
        ghost_knots=config.ghost_knots,
        pin_ends=config.pin_ends,
    )
    arrays = {
        f"basis_{k}": array_to_bytes(bt, "float16")
        for k, bt in enumerate(basis_tensors)
    }
    return make_blob(
        name=group_name,
        codec="layer_spline",
        shape=(num_layers, *layer_shape),
        orig_dtype=orig_dtype,
        meta=meta,
        arrays=arrays,
    )


def encode_hybrid_trajectory(
    group_name: str,
    tensors: list[torch.Tensor],
    config: CodecConfig,
    *,
    layer_indices: list[int] | None = None,
    sub_kwargs: Callable[[int], dict] | None = None,
    sub_configs: Sequence[CodecConfig] | None = None,
    executor: Executor | None = None,
) -> EncodedBlob:
    """Encode L layers into a cross-layer trajectory whose basis tensors use a per-page equation.

    Args:
        sub_kwargs: Returns extra page-codec arguments for basis tensor k (level indices
            chosen by error compensation). It requires an identity trajectory, where basis
            tensor k is layer tensor k; a fitted basis mixes the layers and has no layer to
            compensate for.
        sub_configs: A page-codec configuration per basis tensor (mixed precision: the same
            page codec at different bit widths). Each basis keeps its own configuration in
            the blob, so the decoders read the width per basis. Needs an identity trajectory
            for the same reason `sub_kwargs` does.
        executor: Optional ThreadPoolExecutor over which the per-page sub-codec fits basis
            tensors in chunks. Blob bytes are identical for any executor/worker count.
    """
    if (sub_kwargs is not None or sub_configs is not None) and not (
        config.trajectory_mode == "spline" and config.trajectory_ratio >= 1.0
    ):
        raise ValueError(
            "per-layer page configurations need trajectory_mode='spline' with trajectory_ratio=1.0 "
            "(the basis tensors must be the layer tensors)"
        )
    if sub_configs is not None and len(sub_configs) != len(tensors):
        raise ValueError(f"got {len(sub_configs)} page configurations for {len(tensors)} layer tensors")
    sub_codec = config.hybrid_sub_codec
    if sub_codec not in _HYBRID_SUB_CODECS:
        raise ValueError(
            f"Unsupported hybrid_sub_codec: {sub_codec!r}. Available: {list(_HYBRID_SUB_CODECS)}"
        )
    sub_encoder, _ = _HYBRID_SUB_CODECS[sub_codec]

    num_layers, layer_shape, orig_dtype = _validate_stack(tensors)
    basis_tensors, meta = _fit_basis_tensors(
        tensors,
        config.trajectory_mode,
        config.trajectory_ratio,
        x_spacing=config.x_spacing,
        extrapolate=config.extrapolate,
        layer_indices=layer_indices,
        ghost_knots=config.ghost_knots,
        pin_ends=config.pin_ends,
    )
    arrays: dict[str, tuple[bytes, tuple[int, ...], str]] = {}
    sub_metas: list[dict] = []
    sub_array_keys: list[list[str]] = []
    for k, bt in enumerate(basis_tensors):
        extra = sub_kwargs(k) if sub_kwargs is not None else {}
        basis_config = config if sub_configs is None else sub_configs[k]
        sub_blob = sub_encoder(f"{group_name}.basis_{k}", bt, basis_config, executor=executor, **extra)
        del extra
        sub_metas.append(sub_blob.meta)
        keys_k: list[str] = []
        for arr_name, raw in sub_blob.arrays.items():
            keys_k.append(arr_name)
            arrays[f"basis_{k}.{arr_name}"] = (
                raw,
                sub_blob.array_shapes[arr_name],
                sub_blob.array_dtypes[arr_name],
            )
        sub_array_keys.append(keys_k)

    meta["sub_codec"] = sub_codec
    meta["sub_metas"] = sub_metas
    meta["sub_array_keys"] = sub_array_keys
    return make_blob(
        name=group_name,
        codec="hybrid",
        shape=(num_layers, *layer_shape),
        orig_dtype=orig_dtype,
        meta=meta,
        arrays=arrays,
    )


def decode_trajectory_basis(blob: EncodedBlob, k: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Decode the k-th basis tensor B_k in float32, where W(x) = sum_k w_k(x) * B_k."""
    key = f"basis_{k}"
    layer_shape = tuple(int(d) for d in blob.meta["layer_shape"])
    if blob.codec in ("layer_chebyshev", "layer_spline"):
        return bytes_to_tensor(blob.arrays[key], blob.array_shapes[key], blob.array_dtypes[key], device).float()
    if blob.codec == "hybrid":
        sub_codec = str(blob.meta.get("sub_codec", "quantile_curve"))
        if sub_codec not in _HYBRID_SUB_CODECS:
            raise ValueError(f"Unknown hybrid sub-codec {sub_codec!r}")
        _, sub_decoder = _HYBRID_SUB_CODECS[sub_codec]
        default_keys = ["coeffs", "packed_idx"]
        key_names = blob.meta.get("sub_array_keys", [default_keys] * int(blob.meta["num_basis"]))[k]
        sub_blob = EncodedBlob(
            name=f"{blob.name}.{key}",
            codec=sub_codec,
            shape=layer_shape,
            orig_dtype=blob.orig_dtype,
            meta=blob.meta["sub_metas"][k],
            arrays={an: blob.arrays[f"{key}.{an}"] for an in key_names},
            array_shapes={an: blob.array_shapes[f"{key}.{an}"] for an in key_names},
            array_dtypes={an: blob.array_dtypes[f"{key}.{an}"] for an in key_names},
        )
        return sub_decoder(sub_blob, device=device, dtype=torch.float32)
    raise ValueError(f"Not a trajectory codec: {blob.codec!r}")


def combine_basis(
    basis_at: Callable[[int], torch.Tensor],
    weights: torch.Tensor,
    layer_shape: tuple[int, ...],
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return sum_k weights[k] * B_k as `dtype`, skipping basis tensors with ~zero weight."""
    acc: torch.Tensor | None = None
    for k in range(int(weights.shape[0])):
        wk = float(weights[k])
        if abs(wk) < 1e-7:
            continue
        bk = basis_at(k)
        term = bk if abs(wk - 1.0) < 1e-7 else wk * bk
        acc = term if acc is None else acc + term
    if acc is None:
        return torch.zeros(layer_shape, device=device, dtype=dtype)
    return acc.to(dtype)


def decode_trajectory_at(
    blob: EncodedBlob,
    x: float,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
    *,
    extrapolate: str | None = None,
) -> torch.Tensor:
    """Evaluate cross-layer equation W(x) at integer, fractional, or extrapolated x."""
    weights = _basis_weights_at_x(blob.meta, x, extrapolate=extrapolate)
    layer_shape = tuple(int(d) for d in blob.meta["layer_shape"])
    return combine_basis(lambda k: decode_trajectory_basis(blob, k, device), weights, layer_shape, device, dtype)


def decode_trajectory_all(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> list[torch.Tensor]:
    """Evaluate W(x_i) for every discrete layer coordinate stored in the trajectory."""
    x_coords = blob.meta.get("x_coords")
    if x_coords is not None:
        return [decode_trajectory_at(blob, float(xv), device=device, dtype=dtype) for xv in x_coords]
    num_layers = int(blob.meta["num_layers"])
    return [decode_trajectory_at(blob, float(i), device=device, dtype=dtype) for i in range(num_layers)]


def calibrate_trajectory_x_spots(
    blob: EncodedBlob,
    targets: list[torch.Tensor],
    *,
    device: torch.device | str = "cpu",
    coarse_steps: int = 41,
    refine_iters: int = 16,
    basis: Sequence[torch.Tensor] | None = None,
    window: float | None = None,
) -> list[XCalibrationSpot]:
    """Locate each physical layer page Y on the depth axis by searching for the x whose W(x)
    matches it best, then compare fp16 SHA-256 hashes of the match and the source.

    Args:
        basis: decoded basis tensors B_0..B_{K-1} in float32. When given, W(x) is evaluated as
            the spline's linear combination of them instead of re-decoding the payload for
            every candidate x, roughly K times cheaper for a search over a whole archive.
        window: restrict each page's search to expected_x +/- window. None searches the
            whole trajectory, which also locates a page that is far from where it should be.
    """
    num_layers = int(blob.meta["num_layers"])
    if len(targets) != num_layers:
        raise ValueError(f"Expected {num_layers} target tensors, got {len(targets)}")

    x_coords = blob.meta.get("x_coords", [float(i) for i in range(num_layers)])
    layer_indices = blob.meta.get("layer_indices", list(range(num_layers)))
    x_min = float(blob.meta.get("x_min", x_coords[0]))
    x_max = float(blob.meta.get("x_max", x_coords[-1]))
    layer_shape = tuple(int(d) for d in blob.meta["layer_shape"])

    if basis is None:
        def _eval(xv: float) -> torch.Tensor:
            return decode_trajectory_at(blob, xv, device=device, dtype=torch.float32)
    else:
        if len(basis) != int(blob.meta["num_basis"]):
            raise ValueError(f"Expected {blob.meta['num_basis']} basis tensors, got {len(basis)}")

        def _eval(xv: float) -> torch.Tensor:
            weights = _basis_weights_at_x(blob.meta, xv)
            return combine_basis(basis.__getitem__, weights, layer_shape, device, torch.float32)

    spots: list[XCalibrationSpot] = []
    for i, target in enumerate(targets):
        expected_x = float(x_coords[i])
        if window is None:
            lo, hi = x_min, x_max
        else:
            lo, hi = max(x_min, expected_x - window), min(x_max, expected_x + window)
        found_x, l2_err, cos, recon = find_best_x_for_target(
            _eval,
            target.to(device),
            lo,
            hi,
            coarse_steps=coarse_steps,
            refine_iters=refine_iters,
        )
        src_hash = tensor_fp16_sha256(target)
        rec_hash = tensor_fp16_sha256(recon)
        spots.append(
            XCalibrationSpot(
                layer_index=int(layer_indices[i]),
                expected_x=expected_x,
                found_x=found_x,
                delta_x=found_x - expected_x,
                l2_err=l2_err,
                cosine_sim=cos,
                source_sha256=src_hash,
                recon_sha256=rec_hash,
                exact_hash_match=(src_hash == rec_hash),
            )
        )
    return spots
