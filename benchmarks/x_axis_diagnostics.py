#!/usr/bin/env python3
"""X-axis diagnostics for cross-layer trajectories.

    python -m benchmarks.x_axis_diagnostics SRC_DIR OUT_PREFIX [--roles a,b] [--max-groups 6]

For every (role, shape) layer group it measures whether the pages are evenly spaced in
weight space, checks X-spot calibration (continuous L2 search plus an fp16 SHA-256 oracle),
tests whether arc-length page coordinates help depth compression, and plots how quickly a
virtual page loses its identity as it moves away from a real one.

Large tensors are sliced to their leading 1024x1024 block so a whole model scans in minutes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from waeq.codecs import decode_trajectory_all, decode_trajectory_at, encode_trajectory  # noqa: E402
from waeq.math_ops import compute_error_metrics, find_best_x_for_target, tensor_fp16_sha256  # noqa: E402
from waeq.safetensors_io import SafeTensorsModelSource, group_layer_tensors  # noqa: E402
from waeq.types import CodecConfig, EncodedBlob  # noqa: E402

DELTAS = (0.0, 0.05, 0.1, 0.2, 0.33, 0.5, 0.67, 0.8, 0.95, 1.0)
EXTRA_DELTAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
DEFAULT_ROLES = "self_attn.q_proj.weight,self_attn.o_proj.weight,mlp.down_proj.weight"


def _flat_norm(t: torch.Tensor) -> float:
    return float(t.double().reshape(-1).norm())


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    _, _, _, c, _ = compute_error_metrics(a, b)
    return c


def load_group(source: SafeTensorsModelSource, members: list[tuple[int, str]], max_elems: int) -> tuple[list[torch.Tensor], bool]:
    tensors = [source.get_tensor(name) for _, name in members]
    shape = tuple(tensors[0].shape)
    sliced = tensors[0].numel() * len(tensors) > max_elems
    if sliced:
        rows, cols = min(shape[0], 1024), min(shape[1], 1024)
        tensors = [t[:rows, :cols] for t in tensors]
    return [t.float() for t in tensors], sliced


def spacing_metrics(tensors: list[torch.Tensor]) -> dict:
    flat = [t.double().reshape(-1) for t in tensors]
    n = len(flat)
    norms = [float(t.norm()) for t in flat]
    steps = [float((flat[i] - flat[i - 1]).norm()) for i in range(1, n)]
    adj_cos = [float((flat[i] @ flat[i - 1]) / (norms[i] * norms[i - 1])) for i in range(1, n)]
    total = sum(steps)
    arc = [0.0]
    for s in steps:
        arc.append(arc[-1] + s / total * (n - 1))
    mean_step = sum(steps) / len(steps)
    return {
        "num_layers": n,
        "layer_norm_min": min(norms),
        "layer_norm_max": max(norms),
        "step_mean": mean_step,
        "step_cv": (sum((s - mean_step) ** 2 for s in steps) / len(steps)) ** 0.5 / mean_step,
        "adjacent_cos_mean": sum(adj_cos) / len(adj_cos),
        "adjacent_cos_min": min(adj_cos),
        "adjacent_cos_max": max(adj_cos),
        "arc_length_x": arc,
        "max_arc_deviation_from_uniform_layers": max(abs(arc[i] - i) for i in range(1, n - 1)),
    }


def depth_compression(tensors: list[torch.Tensor], name: str) -> list[dict]:
    stack = torch.stack(tensors)
    rows = []
    for ratio in (0.75, 0.5, 0.25):
        for spacing in ("uniform", "arc_length"):
            blob = encode_trajectory(
                name, tensors,
                CodecConfig(codec="layer_spline", trajectory_ratio=ratio, x_spacing=spacing),
                layer_indices=list(range(len(tensors))),
            )
            recon = torch.stack(decode_trajectory_all(blob, dtype=torch.float32))
            _, rel_l2, _, _, snr = compute_error_metrics(stack, recon)
            rows.append({"ratio": ratio, "x_spacing": spacing, "rel_l2": rel_l2, "snr_db": snr})
    return rows


def identity_curves(tensors: list[torch.Tensor], name: str) -> dict:
    """cos(W(x), Y_left), cos(W(x), Y_right) and ||W(x)||/||Y|| for pages moved along X."""
    n = len(tensors)
    uniform = encode_trajectory(
        name, tensors,
        CodecConfig(codec="layer_spline", trajectory_ratio=1.0, x_spacing="uniform", extrapolate="linear"),
        layer_indices=list(range(n)),
    )
    lobatto = encode_trajectory(
        name, tensors,
        CodecConfig(codec="layer_chebyshev", trajectory_ratio=1.0, x_spacing="chebyshev_lobatto"),
        layer_indices=list(range(n)),
    )
    lobatto_x = [float(v) for v in lobatto.meta["x_coords"]]
    norms = [_flat_norm(t) for t in tensors]
    interior = list(range(1, n - 1))

    def curves(blob: EncodedBlob, x_of) -> list[dict]:
        out = []
        for delta in DELTAS:
            cl, cr, mag = [], [], []
            for i in interior:
                w = decode_trajectory_at(blob, x_of(i, delta), dtype=torch.float32)
                cl.append(_cos(w, tensors[i]))
                cr.append(_cos(w, tensors[i + 1]))
                mag.append(_flat_norm(w) / math.sqrt(norms[i] ** 2 + norms[i + 1] ** 2) * math.sqrt(2))
            out.append({"delta": delta, "cos_left": sum(cl) / len(cl), "cos_right": sum(cr) / len(cr),
                        "norm_vs_pages": sum(mag) / len(mag)})
        return out

    spline = curves(uniform, lambda i, d: i + d)
    cheb = curves(lobatto, lambda i, d: lobatto_x[i] + d * (lobatto_x[i + 1] - lobatto_x[i]))

    extrap = []
    for mode in ("linear", "cubic"):
        for delta in EXTRA_DELTAS:
            w = decode_trajectory_at(uniform, (n - 1) + delta, dtype=torch.float32, extrapolate=mode)
            extrap.append({"mode": f"spline-{mode}", "delta": delta, "cos_last": _cos(w, tensors[-1]),
                           "norm_vs_last": _flat_norm(w) / norms[-1]})
    for delta in EXTRA_DELTAS:
        w = decode_trajectory_at(lobatto, lobatto_x[-1] + delta, dtype=torch.float32)
        extrap.append({"mode": "chebyshev-lobatto", "delta": delta, "cos_last": _cos(w, tensors[-1]),
                       "norm_vs_last": _flat_norm(w) / norms[-1]})

    # Reference for two orthogonal equal-norm pages mixed on a straight line.
    ref = [{"delta": d, "cos_left": (1 - d) / math.hypot(1 - d, d), "cos_right": d / math.hypot(1 - d, d)}
           for d in DELTAS]
    return {"spline_uniform": spline, "chebyshev_lobatto": cheb, "straight_mix_reference": ref,
            "extrapolation": extrap}


def x_spot_calibration(tensors: list[torch.Tensor], name: str, source: SafeTensorsModelSource,
                       members: list[tuple[int, str]]) -> list[dict]:
    """Recover each sampled page's X by L2 search and certify lossless recovery by hash."""
    n = len(tensors)
    lossless = encode_trajectory(
        name, tensors,
        CodecConfig(codec="layer_spline", trajectory_ratio=1.0, x_spacing="uniform"),
        layer_indices=list(range(n)),
    )
    lossy = encode_trajectory(
        name, tensors,
        CodecConfig(codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
                    bits=6, num_knots=8, page_size=512),
        layer_indices=list(range(n)),
    )
    rows = []
    for i in sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1}):
        target = tensors[i]
        row = {"layer_index": members[i][0], "expected_x": float(i)}
        for label, blob in (("lossless", lossless), ("6bit", lossy)):
            found, err, cos, recon = find_best_x_for_target(
                lambda xv, _b=blob: decode_trajectory_at(_b, xv, dtype=torch.float32),
                target, max(0.0, i - 1.0), min(float(n - 1), i + 1.0), coarse_steps=21, refine_iters=12,
            )
            row[label] = {
                "found_x": found, "delta_x": found - i, "rel_l2": err / _flat_norm(target), "cos": cos,
                "fp16_sha256_matches_source": tensor_fp16_sha256(recon) == tensor_fp16_sha256(target),
            }
        rows.append(row)
    return rows


def plot(groups: list[dict], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    g0 = groups[0]
    ax = axes[0]
    sm = g0["spacing"]
    steps = [sm["arc_length_x"][i + 1] - sm["arc_length_x"][i] for i in range(sm["num_layers"] - 1)]
    ax.bar(range(1, sm["num_layers"]), steps, color="#4c78a8", label="||W_l - W_(l-1)|| (in layers of arc length)")
    ax.axhline(1.0, color="k", ls="--", lw=1, label="perfectly even spacing")
    ax.set_xlabel("layer page l")
    ax.set_ylabel("step length")
    ax.set_title(f"Spacing of pages along X\n{g0['group'][:44]}\nCV={sm['step_cv']:.3f}, adjacent cos={sm['adjacent_cos_mean']:+.4f}",
                 fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1]
    ident = g0["identity"]
    for key, color in (("spline_uniform", "#4c78a8"), ("chebyshev_lobatto", "#e45756")):
        xs = [r["delta"] for r in ident[key]]
        ax.plot(xs, [r["cos_left"] for r in ident[key]], color=color, label=f"{key}: cos(W, left page)")
        ax.plot(xs, [r["cos_right"] for r in ident[key]], color=color, ls="--", label=f"{key}: cos(W, right page)")
    ref = ident["straight_mix_reference"]
    ax.plot([r["delta"] for r in ref], [r["cos_left"] for r in ref], color="k", ls=":", label="straight mix of 2 orthogonal pages")
    ax.set_xlabel("offset from the left page (fraction of the gap to the next page)")
    ax.set_ylabel("cosine with the real page")
    ax.set_title("How fast a virtual page loses its identity\n(mean over interior pages)", fontsize=9)
    ax.legend(fontsize=6)

    ax = axes[2]
    for g in groups:
        for row in g["x_spot"]:
            ax.plot(row["expected_x"], row["lossless"]["found_x"], "o", color="#4c78a8", ms=5)
            ax.plot(row["expected_x"], row["6bit"]["found_x"], "x", color="#e45756", ms=6)
    lo = min(r["expected_x"] for r in g0["x_spot"]) - 1
    hi = max(r["expected_x"] for r in g0["x_spot"]) + 1
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="found = expected")
    ax.set_xlabel("expected X (layer index)")
    ax.set_ylabel("X recovered by argmin ||W(x) - Y||")
    ax.set_title("X-spot calibration (o lossless, x 6-bit)\nall groups; max |delta| shown in JSON", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_dir")
    ap.add_argument("out_prefix")
    ap.add_argument("--roles", default=DEFAULT_ROLES)
    ap.add_argument("--max-groups", type=int, default=6)
    ap.add_argument("--max-elems", type=int, default=200_000_000)
    args = ap.parse_args()

    source = SafeTensorsModelSource(args.src_dir)
    groups, _ = group_layer_tensors(source.tensor_shapes, min_dim=2)
    roles = [r for r in args.roles.split(",") if r]
    selected = {name: members for name, members in groups.items() if any(r in name for r in roles)}
    if not selected:
        print(f"[x-axis] no layer groups matching {roles}; available examples: {list(groups)[:6]}", file=sys.stderr)
        return 2
    selected = dict(list(selected.items())[: args.max_groups])

    report: dict = {"source": str(args.src_dir), "roles": roles, "groups": []}
    for name, members in selected.items():
        tensors, sliced = load_group(source, members, args.max_elems)
        print(f"[x-axis] {name}: {len(tensors)} layers, shape {tuple(tensors[0].shape)}"
              f"{' (sliced)' if sliced else ''}", flush=True)
        entry = {
            "group": name,
            "layer_indices": [i for i, _ in members],
            "sliced": sliced,
            "spacing": spacing_metrics(tensors),
            "depth_compression_layer_spline": depth_compression(tensors, name),
            "identity": identity_curves(tensors, name),
            "x_spot": x_spot_calibration(tensors, name, source, members),
        }
        sm = entry["spacing"]
        print(f"    step CV={sm['step_cv']:.3f} adjacent cos={sm['adjacent_cos_mean']:+.4f} "
              f"max arc dev={sm['max_arc_deviation_from_uniform_layers']:.2f} layers", flush=True)
        for row in entry["x_spot"]:
            print(f"    x-spot layer {row['layer_index']:2d}: lossless dx={row['lossless']['delta_x']:+.4f} "
                  f"hash={'match' if row['lossless']['fp16_sha256_matches_source'] else 'DIFF'} | "
                  f"6-bit dx={row['6bit']['delta_x']:+.4f} cos={row['6bit']['cos']:.4f}", flush=True)
        report["groups"].append(entry)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_json, out_png = out_prefix.parent / (out_prefix.name + ".json"), out_prefix.parent / (out_prefix.name + ".png")
    out_json.write_text(json.dumps(report, indent=2))
    plot(report["groups"], out_png)
    print(f"[x-axis] wrote {out_json} and {out_png}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
