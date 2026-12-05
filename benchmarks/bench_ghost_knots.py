#!/usr/bin/env python3
"""The ends of a compressed spline trajectory: false pages and pinned ends.

    python -m benchmarks.bench_ghost_knots OUT_JSON --model LABEL=PATH ... [--roles a,b]
           [--bits 4,6] [--ratios 0.75,0.5,0.25] [--white-control]

A natural spline is straight at its outer knots, and trained weights do not end that way, so the
pages at each end of a `layer_spline` or `hybrid` trajectory below ratio 1.0 are held back by it.
For every (role, shape) layer group this encodes the trajectory as shipped and with each end
option (`ghost_knots=1`: a fitted false page one page step beyond each end; `pin_ends=True`: the
first and last pages kept as the end keyframes), with the layer spline and with the hybrid codec
at every bit width, and records the SNR of each page. `natural_matched` is the shipped spline
given as many basis tensors as the false pages cost: the comparison at equal storage.

No forward pass is involved. Large tensors are sliced to their leading 1024x1024 block, as
x_axis_diagnostics does. With --white-control a group of unrelated Gaussian pages of the first
role's shape is measured as well: trained weights are nearly unrelated across depth, and it
reproduces their profile, so the per-page SNR is a property of the spline and not of the weights.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from waeq.codecs import decode_trajectory_all, encode_trajectory
from waeq.codecs.layer_trajectory import decode_trajectory_basis
from waeq.math_ops import compute_error_metrics
from waeq.safetensors_io import SafeTensorsModelSource, group_layer_tensors
from waeq.types import CodecConfig

DEFAULT_ROLES = "self_attn.q_proj.weight,self_attn.o_proj.weight,mlp.down_proj.weight"
# The end options of `CodecConfig` that each arm adds to the shipped spline.
ENDS: tuple[tuple[str, dict], ...] = (
    ("natural", {}),
    ("pinned", {"pin_ends": True}),
    ("false", {"ghost_knots": 1}),
    ("pinned+false", {"ghost_knots": 1, "pin_ends": True}),
)
SLICE = 1024
REACH = 5  # pages at each end that the summary reports on their own


EXACT_DB = 300.0  # a page kept exactly has no finite SNR; the JSON holds this in its place


def page_snr_db(stack: torch.Tensor, recon: torch.Tensor) -> list[float]:
    """SNR of every page of a (pages, ...) stack against its reconstruction."""
    energy = stack.flatten(1).double().pow(2).sum(dim=1)
    error = (stack - recon).flatten(1).double().pow(2).sum(dim=1)
    return [min(EXACT_DB, v) for v in (10.0 * torch.log10(energy / error)).tolist()]


def codec_config(codec: str, ratio: float, ends: dict) -> CodecConfig:
    if codec == "layer_spline":
        return CodecConfig(codec="layer_spline", trajectory_ratio=ratio, **ends)
    return CodecConfig(codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
                       trajectory_ratio=ratio, bits=int(codec.removeprefix("hybrid_").removesuffix("b")), **ends)


def measure(name: str, pages: torch.Tensor, codecs: list[str], ratios: list[float]) -> list[dict]:
    """One row per (codec, ratio, arm): the SNR of every page under that encoding.

    `pages` (pages, ...) is cast to fp16 first, as a checkpoint's weights are, and every
    reconstruction is measured against those.
    """
    layers = [page.to(torch.float16) for page in pages]
    stack = torch.stack([t.float() for t in layers])
    num_pages = len(layers)
    page_norm = float(stack.flatten(1).double().norm(dim=1).mean())
    rows: list[dict] = []
    for ratio in ratios:
        knots = max(1, min(num_pages, round(num_pages * ratio)))
        if knots < 2:
            continue  # one knot, the mean of the pages, has no ends
        can_fit_false = knots + 2 < num_pages  # the false knots still leave a fit to do
        arms = [(label, ratio, ends) for label, ends in ENDS if can_fit_false or not ends.get("ghost_knots")]
        if knots + 2 <= num_pages:  # the shipped spline with as many basis tensors as the false pages cost
            arms.append(("natural_matched", (knots + 2) / num_pages, {}))
        for codec in codecs:
            for label, arm_ratio, ends in arms:
                t0 = time.perf_counter()
                blob = encode_trajectory(name, layers, codec_config(codec, arm_ratio, ends))
                recon = torch.stack(decode_trajectory_all(blob, device="cpu", dtype=torch.float32))
                row = {
                    "codec": codec,
                    "ratio": ratio,
                    "arm": label,
                    "knots": int(blob.meta["num_knots"]) - 2 * int(ends.get("ghost_knots", 0)),
                    "basis_tensors": int(blob.meta["num_basis"]),
                    "bits_per_param": blob.payload_bytes * 8 / stack.numel(),
                    "snr_db": compute_error_metrics(stack, recon)[4],
                    "page_snr_db": page_snr_db(stack, recon),
                    "encode_sec": time.perf_counter() - t0,
                }
                if codec == "layer_spline" and ends.get("ghost_knots"):
                    # The false pages are levers, not layers: their size next to a real page's.
                    row["false_page_norms"] = [
                        float(decode_trajectory_basis(blob, k).double().norm()) / page_norm
                        for k in (0, row["basis_tensors"] - 1)
                    ]
                rows.append(row)
                print(f"    {codec:13s} K/L {ratio:4.2f} {label:15s} tensors {row['basis_tensors']:3d}  "
                      f"{row['bits_per_param']:5.2f} b/p  SNR {row['snr_db']:6.2f} dB  first pages "
                      + " ".join(f"{v:5.1f}" for v in row["page_snr_db"][:3]), flush=True)
    return rows


def summarize(groups: list[dict]) -> list[dict]:
    """Average groups: overall, the `REACH` pages nearest each end, and the middle."""
    rows = [row for group in groups for row in group["rows"]]
    summary = []
    for codec, ratio, arm in sorted({(row["codec"], row["ratio"], row["arm"]) for row in rows}):
        arm_rows = [row for row in rows if (row["codec"], row["ratio"], row["arm"]) == (codec, ratio, arm)]

        def middle(row: dict) -> float:
            pages = row["page_snr_db"][REACH:-REACH] or row["page_snr_db"]
            return sum(pages) / len(pages)

        summary.append({
            "codec": codec,
            "ratio": ratio,
            "arm": arm,
            "groups": len(arm_rows),
            "bits_per_param": sum(row["bits_per_param"] for row in arm_rows) / len(arm_rows),
            "snr_db": sum(row["snr_db"] for row in arm_rows) / len(arm_rows),
            # by distance from the nearer end, both ends together
            "end_pages_db": [
                sum(row["page_snr_db"][d] + row["page_snr_db"][-1 - d] for row in arm_rows) / (2 * len(arm_rows))
                for d in range(REACH)
            ],
            "middle_db": sum(middle(row) for row in arm_rows) / len(arm_rows),
        })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_json")
    parser.add_argument("--model", action="append", required=True, help="LABEL=PATH to a SafeTensors checkpoint")
    parser.add_argument("--roles", default=DEFAULT_ROLES, help="tensor roles to measure, comma-separated")
    parser.add_argument("--bits", default="4,6", help="bit widths of the hybrid page codec")
    parser.add_argument("--ratios", default="0.75,0.5,0.25", help="trajectory ratios")
    parser.add_argument("--white-control", action="store_true",
                        help="also measure unrelated Gaussian pages of the first role's shape")
    args = parser.parse_args()

    roles = [r for r in args.roles.split(",") if r.strip()]
    codecs = ["layer_spline"] + [f"hybrid_{int(b)}b" for b in args.bits.split(",")]
    ratios = [float(r) for r in args.ratios.split(",")]
    report: dict = {"slice": SLICE, "roles": roles, "models": {}}
    for spec in args.model:
        label, path = spec.split("=", 1)
        source = SafeTensorsModelSource(path)
        groups, _ = group_layer_tensors(source.tensor_shapes, min_dim=2)
        targets = [(name, members) for name, members in groups.items()
                   if any(name.split("[")[0].endswith(role) for role in roles)]
        if not targets:
            print(f"[ends] {label}: none of its {len(groups)} groups is one of {roles}", flush=True)
            continue
        report["models"][label] = {
            "model_type": source.model_config.get("model_type"),
            "num_hidden_layers": source.model_config.get("num_hidden_layers"),
            "groups": [],
        }
        for index, (name, members) in enumerate(targets):
            tensors = [source.get_tensor(member)[:SLICE, :SLICE] for _, member in members]
            stack = torch.stack([t.float() for t in tensors])
            print(f"[ends] {label}: {name}, {len(tensors)} pages of {tuple(stack.shape[1:])}", flush=True)
            measured = [(name, stack)]
            if args.white_control and index == 0:
                torch.manual_seed(0)
                white = torch.randn(stack.shape, dtype=torch.float16) * float(stack.flatten(1).double().std())
                print(f"[ends] {label}: white control of the same shape", flush=True)
                measured.append((f"white control {name}", white.float()))
            for group_name, pages in measured:
                report["models"][label]["groups"].append({
                    "name": group_name,
                    "control": group_name != name,
                    "pages": len(pages),
                    "shape": list(pages.shape[1:]),
                    "rows": measure(group_name, pages, codecs, ratios),
                })
            real = [g for model in report["models"].values() for g in model["groups"] if not g["control"]]
            control = [g for model in report["models"].values() for g in model["groups"] if g["control"]]
            report["summary"] = summarize(real)
            report["summary_white_control"] = summarize(control) if control else []
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
