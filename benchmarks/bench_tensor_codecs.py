#!/usr/bin/env python3
"""Per-tensor comparison of every tensor codec on real trained weights.

    python -m benchmarks.bench_tensor_codecs OUT_JSON [--bits 4,6] [--only SUBSTR]
                                                  [--model LABEL=PATH ...]

No forward pass is involved, so this reaches tensors of models that are too large to run
(routed experts of GLM-5.3-Flash are read one at a time). For each tensor and codec it
records payload bits per parameter, SNR, relative L2 error, max absolute error and cosine
against the source weights as read (BF16, or blockwise FP8 dequantized to FP16).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from waeq.codecs import decode_tensor, encode_tensor
from waeq.math_ops import compute_error_metrics
from waeq.safetensors_io import SafeTensorsModelSource
from waeq.types import CodecConfig

# label -> Hugging Face repo id, resolved from the local hub cache. Checkpoints that are not
# public releases in this exact form (local merges, FP16 conversions) have no id here: pass
# them with --model LABEL=PATH; a label that resolves to nothing is skipped with a note.
MODELS: dict[str, str] = {
    "qwen25-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen35-9b": "",
    "glm45-air": "",
    "glm53-flash": "",
}

TENSORS: tuple[tuple[str, str, str], ...] = (
    ("qwen25-1.5b", "model.layers.14.mlp.down_proj.weight", "Qwen2.5-1.5B L14 down_proj"),
    ("qwen35-9b", "model.language_model.layers.15.mlp.down_proj.weight", "Qwen3.5-9B L15 down_proj"),
    ("glm45-air", "model.layers.20.self_attn.q_proj.weight", "GLM-4.5-Air L20 q_proj"),
    ("glm53-flash", "model.language_model.layers.20.self_attn.o_proj.weight", "GLM-5.3-Flash L20 o_proj"),
    ("glm53-flash", "model.language_model.layers.20.mlp.experts.0.down_proj.weight",
     "GLM-5.3-Flash L20 expert 0 down_proj"),
)

# Spatial codecs fit the weight value against its index inside the page; these settings put
# them at roughly the same bit budget as 4-bit quantile coding for a like-for-like comparison.
SPATIAL: dict[str, CodecConfig] = {
    "chebyshev_deg15_p64": CodecConfig(codec="chebyshev", degree=15, page_size=64),
    "spline_k16_p64": CodecConfig(codec="spline", num_knots=16, page_size=64),
    "dct_lowpass_25pct": CodecConfig(codec="dct", dct_keep_ratio=0.25, bits=8),
}


def quantile_codecs(bits: int) -> dict[str, CodecConfig]:
    codecs = {
        "v1_quantile_curve": CodecConfig(codec="quantile_curve", bits=bits, degree=7, page_size=512),
        "v2_spline_quantile": CodecConfig(codec="spline_quantile", bits=bits, num_knots=8, page_size=512),
        "v2_dct_block": CodecConfig(codec="dct_block", bits=bits, degree=7, dct_block_size=16,
                                    dct_curve="chebyshev", page_size=512),
    }
    if bits >= 6:  # below 6 bits the v3 curve choice collapses onto v2's
        codecs["v3_dct_block"] = CodecConfig(codec="dct_block", bits=bits, dct_block_size=16,
                                             dct_curve="auto", page_size=512)
    return codecs


def hub_snapshot_dir(repo_id: str) -> Path | None:
    """Return the newest cached snapshot directory of a Hugging Face repo, or None."""
    import os

    cache = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
    repo_dir = cache / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    snapshots = sorted(repo_dir.glob("*/config.json"), reverse=True)
    return snapshots[0].parent if snapshots else None


def resolve(label: str, override: str | None) -> Path | None:
    """Return the checkpoint directory for a model label, or None when it is not on this machine."""
    if override:
        return Path(override)
    repo_id = MODELS.get(label, "")
    return hub_snapshot_dir(repo_id) if repo_id else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_json")
    ap.add_argument("--bits", default="4,6")
    ap.add_argument("--only", default="", help="substring filter on the tensor label")
    ap.add_argument("--model", action="append", default=[], help="LABEL=PATH checkpoint directory override")
    args = ap.parse_args()
    overrides = dict(item.split("=", 1) for item in args.model)
    bit_widths = [int(b) for b in args.bits.split(",") if b.strip()]
    bit_widths = [max(1, min(8, b)) for b in bit_widths]

    report: dict = {"tensors": {}}
    sources: dict[str, SafeTensorsModelSource] = {}
    for label, tensor_name, pretty in TENSORS:
        if args.only and args.only not in pretty:
            continue
        path = resolve(label, overrides.get(label))
        if path is None:
            print(f"[tensor] skip {pretty}: no checkpoint for {label}", flush=True)
            continue
        if label not in sources:
            sources[label] = SafeTensorsModelSource(path)
        src = sources[label]
        t = src.get_tensor(tensor_name)
        numel = t.numel()
        ref = t.float()
        entry: dict = {
            "model": label,
            "tensor": tensor_name,
            "shape": list(t.shape),
            "on_disk_dtype": src.tensor_dtypes[tensor_name],
            "numel": numel,
            "codecs": {},
        }
        print(f"[tensor] {pretty}: {tuple(t.shape)} {entry['on_disk_dtype']}", flush=True)
        codecs: dict[str, CodecConfig] = dict(SPATIAL)
        for b in bit_widths:
            codecs.update({f"{k}_{b}b": v for k, v in quantile_codecs(b).items()})
        for cname, cfg in codecs.items():
            t0 = time.perf_counter()
            blob = encode_tensor(tensor_name, t, cfg)
            recon = decode_tensor(blob, device="cpu", dtype=torch.float32)
            rmse, rel_l2, max_err, cos, snr = compute_error_metrics(ref, recon)
            bpp = blob.payload_bytes * 8 / max(1, numel)
            entry["codecs"][cname] = {
                "config": cfg.to_dict(),
                "payload_bytes": blob.payload_bytes,
                "bits_per_param": bpp,
                "ratio_vs_fp16": blob.source_fp16_bytes / max(1, blob.payload_bytes),
                "snr_db": snr,
                "rel_l2": rel_l2,
                "rmse": rmse,
                "max_abs_err": max_err,
                "cosine": cos,
                "encode_sec": time.perf_counter() - t0,
            }
            print(f"    {cname:24s} {bpp:5.2f} b/p  SNR {snr:6.2f} dB  maxErr {max_err:.4f}  cos {cos:.4f}  "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
            del blob, recon
        report["tensors"][pretty] = entry
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
