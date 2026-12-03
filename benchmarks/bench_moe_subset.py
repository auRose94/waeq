#!/usr/bin/env python3
"""Encode the dense part of a Mixture-of-Experts checkpoint plus a strided sample of its
routed experts, to measure an equation archive on a model too large to encode whole in one
sitting.

    python -m benchmarks.bench_moe_subset SRC_DIR OUT_DIR [--configs a,b] [--experts 8]

Prints a census of the checkpoint, then per config: bytes encoded, archive size, bits per
parameter, and the size a whole-model archive would have at the measured rate. Routed
experts are blockwise FP8 on disk for GLM-5.3-Flash, so both an FP16-equivalent ratio and
a ratio against the bytes actually on disk are reported.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from waeq.encoder import encode_safetensors_model
from waeq.safetensors_io import SafeTensorsModelSource
from waeq.types import CodecConfig

from benchmarks.bench_full_model import CONFIGS

BYTES_PER_ELEMENT = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1, "F64": 8}
_EXPERT_INDEX = re.compile(r"\.mlp\.experts\.(\d+)\.")


def category(name: str) -> str:
    if ".mlp.experts." in name:
        return "routed experts"
    if ".embed_tokens." in name or name == "lm_head.weight":
        return "embeddings / lm_head"
    if name.startswith("model.visual"):
        return "vision tower"
    return "dense language-model weights"


def on_disk_bytes(source: SafeTensorsModelSource, name: str) -> int:
    numel = math.prod(source._tensor_shapes[name])
    total = numel * BYTES_PER_ELEMENT[source._tensor_dtypes[name]]
    scale_key = source._fp8_scale_keys.get(name)
    if scale_key is not None:
        total += math.prod(source._tensor_shapes[scale_key]) * BYTES_PER_ELEMENT[source._tensor_dtypes[scale_key]]
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", default="v2_hybrid_pchip_6b,v2_hybrid_dct16_4b")
    ap.add_argument("--experts", type=int, default=8, help="number of routed experts to sample per layer")
    args = ap.parse_args()

    source = SafeTensorsModelSource(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    params: Counter = Counter()
    disk: Counter = Counter()
    tensors: Counter = Counter()
    expert_ids: set[int] = set()
    for name, shape in source._tensor_shapes.items():
        if name in source._aux_scale_keys:
            continue
        cat = category(name)
        params[cat] += math.prod(shape)
        disk[cat] += on_disk_bytes(source, name)
        tensors[cat] += 1
        m = _EXPERT_INDEX.search(name)
        if m:
            expert_ids.add(int(m.group(1)))
    total_params = sum(params.values())
    total_disk = sum(disk.values())

    expert_ids = sorted(expert_ids)
    step = max(1, len(expert_ids) // max(1, args.experts))
    sampled = set(expert_ids[::step][: args.experts])

    def keep(name: str) -> bool:
        m = _EXPERT_INDEX.search(name)
        return m is None or int(m.group(1)) in sampled

    selected = [n for n in source.tensor_names if keep(n)]
    selected_params = sum(math.prod(source._tensor_shapes[n]) for n in selected)
    selected_disk = sum(on_disk_bytes(source, n) for n in selected)

    report: dict = {
        "source": str(args.src_dir),
        "total_params": total_params,
        "total_on_disk_bytes": total_disk,
        "census": {c: {"params": params[c], "tensors": tensors[c], "on_disk_bytes": disk[c]} for c in params},
        "sampled_expert_indices": sorted(sampled),
        "selected_tensors": len(selected),
        "selected_params": selected_params,
        "selected_on_disk_bytes": selected_disk,
        "configs": {},
    }
    print(f"[moe-subset] {Path(args.src_dir).name}: {total_params / 1e9:.1f}B params, "
          f"{total_disk / 2**30:.1f} GiB on disk", flush=True)
    for c in sorted(params, key=lambda k: -params[k]):
        print(f"    {c:30s} {params[c] / 1e9:7.2f}B params {tensors[c]:6d} tensors {disk[c] / 2**30:7.1f} GiB",
              flush=True)
    print(f"[moe-subset] encoding {len(selected)} tensors ({selected_params / 1e9:.2f}B params, "
          f"{selected_disk / 2**30:.2f} GiB on disk); experts sampled per layer: {sorted(sampled)}", flush=True)

    for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
        cfg: CodecConfig = CONFIGS[name]
        archive = out_dir / f"{name}.subset.waeq"
        t0 = time.perf_counter()
        rep = encode_safetensors_model(args.src_dir, archive, cfg, device="cpu", tensor_filter=keep,
                                       bundle_tokenizer=True, compute_metrics=False)
        elapsed = time.perf_counter() - t0
        m = rep.manifest
        row = {
            "codec": cfg.to_dict(),
            "encoded_params": m.total_params,
            "archive_bytes": archive.stat().st_size,
            "payload_bytes": m.payload_bytes,
            "bits_per_param": m.bits_per_param,
            "ratio_vs_fp16": m.compression_ratio,
            "ratio_vs_on_disk": selected_disk / max(1, m.payload_bytes),
            "projected_full_model_archive_bytes": total_params * m.bits_per_param / 8,
            "encode_sec": elapsed,
        }
        report["configs"][name] = row
        (out_dir / "moe_subset_results.json").write_text(json.dumps(report, indent=2))
        print(f"[moe-subset] {name:22s} {m.payload_bytes / 2**30:7.2f} GiB payload  {m.bits_per_param:5.3f} b/p  "
              f"{m.compression_ratio:4.2f}x vs FP16  {row['ratio_vs_on_disk']:4.2f}x vs on-disk  "
              f"projected whole model {row['projected_full_model_archive_bytes'] / 2**30:6.1f} GiB  "
              f"({elapsed:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
