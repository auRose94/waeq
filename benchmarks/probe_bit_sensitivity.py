#!/usr/bin/env python3
"""Ground truth for a bit-allocation proxy: round some matrices and measure the NLL change.

    export PYTHONPATH=src:.
    python -m benchmarks.probe_bit_sensitivity SRC_DIR PROFILE_JSON OUT_JSON [SPEC ...]

Each SPEC names matrices and widths; every combination is one forward pass, reported as the
paired per-token NLL change against the unperturbed reference with its standard error, next
to the summed output error of the rounded matrices from PROFILE_JSON (a `waeq plan-bits`
document).

    matrix:NAME:4,3          one matrix (HF parameter name) at each width
    group:SUFFIX:LO-HI:4,3   every model.layers.{l}.SUFFIX.weight for l in LO..HI, rounded together

The reference is the fp32 source, i.e. the cost of rounding those matrices while everything
else is exact. With --context BITS the reference is the whole model rounded to BITS first
(the situation of a finished archive), and each spec is applied on top of it: the marginal
cost or benefit of moving those matrices within that archive. Text is WikiText-103
validation, disjoint from the benchmark's evaluation passages; the NLL is measured over
--rows joined validation rows.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.bench_full_model import paired_delta
from waeq.compensate import PageQuantizer
from waeq.sources import open_model_source
from waeq.types import CodecConfig


def parse_spec(spec: str) -> tuple[str, list[str], list[int]]:
    kind, _, rest = spec.partition(":")
    if kind == "matrix":
        name, _, widths = rest.rpartition(":")
        names = [name]
    elif kind == "group":
        suffix, layers, widths = rest.split(":")
        lo, hi = (int(x) for x in layers.split("-"))
        names = [f"model.layers.{l}.{suffix}.weight" for l in range(lo, hi + 1)]
    else:
        raise SystemExit(f"{spec!r}: a spec starts with matrix: or group:")
    bits = sorted({int(b) for b in widths.split(",")})
    if not bits or any(b < 1 or b > 8 for b in bits):
        raise SystemExit(f"{spec!r}: widths must be integers in 1..8")
    return kind, names, bits


def label_of(kind: str, names: list[str], spec: str) -> str:
    if kind == "matrix":
        return names[0]
    suffix, layers, _ = spec.partition(":")[2].split(":")
    return f"{suffix} layers {layers}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_dir")
    ap.add_argument("profile", help="JSON document with a `sensitivities` list (waeq plan-bits output)")
    ap.add_argument("out_json")
    ap.add_argument("specs", nargs="*", help="matrix:NAME:BITS or group:SUFFIX:LO-HI:BITS")
    ap.add_argument("--context", type=int, default=None, help="round the whole model to this width first")
    ap.add_argument("--rows", default="200-260", help="joined WikiText-103 validation rows to measure on")
    ap.add_argument("--block", type=int, default=512, help="tokens per forward pass")
    ap.add_argument("--page-size", type=int, default=512)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    src = Path(args.src_dir)
    profile = {p["name"]: {int(b): float(e) for b, e in p["output_error"].items()}
               for p in json.loads(Path(args.profile).read_text())["sensitivities"]}
    unknown = [n for spec in args.specs for n in parse_spec(spec)[1] if n not in profile]
    if unknown:
        raise SystemExit(f"not in the profile: {unknown[:3]}")

    tokenizer = AutoTokenizer.from_pretrained(str(src))
    lo, hi = (int(x) for x in args.rows.split("-"))
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ids = tokenizer("".join(t for t in ds["text"][lo:hi] if t.strip()), return_tensors="pt")["input_ids"][0]
    blocks = [ids[i:i + args.block].unsqueeze(0) for i in range(0, ids.numel() - args.block + 1, args.block)]
    if not blocks:
        raise SystemExit(f"rows {args.rows} give {ids.numel()} tokens with this tokenizer: need at least --block {args.block}")
    model = AutoModelForCausalLM.from_pretrained(str(src), dtype=torch.float32).eval()
    source = open_model_source(src)
    names = list(profile) if args.context is not None else sorted({n for spec in args.specs for n in parse_spec(spec)[1]})
    weights = {n: model.get_submodule(n[: -len(".weight")]).weight.data for n in names}
    original = dict(weights)
    errors: dict[tuple[str, int], torch.Tensor] = {}

    def rounding_error(name: str, bits: int) -> torch.Tensor:
        key = (name, bits)
        if key not in errors:
            cfg = dataclasses.replace(CodecConfig(hybrid_sub_codec="spline_quantile", bits=bits, page_size=args.page_size),
                                      compensate="none")
            q = PageQuantizer(weights[name].float(), cfg)
            page_ids = q.page_ids_all()
            errors[key] = q.value(q.assign(weights[name].float(), page_ids), page_ids) - weights[name].float()
        return errors[key]

    def set_width(group: list[str], bits: int | None) -> None:
        for n in group:
            model.get_submodule(n[: -len(".weight")]).weight.data = (
                weights[n] if bits is None else weights[n] + rounding_error(n, bits).to(weights[n].dtype))

    def token_nll() -> torch.Tensor:
        out = []
        with torch.no_grad():
            for b in blocks:
                logits = model(input_ids=b, use_cache=False).logits[0, :-1]
                out.append(torch.nn.functional.cross_entropy(logits, b[0, 1:], reduction="none"))
        return torch.cat(out)

    document: dict = {"source": str(src), "tokens": int(sum(b.shape[1] - 1 for b in blocks)),
                      "text": f"WikiText-103 validation rows {args.rows} joined, blocks of {args.block} tokens",
                      "context_bits": args.context, "rows": []}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clean = token_nll()
    print(f"fp32 NLL {float(clean.mean()):.5f} over {clean.numel()} tokens", flush=True)
    if args.context is None:
        reference = clean
    else:
        set_width(names, args.context)
        context_vs_clean, se = paired_delta(clean, token_nll())
        document["context_vs_fp32"] = {"delta_nll": context_vs_clean, "se": se}
        print(f"whole model at {args.context} bits vs fp32: {context_vs_clean:+.5f} +- {se:.5f}", flush=True)
        reference = token_nll()

    for spec in args.specs:
        kind, group, widths = parse_spec(spec)
        for bits in widths:
            started = time.time()
            set_width(group, bits)
            delta, se = paired_delta(reference, token_nll())
            set_width(group, args.context)
            known = [n for n in group if bits in profile[n] and (args.context is None or args.context in profile[n])]
            change = (sum(profile[n][bits] - (profile[n][args.context] if args.context is not None else 0.0) for n in known)
                      if len(known) == len(group) else None)
            document["rows"].append({"label": label_of(kind, group, spec), "names": group, "bits": bits,
                                     "delta_nll": delta, "se": se, "output_error_change": change,
                                     "nats_per_unit_error": delta / change if change else None})
            print(f"{bits}b  {label_of(kind, group, spec):40s} {len(group):3d} matrices  dNLL {delta:+.5f} +- {se:.5f}"
                  + (f"   dE {change:+.4g}   nats/unit {delta / change:+.2e}" if change else "")
                  + f"   ({time.time() - started:.0f}s)", flush=True)
            out_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    set_width(names, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
