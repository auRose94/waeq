#!/usr/bin/env python3
"""Virtual-page experiment: run a .waeq model over interpolated and extrapolated depth.

For a trajectory-codec archive (hybrid / layer_spline / layer_chebyshev), every decoder
block's linear weights are evaluated at a caller-chosen depth coordinate x instead of the
block's own integer page, so the network can be stepped through pages that do not exist
in the source model: between two real pages (interpolation) or beyond the first/last page
(extrapolation). Non-linear parameters (norms, conv, gates) come from the nearest real
block. An inserted page applies h <- h + s * (block(h) - h).

    python benchmarks/bench_virtual_depth.py SRC_DIR ARCHIVE OUT_JSON [--layers 28]

Pre-registered prediction (Rosemary Mercury, before the experiment ran, 2026-12-02):
extrapolation will not stay coherent; interpolation might be interesting; only trajectory
codecs can benefit at all (per-page codecs define no W(x)).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from benchmarks.bench_full_model import EVAL_TEXTS, tok_decode, tok_encode, token_nlls
from waeq.eval import evaluate_nll
from waeq.runtime import EquationCausalLM

GEN_PROMPT = "In two sentences, what is a cubic spline?"
GEN_TOKENS = 24

PREDICTION = (
    "Pre-registered by Rosemary Mercury before the experiment ran (2026-12-02): extrapolation "
    "will not stay coherent; interpolation might be interesting; only trajectory codecs can "
    "benefit at all (per-page codecs define no W(x))."
)


def build_arms(n_layers: int) -> list[tuple[str, list[float], list[float] | None, str]]:
    base = [float(i) for i in range(n_layers)]
    last = n_layers - 1

    def shifted(delta: float) -> list[float]:
        return [0.0] + [i + delta for i in range(1, last)] + [float(last)]

    def insert(x_new: float, after: int) -> list[float]:
        return [float(i) for i in range(after + 1)] + [x_new] + [float(i) for i in range(after + 1, n_layers)]

    half = n_layers // 2
    dense_mid = [float(i) for i in range(half - 2)] + [half - 2.0, half - 1.5, half - 1.0, half - 0.5, half,
                                                        half + 0.5, half + 1.0, half + 1.5, half + 2.0] + \
        [float(i) for i in range(half + 3, n_layers)]
    arms: list[tuple[str, list[float], list[float] | None, str]] = [
        ("baseline: integer pages", base, None, "linear"),
        ("interp: shift interior +0.05", shifted(0.05), None, "linear"),
        ("interp: shift interior +0.10", shifted(0.10), None, "linear"),
        ("interp: shift interior +0.20", shifted(0.20), None, "linear"),
        ("interp: shift interior +0.33", shifted(0.33), None, "linear"),
        ("interp: shift interior +0.50", shifted(0.50), None, "linear"),
        (f"interp: insert page x={half - 0.5} (s=0.5)", insert(half - 0.5, half - 1),
         [1.0] * half + [0.5] + [1.0] * (n_layers - half), "linear"),
        (f"interp: insert page x={half - 0.5} (s=1.0)", insert(half - 0.5, half - 1), None, "linear"),
        ("interp: dense half-steps mid (s=0.5)", dense_mid,
         [1.0] * (half - 2) + [0.5] * 9 + [1.0] * (n_layers - half - 3), "linear"),
        (f"extrap: append x={last}.5 linear (s=0.25)", base + [last + 0.5], [1.0] * n_layers + [0.25], "linear"),
        (f"extrap: append x={last}.5 linear (s=1.0)", base + [last + 0.5], None, "linear"),
        (f"extrap: append x={last}.5 cubic (s=1.0)", base + [last + 0.5], None, "cubic"),
        (f"extrap: append x={last}.0+1 linear (s=1.0)", base + [last + 1.0], None, "linear"),
        ("extrap: prepend x=-0.5 linear (s=1.0)", [-0.5] + base, None, "linear"),
        ("extrap: prepend x=-1.0 linear (s=1.0)", [-1.0] + base, None, "linear"),
    ]
    return arms


@torch.no_grad()
def greedy(lm: EquationCausalLM, prompt_ids: torch.Tensor, schedule: list[float],
           scales: list[float] | None, extrapolate: str) -> list[int]:
    cur = prompt_ids.clone()
    out: list[int] = []
    for _ in range(GEN_TOKENS):
        logits = lm.forward_virtual_depth(cur, schedule, residual_scales=scales, extrapolate=extrapolate)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]])], dim=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_dir")
    ap.add_argument("archive")
    ap.add_argument("out_json")
    ap.add_argument("--layers", type=int, required=True)
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    batches = [tok_encode(src_dir, text) for text in EVAL_TEXTS]
    prompt_ids = tok_encode(src_dir, GEN_PROMPT)
    rows: list[dict] = []
    baseline_logits: list[torch.Tensor] = []
    baseline_nll: torch.Tensor | None = None
    baseline_gen: list[int] = []

    lm = EquationCausalLM.from_waeq(args.archive, device="cpu", dtype=torch.float32, tokenizer_path=str(src_dir))
    print(f"[virtual] archive={Path(args.archive).name} layers={args.layers} eval_tokens="
          f"{sum(b.shape[1] - 1 for b in batches)}", flush=True)
    print(f"{'arm':42s} {'PPL':>9s} {'dNLL+-se':>13s} {'top1vsBase':>10s} {'genMatch':>8s}  generation", flush=True)
    for name, schedule, scales, extrapolate in build_arms(args.layers):
        t0 = time.perf_counter()
        logits: list[torch.Tensor] = []

        def fwd(b: torch.Tensor):
            out = lm.forward_virtual_depth(b, schedule, residual_scales=scales, extrapolate=extrapolate)
            logits.append(out.detach().clone())
            return type("Out", (), {"logits": out})()

        ppl = evaluate_nll(fwd, batches)
        tok_nll = token_nlls(logits, batches)
        gen_ids = greedy(lm, prompt_ids, schedule, scales, extrapolate)
        text = tok_decode(src_dir, torch.tensor(gen_ids))
        if baseline_nll is None:
            baseline_nll, baseline_logits, baseline_gen = tok_nll, logits, gen_ids
            d_nll = d_se = 0.0
            top1, match = 1.0, GEN_TOKENS
        else:
            diff = tok_nll - baseline_nll
            d_nll = float(diff.mean())
            d_se = float(diff.std(unbiased=True) / diff.numel() ** 0.5)
            agree = [float((a.argmax(-1) == b.argmax(-1)).double().mean())
                     for a, b in zip(baseline_logits, logits)]
            top1 = sum(agree) / len(agree)
            match = next((i for i, (a, b) in enumerate(zip(baseline_gen, gen_ids)) if a != b), GEN_TOKENS)
        rows.append({
            "arm": name, "nll": ppl.mean_nll, "ppl": ppl.perplexity,
            "delta_nll": d_nll, "delta_nll_se": d_se, "eval_tokens": int(tok_nll.numel()),
            "top1_vs_baseline": top1, "greedy_prefix_match": match, "generation": text,
            "seconds": time.perf_counter() - t0,
        })
        print(f"{name:42s} {ppl.perplexity:9.3f} {d_nll:+7.3f}±{d_se:.3f} {top1 * 100:9.1f}% {match:5d}/{GEN_TOKENS}  {text!r}",
              flush=True)
    lm.close()
    Path(args.out_json).write_text(json.dumps({
        "_meta": {
            "model": src_dir.name,
            "archive": Path(args.archive).name,
            "dtype": "fp32 on CPU",
            "layers": args.layers,
            "eval_tokens": int(sum(b.shape[1] - 1 for b in batches)),
            "greedy_tokens": GEN_TOKENS,
            "baseline": "first arm: the archive at its integer pages; delta_nll is paired against it",
            "prediction": PREDICTION,
        },
        "arms": rows,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
