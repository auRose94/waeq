#!/usr/bin/env python3
"""Full-model benchmark: encode a HuggingFace SafeTensors checkpoint with several equation
configs, then compare each .waeq archive against the source on paired text.

    python -m benchmarks.bench_full_model SRC_DIR OUT_DIR [--configs a,b] [--skip-encode]
                                [--encode-only] [--gen-tokens 48] [--dtype fp32|bf16]
                                [--residency compact|disk_stream]

Per config it reports archive size, compression vs FP16, teacher-forced perplexity, the
paired per-token NLL difference against the source with its standard error, mean logit
cosine and top-1 agreement, greedy generation, and timings. Weights are memoized during
evaluation, so each archive pays one synthesis pass. Results accumulate in
OUT_DIR/results.json (per-token NLLs included, so any two configs can be compared later)
and a config is skipped if already present.

Config names: v1 = Chebyshev quantile curve, v2 = PCHIP curve or block DCT + Chebyshev
curve, v3 = block DCT + PCHIP curve; "hybrid" means every real page is kept and the
cross-layer spline is the identity, so these measure the page codec alone. Configs with a
"gptq_" / "gptqact_" / "imatrix_" prefix encode the same pages with error compensation
(column-wise error feedback, the same with activation order, importance-weighted codebooks);
their input statistics come from WikiText-103 validation blocks.

Everything runs on CPU: the host ROCm stack segfaults on host-to-device copies on the
machine this was written on. fp32 fits up to a few billion parameters; use --dtype bf16
--residency disk_stream for 30B-class models (the memoized weights then take one bf16
copy of the model, about 65 GB for 32B, and the archive payload stays on disk).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from waeq.encoder import encode_safetensors_model
from waeq.eval import evaluate_nll
from waeq.runtime import EquationCausalLM
from waeq.types import CodecConfig

CALIB_SAMPLES = 32  # sequences of 1024 tokens: 32k calibration tokens

CONFIGS: dict[str, CodecConfig] = {
    # v1 page codec: Chebyshev quantile curve. v2: PCHIP curve, or block DCT + Chebyshev curve.
    # v3: block DCT + PCHIP curve (only differs from v2 at 6 bits and above; see dct_block.py),
    # so the 5-bit block-DCT config is a v2 one.
    "v1_hybrid_cheb_4b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="quantile_curve",
        bits=4, degree=7, page_size=512,
    ),
    "v2_hybrid_pchip_4b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=4, num_knots=8, page_size=512,
    ),
    "v2_hybrid_dct16_4b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="dct_block",
        bits=4, degree=7, dct_block_size=16, dct_curve="chebyshev", page_size=512,
    ),
    "v1_hybrid_cheb_6b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="quantile_curve",
        bits=6, degree=7, page_size=512,
    ),
    "v2_hybrid_pchip_6b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=6, num_knots=8, page_size=512,
    ),
    "v2_hybrid_dct16_6b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="dct_block",
        bits=6, degree=7, dct_block_size=16, dct_curve="chebyshev", page_size=512,
    ),
    "v3_hybrid_dct16_6b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="dct_block",
        bits=6, dct_block_size=16, dct_curve="auto", page_size=512,
    ),
    "v2_hybrid_pchip_5b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=5, num_knots=8, page_size=512,
    ),
    "v2_hybrid_dct16_5b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="dct_block",
        bits=5, degree=7, dct_block_size=16, dct_curve="chebyshev", page_size=512,
    ),
    # Error compensation on the PCHIP and Chebyshev page codecs.
    "gptq_hybrid_pchip_4b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=4, num_knots=8, page_size=512, compensate="gptq", calibration_samples=CALIB_SAMPLES,
    ),
    "gptqact_hybrid_pchip_4b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=4, num_knots=8, page_size=512, compensate="gptq", gptq_act_order=True,
        calibration_samples=CALIB_SAMPLES,
    ),
    "imatrix_hybrid_pchip_4b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=4, num_knots=8, page_size=512, compensate="imatrix", calibration_samples=CALIB_SAMPLES,
    ),
    "gptq_hybrid_cheb_4b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="quantile_curve",
        bits=4, degree=7, page_size=512, compensate="gptq", calibration_samples=CALIB_SAMPLES,
    ),
    "gptq_hybrid_pchip_5b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=5, num_knots=8, page_size=512, compensate="gptq", calibration_samples=CALIB_SAMPLES,
    ),
    "v2_hybrid_pchip_3b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=3, num_knots=8, page_size=512,
    ),
    "gptq_hybrid_pchip_3b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=3, num_knots=8, page_size=512, compensate="gptq", calibration_samples=CALIB_SAMPLES,
    ),
}

EVAL_TEXTS = [
    "In numerical analysis, Chebyshev polynomials of the first kind are a sequence of "
    "orthogonal polynomials related to cosine functions. When approximating a smooth "
    "monotonic inverse cumulative distribution function on the interval from minus one to "
    "one, a low-degree polynomial or a monotone cubic Hermite spline captures heavy tails "
    "without storing an explicit lookup table.",

    "Once upon a time, in a quiet workshop full of glowing oscilloscopes and hand-soldered "
    "boards, an engineer discovered that a neural network could be stored not as a raw grid "
    "of floating-point weights, but as a set of compact equations evaluated on the fly. "
    "The robots in the workshop cheered, and they all lived happily ever after.",

    "The city council voted on Tuesday to approve the new transit plan, which will add "
    "twelve electric buses and extend two routes into the northern neighborhoods. "
    "Construction is expected to begin in the spring and finish within eighteen months, "
    "though several residents raised concerns about parking near the main station.",

    "Tom went to the market to buy apples. He counted his coins and found that he had "
    "exactly enough for three bags. On his way home he met his friend Ana, who was looking "
    "for her lost dog. They searched together until the sun went down, and finally they "
    "found the dog asleep under a bench.",

    "Photosynthesis begins when light strikes chlorophyll molecules in the thylakoid "
    "membranes of the chloroplast. The absorbed energy splits water molecules, releasing "
    "oxygen as a by-product and energizing electrons that travel along an electron transport "
    "chain. Along the way, the cell produces ATP and NADPH, which the Calvin cycle in the "
    "stroma then uses to convert carbon dioxide into glucose.",

    "A train leaves the station at 9:40 in the morning traveling at 72 kilometers per hour. "
    "A second train leaves the same station at 10:10, traveling on a parallel track at 96 "
    "kilometers per hour in the same direction. The first train has a head start of 30 "
    "minutes, which at 72 kilometers per hour is 36 kilometers. The second train closes the "
    "gap at 24 kilometers per hour, so it needs 36 divided by 24, which is 1.5 hours, or 90 "
    "minutes.",

    '''def natural_cubic_spline(xs, ys):
    """Return a callable evaluating the natural cubic spline through the points (xs, ys)."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    lower, diag, upper, rhs = [0.0] * n, [1.0] * n, [0.0] * n, [0.0] * n
    for i in range(1, n - 1):
        diag[i] = 2.0 * (h[i - 1] + h[i])
        lower[i] = h[i]
        upper[i] = h[i - 1]
        rhs[i] = 3.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    second = thomas_solve(lower, diag, upper, rhs)
    coeffs = []
    for i in range(n - 1):
        a = (second[i + 1] - second[i]) / (6.0 * h[i])
        b = second[i] / 2.0
        c = (ys[i + 1] - ys[i]) / h[i] - h[i] * (second[i + 1] + 2.0 * second[i]) / 6.0
        coeffs.append((a, b, c, ys[i]))

    def evaluate(x):
        i = min(bisect_right(xs, x) - 1, n - 2)
        t = x - xs[i]
        a, b, c, d = coeffs[i]
        return ((a * t + b) * t + c) * t + d

    return evaluate''',

    '''class Trainer:
    def __init__(self, model, optimizer, schedule, clip_grad=1.0):
        self.model = model
        self.optimizer = optimizer
        self.schedule = schedule
        self.clip_grad = clip_grad
        self.history = []

    def step(self, batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
        self.optimizer.step()
        self.schedule.step()
        self.history.append(float(loss.detach()))
        return self.history[-1]

    def save(self, path):
        torch.save({"model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "schedule": self.schedule.state_dict(),
                    "history": self.history}, path)''',
]

GEN_PROMPT = (
    "Explain in two concise sentences why cubic splines avoid Runge oscillations "
    "compared to high-degree polynomials:"
)


def logit_agreement(src: list[torch.Tensor], other: list[torch.Tensor]) -> tuple[float, float, float]:
    """Return (mean |Δlogit|, mean cosine, top-1 agreement) between paired logit lists."""
    maes: list[float] = []
    coss: list[float] = []
    top1s: list[float] = []
    for s, o in zip(src, other):
        s2 = s.reshape(-1, s.shape[-1]).double()
        o2 = o.reshape(-1, o.shape[-1]).to(s2.device).double()
        maes.append(float((o2 - s2).abs().mean()))
        coss.append(float(torch.nn.functional.cosine_similarity(s2, o2, dim=-1).mean()))
        top1s.append(float((s2.argmax(-1) == o2.argmax(-1)).double().mean()))
    n = max(1, len(maes))
    return sum(maes) / n, sum(coss) / n, sum(top1s) / n


def token_nlls(logits: list[torch.Tensor], batches: list[torch.Tensor]) -> torch.Tensor:
    """Per-token negative log-likelihood of each batch's targets under its logit tensor."""
    ce = torch.nn.functional.cross_entropy
    return torch.cat([
        ce(l[0, :-1, :].float(), b[0, 1:], reduction="none") for l, b in zip(logits, batches)
    ])


def paired_delta(base: torch.Tensor, other: torch.Tensor) -> tuple[float, float]:
    """Mean and standard error of the per-token NLL difference (other - base).

    The paired difference removes most of the between-token variance, so this is a much
    tighter quality estimate than a ratio of two perplexities on a few hundred tokens.
    """
    d = other - base
    return float(d.mean()), float(d.std(unbiased=True) / d.numel() ** 0.5)


# v2-minus-v1 comparisons at matched bit-width, printed after every run.
PAIRS = (
    ("v1_hybrid_cheb_4b", "v2_hybrid_dct16_4b"),
    ("v1_hybrid_cheb_4b", "v2_hybrid_pchip_4b"),
    ("v1_hybrid_cheb_6b", "v2_hybrid_pchip_6b"),
    ("v1_hybrid_cheb_6b", "v2_hybrid_dct16_6b"),
    ("v2_hybrid_dct16_6b", "v3_hybrid_dct16_6b"),
    ("v2_hybrid_pchip_4b", "v2_hybrid_dct16_4b"),
    ("v2_hybrid_pchip_6b", "v3_hybrid_dct16_6b"),
    ("v2_hybrid_pchip_5b", "v2_hybrid_dct16_5b"),
    # compensation against nearest rounding at matched bits
    ("v2_hybrid_pchip_4b", "gptq_hybrid_pchip_4b"),
    ("v2_hybrid_pchip_4b", "imatrix_hybrid_pchip_4b"),
    ("v2_hybrid_pchip_4b", "gptqact_hybrid_pchip_4b"),
    ("gptq_hybrid_pchip_4b", "gptqact_hybrid_pchip_4b"),
    ("v1_hybrid_cheb_4b", "gptq_hybrid_cheb_4b"),
    ("gptq_hybrid_pchip_4b", "gptq_hybrid_cheb_4b"),
    ("v2_hybrid_pchip_5b", "gptq_hybrid_pchip_4b"),
    ("v2_hybrid_pchip_6b", "gptq_hybrid_pchip_4b"),
    ("v2_hybrid_pchip_3b", "gptq_hybrid_pchip_3b"),
    ("v2_hybrid_pchip_5b", "gptq_hybrid_pchip_5b"),
    ("v2_hybrid_pchip_6b", "gptq_hybrid_pchip_5b"),
    ("gptq_hybrid_pchip_4b", "gptq_hybrid_pchip_3b"),
)


def run_source(src_dir: Path, batches: list[torch.Tensor], dtype: torch.dtype, gen_tokens: int,
               out_dir: Path, key: str) -> dict:
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(str(src_dir), dtype=dtype).eval()
    logits: list[torch.Tensor] = []

    def fwd(b: torch.Tensor):
        out = model(input_ids=b, use_cache=False)
        logits.append(out.logits.detach().clone())
        return out

    ppl = evaluate_nll(fwd, batches)
    gen_in = tok_encode(src_dir, GEN_PROMPT)
    with torch.no_grad():
        gen_out = model.generate(gen_in, max_new_tokens=gen_tokens, do_sample=False)
    text = tok_decode(src_dir, gen_out[0][gen_in.shape[1]:])
    torch.save(logits, out_dir / f"source_logits_{key}.pt")
    del model
    gc.collect()
    return {"nll": ppl.mean_nll, "ppl": ppl.perplexity, "generation": text,
            "token_nll": token_nlls(logits, batches).tolist(),
            "elapsed_sec": time.perf_counter() - t0}


_TOKS: dict[str, AutoTokenizer] = {}


def _tok(src_dir: Path):
    if str(src_dir) not in _TOKS:
        _TOKS[str(src_dir)] = AutoTokenizer.from_pretrained(str(src_dir))
    return _TOKS[str(src_dir)]


def tok_encode(src_dir: Path, text: str) -> torch.Tensor:
    return _tok(src_dir)(text, return_tensors="pt")["input_ids"]


def tok_decode(src_dir: Path, ids: torch.Tensor) -> str:
    return _tok(src_dir).decode(ids, skip_special_tokens=True)


def encode_one(src_dir: Path, archive: Path, cfg: CodecConfig, hessian_cache: Path,
                calib_dtype: torch.dtype) -> float:
    """Encode one archive (collecting calibration statistics first if it compensates); seconds."""
    if cfg.compensate == "none":
        t0 = time.perf_counter()
        encode_safetensors_model(src_dir, archive, cfg, device="cpu", compute_metrics=False)
        return time.perf_counter() - t0
    # The statistics are collected once and kept for every compensated archive; the first
    # one pays for them, so its encode time includes the calibration passes.
    t0 = time.perf_counter()
    encode_safetensors_model(
        src_dir, archive, cfg, device="cpu", compute_metrics=False,
        hessian_cache=hessian_cache, calibration_dtype=calib_dtype, keep_hessians=True,
    )
    elapsed = time.perf_counter() - t0
    print(f"[bench] encoded {archive.stem}: {archive.stat().st_size / 2**30:.2f} GiB in {elapsed:.0f}s", flush=True)
    return elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--skip-encode", action="store_true")
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--encode-only", action="store_true", help="Only write missing archives; skip the anchor and evaluation")
    ap.add_argument("--residency", choices=("compact", "disk_stream"), default="compact",
                    help="disk_stream keeps the archive payload on disk instead of in RAM (for 30B+ models)")
    ap.add_argument("--hessian-cache", default=None,
                    help="directory for the calibration input statistics of compensated configs "
                         "(default: OUT_DIR/hessians)")
    ap.add_argument("--calib-dtype", choices=("fp32", "bf16"), default=None,
                    help="dtype the source model runs in during calibration (default: same as --dtype)")
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    calib_dtype = dtype if args.calib_dtype is None else (
        torch.float32 if args.calib_dtype == "fp32" else torch.bfloat16)
    hessian_cache = Path(args.hessian_cache) if args.hessian_cache else out_dir / "hessians"
    batches = [tok_encode(src_dir, t) for t in EVAL_TEXTS]
    n_eval_tokens = int(sum(b.shape[1] - 1 for b in batches))

    results_path = out_dir / "results.json"
    results: dict[str, dict] = json.loads(results_path.read_text()) if results_path.exists() else {}
    anchor_key = "source"

    if args.encode_only:
        for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
            archive = out_dir / f"{name}.waeq"
            if archive.exists():
                continue
            encode_one(src_dir, archive, CONFIGS[name], hessian_cache, calib_dtype)
        return 0

    print(f"[bench] source={src_dir.name} dtype={args.dtype} eval_tokens={n_eval_tokens}", flush=True)
    if anchor_key not in results:
        results[anchor_key] = run_source(src_dir, batches, dtype, args.gen_tokens, out_dir, anchor_key)
        results_path.write_text(json.dumps(results, indent=2))
        print(f"[bench] SOURCE nll={results[anchor_key]['nll']:.4f} ppl={results[anchor_key]['ppl']:.3f}",
              flush=True)
        print(f"[bench] SOURCE GEN: {results[anchor_key]['generation']!r}", flush=True)
    src_logits = torch.load(out_dir / f"source_logits_{anchor_key}.pt", weights_only=True)
    src_ppl = results[anchor_key]["ppl"]
    src_nll = torch.tensor(results[anchor_key]["token_nll"])

    print(f"{'config':22s} {'MB':>8s} {'ratio':>6s} {'b/p':>5s} {'PPL':>8s} {'xPPL':>6s} "
          f"{'dNLL+-se':>11s} {'logitCos':>8s} {'top1':>6s} {'enc_s':>6s} {'tok/s':>6s}", flush=True)
    for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
        if name in results and "ppl" in results[name]:
            r = results[name]
            print(f"{name:22s} (cached) ppl={r['ppl']:.4f}", flush=True)
            continue
        cfg = CONFIGS[name]
        archive = out_dir / f"{name}.waeq"
        enc_sec = float("nan")
        if not archive.exists() and not args.skip_encode:
            enc_sec = encode_one(src_dir, archive, cfg, hessian_cache, calib_dtype)
        lm = EquationCausalLM.from_waeq(archive, device="cpu", dtype=dtype, tokenizer_path=str(src_dir),
                                        residency=args.residency)
        lm.set_weight_caching(True)
        eq_logits: list[torch.Tensor] = []

        def eq_fwd(b: torch.Tensor):
            out = lm.forward(b, use_cache=False)
            eq_logits.append(out.logits.detach().clone())
            return out

        eq_ppl = evaluate_nll(eq_fwd, batches)
        _, mean_cos, top1 = logit_agreement(src_logits, eq_logits)
        tok_nll = token_nlls(eq_logits, batches)
        delta_nll, delta_se = paired_delta(src_nll, tok_nll)
        gen = lm.generate(GEN_PROMPT, max_new_tokens=args.gen_tokens, do_sample=False)
        manifest = lm.reader.manifest
        lm.close()
        del eq_logits, lm
        gc.collect()
        results[name] = {
            "codec": cfg.to_dict(),
            "archive_bytes": archive.stat().st_size,
            "source_fp16_bytes": manifest.source_fp16_bytes,
            "compression_ratio": manifest.compression_ratio,
            "bits_per_param": manifest.bits_per_param,
            "nll": eq_ppl.mean_nll,
            "ppl": eq_ppl.perplexity,
            "ppl_ratio": eq_ppl.perplexity / src_ppl,
            "delta_nll": delta_nll,
            "delta_nll_se": delta_se,
            "eval_tokens": n_eval_tokens,
            "token_nll": tok_nll.tolist(),
            "mean_logit_cos": mean_cos,
            "top1_agreement": top1,
            "generation": gen.generated_text,
            "tokens_per_sec": gen.tokens_per_sec,
            "encode_sec": enc_sec,
            "compensation": manifest.summary_metrics.get("compensation"),
        }
        results_path.write_text(json.dumps(results, indent=2))
        print(f"{name:22s} {archive.stat().st_size / 2**20:8.1f} {manifest.compression_ratio:5.2f}x "
              f"{manifest.bits_per_param:5.2f} {eq_ppl.perplexity:8.4f} "
              f"{eq_ppl.perplexity / src_ppl:5.3f}x {delta_nll:+6.3f}±{delta_se:.3f} {mean_cos:8.4f} "
              f"{top1 * 100:5.1f}% {enc_sec:6.1f} {gen.tokens_per_sec:6.2f}", flush=True)
        print(f"   GEN: {gen.generated_text!r}", flush=True)

    results["_paired"] = {}
    for base, other in PAIRS:
        if all(k in results and "token_nll" in results[k] for k in (base, other)):
            d, se = paired_delta(torch.tensor(results[base]["token_nll"]), torch.tensor(results[other]["token_nll"]))
            results["_paired"][f"{other} - {base}"] = {"delta_nll": d, "se": se}
            print(f"[bench] paired {other} - {base}: {d:+.3f} +- {se:.3f} nats", flush=True)
    results_path.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
