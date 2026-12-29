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
curve, v3 = block DCT + PCHIP curve, v4 = entropy-coded levels (docs/entropy-levels.md),
whose rate is a mean code length: 4219 is 4.219 code bits a weight, the 4.25 bits/param of a
4-bit archive with its page curves, and 3219 the 3.25 of a 3-bit one; "hybrid" means every
real page is kept and the cross-layer spline is the identity, so these measure the page codec
alone. Configs with a
"gptq_" / "gptqact_" / "imatrix_" prefix encode the same pages with error compensation
(column-wise error feedback, the same with activation order, importance-weighted codebooks);
their input statistics come from WikiText-103 validation blocks. "mixs_" / "mixe_" configs
are mixed precision, one bit width per matrix under a byte budget: planned from the measured
output-error profile, or the first/last-layer heuristic.

Everything runs on CPU: the host ROCm stack segfaults on host-to-device copies on the
machine this was written on. fp32 fits up to a few billion parameters; use --dtype bf16
--residency disk_stream for 30B-class models (the memoized weights then take one bf16
copy of the model, about 65 GB for 32B, and the archive payload stays on disk).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from waeq.bitplan import (
    TensorSensitivity,
    budget_for_average,
    describe_plan,
    edge_layer_plan,
    expected_error,
    measure_sensitivities,
    plan_bit_widths,
    sensitivities_from_json,
    sensitivities_to_json,
)
from waeq.encoder import encode_safetensors_model
from waeq.eval import evaluate_nll, token_speeds
from waeq.runtime import EquationCausalLM
from waeq.safetensors_io import is_embedding_or_head
from waeq.sources import open_model_source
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
    # a near-lossless control for a checkpoint the runtime has not been checked on
    "v2_hybrid_pchip_8b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile",
        bits=8, num_knots=8, page_size=512,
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
    # Entropy-coded levels (docs/entropy-levels.md): one uniform grid a tensor and one Huffman
    # code, a float16 scale a page. The rate is a mean code length, so 4219 is the size of a
    # 4-bit archive of the page curves, its scales included, and 3219 of a 3-bit one.
    "v4_hybrid_entropy_3b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="entropy_levels",
        bits=3, page_size=512,
    ),
    "v4_hybrid_entropy_4b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="entropy_levels",
        bits=4, page_size=512,
    ),
    "v4_hybrid_entropy_4219": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="entropy_levels",
        bits=4, code_bits=4.219, page_size=512,
    ),
    "v4_hybrid_entropy_5b": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="entropy_levels",
        bits=5, page_size=512,
    ),
    "gptq_hybrid_entropy_3219": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="entropy_levels",
        bits=3, code_bits=3.219, page_size=512, compensate="gptq", calibration_samples=CALIB_SAMPLES,
    ),
    "gptq_hybrid_entropy_4219": CodecConfig(
        codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="entropy_levels",
        bits=4, code_bits=4.219, page_size=512, compensate="gptq", calibration_samples=CALIB_SAMPLES,
    ),
}

# Mixed precision: the page codec of a base config with a bit width per matrix, chosen to
# hold a byte budget. "mixs" plans from the measured output-error profile of every matrix
# (waeq.bitplan; the same calibration blocks as the compensated configs), "mixe" from the
# first/last-layer heuristic. A budget of 4.25 bits/param is the size of uniform 4-bit.
PLANNED_CONFIGS: dict[str, dict] = {
    "mixs_pchip_325": dict(base="v2_hybrid_pchip_3b", planner="sensitivity", widths=(2, 3, 4, 5), budget=3.25),
    "mixs_pchip_425": dict(base="v2_hybrid_pchip_4b", planner="sensitivity", widths=(3, 4, 5, 6), budget=4.25),
    "mixs_pchip_425_demoted": dict(base="v2_hybrid_pchip_4b", planner="split", keep="demotions",
                                   widths=(3, 4, 5, 6), budget=4.25),
    "mixs_pchip_425_upgraded": dict(base="v2_hybrid_pchip_4b", planner="split", keep="upgrades",
                                    widths=(3, 4, 5, 6), budget=4.25),
    "mixs_pchip_425_gptq": dict(base="v2_hybrid_pchip_4b", planner="sensitivity", widths=(3, 4, 5, 6), budget=4.25,
                                compensate="gptq"),
    # "mixc" plans on the output-error profile revalued with in-context marginals
    # (benchmarks/probe_bit_sensitivity.py --context 4, saved as OUT_DIR/probe_in_context.json)
    "mixc_pchip_325": dict(base="v2_hybrid_pchip_3b", planner="in_context", context=4, widths=(2, 3, 4, 5),
                           budget=3.25),
    "mixc_pchip_425": dict(base="v2_hybrid_pchip_4b", planner="in_context", context=4, widths=(3, 4, 5, 6), budget=4.25),
    "mixc_pchip_525": dict(base="v2_hybrid_pchip_5b", planner="in_context", context=4, widths=(3, 4, 5, 6), budget=5.25),
    # the same with one pair of slopes per projection instead of per (projection, band)
    "mixp_pchip_425": dict(base="v2_hybrid_pchip_4b", planner="in_context", context=4, pool="type", widths=(3, 4, 5, 6),
                           budget=4.25),
    "mixs_pchip_525": dict(base="v2_hybrid_pchip_5b", planner="sensitivity", widths=(3, 4, 5, 6), budget=5.25),
    "mixe_pchip_450": dict(base="v2_hybrid_pchip_4b", planner="edge", first=2, last=2, fine=6),
    # the first/last-layer allocation at the 3-bit budget: "NxF" is N layers at each end at
    # F bits, the rest at 3 (its bits/param depends on depth: 3.48 for 32 layers, 3.38 for 64)
    "mixe_pchip_3_2x5": dict(base="v2_hybrid_pchip_3b", planner="edge", first=2, last=2, fine=5),
    "mixe_pchip_3_2x6": dict(base="v2_hybrid_pchip_3b", planner="edge", first=2, last=2, fine=6),
    "mixe_pchip_3_4x5": dict(base="v2_hybrid_pchip_3b", planner="edge", first=4, last=4, fine=5),
    "mixe_pchip_3_8x4": dict(base="v2_hybrid_pchip_3b", planner="edge", first=8, last=8, fine=4),
    # "mixk" keeps the token embedding and lm_head at `fine` bits: how much of a low-bit
    # archive's loss is the embedding and the output head rather than the matrices
    "mixk_pchip_3e6": dict(base="v2_hybrid_pchip_3b", planner="embed", fine=6),
    "mixk_pchip_3e8": dict(base="v2_hybrid_pchip_3b", planner="embed", fine=8),
    "mixk_pchip_4e6": dict(base="v2_hybrid_pchip_4b", planner="embed", fine=6),
    "mixk_pchip_4e8": dict(base="v2_hybrid_pchip_4b", planner="embed", fine=8),
    # the same with only the input embedding ("i") or only the lm_head ("o"); needs untied weights
    "mixk_pchip_3e6i": dict(base="v2_hybrid_pchip_3b", planner="embed", fine=6, part="input"),
    "mixk_pchip_3e6o": dict(base="v2_hybrid_pchip_3b", planner="embed", fine=6, part="output"),
    # "mixn" keeps every matrix of at most max_params weights at `fine` bits (the 3-bit 9B: the
    # 72 gate projections and convolutions of its linear-attention layers, 0.07% of the model;
    # "w" adds the k and v projections of its 9 attention layers, 0.8% more)
    "mixn_pchip_3e8": dict(base="v2_hybrid_pchip_3b", planner="small", fine=8, max_params=1_000_000),
    "mixn_pchip_3e8w": dict(base="v2_hybrid_pchip_3b", planner="small", fine=8, max_params=8_400_000),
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
    # mixed precision against uniform at the same size (mixe is 0.3 bits/param larger)
    ("v2_hybrid_pchip_3b", "mixs_pchip_325"),
    ("mixs_pchip_325", "v2_hybrid_pchip_4b"),
    ("v2_hybrid_pchip_4b", "mixs_pchip_425"),
    ("v2_hybrid_pchip_3b", "mixc_pchip_325"),
    ("v2_hybrid_pchip_4b", "mixc_pchip_425"),
    ("mixs_pchip_425", "mixc_pchip_425"),
    ("v2_hybrid_pchip_4b", "mixp_pchip_425"),
    ("mixc_pchip_425", "mixp_pchip_425"),
    ("v2_hybrid_pchip_5b", "mixc_pchip_525"),
    ("v2_hybrid_pchip_6b", "mixc_pchip_525"),
    ("gptq_hybrid_pchip_5b", "mixc_pchip_525"),
    ("v2_hybrid_pchip_4b", "mixs_pchip_425_demoted"),
    ("v2_hybrid_pchip_4b", "mixs_pchip_425_upgraded"),
    ("mixs_pchip_425", "mixe_pchip_450"),
    ("v2_hybrid_pchip_5b", "mixe_pchip_450"),
    ("v2_hybrid_pchip_5b", "mixs_pchip_525"),
    ("v2_hybrid_dct16_5b", "mixs_pchip_525"),
    ("v2_hybrid_pchip_6b", "mixs_pchip_525"),
    ("gptq_hybrid_pchip_4b", "mixs_pchip_425"),
    ("gptq_hybrid_pchip_4b", "mixs_pchip_425_gptq"),
    ("mixs_pchip_425", "mixs_pchip_425_gptq"),
    ("v2_hybrid_pchip_5b", "mixs_pchip_425_gptq"),
    ("gptq_hybrid_pchip_5b", "mixs_pchip_425_gptq"),
    ("gptq_hybrid_pchip_5b", "mixs_pchip_525"),
    # what a bit buys on a 9B model, and the first/last-layer allocation at 3 bits
    ("v2_hybrid_pchip_3b", "mixe_pchip_3_2x5"),
    ("mixe_pchip_3_2x5", "v2_hybrid_pchip_4b"),
    ("v2_hybrid_pchip_3b", "mixe_pchip_3_2x6"),
    ("v2_hybrid_pchip_3b", "mixe_pchip_3_4x5"),
    ("v2_hybrid_pchip_3b", "mixe_pchip_3_8x4"),
    ("mixe_pchip_3_2x5", "mixe_pchip_3_2x6"),
    ("mixe_pchip_3_2x5", "mixe_pchip_3_4x5"),
    ("mixe_pchip_3_2x5", "mixe_pchip_3_8x4"),
    ("v2_hybrid_pchip_3b", "v2_hybrid_pchip_4b"),
    ("v2_hybrid_pchip_4b", "v2_hybrid_pchip_8b"),
    # the embedding and lm_head kept fine
    ("v2_hybrid_pchip_3b", "mixk_pchip_3e6"),
    ("v2_hybrid_pchip_3b", "mixk_pchip_3e8"),
    ("v2_hybrid_pchip_4b", "mixk_pchip_4e6"),
    ("v2_hybrid_pchip_4b", "mixk_pchip_4e8"),
    ("v2_hybrid_pchip_5b", "mixk_pchip_4e8"),
    ("v2_hybrid_pchip_6b", "mixk_pchip_4e8"),
    ("v2_hybrid_pchip_3b", "mixk_pchip_3e6i"),
    ("v2_hybrid_pchip_3b", "mixk_pchip_3e6o"),
    ("mixk_pchip_3e6i", "mixk_pchip_3e6o"),
    ("v2_hybrid_pchip_3b", "mixn_pchip_3e8"),
    ("v2_hybrid_pchip_3b", "mixn_pchip_3e8w"),
    ("mixn_pchip_3e8", "mixn_pchip_3e8w"),
    # entropy-coded levels against the page curves, at the widths and at the size of their archives
    ("v2_hybrid_pchip_3b", "v4_hybrid_entropy_3b"),
    ("v2_hybrid_pchip_4b", "v4_hybrid_entropy_4b"),
    ("v2_hybrid_pchip_5b", "v4_hybrid_entropy_5b"),
    ("v2_hybrid_pchip_4b", "v4_hybrid_entropy_4219"),
    ("v2_hybrid_pchip_3b", "gptq_hybrid_entropy_3219"),
    ("gptq_hybrid_pchip_3b", "gptq_hybrid_entropy_3219"),
    ("v4_hybrid_entropy_4219", "gptq_hybrid_entropy_4219"),
    ("gptq_hybrid_pchip_4b", "gptq_hybrid_entropy_4219"),
)


class _TokenStamps(TextStreamer):
    """A streamer that notes when each token comes out instead of printing it."""

    def __init__(self, tokenizer: AutoTokenizer):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.stamps: list[float] = []

    def put(self, value) -> None:
        # The prompt comes first, many tokens at once; after that one token at a time.
        if value.shape[-1] > 1:
            return
        self.stamps.append(time.perf_counter())

    def end(self) -> None:
        pass


def run_source(src_dir: Path, batches: list[torch.Tensor], dtype: torch.dtype, gen_tokens: int,
               out_dir: Path, key: str) -> dict:
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(str(src_dir), dtype=dtype).eval()
    load_sec = time.perf_counter() - t0
    logits: list[torch.Tensor] = []

    def fwd(b: torch.Tensor):
        out = model(input_ids=b, use_cache=False)
        logits.append(out.logits.detach().clone())
        return out

    ppl = evaluate_nll(fwd, batches)
    gen_in = tok_encode(src_dir, GEN_PROMPT)
    streamer = _TokenStamps(_tok(src_dir))
    gen_started = time.perf_counter()
    with torch.no_grad():
        gen_out = model.generate(gen_in, max_new_tokens=gen_tokens, do_sample=False, streamer=streamer)
    text = tok_decode(src_dir, gen_out[0][gen_in.shape[1]:])
    torch.save(logits, out_dir / f"source_logits_{key}.pt")
    del model
    gc.collect()
    return {"nll": ppl.mean_nll, "ppl": ppl.perplexity, "generation": text,
            "token_nll": token_nlls(logits, batches).tolist(),
            "elapsed_sec": time.perf_counter() - t0, "load_sec": load_sec,
            "threads": torch.get_num_threads(),
            "generation_timing": token_speeds(streamer.stamps, gen_started)}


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
                calib_dtype: torch.dtype, bit_plan: dict[str, int] | None = None) -> float:
    """Encode one archive (collecting calibration statistics first if it compensates); seconds."""
    if cfg.compensate == "none":
        t0 = time.perf_counter()
        encode_safetensors_model(src_dir, archive, cfg, device="cpu", compute_metrics=False, bit_plan=bit_plan)
        return time.perf_counter() - t0
    # The statistics are collected once and kept for every compensated archive; the first
    # one pays for them, so its encode time includes the calibration passes.
    t0 = time.perf_counter()
    encode_safetensors_model(
        src_dir, archive, cfg, device="cpu", compute_metrics=False,
        hessian_cache=hessian_cache, calibration_dtype=calib_dtype, keep_hessians=True, bit_plan=bit_plan,
    )
    elapsed = time.perf_counter() - t0
    print(f"[bench] encoded {archive.stem}: {archive.stat().st_size / 2**30:.2f} GiB in {elapsed:.0f}s", flush=True)
    return elapsed


def matrix_names(src_dir: Path) -> list[str]:
    source = open_model_source(src_dir)
    try:
        return [n for n, shape in source.tensor_shapes.items() if len(shape) == 2]
    finally:
        getattr(source, "close", lambda: None)()


def sensitivities_for(src_dir: Path, out_dir: Path, base_cfg: CodecConfig, widths: tuple[int, ...],
                      hessian_cache: Path, calib_dtype: torch.dtype):
    """The measured output-error profile of every matrix, cached in OUT_DIR (one calibration pass per model)."""
    cache = out_dir / f"sensitivity_{base_cfg.hybrid_sub_codec}_{'-'.join(str(w) for w in widths)}_output_error.json"
    if cache.exists():
        document = json.loads(cache.read_text())
        return sensitivities_from_json(document["sensitivities"]), document["measured"]
    profiles, measured = measure_sensitivities(
        src_dir, base_cfg, bit_widths=widths, hessian_cache=hessian_cache, calibration_dtype=calib_dtype,
    )
    cache.write_text(json.dumps({"measured": measured, "sensitivities": sensitivities_to_json(profiles)}, indent=2))
    return profiles, measured


def in_context_profiles(profiles: list, probe_path: Path, base: int, pool: str = "band") -> tuple[list, dict[str, Any]]:
    """The output-error profile revalued with in-context marginals: a profile in nats.

    `probe_bit_sensitivity.py --context BASE` measured, for every (projection, band) group,
    the NLL change of moving the whole group from BASE bits to each other width with the rest
    of the model at BASE. A matrix takes its share of its group's change in proportion to its
    share of the group's change in output error: below BASE the slope is the demotion's, at or
    above it the pooled upgrades'. A demotion measured as a gain is noise around zero and gets
    a quarter of the median demotion slope; an upgrade measured as a loss gets no slope.
    `pool="type"` estimates one pair of slopes per projection from all its bands (14 numbers
    instead of 56), which leaves the planner less noise to chase.
    """
    document = json.loads(probe_path.read_text())
    if document.get("context_bits") != base:
        raise SystemExit(f"{probe_path}: measured around {document.get('context_bits')} bits, not {base}")
    error = {p.name: p.output_error for p in profiles}
    groups: dict[str, list[dict]] = {}
    for row in document["rows"]:
        if row["bits"] in error[row["names"][0]]:  # a width the profile did not measure is not planned
            groups.setdefault(row["label"], []).append(row)
    if not groups or any(not any(row["bits"] > base for row in rows) and not any(row["bits"] < base for row in rows)
                         for rows in groups.values()):
        raise SystemExit(f"{probe_path}: no measured width on either side of {base} bits for some group")
    marginals: dict[str, dict[str, Any]] = {}
    pooled: dict[str, dict[bool, tuple[float, float]]] = {}
    for label, rows in groups.items():
        key = label.split(" layers")[0] if pool == "type" else label
        for row in rows:
            marginals.setdefault(label, {})[str(row["bits"])] = {"delta_nll": row["delta_nll"], "se": row["se"]}
            if not row["output_error_change"]:
                continue
            below = row["bits"] < base
            weight = (row["output_error_change"] / row["se"]) ** 2
            num, den = pooled.setdefault(key, {}).get(below, (0.0, 0.0))
            pooled[key][below] = (num + weight * row["nats_per_unit_error"], den + weight)
    slopes = {key: (stats.get(True, (0.0, 0.0))[0] / max(stats.get(True, (0.0, 0.0))[1], 1e-300),
                    stats.get(False, (0.0, 0.0))[0] / max(stats.get(False, (0.0, 0.0))[1], 1e-300))
              for key, stats in pooled.items()}
    typical = statistics.median(max(down, 0.0) for down, _ in slopes.values())
    out = []
    for label, rows in groups.items():
        down, up = slopes[label.split(" layers")[0] if pool == "type" else label]
        down = typical / 4 if down <= 0 else down
        up = max(up, 0.0)
        slopes[label] = (down, up)
        for name in rows[0]["names"]:
            out.append(TensorSensitivity(name, next(p.params for p in profiles if p.name == name), {
                b: (down * e if b <= base else down * error[name][base] + up * (e - error[name][base]))
                for b, e in error[name].items()}))
    calibration = {"probe": probe_path.name, "context_bits": base, "text": document["text"], "pool": pool,
                   "slopes": {k: {"demotion": v[0], "upgrade": v[1]} for k, v in slopes.items()},
                   "marginals": marginals}
    return out, calibration


def planned_config(name: str, src_dir: Path, out_dir: Path, hessian_cache: Path,
                   calib_dtype: torch.dtype) -> tuple[CodecConfig, dict[str, int], dict]:
    """The config, the {tensor: bits} plan and a description of it for a mixed-precision name."""
    spec = PLANNED_CONFIGS[name]
    cfg = CONFIGS[spec["base"]]
    if spec.get("compensate"):
        cfg = replace(cfg, compensate=spec["compensate"])
    if spec["planner"] == "edge":
        plan = edge_layer_plan(matrix_names(src_dir), base_bits=cfg.bits, fine_bits=spec["fine"],
                               first=spec["first"], last=spec["last"])
        return cfg, plan, describe_plan(plan)
    if spec["planner"] == "embed":
        # everything at the base width except the token embedding and/or the lm_head (a tied
        # lm_head is the embedding's tensor under another name, so it follows either part)
        part = spec.get("part", "both")

        def raised(name: str) -> bool:
            if not is_embedding_or_head(name):
                return False
            is_head = any(t in name.lower() for t in ("lm_head", "embed_out", "output.weight"))
            return part == "both" or (part == "output") == is_head

        plan = {n: spec["fine"] for n in matrix_names(src_dir) if raised(n)}
        return cfg, plan, describe_plan(plan)
    if spec["planner"] == "small":
        # every matrix of at most max_params weights at the fine width: on a hybrid model these
        # are the gate projections and the depthwise convolutions of its linear-attention layers
        shapes = open_model_source(src_dir).tensor_shapes
        plan = {n: spec["fine"] for n, shape in shapes.items()
                if len(shape) >= 2 and math.prod(shape) <= spec["max_params"]}
        return cfg, plan, describe_plan(plan)
    # Plan without compensation, on the same calibration blocks as the compensated archives.
    plan_cfg = replace(cfg, compensate="none", calibration_samples=CALIB_SAMPLES)
    profiles, measured = sensitivities_for(src_dir, out_dir, plan_cfg, spec["widths"], hessian_cache, calib_dtype)
    raw = profiles
    calibration = None
    if spec["planner"] == "in_context":
        # The marginals were measured around the context width; the plan's budget can be lower.
        context = spec.get("context", cfg.bits)
        profiles, calibration = in_context_profiles(profiles, out_dir / "probe_in_context.json", context,
                                                    spec.get("pool", "band"))
    plan = plan_bit_widths(profiles, budget_bytes=budget_for_average(profiles, spec["budget"]))
    if spec["planner"] == "split":
        # One half of that plan on its own, everything else at the base width: which half of
        # the plan the measured NLL follows.
        keep = spec["keep"]
        plan = {n: (b if (b < cfg.bits) == (keep == "demotions") else cfg.bits) for n, b in plan.items()}
    info = describe_plan(plan, profiles)
    info["budget_bits_per_param"] = spec["budget"]
    info["measured"] = measured
    info["calibration"] = calibration
    # The proxy's prediction for uniform widths, to compare with the measured dNLL of the
    # uniform archives: how far the proxy can be trusted, relative to its own scale.
    uniform = {str(b): expected_error({p.name: b for p in profiles}, profiles) for b in spec["widths"]}
    info["uniform_expected_output_error"] = uniform
    info["relative_to_uniform"] = {b: info["expected_output_error"] / e for b, e in uniform.items()}
    return cfg, plan, info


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
    ap.add_argument("--load-workers", type=int, default=1,
                    help="processes that decode the experts of a stacked MoE layer when the archive is loaded, several "
                         "at a time (1 = in this process; 0 = one per core). Identical weights for any count")
    ap.add_argument("--decoder", choices=("auto", "native", "python"), default="auto",
                    help="who decodes a stacked MoE model's experts when the archive is loaded: the Rust module "
                         "of WoEQ when it is installed (native needs it; python never uses it)")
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
            cfg, bit_plan, _ = (planned_config(name, src_dir, out_dir, hessian_cache, calib_dtype)
                                if name in PLANNED_CONFIGS else (CONFIGS[name], None, None))
            encode_one(src_dir, archive, cfg, hessian_cache, calib_dtype, bit_plan=bit_plan)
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
        bit_plan, plan_info = None, None
        if name in PLANNED_CONFIGS:
            cfg, bit_plan, plan_info = planned_config(name, src_dir, out_dir, hessian_cache, calib_dtype)
            print(f"[bench] {name}: {plan_info['tensors_per_width']}", flush=True)
        else:
            cfg = CONFIGS[name]
        archive = out_dir / f"{name}.waeq"
        enc_sec = float("nan")
        if not archive.exists() and not args.skip_encode:
            enc_sec = encode_one(src_dir, archive, cfg, hessian_cache, calib_dtype, bit_plan=bit_plan)
        load_started = time.perf_counter()
        lm = EquationCausalLM.from_waeq(archive, device="cpu", dtype=dtype, tokenizer_path=str(src_dir),
                                        residency=args.residency, workers=args.load_workers, decoder=args.decoder)
        load_sec = time.perf_counter() - load_started
        print(f"[bench] {name}: loaded in {load_sec:.1f}s with {lm.store.workers} worker(s) "
              f"({lm.store.decoder})", flush=True)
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
        # The moment each token comes out; the first pays for the prompt and the rest do not.
        stamps: list[float] = []
        gen_started = time.perf_counter()
        gen = lm.generate(GEN_PROMPT, max_new_tokens=args.gen_tokens, do_sample=False,
                          token_cb=lambda _piece: stamps.append(time.perf_counter()))
        generation_timing = token_speeds(stamps, gen_started)
        manifest = lm.reader.manifest
        workers_used, decoder_used = lm.store.workers, lm.store.decoder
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
            "generation_timing": generation_timing,
            "load_sec": load_sec,
            "load_workers": workers_used,
            "decoder": decoder_used,
            "threads": torch.get_num_threads(),
            "encode_sec": enc_sec,
            "compensation": manifest.summary_metrics.get("compensation"),
            "bit_allocation": ({**manifest.summary_metrics["bit_allocation"], "description": plan_info}
                               if "bit_allocation" in manifest.summary_metrics else None),
        }
        results_path.write_text(json.dumps(results, indent=2))
        print(f"{name:22s} {archive.stat().st_size / 2**20:8.1f} {manifest.compression_ratio:5.2f}x "
              f"{manifest.bits_per_param:5.2f} {eq_ppl.perplexity:8.4f} "
              f"{eq_ppl.perplexity / src_ppl:5.3f}x {delta_nll:+6.3f}±{delta_se:.3f} {mean_cos:8.4f} "
              f"{top1 * 100:5.1f}% {enc_sec:6.1f} {gen.tokens_per_sec:6.2f}", flush=True)
        print(f"   GEN: {gen.generated_text!r}", flush=True)
        timing = generation_timing
        print(f"[bench] {name}: load {load_sec:.1f}s on {workers_used} worker(s), {decoder_used}; "
              f"first token {timing['first_token_sec']:.2f}s, then {timing['steady_tokens_per_sec']:.2f} tokens/s "
              f"over {timing['tokens'] - 1} (median {timing['median_token_ms']:.0f} ms), "
              f"{torch.get_num_threads()} threads", flush=True)

    # How well the output-error proxy predicts the measured excess NLL. Its units are its
    # own, so everything is a ratio: uniform widths relative to 4 bits, and each plan relative
    # to the uniform width of its base config.
    predicted = next((r["bit_allocation"]["description"] for r in results.values()
                      if isinstance(r, dict) and r.get("bit_allocation")
                      and "uniform_expected_output_error" in (r["bit_allocation"]["description"] or {})), None)
    uniform_names = {b: f"v2_hybrid_pchip_{b}b" for b in (3, 4, 5, 6)}
    if predicted and all(n in results for n in uniform_names.values()):
        p = predicted["uniform_expected_output_error"]
        proxy: dict = {"relative_to_4_bits": {}, "plans": {}}
        for b, name in uniform_names.items():
            measured = results[name]["delta_nll"] / results["v2_hybrid_pchip_4b"]["delta_nll"]
            proxy["relative_to_4_bits"][str(b)] = {"predicted": p[str(b)] / p["4"], "measured": measured}
            print(f"[bench] proxy at {b} bits, relative to 4 bits: predicted {p[str(b)] / p['4']:.2f}x, "
                  f"measured {measured:.2f}x", flush=True)
        for name, r in results.items():
            if not isinstance(r, dict) or not r.get("bit_allocation"):
                continue
            description = r["bit_allocation"]["description"] or {}
            if "relative_to_uniform" not in description or "delta_nll" not in r:
                continue
            base = str(r["codec"]["bits"])
            measured = r["delta_nll"] / results[uniform_names[int(base)]]["delta_nll"]
            proxy["plans"][name] = {"budget_bits_per_param": description["budget_bits_per_param"],
                                    "predicted": description["relative_to_uniform"][base], "measured": measured}
            print(f"[bench] proxy for {name}, relative to uniform {base} bits: predicted "
                  f"{description['relative_to_uniform'][base]:.2f}x, measured {measured:.2f}x", flush=True)
        results["_proxy"] = proxy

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
