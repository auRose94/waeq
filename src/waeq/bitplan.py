"""Mixed precision: give each matrix its own bit width under a byte budget.

Uniform quantization spends the same bits on every matrix. This module has the pieces for
spending them unevenly: a cheap per-matrix profile, a budgeted allocation and a
first/last-layer heuristic. What it does not have is a proxy that predicts perplexity.

The profile is the output error of rounding each matrix alone,

    E(b) = 1/2 * trace(dW_b H dW_b^T) / tokens        (H a sum over tokens, as `waeq.compensate`)

on calibration text. Summed over Qwen2.5-1.5B-Instruct it reproduces the measured
rate-distortion curve of the uniform encodings within about 10% from 3 to 6 bits. As a guide
to *where* the bits should go it fails, and the plans that minimise it measured no better than
uniform at 4.25 bits/param and worse at 3.25 and 5.25. Probes that round one group of
matrices at a time showed why:

- E is in each matrix's own output units. One unit in `gate_proj`, `up_proj` or `q_proj`
  costs 4-15x less NLL than one in `o_proj`, `down_proj` or `v_proj`, whose output (through
  the block for `v`) is the residual stream.
- A unit costs 2-7x less in the first and the last layers than in the middle ones. The
  proxy's two largest matrices of that model (layer 1 `gate_proj`, `up_proj`) cost nothing
  when rounded alone.
- The rest of the model matters, but less: demotions cost about a third more inside a 4-bit
  model than on the clean one. What the clean model cannot price is an upgrade, whose
  benefit per matrix is at the noise floor until everything else is quantized.

Weighting E by the loss gradient does not repair it either (at a converged model the
gradient is tiny and unevenly so across depth). `plan_bit_widths` allocates correctly for
whatever profile it is given; `edge_layer_plan` is the allocation that has measurably beaten
uniform rounding at 4-bit size.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from waeq.compensate import (
    PageQuantizer,
    calibration_batches_from_texts,
    collect_hessian_store,
    default_calibration_text,
    linear_name_of_tensor,
)
from waeq.types import CodecConfig

CURVE_BITS = 0.25  # the page curve costs 16 bytes per 512-weight page at every width


def curve_bits_for(config: CodecConfig) -> float:
    """Bits of page curve a parameter costs under `config`: the record's width a page, or float16 knots.

    Without a record every page curve costs its 128 float16 bits over 512 weights, as
    `CURVE_BITS` says; with one, its `curve_record` bits over the same 512.
    """
    return config.curve_record / 512.0 if config.curve_record else CURVE_BITS


@dataclass(frozen=True)
class TensorSensitivity:
    """A matrix and the squared output error per token of rounding it, alone, at each width."""

    name: str
    params: int
    output_error: dict[int, float]

    @property
    def bit_widths(self) -> tuple[int, ...]:
        return tuple(sorted(self.output_error))


def tensor_output_error(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    hessian_tokens: int,
    config: CodecConfig,
    bit_widths: Sequence[int],
) -> dict[int, float]:
    """E(b) for `weight`: nearest-rounded alone at each width, in units of squared output per token."""
    w = weight.detach().float()
    H = hessian.to(device=w.device, dtype=torch.float32) / float(hessian_tokens)
    out: dict[int, float] = {}
    for bits in sorted({int(b) for b in bit_widths}):
        quantizer = PageQuantizer(w, dataclasses.replace(config, bits=bits, compensate="none"))
        page_ids = quantizer.page_ids_all()
        d = quantizer.value(quantizer.assign(w, page_ids), page_ids) - w
        out[bits] = 0.5 * float(((d @ H) * d).sum())
    return out


def bytes_for(params: int, bits: int, curve_bits: float = CURVE_BITS) -> float:
    """Encoded size of a matrix's page payload at `bits`."""
    return params * (bits + curve_bits) / 8.0


def plan_bit_widths(
    sensitivities: Sequence[TensorSensitivity],
    *,
    budget_bytes: float,
    curve_bits: float = CURVE_BITS,
) -> dict[str, int]:
    """Pick one width per tensor to minimise the summed output error within `budget_bytes`.

    Every tensor must offer the same set of widths. Two candidates are built, a penalty
    threshold (exact for convex profiles up to the budget it leaves over) and a greedy climb
    from the narrowest encoding by error reduction per byte; each is improved by exchanges
    until nothing helps, and the better one is returned. If the budget covers every tensor
    at its widest, all take it.
    """
    if not sensitivities:
        return {}
    widths = sorted(sensitivities[0].output_error)
    if any(sorted(s.output_error) != widths for s in sensitivities):
        raise ValueError("every tensor must offer the same bit widths")
    if budget_bytes < 0:
        raise ValueError("the budget cannot be negative")

    def total(plan: Mapping[str, int]) -> float:
        return sum(bytes_for(s.params, plan[s.name], curve_bits) for s in sensitivities)

    widest = {s.name: widths[-1] for s in sensitivities}
    if budget_bytes >= total(widest):
        return widest
    narrowest = {s.name: widths[0] for s in sensitivities}
    if budget_bytes < total(narrowest) - 1e-6:
        raise ValueError(
            f"a budget of {budget_bytes:.0f} bytes is below the {total(narrowest):.0f} bytes of the "
            f"narrowest encoding ({widths[0]} bits everywhere)"
        )

    def choose(lam: float) -> dict[str, int]:
        return {
            s.name: min(widths, key=lambda b: s.output_error[b] + lam * bytes_for(s.params, b, curve_bits))
            for s in sensitivities
        }

    # The smallest penalty per byte that stays inside the budget buys the widest set of
    # upgrades whose error reduction per byte clears it.
    lo, hi = 0.0, 1.0
    while total(choose(hi)) > budget_bytes:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total(choose(mid)) <= budget_bytes:
            hi = mid
        else:
            lo = mid
    plan = choose(hi)

    # The penalty threshold leaves part of the budget unused, and with few tensors that can
    # matter. Compare it with climbs from both ends, then improve each by exchanges (one
    # matrix down, another up) until nothing helps, and keep the best.
    def improve(start: Mapping[str, int]) -> dict[str, int]:
        plan = dict(start)
        rate_of = {s.name: {b: bytes_for(s.params, b, curve_bits) for b in widths} for s in sensitivities}
        error_of = {s.name: s.output_error for s in sensitivities}
        spent = sum(rate_of[n][plan[n]] for n in plan)
        while True:
            best: tuple[float, str, int, str, int] | None = None
            for down in sensitivities:
                for up in sensitivities:
                    if up.name == down.name:
                        continue
                    for lower in widths:
                        if lower >= plan[down.name]:
                            break
                        for higher in widths:
                            if higher <= plan[up.name]:
                                continue
                            freed = rate_of[down.name][plan[down.name]] - rate_of[down.name][lower]
                            needed = rate_of[up.name][higher] - rate_of[up.name][plan[up.name]]
                            if needed > freed + (budget_bytes - spent) + 1e-9:
                                continue
                            # what the upgrade buys less what the demotion costs (a narrower width errs more)
                            gain = ((error_of[up.name][plan[up.name]] - error_of[up.name][higher])
                                    - (error_of[down.name][lower] - error_of[down.name][plan[down.name]]))
                            if gain > 1e-18 and (best is None or gain > best[0]):
                                best = (gain, down.name, lower, up.name, higher)
            if best is None:
                return plan
            _, down_name, lower, up_name, higher = best
            spent += rate_of[up_name][higher] - rate_of[up_name][plan[up_name]]
            spent -= rate_of[down_name][plan[down_name]] - rate_of[down_name][lower]
            plan[down_name], plan[up_name] = lower, higher

    def climb(start: Mapping[str, int], step: int) -> dict[str, int]:
        """From `start`, one width step at a time by the best error change per byte: `step`
        +1 buys upgrades until the budget is spent, -1 sells demotions until the plan fits."""
        plan = dict(start)
        spent = total(plan)
        while True:
            if step < 0 and spent <= budget_bytes + 1e-9:
                return plan  # the demotions have brought it inside the budget
            best: tuple[float, TensorSensitivity, int] | None = None
            for s in sensitivities:
                i = widths.index(plan[s.name]) + step
                if not 0 <= i < len(widths):
                    continue
                nxt = widths[i]
                cost = bytes_for(s.params, nxt, curve_bits) - bytes_for(s.params, plan[s.name], curve_bits)
                if step > 0 and cost > budget_bytes - spent + 1e-9:
                    continue  # cannot afford the upgrade
                gain = (s.output_error[plan[s.name]] - s.output_error[nxt]) / cost * step
                if (step > 0 and gain <= 0) or (best is not None and gain <= best[0]):
                    continue
                best = (gain, s, nxt)
            if best is None:
                return plan
            _, s, nxt = best
            spent += bytes_for(s.params, nxt, curve_bits) - bytes_for(s.params, plan[s.name], curve_bits)
            plan[s.name] = nxt

    def summed(plan: Mapping[str, int]) -> float:
        by_name = {s.name: s for s in sensitivities}
        return sum(by_name[n].output_error[b] for n, b in plan.items())

    return min([improve(plan), improve(climb(narrowest, +1)), improve(climb(widest, -1))], key=summed)


def edge_layer_plan(
    tensor_names: Sequence[str],
    *,
    base_bits: int,
    fine_bits: int,
    first: int,
    last: int,
) -> dict[str, int]:
    """The simple heuristic to compare against: the first `first` and last `last` decoder
    layers' matrices at `fine_bits`, everything else at `base_bits`."""
    layers = sorted({int(m.group(1)) for n in tensor_names for m in [re.search(r"\.layers\.(\d+)\.", n)] if m})
    fine = set(layers[:first]) | (set(layers[-last:]) if last else set())
    plan: dict[str, int] = {}
    for name in tensor_names:
        m = re.search(r"\.layers\.(\d+)\.", name)
        if m:
            plan[name] = fine_bits if int(m.group(1)) in fine else base_bits
    return plan


def budget_for_average(sensitivities: Sequence[TensorSensitivity], bits_per_param: float) -> float:
    """The byte budget whose average over the planned matrices is `bits_per_param`, curve included.

    With `bits_per_param` = 4.25 the plan costs exactly what rounding every matrix to
    4 bits costs.
    """
    return sum(s.params for s in sensitivities) * bits_per_param / 8.0


def measure_sensitivities(
    source_path: str | Path,
    config: CodecConfig,
    *,
    bit_widths: Sequence[int],
    tensor_filter: Callable[[str], bool] | None = None,
    calibration_texts: Sequence[str] | None = None,
    hessian_cache: str | Path | None = None,
    calibration_dtype: torch.dtype = torch.float32,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> tuple[list[TensorSensitivity], dict[str, Any]]:
    """Measure every matrix's output-error profile on a checkpoint.

    Needs the input second moments of `waeq.compensate` (collected here, or reused from
    `hessian_cache` and kept for the next call) and the weights; no backward pass.
    Returns the profiles and a dict describing how they were measured.
    """
    from transformers import AutoTokenizer

    from waeq.sources import open_model_source

    widths = sorted({int(b) for b in bit_widths})
    if not widths or any(b < 1 or b > 8 for b in widths):
        raise ValueError(f"bit widths must be in 1..8, got {list(bit_widths)}")
    source = open_model_source(source_path)
    try:
        if source.model_dir is None:
            raise ValueError("sensitivity measurement needs a model directory: it runs the model on calibration text")
        shapes = {
            name: shape
            for name, shape in source.tensor_shapes.items()
            if tensor_filter is None or tensor_filter(name)
        }
        names = [n for n, shape in shapes.items() if len(shape) == 2]
        tokenizer = AutoTokenizer.from_pretrained(str(source.model_dir))
        if calibration_texts is None:
            calibration_texts = [default_calibration_text()]
        batches = calibration_batches_from_texts(
            tokenizer, list(calibration_texts), count=config.calibration_samples,
            length=config.calibration_length, seed=config.calibration_seed,
        )
        hessian_tokens = sum(int(b.shape[1]) for b in batches)

        store = collect_hessian_store(
            source.model_dir, batches, tensor_names=names, cache_dir=hessian_cache,
            layers_per_pass=config.calibration_layers_per_pass, dtype=calibration_dtype,
            progress_cb=progress_cb,
        )
        profiles: list[TensorSensitivity] = []
        for i, name in enumerate(names):
            linear = linear_name_of_tensor(name)
            if linear not in store:
                continue  # not a Linear the calibration reached
            weight = source.get_tensor(name, device="cpu")
            hessian = store.get(linear)
            profiles.append(TensorSensitivity(
                name=name,
                params=int(weight.numel()),
                output_error=tensor_output_error(
                    weight, hessian, hessian_tokens=hessian_tokens, config=config, bit_widths=widths,
                ),
            ))
            del hessian, weight
            if progress_cb is not None:
                progress_cb("sensitivity", i + 1, len(names))
        return profiles, {
            "proxy": "squared output error per token of nearest rounding, 1/2 tr(dW H dW^T) / tokens",
            "calibration_tokens": hessian_tokens,
            "bit_widths": widths,
            "calibration_samples": config.calibration_samples,
            "calibration_length": config.calibration_length,
            "calibration_seed": config.calibration_seed,
            "calibration": config.calibration or "wikitext-103-valid",
        }
    finally:
        getattr(source, "close", lambda: None)()


def load_bit_plan(path: str | Path) -> tuple[dict[str, int], dict[str, Any]]:
    """Read a plan written by `waeq plan-bits`: ({tensor name: bits}, the whole document)."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    bits = document.get("bits", document)
    if not isinstance(bits, dict) or not all(isinstance(v, int) for v in bits.values()):
        raise ValueError(f"{path}: expected a JSON object mapping tensor names to integer bit widths")
    return {str(k): int(v) for k, v in bits.items()}, document


def sensitivities_to_json(sensitivities: Sequence[TensorSensitivity]) -> list[dict[str, Any]]:
    return [{"name": s.name, "params": s.params, "output_error": {str(b): e for b, e in s.output_error.items()}}
            for s in sensitivities]


def sensitivities_from_json(items: Sequence[Mapping[str, Any]]) -> list[TensorSensitivity]:
    return [TensorSensitivity(name=str(i["name"]), params=int(i["params"]),
                              output_error={int(b): float(e) for b, e in i["output_error"].items()}) for i in items]


def expected_error(plan: Mapping[str, int], sensitivities: Sequence[TensorSensitivity]) -> float:
    """The proxy's value for an allocation: the summed output error over the planned matrices."""
    by_name = {s.name: s for s in sensitivities}
    return sum(by_name[name].output_error[bits] for name, bits in plan.items() if name in by_name)


def equivalent_uniform_width(error: float, sensitivities: Sequence[TensorSensitivity]) -> float | None:
    """The uniform width whose summed output error is `error`.

    Linear in log error between the measured widths and extrapolated beyond them (the error
    falls about 4x per bit), so a plan predicted to halve the error of uniform 4 bits reads
    as "matches a uniform 5-bit encoding". None when the profiles do not fall with width.
    """
    if not sensitivities or error <= 0.0:
        return None
    widths = sorted(sensitivities[0].output_error)
    if len(widths) < 2:
        return None
    errors = [expected_error({s.name: b for s in sensitivities}, sensitivities) for b in widths]
    if any(e <= 0.0 for e in errors) or any(errors[i] <= errors[i + 1] for i in range(len(errors) - 1)):
        return None
    logs = [math.log(e) for e in errors]  # strictly decreasing
    y = math.log(error)
    for i in range(len(widths) - 1):
        if logs[i] >= y >= logs[i + 1]:
            return widths[i] + (y - logs[i]) / (logs[i + 1] - logs[i]) * (widths[i + 1] - widths[i])
    i = 0 if y > logs[0] else len(widths) - 2
    return widths[i] + (y - logs[i]) / (logs[i + 1] - logs[i]) * (widths[i + 1] - widths[i])


def describe_plan(
    plan: Mapping[str, int],
    sensitivities: Sequence[TensorSensitivity] = (),
    *,
    params: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Histogram, average width and (when profiles are given) the summed output error of the plan.

    `params` supplies parameter counts when there is no profile (the average width needs them).
    """
    counts = dict(params or {})
    counts.update({s.name: s.params for s in sensitivities})
    histogram: dict[int, int] = {}
    param_histogram: dict[int, int] = {}
    for name, bits in plan.items():
        histogram[bits] = histogram.get(bits, 0) + 1
        param_histogram[bits] = param_histogram.get(bits, 0) + counts.get(name, 0)
    total_params = sum(param_histogram.values())
    error = expected_error(plan, sensitivities) if sensitivities else None
    return {
        "tensors": len(plan),
        "tensors_per_width": {str(b): n for b, n in sorted(histogram.items())},
        "params_per_width": {str(b): n for b, n in sorted(param_histogram.items())},
        "average_bits": (sum(b * n for b, n in param_histogram.items()) / total_params) if total_params else None,
        "expected_output_error": error,
        "equivalent_uniform_width": equivalent_uniform_width(error, sensitivities) if error is not None else None,
    }


__all__ = [
    "CURVE_BITS",
    "TensorSensitivity",
    "budget_for_average",
    "bytes_for",
    "curve_bits_for",
    "describe_plan",
    "edge_layer_plan",
    "equivalent_uniform_width",
    "expected_error",
    "load_bit_plan",
    "measure_sensitivities",
    "plan_bit_widths",
    "sensitivities_from_json",
    "sensitivities_to_json",
    "tensor_output_error",
]
