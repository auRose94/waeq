#!/usr/bin/env python3
"""The page curve records against float16 knots: per tensor, on the whole model, and the 35-bit gate.

    python -m benchmarks.bench_curve_record tensors [--out results/curve_record_tensors.json]
                                                    [--models a,b] [--bits 3,4,5,6,7,8] [--records 67,73,35]
    python -m benchmarks.bench_curve_record model SRC_DIR OUT_DIR [--configs a,b] [--model-label qwen25-1.5b]
                                                    [--reuse-baselines auto|yes|no] [--commit PATH]
                                                    [--gen-tokens N] [--dtype fp32|bf16] [--encode-only]
                                                    [--skip-encode] [--residency compact|disk_stream]
                                                    [--load-workers N] [--decoder auto|native|python]
    python -m benchmarks.bench_curve_record assemble SRC_DIR OUT_DIR [--commit PATH] [--model-label ...]

Part 1 encodes five tensors of each of Qwen2.5-1.5B-Instruct, Qwen3-0.6B and SmolLM2-360M-Instruct
(the tensors of docs/curve-records.md: a late down_proj, a gate_proj, a q_proj, an o_proj and 4,096
rows of the embedding; where a model has fewer layers, the nearest it has) at 3 to 8 bits, for
float16 knots and for the records 67, 73 and 35, through the real codec (`encode_tensor` and
`decode_tensor`, never the record module alone). Each cell records SNR against the source and SNR
against the float16-knot encode of the same tensor and width (`compute_error_metrics`, the README's
definition), the bytes the curve arrays take as the container stores them (each array padded to
eight bytes), the encode time, whether the tensor took the record or fell back, and the share of
pages whose residual was clipped.

Part 2 is the whole of Qwen2.5-1.5B-Instruct. It imports `benchmarks.bench_full_model`, adds the
record configurations to its CONFIGS and PAIRS (v2_hybrid_pchip_4b_r67, gptq_hybrid_pchip_4b_r35,
...), and calls its main() one configuration at a time: the numbers come from the same code the
README's tables came from, its results.json is rewritten after every configuration, and a stopped
run resumes by skipping the configurations already in it. The six float16-knot configurations are
not re-encoded: their token NLLs are reused from the committed results files when this run's
recomputed source anchor matches theirs (the largest absolute difference is recorded under _meta),
and encoded and evaluated here when it does not. The commit file keeps the shape bench_full_model
writes, with _paired and _meta.

Part 3 is the gate and the tier table. The 35-bit record is offered only if, at 4, 5 and 6 bits,
its paired NLL against the float16-knot archive of the same width is within two standard errors of
zero; the gate prints PASS or FAIL for each width and overall and lands under _meta.gate_35. The
tier table is a Markdown row for each record and each width: bits a parameter, the archive's size
and what it saved against float16 knots, the mean tensor SNR cost, the paired NLL with its standard
error, and the encode time. Both print and land under _meta.

Everything runs on CPU, as bench_full_model does. Scratch archives and the calibration statistics
go to OUT_DIR (give it a few tens of GB for a 1.5B grid); the commit file goes to results/.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from benchmarks.bench_full_model import paired_delta  # noqa: E402
import benchmarks.bench_full_model as bfm  # noqa: E402
from benchmarks.bench_tensor_codecs import hub_snapshot_dir  # noqa: E402
from waeq.codecs import decode_tensor, encode_tensor  # noqa: E402
from waeq.codecs.base import blob_y_knots, bytes_to_tensor  # noqa: E402
from waeq.codecs.curve_record import LAYOUTS, _page_fields, record_bytes, tables_of  # noqa: E402
from waeq.math_ops import compute_error_metrics  # noqa: E402
from waeq.safetensors_io import SafeTensorsModelSource  # noqa: E402
from waeq.types import CodecConfig  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

MODELS: dict[str, str] = {
    "qwen25-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
}

# The tensors of docs/curve-records.md's probe, and the layer each is taken from. The 1.5B has
# 28 layers and every model here has at least that, so the clamp below moves nothing today; it
# is the rule the doc names for a model with fewer layers.
DOC_TENSORS: tuple[tuple[str, int], ...] = (
    ("mlp.down_proj", 14),
    ("mlp.gate_proj", 26),
    ("self_attn.q_proj", 14),
    ("self_attn.o_proj", 7),
)
DOC_EMBED_ROWS = 4096

BITS: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
RECORD_WIDTHS: tuple[int, ...] = (67, 73, 35)

# The six float16-knot configurations of bench_full_model whose token NLLs the committed
# results files hold; each is also the float16 side of its records' pairs.
BASE_CONFIGS: tuple[str, ...] = (
    "v2_hybrid_pchip_3b",
    "v2_hybrid_pchip_4b",
    "v2_hybrid_pchip_5b",
    "v2_hybrid_pchip_6b",
    "gptq_hybrid_pchip_4b",
    "gptq_hybrid_pchip_5b",
)
COMMITTED_BASELINES: tuple[str, ...] = (
    "v2_full_model_qwen25-1.5b.json",
    "v2_compensation_qwen25-1.5b.json",
    "v2_mixed_precision_qwen25-1.5b.json",
)

# The recomputed source anchor must match the committed one this tightly (nats, largest
# absolute difference over the evaluation tokens) for its baselines to be reused.
ANCHOR_TOLERANCE_NATS = 1e-4

GATE_WIDTHS = (4, 5, 6)  # where the 35-bit record has to tie the float16-knot archive


# ---------------------------------------------------------------------------
# The record configurations of bench_full_model
# ---------------------------------------------------------------------------

def record_name(base: str, width: int) -> str:
    return f"{base}_r{width}"


def install_record_configs() -> None:
    """Add the record configurations to bench_full_model's CONFIGS and PAIRS, in place.

    Each float16-knot configuration gains its three records at the same width and page
    codec, and every record gains its pair against the float16-knot archive of the same
    width, which is the paired NLL the tier table and the gate read. CONFIGS is mutated
    through the dict; PAIRS is a tuple, so bench_full_model's own name is rebound.
    """
    for base in BASE_CONFIGS:
        for width in RECORD_WIDTHS:
            name = record_name(base, width)
            bfm.CONFIGS[name] = replace(bfm.CONFIGS[base], curve_record=width)
            pair = (base, name)
            if pair not in bfm.PAIRS:
                bfm.PAIRS = bfm.PAIRS + (pair,)


def check_configs(names: list[str]) -> None:
    unknown = [n for n in names if n not in bfm.CONFIGS]
    if unknown:
        raise SystemExit(f"unknown configuration(s) {unknown}; known records are "
                         f"{[record_name(b, w) for b in BASE_CONFIGS for w in RECORD_WIDTHS]}")


# ---------------------------------------------------------------------------
# Part 1: the tensor level
# ---------------------------------------------------------------------------

def _curve_arrays_of(blob) -> tuple[str, ...]:
    """The names of the arrays that hold a blob's page curves: its float16 knots, or the
    three record arrays."""
    return ("y_knots",) if "curve_record" not in blob.meta else ("knot_records", "curve_templates", "curve_steps")


def _padded_curve_bytes(blob) -> int:
    """The bytes the curve arrays take as the container stores them, each padded to eight."""
    return sum(-(-len(blob.arrays[name]) // 8) * 8 for name in _curve_arrays_of(blob))


def _tables_from_blob(blob):
    """The CurveTables a record blob carries, as tables_of reads them."""
    tables = tables_of(
        {
            "curve_templates": bytes_to_tensor(
                blob.arrays["curve_templates"], blob.array_shapes["curve_templates"],
                blob.array_dtypes["curve_templates"],
            ),
            "curve_steps": bytes_to_tensor(
                blob.arrays["curve_steps"], blob.array_shapes["curve_steps"], blob.array_dtypes["curve_steps"],
            ),
        },
        blob.meta,
    )
    return tables


def _tensor_targets(source: SafeTensorsModelSource) -> list[tuple[str, str]]:
    """The doc's five tensors as this checkpoint names them, with the layer clamp applied."""
    shapes = source.tensor_shapes
    layers = source.model_config.get("num_hidden_layers")
    if not layers:
        raise SystemExit(f"{source.model_config.get('model_type')}: its config says no num_hidden_layers")
    targets: list[tuple[str, str]] = []
    for role, layer in DOC_TENSORS:
        index = min(layer, layers - 1)
        name = f"model.layers.{index}.{role}.weight"
        if name not in shapes:
            raise SystemExit(f"{name} is not in the checkpoint; the doc's tensors do not fit this model")
        targets.append((name, role))
    embed = "model.embed_tokens.weight"
    if embed not in shapes:
        raise SystemExit(f"{embed} is not in the checkpoint; the doc's tensors do not fit this model")
    targets.append((embed, "embed_tokens"))
    return targets


def measure_tensor(source: SafeTensorsModelSource, name: str, role: str, bits_list: list[int],
                   records: list[int], report: dict, out_path: Path) -> dict:
    """One tensor of part 1: the float16-knot cell and the record cells at every width.

    The float16-knot blob of a width is encoded first: its reconstruction is what the record
    cells' second SNR is measured against, and its stored knots are the knots the record was
    fitted from, which is what the clipped-residual share reads.
    """
    t = source.get_tensor(name)
    rows = DOC_EMBED_ROWS if role == "embed_tokens" else None
    if rows is not None:
        t = t[:min(rows, t.shape[0])]
    ref = t.float()
    num_pages = (t.numel() + 511) // 512
    entry = {"name": name, "role": role, "shape": list(t.shape), "numel": int(t.numel()),
             "pages": num_pages, "on_disk_dtype": source.tensor_dtypes.get(name), "cells": {}}
    print(f"[curve-record] {name} {tuple(t.shape)} {entry['on_disk_dtype']}", flush=True)
    for bits in bits_list:
        cells: dict = {}
        plain_cfg = CodecConfig(codec="spline_quantile", bits=bits, num_knots=8, page_size=512)
        t0 = time.perf_counter()
        plain_blob = encode_tensor(name, t, plain_cfg)
        plain_enc = time.perf_counter() - t0
        plain_recon = decode_tensor(plain_blob, device="cpu", dtype=torch.float32)
        snr_src = compute_error_metrics(ref, plain_recon)[4]
        cells["float16"] = {
            "took_record": False, "curve_record": None,
            "snr_db": snr_src, "snr_vs_float16_db": 0.0,
            "curve_bytes": _padded_curve_bytes(plain_blob), "encode_sec": plain_enc,
            "clipped_share": None,
        }
        print(f"    {bits}b float16  SNR {snr_src:7.3f} dB  curve {_padded_curve_bytes(plain_blob):9d} B  "
              f"enc {plain_enc:6.1f}s", flush=True)
        # The knots the page fit gave: the record was fitted from these, and the clipped
        # share of its residuals comes from them and the blob's tables.
        fitted_knots = blob_y_knots(plain_blob, num_pages, "cpu")
        for width in records:
            cfg = replace(plain_cfg, curve_record=width)
            t0 = time.perf_counter()
            blob = encode_tensor(name, t, cfg)
            enc_sec = time.perf_counter() - t0
            took = "curve_record" in blob.meta
            recon = decode_tensor(blob, device="cpu", dtype=torch.float32)
            snr = compute_error_metrics(ref, recon)[4]
            # the float16-knot reconstruction of the same tensor and width as the reference:
            # the record's distance from what the archive would have decoded to without it
            snr_vs_fp16 = compute_error_metrics(plain_recon, recon)[4]
            del recon
            clipped = None
            if took:
                fields = _page_fields(fitted_knots, _tables_from_blob(blob), LAYOUTS[width])
                clipped = float(fields["clipped"].to(torch.float64).mean().item())
            cells[f"r{width}"] = {
                "took_record": took, "curve_record": width if took else None,
                "snr_db": snr, "snr_vs_float16_db": snr_vs_fp16,
                "curve_bytes": _padded_curve_bytes(blob), "encode_sec": enc_sec,
                "clipped_share": clipped, "curve_bytes_theory": record_bytes(num_pages, LAYOUTS[width]),
            }
            clip = "-" if clipped is None else f"{clipped * 100:5.2f}%"
            print(f"    {bits}b r{width:<4d} SNR {snr:7.3f} dB  cost {snr - snr_src:+7.3f} dB vs float16  "
                  f"curve {cells[f'r{width}']['curve_bytes']:9d} B  {'record' if took else 'FELL BACK'}  "
                  f"clipped {clip}  enc {enc_sec:6.1f}s", flush=True)
        del fitted_knots, plain_blob, plain_recon
        entry["cells"][f"{bits}b"] = cells
        report["models"][report["_current_model"]]["tensors"] = [
            e for e in report["models"][report["_current_model"]]["tensors"] if e.get("name") != name
        ] + [entry]
        out_path.write_text(json.dumps(report, indent=2))
    return entry


def cmd_tensors(args) -> int:
    bits_list = [int(b) for b in args.bits.split(",") if b.strip()]
    records = [int(r) for r in args.records.split(",") if r.strip()]
    labels = [m.strip() for m in args.models.split(",") if m.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "meta": {
            "snr": "compute_error_metrics[4]: float64 reductions, 20 log10(|src| / |err|)",
            "snr_reference": "the source tensor as read (float16 on disk), .float()",
            "snr_vs_float16": "against decode_tensor of the float16-knot blob of the same tensor and width",
            "curve_bytes": "the curve arrays as the container stores them, each padded to eight bytes",
            "clipped_share": "share of pages whose residual did not fit its code, from the fitted knots "
                             "and the blob's tables (waeq.codecs.curve_record._page_fields)",
            "config": {"codec": "spline_quantile", "num_knots": 8, "page_size": 512},
            "bits": bits_list, "records": records, "doc_embed_rows": DOC_EMBED_ROWS,
            "doc_layers": {role: layer for role, layer in DOC_TENSORS},
            "threads": torch.get_num_threads(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "models": {},
    }
    for label in labels:
        path = hub_snapshot_dir(MODELS[label]) if MODELS[label] else None
        if path is None:
            print(f"[curve-record] skip {label}: no cached snapshot of {MODELS[label]!r}", flush=True)
            continue
        source = SafeTensorsModelSource(path)
        report["models"][label] = {
            "path": str(path), "num_hidden_layers": source.model_config.get("num_hidden_layers"),
            "tensors": [],
        }
        report["_current_model"] = label
        for name, role in _tensor_targets(source):
            measure_tensor(source, name, role, bits_list, records, report, out_path)
        del source
    report["meta"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    report.pop("_current_model", None)
    out_path.write_text(json.dumps(report, indent=2))
    _print_tensor_summary(report, bits_list, records)
    return 0


def _print_tensor_summary(report: dict, bits_list: list[int], records: list[int]) -> None:
    """The doc's probe table's shape: the mean SNR cost against float16 knots over the five
    tensors of each model, at every width and record."""
    print("\n[curve-record] mean SNR against the float16-knot encode of the same width, dB "
          "(negative = the record costs)", flush=True)
    print(f"{'model':16s} {'bits':>4s} " + " ".join(f"{'r' + str(w):>9s}" for w in records), flush=True)
    for label, model in report["models"].items():
        for bits in bits_list:
            cells = [t["cells"][f"{bits}b"] for t in model["tensors"] if f"{bits}b" in t["cells"]]
            row = []
            for width in records:
                costs = [c[f"r{width}"]["snr_db"] - c["float16"]["snr_db"]
                         for c in cells if f"r{width}" in c]
                row.append(f"{statistics.fmean(costs):9.3f}" if costs else f"{'-':>9s}")
            print(f"{label:16s} {bits:4d} " + " ".join(row), flush=True)


# ---------------------------------------------------------------------------
# Part 2 and 3: the whole model, the gate, the tier table
# ---------------------------------------------------------------------------

def _load_committed(label: str) -> dict[str, dict]:
    """The committed results files of this model's label that hold the float16-knot baselines."""
    docs: dict[str, dict] = {}
    for fname in COMMITTED_BASELINES:
        if label not in fname:
            continue
        path = RESULTS_DIR / fname
        if not path.exists():
            continue
        docs[fname] = json.loads(path.read_text())
    return docs


def _compare_anchor(results: dict, docs: dict[str, dict]) -> dict:
    """The run's recomputed source anchor against each committed source's token NLL.

    The largest absolute difference over the evaluation tokens decides whether the committed
    baselines are reused: the same texts and the same tokenizer must have produced them.
    """
    mine = torch.tensor(results["source"]["token_nll"])
    per_file: dict[str, dict] = {}
    diffs: list[float] = []
    for fname, doc in docs.items():
        committed = doc.get("source", {}).get("token_nll")
        if not committed:
            per_file[fname] = {"error": "no source.token_nll in the committed file"}
            continue
        theirs = torch.tensor(committed)
        if theirs.numel() != mine.numel():
            per_file[fname] = {"error": f"token count {theirs.numel()} against {mine.numel()}"}
            continue
        d = float((mine - theirs).abs().max().item())
        per_file[fname] = {"max_abs_diff": d}
        diffs.append(d)
    largest = max(diffs) if diffs else None
    return {
        "recomputed_source_nll": results["source"]["nll"],
        "committed_source_nll": {f: d.get("source", {}).get("nll") for f, d in docs.items()},
        "per_committed_file": per_file,
        "largest_abs_diff": largest,
        "tolerance": ANCHOR_TOLERANCE_NATS,
        "matches": largest is not None and largest <= ANCHOR_TOLERANCE_NATS,
    }


def _seed_baselines(results: dict, docs: dict[str, dict]) -> dict[str, str]:
    """Copy the committed float16-knot configurations into the results, first file that has one."""
    seeded: dict[str, str] = {}
    for name in BASE_CONFIGS:
        if name in results and "token_nll" in results[name]:
            continue
        for fname, doc in docs.items():
            entry = doc.get(name)
            if entry and "token_nll" in entry:
                results[name] = json.loads(json.dumps(entry))
                seeded[name] = fname
                break
    return seeded


def _recompute_paired(results: dict) -> None:
    """bench_full_model's _paired block, over every pair whose two sides hold token NLLs."""
    paired: dict = {}
    for base, other in bfm.PAIRS:
        if all(k in results and "token_nll" in results[k] for k in (base, other)):
            d, se = paired_delta(torch.tensor(results[base]["token_nll"]),
                                 torch.tensor(results[other]["token_nll"]))
            paired[f"{other} - {base}"] = {"delta_nll": d, "se": se}
    results["_paired"] = paired


def _gate(results: dict) -> dict:
    """The 35-bit gate: at 4, 5 and 6 bits, the paired NLL of the record against the
    float16-knot archive of the same width within two standard errors of zero."""
    gate: dict = {}
    for bits in GATE_WIDTHS:
        base = f"v2_hybrid_pchip_{bits}b"
        key = f"{record_name(base, 35)} - {base}"
        pair = (results.get("_paired") or {}).get(key)
        if pair is None:
            gate[str(bits)] = {"pair": key, "missing": True}
            continue
        d, se = pair["delta_nll"], pair["se"]
        gate[str(bits)] = {"pair": key, "delta_nll": d, "se": se, "two_se": 2.0 * se,
                           "within_two_se": bool(abs(d) <= 2.0 * se)}
    measured = [w for w in GATE_WIDTHS if not gate.get(str(w), {}).get("missing")]
    gate["overall"] = (all(gate[str(w)]["within_two_se"] for w in GATE_WIDTHS)
                       if len(measured) == len(GATE_WIDTHS) else None)
    return gate


def _tensor_snr_costs(tensors_path: Path | None, label: str) -> dict[str, float]:
    """The mean SNR cost of each record at each width, over the five tensors of part 1.

    The key is "<bits>b|r<width>": a record's SNR against the source minus the
    float16-knot encode's, averaged over the tensors. Negative is what the record costs.
    """
    if tensors_path is None or not tensors_path.exists():
        return {}
    doc = json.loads(tensors_path.read_text())
    model = doc.get("models", {}).get(label)
    if not model:
        return {}
    per_key: dict[str, list[float]] = {}
    for tensor in model["tensors"]:
        for cells_key, cells in tensor["cells"].items():
            plain = cells.get("float16")
            if not plain:
                continue
            for width in RECORD_WIDTHS:
                rec = cells.get(f"r{width}")
                if rec:
                    per_key.setdefault(f"{cells_key}|r{width}", []).append(rec["snr_db"] - plain["snr_db"])
    return {k: statistics.fmean(v) for k, v in per_key.items()}


def _float16_encode_sec() -> dict | None:
    """The encode times of the float16-knot baselines, when they were timed here.

    A run that reuses the committed token NLLs does not encode the float16-knot
    archives, so their encode times are measured separately and land in
    results/curve_record_fp16_encode_sec.json (encode-only, through
    bench_full_model.encode_one, at the thread count of the record encodes they are
    compared with; the compensated baselines take their calibration statistics from the
    warm hessian cache). None when that file is absent.
    """
    path = RESULTS_DIR / "curve_record_fp16_encode_sec.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    doc["measured"] = ("encode-only through bench_full_model.encode_one; token NLLs were not "
                       "re-measured, the pairs still read the reused ones")
    return doc


def _tier_rows(results: dict, snr_costs: dict[str, float | None]) -> list[dict]:
    """One row for each record and each width: the numbers someone choosing reads."""
    rows = []
    for width in RECORD_WIDTHS:
        for base in BASE_CONFIGS:
            name = record_name(base, width)
            r = results.get(name)
            if not r or "ppl" not in r:
                continue
            fp16 = results.get(base, {})
            saved = fp16.get("archive_bytes") - r["archive_bytes"] if fp16.get("archive_bytes") else None
            pair = (results.get("_paired") or {}).get(f"{name} - {base}")
            layout = LAYOUTS[width]
            rows.append({
                "record": width, "record_bits_a_page": layout.width,
                "config": name, "base": base, "bits": int(r["codec"]["bits"]),
                "bits_per_param": r["bits_per_param"],
                "archive_bytes": r["archive_bytes"],
                "float16_archive_bytes": fp16.get("archive_bytes"),
                "saved_bytes": saved,
                "saved_share": (saved / fp16["archive_bytes"]) if saved is not None and fp16.get("archive_bytes") else None,
                "mean_tensor_snr_cost_db": snr_costs.get(f"{r['codec']['bits']}b|r{width}"),
                "paired_delta_nll": pair["delta_nll"] if pair else None,
                "paired_se": pair["se"] if pair else None,
                "encode_sec": r.get("encode_sec"),
            })
    return rows


def _tier_table(rows: list[dict]) -> str:
    """The tier table in Markdown, as it prints and as _meta keeps it."""
    head = ("| record | config | bits | bits/param | archive MiB | saved vs float16 knots | "
            "mean tensor SNR cost dB | paired dNLL +- SE nats | encode s |")
    lines = [head, "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        saved = "-" if r["saved_bytes"] is None else (
            f"{r['saved_bytes'] / 2 ** 20:+8.2f} MiB ({r['saved_share'] * 100:+.2f}%)")
        snr = "-" if r["mean_tensor_snr_cost_db"] is None else f"{r['mean_tensor_snr_cost_db']:+.3f}"
        pair = "-" if r["paired_delta_nll"] is None else \
            f"{r['paired_delta_nll']:+.3f} +- {r['paired_se']:.3f}"
        enc = "-" if r["encode_sec"] is None else f"{r['encode_sec']:.0f}"
        lines.append(
            f"| {r['record']} | {r['config']} | {r['bits']} | {r['bits_per_param']:.3f} | "
            f"{r['archive_bytes'] / 2 ** 20:.1f} | {saved} | {snr} | {pair} | {enc} |")
    return "\n".join(lines)


def _assemble(src_dir: Path, out_dir: Path, commit_path: Path, label: str,
              anchor: dict | None, reuse: dict, gen_tokens: int) -> dict:
    """The commit file: bench_full_model's shape, with _meta carrying the gate and the table."""
    results = json.loads((out_dir / "results.json").read_text())
    _recompute_paired(results)
    gate = _gate(results)
    tensors_path = RESULTS_DIR / "curve_record_tensors.json"
    snr_costs = _tensor_snr_costs(tensors_path, label)
    rows = _tier_rows(results, snr_costs)
    table = _tier_table(rows)
    record_meta = {str(w): {"curves": LAYOUTS[w].curves, "inner_bits": LAYOUTS[w].inner_bits,
                            "bits_a_page": LAYOUTS[w].width} for w in RECORD_WIDTHS}
    results["_meta"] = {
        "model": label,
        "src_dir": str(src_dir),
        "committed_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "records": record_meta,
        "record_configs": [record_name(b, w) for b in BASE_CONFIGS for w in RECORD_WIDTHS],
        "baselines": reuse,
        "source_anchor": anchor,
        "float16_encode_sec": _float16_encode_sec(),
        "gate_35": gate,
        "gate_pairs": [f"{record_name(f'v2_hybrid_pchip_{b}b', 35)} - v2_hybrid_pchip_{b}b" for b in GATE_WIDTHS],
        "tier_table": table,
        "tier_rows": rows,
        "tensor_snr_file": str(tensors_path) if tensors_path.exists() else None,
        "eval_gen_tokens": gen_tokens,
        "threads": torch.get_num_threads(),
    }
    commit_path.parent.mkdir(parents=True, exist_ok=True)
    commit_path.write_text(json.dumps(results, indent=2))
    return results


def _print_gate(gate: dict) -> None:
    for bits in GATE_WIDTHS:
        g = gate.get(str(bits), {})
        if g.get("missing"):
            print(f"[curve-record] gate 35 at {bits}b: pair not measured", flush=True)
        else:
            verdict = "PASS" if g["within_two_se"] else "FAIL"
            print(f"[curve-record] gate 35 at {bits}b: {verdict}  "
                  f"dNLL {g['delta_nll']:+.4f} +- {g['se']:.4f}  (two SE {g['two_se']:.4f})", flush=True)
    if gate.get("overall") is None:
        print("[curve-record] gate 35 overall: undetermined (a width is missing)", flush=True)
    else:
        print(f"[curve-record] gate 35 overall: {'PASS' if gate['overall'] else 'FAIL'}", flush=True)


def _run_bfm_main(src_dir: Path, out_dir: Path, configs: list[str], args) -> None:
    """One invocation of bench_full_model.main() over these configurations."""
    argv = [str(src_dir), str(out_dir), "--configs", ",".join(configs),
            "--gen-tokens", str(args.gen_tokens), "--dtype", args.dtype,
            "--residency", args.residency, "--load-workers", str(args.load_workers),
            "--decoder", args.decoder]
    if args.encode_only:
        argv.append("--encode-only")
    if args.skip_encode:
        argv.append("--skip-encode")
    old = sys.argv
    try:
        sys.argv = [old[0], *argv]
        bfm.main()
    finally:
        sys.argv = old


def cmd_model(args) -> int:
    install_record_configs()
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit_path = Path(args.commit) if args.commit else RESULTS_DIR / f"curve_record_{args.model_label}.json"
    results_path = out_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    # The source anchor: bench_full_model's own source run, once, then the comparison against
    # the committed one decides whose token NLLs the pairs use.
    docs = _load_committed(args.model_label)
    anchor: dict | None = None
    reuse: dict = {"reused": False, "seeded_from": {}, "committed_files": sorted(docs)}
    if "source" not in results or "token_nll" not in results.get("source", {}):
        print("[curve-record] computing the source anchor (bench_full_model's source run)", flush=True)
        t0 = time.perf_counter()
        _run_bfm_main(src_dir, out_dir, [], args)
        print(f"[curve-record] source anchor computed in {time.perf_counter() - t0:.0f}s", flush=True)
        results = json.loads(results_path.read_text())
    if docs:
        anchor = _compare_anchor(results, docs)
        reuse_ok = anchor["matches"] and args.reuse_baselines != "no"
        if args.reuse_baselines == "yes" and not anchor["matches"]:
            print("[curve-record] --reuse-baselines yes but the anchor does not match: the "
                  "baselines are encoded and evaluated here", flush=True)
        if reuse_ok:
            seeded = _seed_baselines(results, docs)
            reuse = {"reused": bool(seeded), "seeded_from": seeded, "committed_files": sorted(docs),
                     "note": "token NLLs copied from the committed results files; the archives "
                             "were not re-encoded"}
            if seeded:
                results_path.write_text(json.dumps(results, indent=2))
        if anchor["largest_abs_diff"] is None:
            print("[curve-record] none of the committed files holds a source.token_nll to "
                  "compare the anchor against: the baselines are encoded and evaluated here",
                  flush=True)
        else:
            print(f"[curve-record] source anchor largest abs diff vs committed: "
                  f"{anchor['largest_abs_diff']:.3e} nats (tolerance {ANCHOR_TOLERANCE_NATS:.0e}) -> "
                  f"{'reuse' if reuse_ok else 'encode and evaluate the baselines here'}", flush=True)
    else:
        print(f"[curve-record] no committed baselines for {args.model_label}: the float16-knot "
              f"configurations are measured only when asked for in --configs", flush=True)

    # The grid: the record configurations asked for, plus the float16-knot baselines this run
    # must produce itself when the committed ones exist but were declined.
    requested = [c.strip() for c in args.configs.split(",") if c.strip()]
    check_configs(requested)
    grid = list(requested)
    if docs and not reuse["reused"]:
        missing = [b for b in BASE_CONFIGS if b not in results or "token_nll" not in results.get(b, {})]
        grid += [b for b in missing if b not in grid]
    elif docs and reuse["reused"]:
        unseeded = [b for b in BASE_CONFIGS if b not in results]
        if unseeded:
            grid += [b for b in unseeded if b not in grid]

    for name in grid:
        results = json.loads(results_path.read_text()) if results_path.exists() else {}
        if name in results and "ppl" in results[name]:
            print(f"[curve-record] {name}: already in {results_path.name}, skipping", flush=True)
            continue
        print(f"[curve-record] === {name} ===", flush=True)
        t0 = time.perf_counter()
        _run_bfm_main(src_dir, out_dir, [name], args)
        wall = time.perf_counter() - t0
        results = json.loads(results_path.read_text())
        r = results.get(name, {})
        enc, load = r.get("encode_sec"), r.get("load_sec")
        print(f"[curve-record] {name}: wall {wall:.0f}s (encode {enc if enc == enc else '-'}, "
              f"load {load if load == load else '-'}, evaluation and generation the rest)", flush=True)
        _assemble(src_dir, out_dir, commit_path, args.model_label, anchor, reuse, args.gen_tokens)
        print(f"[curve-record] commit rewritten: {commit_path}", flush=True)

    if not args.encode_only:
        results = _assemble(src_dir, out_dir, commit_path, args.model_label, anchor, reuse, args.gen_tokens)
        _print_gate(results["_meta"]["gate_35"])
        print("\n[curve-record] tier table\n", flush=True)
        print(results["_meta"]["tier_table"], flush=True)
    return 0


def cmd_assemble(args) -> int:
    install_record_configs()
    commit_path = Path(args.commit) if args.commit else RESULTS_DIR / f"curve_record_{args.model_label}.json"
    # A rebuild keeps the anchor, the baseline provenance and the generation length the run
    # recorded, if there is one.
    anchor, reuse, gen_tokens = None, {"reused": None, "note": "assembled from OUT_DIR/results.json"}, 48
    if commit_path.exists():
        previous = json.loads(commit_path.read_text()).get("_meta", {})
        anchor = previous.get("source_anchor")
        reuse = previous.get("baselines", reuse)
        gen_tokens = previous.get("eval_gen_tokens", 48)
    results = _assemble(Path(args.src_dir), Path(args.out_dir), commit_path, args.model_label,
                        anchor, reuse, gen_tokens)
    _print_gate(results["_meta"]["gate_35"])
    print("\n[curve-record] tier table\n", flush=True)
    print(results["_meta"]["tier_table"], flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("tensors", help="part 1: five tensors of each model, float16 knots against the records")
    p1.add_argument("--out", default=str(RESULTS_DIR / "curve_record_tensors.json"))
    p1.add_argument("--models", default=",".join(MODELS))
    p1.add_argument("--bits", default=",".join(str(b) for b in BITS))
    p1.add_argument("--records", default=",".join(str(w) for w in RECORD_WIDTHS))
    p1.set_defaults(func=cmd_tensors)

    p2 = sub.add_parser("model", help="parts 2 and 3: the whole model, the gate and the tier table")
    p2.add_argument("src_dir")
    p2.add_argument("out_dir")
    p2.add_argument("--configs", default=",".join(record_name(b, w) for b in BASE_CONFIGS for w in RECORD_WIDTHS))
    p2.add_argument("--model-label", default="qwen25-1.5b",
                    help="which committed results files the baselines come from (default: qwen25-1.5b)")
    p2.add_argument("--reuse-baselines", choices=("auto", "yes", "no"), default="auto",
                    help="auto: reuse the committed token NLLs when the recomputed source anchor matches them")
    p2.add_argument("--commit", default=None,
                    help="the results file under results/ (default: results/curve_record_LABEL.json)")
    p2.add_argument("--gen-tokens", type=int, default=48)
    p2.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    p2.add_argument("--encode-only", action="store_true")
    p2.add_argument("--skip-encode", action="store_true")
    p2.add_argument("--residency", choices=("compact", "disk_stream"), default="compact")
    p2.add_argument("--load-workers", type=int, default=1)
    p2.add_argument("--decoder", choices=("auto", "native", "python"), default="auto")
    p2.set_defaults(func=cmd_model)

    p3 = sub.add_parser("assemble", help="rebuild the commit file from OUT_DIR/results.json, run nothing")
    p3.add_argument("src_dir")
    p3.add_argument("out_dir")
    p3.add_argument("--commit", default=None)
    p3.add_argument("--model-label", default="qwen25-1.5b")
    p3.set_defaults(func=cmd_assemble)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
