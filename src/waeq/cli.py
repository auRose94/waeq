"""Command-line interface for Weights-as-Equations (waeq)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

from collections.abc import Callable

from waeq.bitplan import (
    budget_for_average,
    curve_bits_for,
    describe_plan,
    edge_layer_plan,
    expected_error,
    load_bit_plan,
    measure_sensitivities,
    plan_bit_widths,
    sensitivities_to_json,
)
from waeq.codecs import ALL_CODECS
from waeq.codecs.curve_record import OFFERED
from waeq.compensate import COMPENSATION_MODES
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.eval import benchmark_codecs_on_source, compare_source_vs_waeq
from waeq.gguf import inspect_gguf
from waeq.gguf_writer import WRITABLE_GGML_TYPES, export_waeq_to_gguf
from waeq.runtime import EquationCausalLM
from waeq.safetensors_io import SafeTensorsModelSource
from waeq.sources import open_model_source
from waeq.types import CodecConfig
from waeq.verify import verify_archive_against_source


def _fmt_bytes(n: int | float) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(val) < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TB"


def _record_metas(entries):
    """The meta of every blob, or hybrid basis, that stores a curve record."""
    for entry in entries:
        if entry.kind == "trajectory":
            for meta in entry.meta.get("sub_metas") or []:
                if "curve_record" in meta:
                    yield meta
        elif "curve_record" in entry.meta:
            yield entry.meta


def _curve_record_summary(entries) -> dict | None:
    """What a manifest's curve records do, for the encode summary and `waeq inspect`.

    Each page with a record would have carried eight float16 knots, 16 bytes; it carries
    its record instead, with its share of the tensor's curve table, and what that saves
    against the float16 knots is what the summary counts. The saving is the format's own
    arithmetic, `record_bytes`, which keeps the arrays as the container stores them, each
    padded to eight bytes; only a blob the recordable rule accepted is counted, so every
    line of it is positive.
    """
    from waeq.codecs.curve_record import layout_of, record_bytes

    widths: set[int] = set()
    curves: set[int] = set()
    pages = 0
    saved = 0
    blobs = 0
    for meta in _record_metas(entries):
        layout = layout_of(meta)
        blob_pages = int(meta["num_pages"])
        widths.add(layout.width)
        curves.add(layout.curves)
        pages += blob_pages
        saved += blob_pages * 16 - record_bytes(blob_pages, layout)
        blobs += 1
    if not blobs:
        return None
    return {
        "widths": sorted(widths),
        "curves": sorted(curves),
        "blobs": blobs,
        "pages": pages,
        "saved_bytes": saved,
    }


def _record_line(summary: dict) -> str:
    widths = " and ".join(str(w) for w in summary["widths"])
    curves = "/".join(str(c) for c in summary["curves"])
    return (
        f"  Curve record: {widths} bits a page on {summary['blobs']} blobs "
        f"({summary['pages']:,} pages, {curves} curves a table), "
        f"{_fmt_bytes(summary['saved_bytes'])} saved against float16 knots"
    )


def _codec_config(args: argparse.Namespace) -> CodecConfig:
    """The codec configuration named by an encode/plan-bits argument namespace."""
    return CodecConfig(
        codec=args.codec,
        bits=args.bits,
        code_bits=getattr(args, "code_bits", 0.0),
        degree=args.degree,
        page_size=args.page_size,
        num_knots=args.num_knots,
        dct_keep_ratio=args.dct_keep_ratio,
        dct_block_size=args.dct_block_size,
        dct_page_layout=args.dct_page_layout,
        dct_curve=args.dct_curve,
        trajectory_ratio=args.trajectory_ratio,
        trajectory_mode=args.trajectory_mode,
        hybrid_sub_codec=args.hybrid_sub_codec,
        x_spacing=args.x_spacing,
        extrapolate=args.extrapolate,
        ghost_knots=args.ghost_knots,
        pin_ends=args.pin_ends,
        lloyd_iters=args.lloyd_iters,
        keep_1d_fp16=not getattr(args, "quantize_1d", False),
        keep_embeddings_fp16=getattr(args, "keep_embeddings_fp16", False),
        compensate=getattr(args, "compensate", "none"),
        gptq_blocksize=getattr(args, "gptq_blocksize", 128),
        gptq_damp=getattr(args, "gptq_damp", 0.01),
        gptq_act_order=getattr(args, "act_order", False),
        curve_record=getattr(args, "curve_record", 0),
        keep_small_fp16=getattr(args, "keep_small_fp16", 0),
        calibration_samples=getattr(args, "calib_samples", 8),
        calibration_length=getattr(args, "calib_length", 1024),
        calibration_seed=getattr(args, "calib_seed", 0),
        calibration_layers_per_pass=getattr(args, "calib_layers_per_pass", 0),
    )


def _calibration_texts(args: argparse.Namespace) -> list[str] | None:
    files = getattr(args, "calib_text_file", None)
    return [Path(f).read_text(encoding="utf-8") for f in files] if files else None


def _calibration_dtype(args: argparse.Namespace) -> torch.dtype:
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[getattr(args, "calib_dtype", "fp32")]


def _progress_printer(args: argparse.Namespace) -> Callable[[str, int, int], None]:
    def _progress(name: str, done: int, total: int) -> None:
        if not args.quiet:
            stage = name.split(":")[0].split(" ")[0]
            what = name if stage in ("calibration", "hessians", "sensitivity") else f"encoded {name}"
            print(f"[{done:4d}/{total:4d}] {what}", file=sys.stderr)
    return _progress


def _cmd_encode(args: argparse.Namespace) -> int:
    cfg = _codec_config(args)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calibration_texts = _calibration_texts(args)
    calibration_dtype = _calibration_dtype(args)
    bit_plan = load_bit_plan(args.bit_plan)[0] if args.bit_plan else None

    report = encode_safetensors_model(
        args.source,
        args.output,
        cfg,
        device=device,
        bundle_tokenizer=not args.no_tokenizer,
        compute_metrics=not args.skip_metrics,
        progress_cb=_progress_printer(args),
        calibration_texts=calibration_texts,
        hessian_cache=args.hessian_cache,
        calibration_dtype=calibration_dtype,
        workers=args.workers,
        bit_plan=bit_plan,
    )
    m = report.manifest
    out_file_size = Path(args.output).stat().st_size
    summary = {
        "output": report.output_path,
        "codec": cfg.codec,
        "total_params": m.total_params,
        "source_fp16_bytes": m.source_fp16_bytes,
        "payload_bytes": m.payload_bytes,
        "file_bytes": out_file_size,
        "compression_ratio": round(m.compression_ratio, 4),
        "bits_per_param": round(m.bits_per_param, 4),
        "elapsed_sec": round(report.elapsed_sec, 3),
        "summary_metrics": m.summary_metrics,
    }
    record_summary = _curve_record_summary(m.entries) if cfg.curve_record else None
    if record_summary is not None:
        summary["curve_record"] = record_summary
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Encoded {args.source} -> {args.output} ({cfg.codec}) in {report.elapsed_sec:.2f}s\n"
            f"  Params:       {m.total_params:,}\n"
            f"  Source FP16:  {_fmt_bytes(m.source_fp16_bytes)}\n"
            f"  WAEQ payload: {_fmt_bytes(m.payload_bytes)} (file {_fmt_bytes(out_file_size)})\n"
            f"  Compression:  {m.compression_ratio:.2f}x ({m.bits_per_param:.2f} bits/param)"
        )
        if cfg.curve_record:
            # what the pages did with the record: some tensors may have kept their float16 knots
            print(_record_line(record_summary) if record_summary else
                  f"  Curve record: asked for {cfg.curve_record} bits a page; every tensor kept its float16 knots")
        # only what was computed: --skip-metrics leaves the metrics out, and a compensated encode
        # still has its compensation summary in the same dictionary
        if "global_rmse" in m.summary_metrics:
            print(
                f"  Global RMSE:  {m.summary_metrics['global_rmse']:.6f} | "
                f"Weighted Cosine: {m.summary_metrics['weighted_cosine_sim']:.6f}"
            )
        comp = m.summary_metrics.get("compensation")
        if comp:
            skipped = f" ({comp['skipped_tensors']} left to nearest rounding)" if comp["skipped_tensors"] else ""
            print(f"  Compensation: {comp['mode']} on {comp['compensated_tensors']} tensors{skipped}")
            if comp.get("output_error_vs_nearest") is not None:
                print(
                    f"  Output error: {comp['output_error_vs_nearest']:.3f}x nearest rounding "
                    f"({comp['output_error_db']:.2f} dB lower)"
                )
    return 0


def _cmd_plan_bits(args: argparse.Namespace) -> int:
    cfg = _codec_config(args)
    if args.first_layers or args.last_layers:
        return _write_edge_plan(args, cfg)
    progress_cb = _progress_printer(args)
    sensitivities, how = measure_sensitivities(
        args.source, cfg, bit_widths=_parse_widths(args.widths), calibration_texts=_calibration_texts(args),
        hessian_cache=args.hessian_cache, calibration_dtype=_calibration_dtype(args), progress_cb=progress_cb,
    )
    if not sensitivities:
        raise SystemExit("no matrix of this checkpoint could be profiled (no linear layer with calibration data)")
    widths = list(sensitivities[0].bit_widths)
    base = cfg.bits
    if base not in widths:
        raise SystemExit(f"--bits {base} is not among the measured widths {widths}; the plan is compared against --bits")
    curve_bits = curve_bits_for(cfg)
    budget_bits = args.budget_bits if args.budget_bits is not None else base + curve_bits
    budget = budget_for_average(sensitivities, budget_bits)
    plan = plan_bit_widths(sensitivities, budget_bytes=budget, curve_bits=curve_bits)
    description = describe_plan(plan, sensitivities)
    uniform = {b: expected_error({s.name: b for s in sensitivities}, sensitivities) for b in widths}
    document = {
        "source": str(args.source),
        "planner": "minimum summed output error under the budget",
        "codec": cfg.to_dict(),
        "budget_bits_per_param": budget_bits,
        "curve_bits": curve_bits,
        "measured": how,
        "description": description,
        "uniform_expected_output_error": {str(b): e for b, e in uniform.items()},
        "bits": dict(sorted(plan.items())),
        "sensitivities": sensitivities_to_json(sensitivities),
    }
    plan_path = Path(args.plan)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps({k: v for k, v in document.items() if k != "sensitivities"}, indent=2))
    else:
        print(f"Planned {len(plan)} matrices for an average of {description['average_bits']:.3f} bits "
              f"(budget {budget_bits:.3f} bits/param including the curve) -> {plan_path}")
        print("  tensors per width: " + ", ".join(f"{b} bits: {n}" for b, n in description["tensors_per_width"].items()))
        plan_error = description["expected_output_error"]
        print(f"  summed output error of nearest rounding, relative to uniform {base} bits: "
              f"{plan_error / uniform[base]:.3f}x (equivalent uniform width "
              f"{description['equivalent_uniform_width']:.2f} bits, by that proxy)")
        print("  note: that proxy tracks uniform encodings, not allocations. On Qwen2.5-1.5B-Instruct the plan "
              "it makes here\n        measured no better than uniform 4-bit; --first-layers/--last-layers writes the "
              "heuristic that did (README, Mixed precision).")
        ranked = sorted(sensitivities, key=lambda s: -s.output_error[base])
        print(f"  largest output error at {base} bits (share of the uniform {base}-bit total):")
        for s in ranked[:10]:
            print(f"    {100 * s.output_error[base] / uniform[base]:5.1f}%  {plan[s.name]} bits  {s.name}")
    return 0


def _write_edge_plan(args: argparse.Namespace, cfg: CodecConfig) -> int:
    """The first/last-layer heuristic: no profiling pass, and the plan that has beaten uniform at 4-bit size."""
    fine = args.fine_bits or cfg.bits + 2
    if fine <= cfg.bits:
        raise SystemExit(f"--fine-bits {fine} must be above --bits {cfg.bits}")
    source = open_model_source(args.source)
    try:
        params = {name: math.prod(shape) for name, shape in source.tensor_shapes.items() if len(shape) == 2}
    finally:
        getattr(source, "close", lambda: None)()
    plan = edge_layer_plan(list(params), base_bits=cfg.bits, fine_bits=fine,
                           first=args.first_layers, last=args.last_layers)
    if not plan:
        raise SystemExit("no decoder-layer matrices found (names like model.layers.N....); nothing to plan")
    description = describe_plan(plan, params=params)
    document = {
        "source": str(args.source),
        "planner": {"kind": "first and last decoder layers at the fine width", "base_bits": cfg.bits,
                    "fine_bits": fine, "first": args.first_layers, "last": args.last_layers},
        "codec": cfg.to_dict(),
        "curve_bits": curve_bits_for(cfg),
        "description": description,
        "bits": dict(sorted(plan.items())),
    }
    plan_path = Path(args.plan)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(document, indent=2))
    else:
        print(f"Planned {len(plan)} matrices: the first {args.first_layers} and last {args.last_layers} decoder layers' "
              f"matrices at {fine} bits, the rest at {cfg.bits} -> {plan_path}")
        print("  tensors per width: " + ", ".join(f"{b} bits: {n}" for b, n in description["tensors_per_width"].items()))
        print(f"  average {description['average_bits']:.3f} bits, {description['average_bits'] + curve_bits_for(cfg):.3f} "
              f"bits/param including the curve")
    return 0


def _parse_widths(spec: str) -> list[int]:
    widths = sorted({int(w) for w in spec.split(",") if w.strip()})
    if not widths:
        raise SystemExit("--widths needs a comma-separated list such as 3,4,5,6")
    return widths


def _cmd_inspect(args: argparse.Namespace) -> int:
    with WaeqReader(args.archive) as reader:
        m = reader.manifest
        ok = reader.verify_checksum() if args.verify else None
        trajs = [e for e in m.entries if e.kind == "trajectory"]
        tensors = [e for e in m.entries if e.kind == "tensor"]
        info = {
            "path": str(args.archive),
            "format_version": m.format_version,
            "model_type": m.model_config.get("model_type"),
            "codec_config": m.codec_config.to_dict(),
            "total_params": m.total_params,
            "source_fp16_bytes": m.source_fp16_bytes,
            "payload_bytes": m.payload_bytes,
            "compression_ratio": round(m.compression_ratio, 4),
            "bits_per_param": round(m.bits_per_param, 4),
            "trajectory_groups": len(trajs),
            "standalone_tensors": len(tensors),
            "curve_record": _curve_record_summary(m.entries),
            "tied_weights": m.tied_weights,
            "bundled_tokenizer_files": sorted(m.tokenizer_files.keys()),
            "sha256": m.sha256,
            "checksum_verified": ok,
            "summary_metrics": m.summary_metrics,
        }
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"WAEQ Archive: {args.archive} (v{m.format_version})")
            print(f"  Model type:   {info['model_type']}")
            print(f"  Codec:        {m.codec_config.codec} ({m.codec_config.to_dict()})")
            print(f"  Params:       {m.total_params:,}")
            print(f"  Source FP16:  {_fmt_bytes(m.source_fp16_bytes)}")
            print(f"  Payload:      {_fmt_bytes(m.payload_bytes)}")
            print(f"  Compression:  {m.compression_ratio:.2f}x ({m.bits_per_param:.2f} bits/param)")
            print(f"  Entries:      {len(trajs)} trajectories, {len(tensors)} standalone tensors")
            if info["curve_record"] is not None:
                print(_record_line(info["curve_record"]))
            print(f"  Tokenizer:    {', '.join(info['bundled_tokenizer_files']) or 'none'}")
            if ok is not None:
                print(f"  SHA-256:      {'VALID' if ok else 'CORRUPTED'} ({m.sha256[:16]}...)")
        return 0 if (ok is None or ok) else 2


def _cmd_generate(args: argparse.Namespace) -> int:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    layer_x_fn = None
    if args.layer_drift != 0.0:
        drift = float(args.layer_drift)

        def layer_x_fn(step: int, layer_idx: int) -> float:
            return float(layer_idx) + drift * math.sin(step * 0.25)

    with EquationCausalLM.from_waeq(
        args.archive,
        device=device,
        dtype=dtype,
        residency=args.residency,
        tokenizer_path=args.tokenizer,
        verify_checksum=args.verify,
        workers=args.workers,
    ) as lm:
        def _stream(tok: str) -> None:
            print(tok, end="", flush=True)

        if args.stream:
            print(args.prompt, end="", flush=True)

        if args.cache_weights:
            lm.set_weight_caching(True)
        res = lm.generate(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            do_sample=not args.greedy,
            seed=args.seed,
            layer_x_fn=layer_x_fn,
            token_cb=_stream if args.stream else None,
        )
        if args.stream:
            print()
        elif args.json:
            print(
                json.dumps(
                    {
                        "prompt": res.prompt,
                        "generated_text": res.generated_text,
                        "prompt_tokens": res.prompt_tokens,
                        "generated_tokens": res.generated_tokens,
                        "total_time_sec": round(res.total_time_sec, 4),
                        "tokens_per_sec": round(res.tokens_per_sec, 2),
                        "synthesis_stats": res.synthesis_stats,
                    },
                    indent=2,
                )
            )
        else:
            print(res.full_text)
            eq_mb = res.synthesis_stats["equation_bytes_read"] / (1024 * 1024)
            expansion = res.synthesis_stats["fp16_bytes_per_equation_byte"]
            print(
                f"\n--- {res.generated_tokens} tokens in {res.total_time_sec:.2f}s "
                f"({res.tokens_per_sec:.2f} tok/s) | synthesized from {eq_mb:.1f} MB of equations "
                f"({expansion:.2f}x FP16-equivalent bytes; weights are materialized per matmul) ---",
                file=sys.stderr,
            )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.source)
    texts = [args.text] if args.text else [Path(args.text_file).read_text(encoding="utf-8")]
    batches = [tok(t, return_tensors="pt")["input_ids"] for t in texts]
    report = compare_source_vs_waeq(args.source, args.archive, batches, device=device)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        d = report.to_dict()
        print(
            f"FP16 Source vs WAEQ Parity:\n"
            f"  Source PPL:          {d['source_ppl']} (NLL {d['source_nll']})\n"
            f"  WAEQ PPL:            {d['waeq_ppl']} (NLL {d['waeq_nll']}) [ratio {d['ppl_ratio']}x]\n"
            f"  Logit Cosine Sim:    {d['mean_logit_cos']}\n"
            f"  Top-1 Agreement:     {d['top1_agreement'] * 100:.2f}%\n"
            f"  Compression Ratio:   {d['compression_ratio']}x ({d['bits_per_param']} bits/param)\n"
            f"  FP16 bytes per equation byte (runtime): {d['fp16_bytes_per_equation_byte']}x"
        )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    source = SafeTensorsModelSource(args.source)
    with WaeqReader(args.archive) as reader:
        results = verify_archive_against_source(
            reader, source, max_groups=args.groups, window=args.window, min_cosine=args.min_cosine,
            max_dx=args.max_dx, basis_budget_bytes=int(args.basis_budget_gib * 2**30), device=device,
        )
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        for r in results:
            if r.skipped_reason:
                print(f"SKIPPED   {r.name}: {r.skipped_reason}", flush=True)
            elif r.kind == "trajectory":
                print(f"{'OK      ' if r.ok else 'MISMATCH'} {r.name}: {r.pages} pages, "
                      f"bit-exact {r.hash_matches}/{r.pages}, max |dx| {r.max_abs_dx:.4f}, "
                      f"min cos {r.min_cosine:.4f} ({r.seconds:.1f}s)", flush=True)
                for member, found_x, cosine in r.misplaced:
                    print(f"           member {member} is not at its spot: best match at x = {found_x:.3f}, "
                          f"cos {cosine:.4f}", flush=True)
            else:
                print(f"{'OK      ' if r.ok else 'MISMATCH'} {r.name}: tensor, "
                      f"{'bit-exact' if r.hash_matches else 'cos %.4f' % r.min_cosine}", flush=True)
    checked = [r for r in results if not r.skipped_reason]
    failed = [r for r in checked if not r.ok]
    if not checked:
        print("nothing could be checked", file=sys.stderr)
        return 3
    pages = sum(r.pages for r in checked)
    print(f"[verify] {args.archive}: {len(checked)} entries, {pages} tensors checked, "
          f"{sum(r.pages for r in failed)} failed, {len(results) - len(checked)} skipped -> "
          f"{'MATCH' if not failed else 'MISMATCH'}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def _cmd_bench(args: argparse.Namespace) -> int:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    configs = [
        ("quantile-6b-deg7", CodecConfig(codec="quantile_curve", bits=6, degree=7, page_size=512)),
        ("quantile-4b-deg7", CodecConfig(codec="quantile_curve", bits=4, degree=7, page_size=512)),
        ("spline-quantile-6b-8k", CodecConfig(codec="spline_quantile", bits=6, num_knots=8, page_size=512)),
        ("spline-quantile-4b-8k", CodecConfig(codec="spline_quantile", bits=4, num_knots=8, page_size=512)),
        ("dct-block16-auto-6b", CodecConfig(codec="dct_block", bits=6, dct_block_size=16, page_size=512)),
        ("dct-block16-auto-4b", CodecConfig(codec="dct_block", bits=4, dct_block_size=16, page_size=512)),
        ("dct-block16-cheb-6b", CodecConfig(codec="dct_block", bits=6, degree=7, dct_block_size=16,
                                           dct_curve="chebyshev", page_size=512)),
        ("hybrid-spline-100-4b", CodecConfig(codec="hybrid", trajectory_mode="spline", trajectory_ratio=1.0, bits=4, degree=7, page_size=512)),
        ("hybrid-pchip-100-4b", CodecConfig(codec="hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile", trajectory_ratio=1.0, bits=4, num_knots=8, page_size=512)),
        ("chebyshev-spatial", CodecConfig(codec="chebyshev", degree=15, page_size=64)),
        ("spline-spatial", CodecConfig(codec="spline", num_knots=16, page_size=64)),
        ("dct-lowpass-25pct", CodecConfig(codec="dct", dct_keep_ratio=0.25, bits=8)),
        ("entropy-levels-4b", CodecConfig(codec="entropy_levels", bits=4, page_size=512)),
        ("entropy-levels-4.22b", CodecConfig(codec="entropy_levels", bits=4, code_bits=4.219, page_size=512)),
    ]
    rows = benchmark_codecs_on_source(
        args.source,
        configs,
        device=device,
        max_tensors=args.max_tensors,
    )
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'Codec Config':26s} {'Ratio':>7s} {'b/p':>6s} {'RMSE':>10s} {'Cosine':>10s}")
        print("-" * 64)
        for r in rows:
            print(
                f"{r['label']:26s} {r['compression_ratio']:6.2f}x {r['bits_per_param']:6.2f} "
                f"{r['rmse']:10.6f} {r['cosine_sim']:10.6f}"
            )
    return 0


def _cmd_gguf_info(args: argparse.Namespace) -> int:
    summaries = [inspect_gguf(p) for p in args.files]
    if args.json:
        payload = summaries[0] if len(summaries) == 1 else summaries
        print(json.dumps(payload, indent=2))
        return 0
    for idx, info in enumerate(summaries):
        if idx > 0:
            print()
        print(f"GGUF File: {info['path']} (v{info['version']}, {info['endian']}-endian, align={info['alignment']})")
        print(f"  Architecture: {info['architecture']} (model_type={info['model_config'].get('model_type')})")
        print(f"  File size:    {_fmt_bytes(info['file_bytes'])} (data offset {info['data_offset']})")
        print(f"  Tensors:      {info['tensor_count']} ({info['total_params']:,} params, {_fmt_bytes(info['total_tensor_bytes'])})")
        print(f"  KV entries:   {info['kv_count']}")
        print("  Types:")
        for tname, cnt in info["type_histogram"].items():
            b = info["bytes_per_type"][tname]
            print(f"    {tname:10s} {cnt:6d} tensors  {_fmt_bytes(b)}")
        print("  KV summary (non-tokenizer):")
        shown = 0
        for k, v in info["kv_summary"].items():
            if k.startswith("tokenizer."):
                continue
            print(f"    {k} = {v}")
            shown += 1
            if shown >= 20:
                break
        if info["sample_tensors"]:
            print("  Sample tensors (GGUF -> HF):")
            for s in info["sample_tensors"]:
                print(
                    f"    {s['gguf_name']} -> {s['hf_name']} "
                    f"[{s['type']}, shape={tuple(s['torch_shape'])}, {_fmt_bytes(s['bytes'])}]"
                )
    return 0


def _cmd_export_gguf(args: argparse.Namespace) -> int:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _progress(name: str, done: int, total: int) -> None:
        if not args.quiet:
            print(f"[{done:4d}/{total:4d}] exported {name}", file=sys.stderr)

    report = export_waeq_to_gguf(
        args.archive,
        args.output,
        like_path=args.like,
        tensor_type=args.type,
        type_per=args.type_per,
        device=device,
        progress_cb=_progress,
    )
    summary = {
        "output": report.output_path,
        "tensor_count": report.tensor_count,
        "total_params": report.total_params,
        "file_bytes": report.file_bytes,
        "type_counts": report.type_counts,
        "elapsed_sec": round(report.elapsed_sec, 3),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Exported {args.archive} -> {report.output_path} in {report.elapsed_sec:.2f}s\n"
            f"  Tensors:  {report.tensor_count} ({report.total_params:,} params)\n"
            f"  File:     {_fmt_bytes(report.file_bytes)}\n"
            f"  Types:    {report.type_counts}"
        )
    return 0


def _add_codec_arguments(parser: argparse.ArgumentParser, *, default_sub_codec: str = "quantile_curve") -> None:
    parser.add_argument("--codec", choices=ALL_CODECS, default="hybrid")
    parser.add_argument("--bits", type=int, default=4,
                        help="bits per coordinate; for entropy_levels the mean code length a weight is asked for")
    parser.add_argument("--code-bits", type=float, default=0.0,
                        help="entropy_levels: the mean code length a weight is asked for, any positive number, "
                             "in place of --bits (4.219 is the 4.25 bits/param of a 4-bit archive with its page curves)")
    parser.add_argument("--degree", type=int, default=7)
    parser.add_argument("--page-size", type=int, default=512)
    parser.add_argument("--num-knots", type=int, default=8)
    parser.add_argument("--dct-keep-ratio", type=float, default=0.25)
    parser.add_argument("--dct-block-size", type=int, default=16)
    parser.add_argument("--dct-page-layout", choices=("block_row", "role_major"), default="block_row",
                       help="dct_block: cut pages along block rows, or group same-frequency coefficients")
    parser.add_argument("--dct-curve", choices=("auto", "pchip", "chebyshev"), default="auto",
                       help="dct_block: per-page quantile curve (auto: pchip at 6+ bits, chebyshev below)")
    parser.add_argument("--trajectory-ratio", type=float, default=1.0)
    parser.add_argument("--trajectory-mode", choices=("spline", "chebyshev"), default="spline")
    parser.add_argument("--hybrid-sub-codec",
                        choices=("quantile_curve", "spline_quantile", "dct_block", "entropy_levels"),
                        default=default_sub_codec)
    parser.add_argument("--x-spacing", choices=("uniform", "arc_length", "chebyshev_lobatto"), default="uniform")
    parser.add_argument("--extrapolate", choices=("clamp", "linear", "cubic"), default="linear")
    parser.add_argument("--ghost-knots", type=int, choices=(0, 1), default=0,
                        help="spline trajectory below --trajectory-ratio 1: fit a false page one page step "
                             "beyond each end and store it like the others, which frees the first and last "
                             "pages from the spline's straight-end condition")
    parser.add_argument("--pin-ends", action="store_true",
                        help="spline trajectory below --trajectory-ratio 1: keep the first and last pages "
                             "themselves as the end keyframes instead of fitted compromises")
    parser.add_argument("--lloyd-iters", type=int, default=10)
    parser.add_argument("--curve-record", type=int, choices=OFFERED, default=0,
                        help="spline_quantile pages, and dct_block's PCHIP ones: store each page's curve as a "
                             "67-, 73- or 35-bit record instead of float16 knots: 61, 55 or 93 bits less a page of "
                             "512 weights, 1.7 to 3.5%% of an archive for 67 and 73 and 2.7 to 5.1%% for 35, for "
                             "under 0.025 dB of tensor SNR at 67 and 73 and 0.02 to 0.12 dB at 35, whose encode "
                             "takes 7 to 11 times as long (docs/curve-records.md)")
    parser.add_argument("--compensate", choices=COMPENSATION_MODES, default="none",
                        help="choose each weight's level from its layer's input statistics: "
                             "gptq (column-wise error feedback) or imatrix (importance-weighted codebooks)")
    parser.add_argument("--gptq-blocksize", type=int, default=128)
    parser.add_argument("--gptq-damp", type=float, default=0.01)
    parser.add_argument("--act-order", action="store_true",
                        help="gptq: quantize input channels by decreasing calibration energy")


def _add_calibration_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--calib-text-file", action="append",
                        help="UTF-8 text file to calibrate on (repeatable); default: WikiText-103 validation")
    parser.add_argument("--calib-samples", type=int, default=8, help="number of calibration sequences")
    parser.add_argument("--calib-length", type=int, default=1024, help="tokens per calibration sequence")
    parser.add_argument("--calib-seed", type=int, default=0)
    parser.add_argument("--calib-dtype", choices=("fp32", "bf16", "fp16"), default="fp32",
                        help="dtype the source model runs in while its inputs are measured")
    parser.add_argument("--hessian-cache", default=None,
                        help="directory for the per-layer input statistics (in memory when omitted)")
    parser.add_argument("--calib-layers-per-pass", type=int, default=0,
                        help="measure this many decoder layers per forward pass (0: all at once); needs --hessian-cache")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="waeq",
        description="Weights-as-Equations: analytic curve & cross-layer trajectory quantization for F16 SafeTensors LLMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # encode
    p_enc = sub.add_parser("encode", help="Encode an F16 SafeTensors model into a .waeq archive")
    p_enc.add_argument("source", help="Path to HuggingFace SafeTensors model directory or file")
    p_enc.add_argument("output", help="Output .waeq archive path")
    _add_codec_arguments(p_enc)
    _add_calibration_arguments(p_enc)
    p_enc.add_argument("--quantize-1d", action="store_true")
    p_enc.add_argument("--keep-embeddings-fp16", action="store_true")
    p_enc.add_argument("--keep-small-fp16", type=int, default=0, metavar="N",
                       help="store tensors of at most N weights losslessly in fp16, as the 1D ones are")
    p_enc.add_argument("--no-tokenizer", action="store_true")
    p_enc.add_argument("--skip-metrics", action="store_true")
    p_enc.add_argument("--workers", type=int, default=1,
                       help="encoder worker threads for chunked page-codec fitting "
                            "(1 = sequential; 0 = auto: CPU count capped at 32)")
    p_enc.add_argument("--bit-plan", default=None,
                       help="mixed precision: JSON plan from `waeq plan-bits` giving each matrix its bit width")
    p_enc.add_argument("--device", default=None)
    p_enc.add_argument("--quiet", action="store_true")
    p_enc.add_argument("--json", action="store_true")
    p_enc.set_defaults(func=_cmd_encode)

    # plan-bits
    p_pb = sub.add_parser("plan-bits", help="Write a mixed-precision plan: one bit width per matrix")
    p_pb.add_argument("source", help="Path to the HuggingFace SafeTensors model directory to profile")
    p_pb.add_argument("plan", help="Output JSON: the plan, and (unless --first-layers/--last-layers) the measured profile")
    _add_codec_arguments(p_pb, default_sub_codec="spline_quantile")
    _add_calibration_arguments(p_pb)
    p_pb.add_argument("--widths", default="3,4,5,6", help="bit widths the plan may choose from (comma-separated)")
    p_pb.add_argument("--budget-bits", type=float, default=None,
                      help="average bits per parameter over the planned matrices, curve included "
                           "(4.25 = the size of rounding everything to 4 bits); default: the --bits of the codec")
    p_pb.add_argument("--first-layers", type=int, default=0,
                      help="skip the profile: give the matrices of the first N decoder layers --fine-bits instead")
    p_pb.add_argument("--last-layers", type=int, default=0, help="... and of the last N decoder layers")
    p_pb.add_argument("--fine-bits", type=int, default=None,
                      help="width of those matrices (default: --bits + 2)")
    p_pb.add_argument("--device", default=None)
    p_pb.add_argument("--quiet", action="store_true")
    p_pb.add_argument("--json", action="store_true")
    p_pb.set_defaults(func=_cmd_plan_bits)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect a .waeq archive manifest and verify checksum")
    p_ins.add_argument("archive", help="Path to .waeq archive")
    p_ins.add_argument("--verify", action="store_true", help="Verify streaming SHA-256 payload checksum")
    p_ins.add_argument("--json", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect)

    # generate
    p_gen = sub.add_parser("generate", help="Load a .waeq archive and run streaming token generation")
    p_gen.add_argument("archive", help="Path to .waeq archive")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--max-new-tokens", type=int, default=64)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--top-k", type=int, default=50)
    p_gen.add_argument("--top-p", type=float, default=0.95)
    p_gen.add_argument("--greedy", action="store_true")
    p_gen.add_argument("--seed", type=int, default=0)
    p_gen.add_argument("--residency", choices=("compact", "disk_stream"), default="compact")
    p_gen.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    p_gen.add_argument("--device", default=None)
    p_gen.add_argument("--tokenizer", default=None)
    p_gen.add_argument("--layer-drift", type=float, default=0.0, help="Experimental sinusoidal layer-X interpolation amplitude")
    p_gen.add_argument("--cache-weights", action="store_true", help="Memoize synthesized weights (fast repeated tokens; costs a materialized model's worth of RAM)")
    p_gen.add_argument("--workers", type=int, default=1,
                       help="synthesis worker threads for chunked per-page decoding "
                            "(1 = sequential; 0 = auto: CPU count capped at 32); for a stacked-expert model "
                            "also the number of processes that decode the experts of a layer when the archive "
                            "is loaded (Linux)")
    p_gen.add_argument("--verify", action="store_true")
    p_gen.add_argument("--stream", action="store_true")
    p_gen.add_argument("--json", action="store_true")
    p_gen.set_defaults(func=_cmd_generate)

    # eval
    p_ev = sub.add_parser("eval", help="Compare FP16 source model vs .waeq archive on paired text")
    p_ev.add_argument("source", help="Source HuggingFace SafeTensors model directory")
    p_ev.add_argument("archive", help="Encoded .waeq archive")
    grp = p_ev.add_mutually_exclusive_group(required=True)
    grp.add_argument("--text", help="Inline evaluation text")
    grp.add_argument("--text-file", help="Path to evaluation text file")
    p_ev.add_argument("--device", default=None)
    p_ev.add_argument("--json", action="store_true")
    p_ev.set_defaults(func=_cmd_eval)

    # bench
    p_bn = sub.add_parser("bench", help="Benchmark multiple equation codecs on a SafeTensors source")
    p_bn.add_argument("source", help="Path to HuggingFace SafeTensors model directory or file")
    p_bn.add_argument("--max-tensors", type=int, default=None)
    p_bn.add_argument("--device", default=None)
    p_bn.add_argument("--json", action="store_true")
    p_bn.set_defaults(func=_cmd_bench)

    # verify
    p_vf = sub.add_parser("verify", help="Check that a .waeq archive still matches its source checkpoint")
    p_vf.add_argument("source", help="Source HuggingFace SafeTensors model directory it was encoded from")
    p_vf.add_argument("archive", help="Encoded .waeq archive")
    p_vf.add_argument("--groups", type=int, default=None,
                      help="check at most this many trajectories, spread over the model (default: all)")
    p_vf.add_argument("--window", type=float, default=0.5, help="search each page within +/- this many pages")
    p_vf.add_argument("--min-cosine", type=float, default=0.98, help="below this a page is not from this source")
    p_vf.add_argument("--max-dx", type=float, default=0.01, help="further than this a page counts as misplaced")
    p_vf.add_argument("--basis-budget-gib", type=float, default=8.0,
                      help="skip trajectories whose decoded basis would need more than this much RAM")
    p_vf.add_argument("--device", default=None)
    p_vf.add_argument("--json", action="store_true")
    p_vf.set_defaults(func=_cmd_verify)

    # gguf-info
    p_gi = sub.add_parser("gguf-info", help="Inspect GGUF file KV metadata, tensor types, and HF name mappings")
    p_gi.add_argument("files", nargs="+", help="One or more .gguf files to inspect")
    p_gi.add_argument("--json", action="store_true")
    p_gi.set_defaults(func=_cmd_gguf_info)

    # export-gguf
    p_eg = sub.add_parser("export-gguf", help="Export a .waeq archive to a single-file GGUF v3 model")
    p_eg.add_argument("archive", help="Input .waeq archive path")
    p_eg.add_argument("output", help="Output .gguf file path")
    p_eg.add_argument("--like", required=True, help="Reference GGUF of the same architecture to copy KV metadata from")
    p_eg.add_argument(
        "--type",
        choices=tuple(WRITABLE_GGML_TYPES.keys()),
        default="Q8_0",
        help="Default GGML quantization type for 2D+ tensors (1D tensors stay F32 unless overridden)",
    )
    p_eg.add_argument(
        "--type-per",
        action="append",
        default=[],
        metavar="REGEX=TYPE",
        help="Override quantization type for tensors matching REGEX (repeatable; first match wins)",
    )
    p_eg.add_argument("--device", default=None)
    p_eg.add_argument("--quiet", action="store_true")
    p_eg.add_argument("--json", action="store_true")
    p_eg.set_defaults(func=_cmd_export_gguf)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
