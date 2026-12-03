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

from waeq.codecs import ALL_CODECS
from waeq.compensate import COMPENSATION_MODES
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.eval import benchmark_codecs_on_source, compare_source_vs_waeq
from waeq.gguf import inspect_gguf
from waeq.gguf_writer import WRITABLE_GGML_TYPES, export_waeq_to_gguf
from waeq.runtime import EquationCausalLM
from waeq.safetensors_io import SafeTensorsModelSource
from waeq.types import CodecConfig
from waeq.verify import verify_archive_against_source


def _fmt_bytes(n: int | float) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(val) < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TB"


def _cmd_encode(args: argparse.Namespace) -> int:
    cfg = CodecConfig(
        codec=args.codec,
        bits=args.bits,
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
        lloyd_iters=args.lloyd_iters,
        keep_1d_fp16=not args.quantize_1d,
        keep_embeddings_fp16=args.keep_embeddings_fp16,
        compensate=args.compensate,
        gptq_blocksize=args.gptq_blocksize,
        gptq_damp=args.gptq_damp,
        gptq_act_order=args.act_order,
        calibration_samples=args.calib_samples,
        calibration_length=args.calib_length,
        calibration_seed=args.calib_seed,
        calibration_layers_per_pass=args.calib_layers_per_pass,
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calibration_texts = (
        [Path(f).read_text(encoding="utf-8") for f in args.calib_text_file] if args.calib_text_file else None
    )
    calibration_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.calib_dtype]

    def _progress(name: str, done: int, total: int) -> None:
        if not args.quiet:
            what = name if name.startswith(("calibration", "hessians")) else f"encoded {name}"
            print(f"[{done:4d}/{total:4d}] {what}", file=sys.stderr)

    report = encode_safetensors_model(
        args.source,
        args.output,
        cfg,
        device=device,
        bundle_tokenizer=not args.no_tokenizer,
        compute_metrics=not args.skip_metrics,
        progress_cb=_progress,
        calibration_texts=calibration_texts,
        hessian_cache=args.hessian_cache,
        calibration_dtype=calibration_dtype,
        workers=args.workers,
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
        if m.summary_metrics:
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
    p_enc.add_argument("--codec", choices=ALL_CODECS, default="hybrid")
    p_enc.add_argument("--bits", type=int, default=4)
    p_enc.add_argument("--degree", type=int, default=7)
    p_enc.add_argument("--page-size", type=int, default=512)
    p_enc.add_argument("--num-knots", type=int, default=8)
    p_enc.add_argument("--dct-keep-ratio", type=float, default=0.25)
    p_enc.add_argument("--dct-block-size", type=int, default=16)
    p_enc.add_argument("--dct-page-layout", choices=("block_row", "role_major"), default="block_row",
                       help="dct_block: cut pages along block rows, or group same-frequency coefficients")
    p_enc.add_argument("--dct-curve", choices=("auto", "pchip", "chebyshev"), default="auto",
                       help="dct_block: per-page quantile curve (auto: pchip at 6+ bits, chebyshev below)")
    p_enc.add_argument("--trajectory-ratio", type=float, default=1.0)
    p_enc.add_argument("--trajectory-mode", choices=("spline", "chebyshev"), default="spline")
    p_enc.add_argument("--hybrid-sub-codec", choices=("quantile_curve", "spline_quantile", "dct_block"), default="quantile_curve")
    p_enc.add_argument("--x-spacing", choices=("uniform", "arc_length", "chebyshev_lobatto"), default="uniform")
    p_enc.add_argument("--extrapolate", choices=("clamp", "linear", "cubic"), default="linear")
    p_enc.add_argument("--lloyd-iters", type=int, default=10)
    p_enc.add_argument("--compensate", choices=COMPENSATION_MODES, default="none",
                       help="choose each weight's level from its layer's input statistics: "
                            "gptq (column-wise error feedback) or imatrix (importance-weighted codebooks)")
    p_enc.add_argument("--gptq-blocksize", type=int, default=128)
    p_enc.add_argument("--gptq-damp", type=float, default=0.01)
    p_enc.add_argument("--act-order", action="store_true",
                       help="gptq: quantize input channels by decreasing calibration energy")
    p_enc.add_argument("--calib-text-file", action="append",
                       help="UTF-8 text file to calibrate on (repeatable); default: WikiText-103 validation")
    p_enc.add_argument("--calib-samples", type=int, default=8, help="number of calibration sequences")
    p_enc.add_argument("--calib-length", type=int, default=1024, help="tokens per calibration sequence")
    p_enc.add_argument("--calib-seed", type=int, default=0)
    p_enc.add_argument("--calib-dtype", choices=("fp32", "bf16", "fp16"), default="fp32",
                       help="dtype the source model runs in while its inputs are measured")
    p_enc.add_argument("--hessian-cache", default=None,
                       help="directory for the per-layer input statistics (in memory when omitted)")
    p_enc.add_argument("--calib-layers-per-pass", type=int, default=0,
                       help="measure this many decoder layers per forward pass (0: all at once); needs --hessian-cache")
    p_enc.add_argument("--quantize-1d", action="store_true")
    p_enc.add_argument("--keep-embeddings-fp16", action="store_true")
    p_enc.add_argument("--no-tokenizer", action="store_true")
    p_enc.add_argument("--skip-metrics", action="store_true")
    p_enc.add_argument("--workers", type=int, default=1,
                       help="encoder worker threads for chunked page-codec fitting "
                            "(1 = sequential; 0 = auto: CPU count capped at 32)")
    p_enc.add_argument("--device", default=None)
    p_enc.add_argument("--quiet", action="store_true")
    p_enc.add_argument("--json", action="store_true")
    p_enc.set_defaults(func=_cmd_encode)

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
                            "(1 = sequential; 0 = auto: CPU count capped at 32)")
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
