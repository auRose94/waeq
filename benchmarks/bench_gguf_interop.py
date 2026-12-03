#!/usr/bin/env python3
"""Real-file validation suite for waeq <-> GGUF interoperability.

Validates:
  1. Reader dequantization SNR against FP16/BF16 SafeTensors references for two GGUF
     models (a GLM-4.5-Air IQ4_NL and a Qwen3.5 Q4_K_M), plus llama-quantize cross-check
     across all 12 quantized dequantizer types.
  2. GGUF -> .waeq import (two layers of a Qwen2.5-1.5B-Instruct Q8_0 GGUF) and archive
     checksum/manifest verification.
  3. .waeq -> GGUF export (Q8_0 and IQ4_NL) of a Qwen2.5-1.5B-Instruct archive with --like
     reference metadata, validated via llama-completion and llama-perplexity on CPU.

Input files come from the environment (sections whose inputs are unset are skipped):
  WAEQ_GGUF_GLM45_IQ4_NL, WAEQ_GGUF_GLM45_HF       a GLM-4.5-Air IQ4_NL GGUF and its HF checkpoint
  WAEQ_GGUF_QWEN35_Q4_K_M, WAEQ_GGUF_QWEN35_HF     a Qwen3.5 Q4_K_M GGUF and its HF checkpoint
  WAEQ_GGUF_QWEN_REF                               a Qwen2.5-1.5B-Instruct Q8_0 GGUF (metadata template)
  WAEQ_GGUF_QWEN_WAEQ                              a .waeq archive of that model
  WAEQ_GGUF_SCRATCH                                scratch directory (default ./waeq-gguf-scratch)
Results record file names only. Writes results/v2_gguf_interop.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks.bench_full_model import EVAL_TEXTS
from waeq.container import WaeqReader
from waeq.encoder import encode_safetensors_model
from waeq.gguf import GGMLType, GGUFValueType, GgufKV, GgufModelSource, GgufReader
from waeq.gguf_writer import export_waeq_to_gguf, quantize_tensor, write_gguf_from_tensors
from waeq.math_ops import compute_error_metrics
from waeq.safetensors_io import SafeTensorsModelSource
from waeq.types import CodecConfig

DEFAULT_SCRATCH = Path(os.environ.get("WAEQ_GGUF_SCRATCH", "waeq-gguf-scratch"))
DEFAULT_OUT_JSON = Path("results/v2_gguf_interop.json")


def _input(name: str) -> Path | None:
    """An optional input file from the environment; None leaves the section it belongs to out."""
    value = os.environ.get(name)
    return Path(value) if value else None


GLM45_GGUF = _input("WAEQ_GGUF_GLM45_IQ4_NL")
GLM45_HF = _input("WAEQ_GGUF_GLM45_HF")
QWEN35_GGUF = _input("WAEQ_GGUF_QWEN35_Q4_K_M")
QWEN35_HF = _input("WAEQ_GGUF_QWEN35_HF")
QWEN_WAEQ = _input("WAEQ_GGUF_QWEN_WAEQ")
QWEN_REF_GGUF = _input("WAEQ_GGUF_QWEN_REF")

_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")


def _cpu_llama_env() -> dict[str, str]:
    env = dict(os.environ)
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    return env


def validate_reader_snr() -> dict[str, Any]:
    """Compare GgufModelSource dequantized tensors against FP16 SafeTensors references."""
    specs = [
        (
            "glm45air_iq4_nl",
            GLM45_GGUF,
            GLM45_HF,
            [
                ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.weight"),
                ("model.layers.0.self_attn.k_proj.weight", "model.layers.0.self_attn.k_proj.weight"),
                ("model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.v_proj.weight"),
                ("model.layers.0.self_attn.o_proj.weight", "model.layers.0.self_attn.o_proj.weight"),
                ("model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.gate_proj.weight"),
                ("model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.up_proj.weight"),
                ("model.layers.0.mlp.down_proj.weight", "model.layers.0.mlp.down_proj.weight"),
                ("model.layers.1.self_attn.v_proj.weight", "model.layers.1.self_attn.v_proj.weight"),
                ("model.layers.0.input_layernorm.weight", "model.layers.0.input_layernorm.weight"),
            ],
        ),
        (
            "qwen35_q4_k_m",
            QWEN35_GGUF,
            QWEN35_HF,
            [
                ("model.layers.31.self_attn.q_proj.weight", "model.language_model.layers.31.self_attn.q_proj.weight"),
                ("model.layers.31.self_attn.v_proj.weight", "model.language_model.layers.31.self_attn.v_proj.weight"),
                ("model.layers.31.self_attn.o_proj.weight", "model.language_model.layers.31.self_attn.o_proj.weight"),
                ("model.layers.0.mlp.gate_proj.weight", "model.language_model.layers.0.mlp.gate_proj.weight"),
                ("model.layers.0.mlp.up_proj.weight", "model.language_model.layers.0.mlp.up_proj.weight"),
                ("model.layers.0.mlp.down_proj.weight", "model.language_model.layers.0.mlp.down_proj.weight"),
                ("model.layers.31.mlp.down_proj.weight", "model.language_model.layers.31.mlp.down_proj.weight"),
            ],
        ),
    ]

    out: dict[str, Any] = {}
    specs = [spec for spec in specs if spec[1] is not None and spec[2] is not None]
    for model_key, gguf_path, hf_path, tensor_pairs in specs:
        rows: list[dict[str, Any]] = []
        with GgufModelSource(gguf_path) as gsrc:
            hsrc = SafeTensorsModelSource(hf_path)
            for g_hf, h_name in tensor_pairs:
                gt = gsrc.get_tensor(g_hf)
                ht = hsrc.get_tensor(h_name).float()
                rmse, rel_l2, max_abs, cos, snr = compute_error_metrics(ht, gt)
                rows.append(
                    {
                        "tensor": g_hf,
                        "gguf_name": gsrc.gguf_name_for(g_hf),
                        "hf_ref_name": h_name,
                        "ggml_type": gsrc.tensor_dtypes[g_hf],
                        "shape": list(gt.shape),
                        "snr_db": None if not np.isfinite(snr) else round(float(snr), 4),
                        "cosine_sim": round(float(cos), 6),
                        "rmse": round(float(rmse), 6),
                        "rel_l2": round(float(rel_l2), 6),
                        "max_abs_err": round(float(max_abs), 6),
                    }
                )
                del gt, ht
        gc.collect()
        out[model_key] = {
            "gguf_file": gguf_path.name,
            "hf_reference": hf_path.name,
            "tensors": rows,
        }
    return out


def validate_llama_quantize_oracle(scratch_dir: Path) -> dict[str, Any]:
    """Cross-check all 12 quantized dequantizers and 4 quantizers against C++ llama-quantize."""
    qdir = scratch_dir / "qcheck"
    qdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    h_dim, i_dim, vocab = 256, 512, 256
    tensors = {
        "token_embd.weight": rng.standard_normal((vocab, h_dim)).astype(np.float32) * 0.05,
        "output.weight": rng.standard_normal((vocab, h_dim)).astype(np.float32) * 0.05,
        "output_norm.weight": np.ones((h_dim,), dtype=np.float32),
        "blk.0.attn_norm.weight": np.ones((h_dim,), dtype=np.float32),
        "blk.0.ffn_norm.weight": np.ones((h_dim,), dtype=np.float32),
        "blk.0.attn_q.weight": rng.standard_normal((h_dim, h_dim)).astype(np.float32) * 0.05,
        "blk.0.attn_k.weight": rng.standard_normal((h_dim, h_dim)).astype(np.float32) * 0.05,
        "blk.0.attn_v.weight": rng.standard_normal((h_dim, h_dim)).astype(np.float32) * 0.05,
        "blk.0.attn_output.weight": rng.standard_normal((h_dim, h_dim)).astype(np.float32) * 0.05,
        "blk.0.ffn_gate.weight": rng.standard_normal((i_dim, h_dim)).astype(np.float32) * 0.05,
        "blk.0.ffn_up.weight": rng.standard_normal((i_dim, h_dim)).astype(np.float32) * 0.05,
        "blk.0.ffn_down.weight": rng.standard_normal((h_dim, i_dim)).astype(np.float32) * 0.05,
    }
    kvs = [
        GgufKV("general.architecture", GGUFValueType.STRING, "llama"),
        GgufKV("general.name", GGUFValueType.STRING, "qcheck"),
        GgufKV("general.file_type", GGUFValueType.UINT32, 1),
        GgufKV("llama.context_length", GGUFValueType.UINT32, 512),
        GgufKV("llama.embedding_length", GGUFValueType.UINT32, h_dim),
        GgufKV("llama.block_count", GGUFValueType.UINT32, 1),
        GgufKV("llama.feed_forward_length", GGUFValueType.UINT32, i_dim),
        GgufKV("llama.attention.head_count", GGUFValueType.UINT32, 4),
        GgufKV("llama.attention.head_count_kv", GGUFValueType.UINT32, 4),
        GgufKV("llama.attention.layer_norm_rms_epsilon", GGUFValueType.FLOAT32, 1e-6),
        GgufKV("llama.rope.dimension_count", GGUFValueType.UINT32, h_dim // 4),
        GgufKV("llama.vocab_size", GGUFValueType.UINT32, vocab),
    ]
    f16_path = qdir / "ref_f16.gguf"
    write_gguf_from_tensors(f16_path, tensors, kvs, default_type=GGMLType.F16)
    with GgufReader(f16_path) as rf:
        w_f16 = rf.read_tensor_numpy("blk.0.ffn_gate.weight")

    env = _cpu_llama_env()
    dequant_rows: list[dict[str, Any]] = []
    quant_parity: dict[str, Any] = {}
    q_specs = [
        ("Q4_0", GGMLType.Q4_0),
        ("Q4_1", GGMLType.Q4_1),
        ("Q5_0", GGMLType.Q5_0),
        ("Q5_1", GGMLType.Q5_1),
        ("Q8_0", GGMLType.Q8_0),
        ("Q2_K", GGMLType.Q2_K),
        ("Q3_K_S", GGMLType.Q3_K),
        ("Q4_K_S", GGMLType.Q4_K),
        ("Q5_K_S", GGMLType.Q5_K),
        ("Q6_K", GGMLType.Q6_K),
        ("IQ4_NL", GGMLType.IQ4_NL),
        ("IQ4_XS", GGMLType.IQ4_XS),
    ]
    for cli_qtype, expected_gtype in q_specs:
        qpath = qdir / f"out_{cli_qtype}.gguf"
        subprocess.run(
            ["llama-quantize", str(f16_path), str(qpath), cli_qtype, "4"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        with GgufReader(qpath) as rq:
            info = rq.tensors["blk.0.ffn_gate.weight"]
            recon = rq.read_tensor_numpy("blk.0.ffn_gate.weight")
            _, _, max_abs, cos, snr = compute_error_metrics(
                torch.from_numpy(w_f16), torch.from_numpy(recon)
            )
            dequant_rows.append(
                {
                    "cli_type": cli_qtype,
                    "ggml_type": info.ggml_type.name,
                    "snr_db": round(float(snr), 4),
                    "cosine_sim": round(float(cos), 6),
                    "max_abs_err": round(float(max_abs), 6),
                }
            )
            if expected_gtype in (GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.IQ4_NL):
                llama_raw = rq.raw_tensor_bytes("blk.0.ffn_gate.weight")
                our_raw = quantize_tensor(w_f16, expected_gtype)
                exact_pct = 100.0 * float(
                    np.mean(np.frombuffer(llama_raw, np.uint8) == np.frombuffer(our_raw, np.uint8))
                )
                quant_parity[expected_gtype.name] = {
                    "byte_exact_pct": round(exact_pct, 4),
                    "n_bytes": len(our_raw),
                }

    return {"dequant_types": dequant_rows, "quantizer_vs_llama_quantize": quant_parity}


def validate_gguf_import(scratch_dir: Path) -> dict[str, Any]:
    """Encode layers 0-1 of Qwen2.5-1.5B-Instruct Q8_0 GGUF into a .waeq archive and inspect."""
    if QWEN_REF_GGUF is None:
        return {"skipped": "WAEQ_GGUF_QWEN_REF is not set"}
    out_waeq = scratch_dir / "qwen25_from_gguf_layers01.waeq"
    cfg = CodecConfig(
        codec="hybrid",
        trajectory_mode="spline",
        hybrid_sub_codec="spline_quantile",
        bits=6,
        num_knots=8,
        page_size=512,
    )
    report = encode_safetensors_model(
        QWEN_REF_GGUF,
        out_waeq,
        cfg,
        device="cpu",
        bundle_tokenizer=False,
        compute_metrics=True,
        tensor_filter=lambda name: name.startswith(("model.layers.0.", "model.layers.1.")),
    )
    with WaeqReader(out_waeq) as reader:
        ok = reader.verify_checksum()
        m = reader.manifest
        trajs = [e for e in m.entries if e.kind == "trajectory"]
        standalones = [e for e in m.entries if e.kind == "tensor"]
        return {
            "source_gguf": QWEN_REF_GGUF.name,
            "output_waeq": out_waeq.name,
            "model_type": m.model_config.get("model_type"),
            "trajectory_groups": len(trajs),
            "standalone_tensors": len(standalones),
            "total_params": m.total_params,
            "compression_ratio": round(m.compression_ratio, 4),
            "bits_per_param": round(m.bits_per_param, 4),
            "checksum_verified": ok,
            "summary_metrics": m.summary_metrics,
            "elapsed_sec": round(report.elapsed_sec, 3),
        }


def _run_llama_completion(model_path: Path, prompt: str, n_predict: int = 24, threads: int = 6) -> str:
    res = subprocess.run(
        [
            "llama-completion",
            "-m",
            str(model_path),
            "-p",
            prompt,
            "-n",
            str(n_predict),
            "--temp",
            "0",
            "-ngl",
            "0",
            "-t",
            str(threads),
            "-dev",
            "none",
            "--no-conversation",
        ],
        env=_cpu_llama_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _run_llama_perplexity(model_path: Path, text_path: Path, ctx: int = 256, threads: int = 6) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            "llama-perplexity",
            "-m",
            str(model_path),
            "-f",
            str(text_path),
            "-c",
            str(ctx),
            "-ngl",
            "0",
            "-t",
            str(threads),
            "-dev",
            "none",
        ],
        env=_cpu_llama_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    combined = res.stdout + "\n" + res.stderr
    m = _PPL_RE.search(combined)
    if m is None:
        raise RuntimeError(f"Could not parse perplexity from llama-perplexity output:\n{combined[-1000:]}")
    return {
        "ppl": float(m.group(1)),
        "ppl_stderr": float(m.group(2)),
        "ctx": ctx,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def validate_waeq_export(scratch_dir: Path, *, reuse_exports: bool = False) -> dict[str, Any]:
    """Export Qwen2.5-1.5B .waeq archive to Q8_0 and IQ4_NL, then run llama.cpp completion & PPL."""
    if QWEN_WAEQ is None or QWEN_REF_GGUF is None:
        return {"skipped": "WAEQ_GGUF_QWEN_WAEQ and WAEQ_GGUF_QWEN_REF are not both set"}
    q8_path = scratch_dir / "qwen25_1.5b_waeq_q8_0.gguf"
    iq4_path = scratch_dir / "qwen25_1.5b_waeq_iq4_nl.gguf"
    eval_txt = scratch_dir / "eval_texts.txt"
    eval_txt.write_text("\n\n".join(EVAL_TEXTS) + "\n", encoding="utf-8")

    exports_info: dict[str, Any] = {}
    for label, out_path, qtype in [
        ("waeq_q8_0", q8_path, "Q8_0"),
        ("waeq_iq4_nl", iq4_path, "IQ4_NL"),
    ]:
        if reuse_exports and out_path.is_file():
            with GgufReader(out_path) as r:
                tcounts: dict[str, int] = {}
                for info in r.tensors.values():
                    tcounts[info.ggml_type.name] = tcounts.get(info.ggml_type.name, 0) + 1
                exports_info[label] = {
                    "file": out_path.name,
                    "type": qtype,
                    "tensor_count": len(r.tensors),
                    "file_bytes": out_path.stat().st_size,
                    "type_counts": dict(sorted(tcounts.items())),
                    "reused": True,
                }
        else:
            rep = export_waeq_to_gguf(
                QWEN_WAEQ,
                out_path,
                like_path=QWEN_REF_GGUF,
                tensor_type=qtype,
                device="cpu",
            )
            exports_info[label] = {
                "file": out_path.name,
                "type": qtype,
                "tensor_count": rep.tensor_count,
                "total_params": rep.total_params,
                "file_bytes": rep.file_bytes,
                "type_counts": rep.type_counts,
                "export_elapsed_sec": round(rep.elapsed_sec, 3),
                "reused": False,
            }
            gc.collect()

    prompt = "The capital of France is"
    models = [
        ("ref_q8_0", QWEN_REF_GGUF),
        ("waeq_q8_0", q8_path),
        ("waeq_iq4_nl", iq4_path),
    ]
    eval_results: dict[str, Any] = {}
    for label, mpath in models:
        sample = _run_llama_completion(mpath, prompt, n_predict=24, threads=6)
        ppl_info = _run_llama_perplexity(mpath, eval_txt, ctx=256, threads=6)
        eval_results[label] = {
            "model_file": mpath.name,
            "file_bytes": mpath.stat().st_size,
            "prompt": prompt,
            "completion": sample,
            **ppl_info,
        }

    ref_ppl = eval_results["ref_q8_0"]["ppl"]
    for label in ("waeq_q8_0", "waeq_iq4_nl"):
        eval_results[label]["ppl_ratio_vs_ref"] = round(eval_results[label]["ppl"] / ref_ppl, 4)

    return {
        "source_waeq": QWEN_WAEQ.name,
        "reference_gguf": QWEN_REF_GGUF.name,
        "eval_text_source": "benchmarks.bench_full_model.EVAL_TEXTS (8 passages)",
        "exports": exports_info,
        "llama_cpp_eval": eval_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate waeq <-> GGUF interoperability on real files.")
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--reuse-exports", action="store_true")
    args = parser.parse_args(argv)

    args.scratch.mkdir(parents=True, exist_ok=True)
    print("[1/4] Validating GGUF reader SNR against SafeTensors references...", file=sys.stderr)
    reader_snr = validate_reader_snr()
    print("[2/4] Cross-checking 12 dequantizers & 4 quantizers against llama-quantize...", file=sys.stderr)
    oracle = validate_llama_quantize_oracle(args.scratch)
    print("[3/4] Validating GGUF -> .waeq import on Qwen2.5-1.5B layers 0-1...", file=sys.stderr)
    gguf_import = validate_gguf_import(args.scratch)
    print("[4/4] Validating .waeq -> GGUF export (Q8_0 & IQ4_NL) + llama.cpp completion & PPL...", file=sys.stderr)
    waeq_export = validate_waeq_export(args.scratch, reuse_exports=args.reuse_exports)

    payload = {
        "reader_snr": reader_snr,
        "llama_quantize_oracle": oracle,
        "gguf_import_validation": gguf_import,
        "waeq_export_validation": waeq_export,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote validation results to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
