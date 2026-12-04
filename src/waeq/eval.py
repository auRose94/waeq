"""Evaluation harness for equation-quantized models: perplexity, logit parity, and codec comparison."""
from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from waeq.codecs import decode_tensor, decode_trajectory_all, encode_tensor, encode_trajectory, is_trajectory_codec
from waeq.math_ops import compute_error_metrics
from waeq.runtime import EquationCausalLM
from waeq.safetensors_io import SafeTensorsModelSource, group_layer_tensors
from waeq.types import CodecConfig


@dataclass(frozen=True)
class PerplexityResult:
    """Paired next-token cross-entropy loss and perplexity over token windows."""

    mean_nll: float
    perplexity: float
    num_tokens: int


@dataclass(frozen=True)
class ParityReport:
    """Comparison between an FP16 HuggingFace source model and its .waeq equation runtime."""

    source_ppl: PerplexityResult
    waeq_ppl: PerplexityResult
    ppl_ratio: float
    mean_logit_mae: float
    mean_logit_cos: float
    top1_agreement: float
    compression_ratio: float
    bits_per_param: float
    fp16_bytes_per_equation_byte: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_nll": round(self.source_ppl.mean_nll, 6),
            "source_ppl": round(self.source_ppl.perplexity, 4),
            "waeq_nll": round(self.waeq_ppl.mean_nll, 6),
            "waeq_ppl": round(self.waeq_ppl.perplexity, 4),
            "ppl_ratio": round(self.ppl_ratio, 4),
            "mean_logit_mae": round(self.mean_logit_mae, 6),
            "mean_logit_cos": round(self.mean_logit_cos, 6),
            "top1_agreement": round(self.top1_agreement, 4),
            "compression_ratio": round(self.compression_ratio, 4),
            "bits_per_param": round(self.bits_per_param, 4),
            "fp16_bytes_per_equation_byte": round(self.fp16_bytes_per_equation_byte, 4),
        }


@torch.no_grad()
def evaluate_nll(
    model_forward,
    token_batches: list[torch.Tensor],
) -> PerplexityResult:
    """Evaluate exact next-token negative log-likelihood over token batches (each (B, T))."""
    total_nll = 0.0
    total_tokens = 0
    for batch in token_batches:
        if batch.ndim == 1:
            batch = batch.unsqueeze(0)
        if batch.shape[1] < 2:
            continue
        out = model_forward(batch)
        logits = out.logits[:, :-1, :].float()
        targets = batch[:, 1:].to(logits.device)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tokens += int(targets.numel())

    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(min(mean_nll, 50.0))
    return PerplexityResult(mean_nll=mean_nll, perplexity=ppl, num_tokens=total_tokens)


def token_speeds(stamps: list[float], started: float) -> dict[str, float]:
    """How fast tokens came out, from the moments they did.

    `stamps` holds the moment each token appeared and `started` the moment generation
    began. The first token pays for the prompt, so the rate is taken over the ones after
    it; a lone token has a latency and no rate.
    """
    gaps = [later - earlier for earlier, later in zip(stamps, stamps[1:])]
    return {
        "tokens": len(stamps),
        "first_token_sec": stamps[0] - started if stamps else math.nan,
        "steady_tokens_per_sec": len(gaps) / sum(gaps) if gaps else math.nan,
        "median_token_ms": 1000.0 * statistics.median(gaps) if gaps else math.nan,
    }


@torch.no_grad()
def compare_source_vs_waeq(
    source_model_dir: str | os.PathLike[str],
    waeq_path: str | os.PathLike[str],
    token_batches: list[torch.Tensor],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float16,
) -> ParityReport:
    """Compare FP16 HuggingFace source model vs .waeq runtime on paired token batches."""
    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    eff_dtype = torch.float32 if (dev.type == "cpu" and dtype == torch.float16) else dtype

    src_model = AutoModelForCausalLM.from_pretrained(str(source_model_dir), dtype=eff_dtype).to(dev)
    src_model.eval()

    src_logits_list: list[torch.Tensor] = []

    def _src_fwd(b: torch.Tensor):
        out = src_model(input_ids=b.to(dev), use_cache=False)
        src_logits_list.append(out.logits.detach().float().cpu())
        return out

    src_ppl = evaluate_nll(_src_fwd, token_batches)
    del src_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    with EquationCausalLM.from_waeq(waeq_path, device=dev, dtype=eff_dtype) as eq_lm:
        eq_lm.store.stats.reset()
        waeq_logits_list: list[torch.Tensor] = []

        def _waeq_fwd(b: torch.Tensor):
            out = eq_lm.forward(b, use_cache=False)
            waeq_logits_list.append(out.logits.detach().float().cpu())
            return out

        waeq_ppl = evaluate_nll(_waeq_fwd, token_batches)
        fp16_per_eq_byte = eq_lm.store.stats.fp16_bytes_per_equation_byte
        comp_ratio = eq_lm.reader.manifest.compression_ratio
        bpp = eq_lm.reader.manifest.bits_per_param

    maes, coss, top1s = [], [], []
    for sl, wl in zip(src_logits_list, waeq_logits_list):
        maes.append(float((wl - sl).abs().mean().item()))
        coss.append(float(F.cosine_similarity(sl.reshape(-1, sl.shape[-1]), wl.reshape(-1, wl.shape[-1]), dim=-1).mean().item()))
        top1s.append(float((sl.argmax(dim=-1) == wl.argmax(dim=-1)).float().mean().item()))

    return ParityReport(
        source_ppl=src_ppl,
        waeq_ppl=waeq_ppl,
        ppl_ratio=waeq_ppl.perplexity / max(1e-9, src_ppl.perplexity),
        mean_logit_mae=sum(maes) / max(1, len(maes)),
        mean_logit_cos=sum(coss) / max(1, len(coss)),
        top1_agreement=sum(top1s) / max(1, len(top1s)),
        compression_ratio=comp_ratio,
        bits_per_param=bpp,
        fp16_bytes_per_equation_byte=fp16_per_eq_byte,
    )


def benchmark_codecs_on_source(
    source_path: str | os.PathLike[str],
    configs: list[tuple[str, CodecConfig]],
    *,
    device: torch.device | str = "cpu",
    max_tensors: int | None = None,
) -> list[dict[str, Any]]:
    """Measure reconstruction fidelity & compression across multiple equation codecs on a source."""
    source = SafeTensorsModelSource(source_path)
    results: list[dict[str, Any]] = []

    for label, cfg in configs:
        total_src = 0
        total_enc = 0
        total_params = 0
        weighted_mse = 0.0
        weighted_cos = 0.0

        if is_trajectory_codec(cfg.codec):
            groups, standalone = group_layer_tensors(source.tensor_shapes, min_dim=2)
            count = 0
            for gname, members in groups.items():
                if max_tensors is not None and count >= max_tensors:
                    break
                tensors = [source.get_tensor(m, device=device) for _, m in members]
                blob = encode_trajectory(gname, tensors, cfg)
                recons = decode_trajectory_all(blob, device=device, dtype=torch.float32)
                tgt = torch.stack([t.float() for t in tensors], dim=0)
                rec = torch.stack(recons, dim=0)
                rmse, _, _, cos, _ = compute_error_metrics(tgt, rec)
                n = int(tgt.numel())
                total_params += n
                total_src += blob.source_fp16_bytes
                total_enc += blob.payload_bytes
                weighted_mse += (rmse ** 2) * n
                weighted_cos += cos * n
                count += 1
        else:
            count = 0
            for name in source.tensor_names:
                shape = source.tensor_shapes[name]
                if len(shape) < 2:
                    continue
                if max_tensors is not None and count >= max_tensors:
                    break
                t = source.get_tensor(name, device=device)
                blob = encode_tensor(name, t, cfg)
                rec = decode_tensor(blob, device=device, dtype=torch.float32)
                rmse, _, _, cos, _ = compute_error_metrics(t, rec)
                n = int(t.numel())
                total_params += n
                total_src += blob.source_fp16_bytes
                total_enc += blob.payload_bytes
                weighted_mse += (rmse ** 2) * n
                weighted_cos += cos * n
                count += 1

        global_rmse = math.sqrt(weighted_mse / max(1, total_params))
        results.append(
            {
                "label": label,
                "codec": cfg.codec,
                "params": total_params,
                "source_fp16_bytes": total_src,
                "encoded_bytes": total_enc,
                "compression_ratio": round(total_src / max(1, total_enc), 4),
                "bits_per_param": round((total_enc * 8.0) / max(1, total_params), 4),
                "rmse": global_rmse,
                "cosine_sim": round(weighted_cos / max(1, total_params), 6),
            }
        )

    return results
