"""End-to-end F16 SafeTensors -> .waeq equation encoder pipeline."""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from collections import Counter
from dataclasses import dataclass, replace

import torch

from waeq.codecs import (
    decode_tensor,
    decode_trajectory_all,
    encode_tensor,
    encode_trajectory,
    is_trajectory_codec,
)
from waeq.codecs.base import resolve_workers, torch_thread_pool
from waeq.codecs.dct_block import encode_dct_block
from waeq.codecs.entropy_levels import encode_entropy_levels
from waeq.codecs.layer_trajectory import encode_hybrid_trajectory
from waeq.codecs.passthrough import encode_passthrough
from waeq.codecs.quantile_curve import encode_quantile_curve
from waeq.codecs.spline_quantile import encode_spline_quantile
from waeq.compensate import (
    DEFAULT_CALIBRATION_LABEL,
    Compensator,
    calibration_batches_from_texts,
    check_compensation_config,
    collect_hessian_store,
    default_calibration_text,
)
from waeq.container import WaeqWriter, encode_tokenizer_files
from waeq.math_ops import compute_error_metrics
from waeq.safetensors_io import (
    group_layer_tensors,
    is_embedding_or_head,
)
from waeq.sources import ModelSource, open_model_source
from waeq.types import CodecConfig, EncodedBlob, ModelManifest, TensorMetrics


@dataclass(frozen=True)
class EncodeReport:
    """Summary returned by encode_safetensors_model."""

    output_path: str
    manifest: ModelManifest
    tensor_metrics: tuple[TensorMetrics, ...]
    elapsed_sec: float


def _should_passthrough(name: str, shape: tuple[int, ...], config: CodecConfig) -> bool:
    if config.codec == "passthrough":
        return True
    if config.keep_1d_fp16 and len(shape) <= 1:
        return True
    if config.keep_embeddings_fp16 and is_embedding_or_head(name):
        return True
    if config.keep_small_fp16:
        # a tensor this small is a rule and not a mass of weights: what it decides is not
        # averaged over its many entries, so it is kept as it is
        held = 1
        for extent in shape:
            held *= int(extent)
        if held <= config.keep_small_fp16:
            return True
    return False


def _prepare_compensator(
    source: ModelSource,
    config: CodecConfig,
    tensor_names: list[str],
    *,
    calibration_texts: Sequence[str] | None,
    hessian_cache: str | os.PathLike[str] | None,
    calibration_dtype: torch.dtype,
    keep_hessians: bool,
    progress_cb: Callable[[str, int, int], None] | None,
) -> tuple[CodecConfig, Compensator | None]:
    """Collect the input statistics that `config.compensate` needs; (config, None) if it is "none"."""
    if config.compensate == "none":
        return config, None
    check_compensation_config(config)
    if source.model_dir is None:
        raise ValueError("error compensation needs a model directory: it loads the tokenizer and the model for calibration")
    if not config.calibration:
        config = replace(config, calibration="custom text" if calibration_texts else DEFAULT_CALIBRATION_LABEL)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(source.model_dir))
    if calibration_texts is None:
        calibration_texts = [default_calibration_text()]
    batches = calibration_batches_from_texts(
        tokenizer,
        list(calibration_texts),
        count=config.calibration_samples,
        length=config.calibration_length,
        seed=config.calibration_seed,
    )
    store = collect_hessian_store(
        source.model_dir,
        batches,
        tensor_names=tensor_names,
        cache_dir=hessian_cache,
        layers_per_pass=config.calibration_layers_per_pass,
        dtype=calibration_dtype,
        progress_cb=progress_cb,
    )
    return config, Compensator(config, store, drop_after_use=not keep_hessians)


def _check_bit_plan(bit_plan: Mapping[str, int], names: Sequence[str]) -> dict[str, int]:
    """Validate a {tensor name: bits} plan against the tensors being encoded."""
    unknown = sorted(set(bit_plan) - set(names))
    if unknown:
        raise ValueError(f"the bit plan names {len(unknown)} tensors that are not being encoded, e.g. {unknown[:3]}")
    plan = {}
    for name, bits in bit_plan.items():
        if not isinstance(bits, int) or isinstance(bits, bool) or not 1 <= bits <= 8:
            raise ValueError(f"bit plan for {name!r} must be an integer in 1..8, got {bits!r}")
        plan[name] = int(bits)
    return plan


def _encode_page_tensor(
    name: str,
    tensor: torch.Tensor,
    config: CodecConfig,
    executor: ThreadPoolExecutor | None,
    **page_kwargs,
) -> EncodedBlob:
    """Encode one standalone tensor with the same codec dispatch as encode_tensor.

    The per-page codecs accept an executor, and the curve ones fit their pages in chunks on
    the pool (byte-identical results); `page_kwargs` (compensation) takes the whole-tensor
    path inside them. Every other codec is dispatched unchanged.
    """
    codec_name = config.codec
    if codec_name == "hybrid":
        codec_name = config.hybrid_sub_codec
    elif codec_name in ("layer_chebyshev", "layer_spline"):
        return encode_tensor(name, tensor, config)
    if codec_name == "quantile_curve":
        return encode_quantile_curve(name, tensor, config, executor=executor, **page_kwargs)
    if codec_name == "spline_quantile":
        return encode_spline_quantile(name, tensor, config, executor=executor, **page_kwargs)
    if codec_name == "dct_block":
        return encode_dct_block(name, tensor, config, executor=executor)
    if codec_name == "entropy_levels":
        return encode_entropy_levels(name, tensor, config, executor=executor, **page_kwargs)
    return encode_tensor(name, tensor, config, **page_kwargs)


class _GroupPrefetcher:
    """Preload the next trajectory group's source tensors in a background thread.

    Overlaps checkpoint I/O (and safetensors dequantization) with pool encoding so no
    core sits idle waiting on disk between groups. The cost is one extra group of
    tensors resident while the current group encodes.
    """

    def __init__(self, source: ModelSource, device: torch.device | str) -> None:
        self._source = source
        self._device = device
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="waeq-prefetch")
        self._pending: Future | None = None

    def request(self, member_names: Sequence[str]) -> None:
        if self._pending is not None:
            raise RuntimeError("a group prefetch is already pending")
        self._pending = self._executor.submit(
            lambda: [self._source.get_tensor(n, device=self._device) for n in member_names]
        )

    def take(self) -> list[torch.Tensor]:
        if self._pending is None:
            raise RuntimeError("no group prefetch was requested")
        try:
            return self._pending.result()
        finally:
            self._pending = None

    def close(self) -> None:
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None
        self._executor.shutdown(wait=True)


def encode_safetensors_model(
    source_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    config: CodecConfig,
    *,
    device: torch.device | str = "cpu",
    bundle_tokenizer: bool = True,
    compute_metrics: bool = True,
    progress_cb: Callable[[str, int, int], None] | None = None,
    tensor_filter: Callable[[str], bool] | None = None,
    calibration_texts: Sequence[str] | None = None,
    hessian_cache: str | os.PathLike[str] | None = None,
    calibration_dtype: torch.dtype = torch.float32,
    keep_hessians: bool = False,
    workers: int | None = 1,
    prefetch: bool = True,
    bit_plan: Mapping[str, int] | None = None,
    payload_to: str | os.PathLike[str] | None = None,
) -> EncodeReport:
    """Stream an F16 SafeTensors model into a standalone .waeq equation archive.

    Args:
        source_path: Path to HuggingFace model directory or .safetensors file.
        output_path: Destination .waeq archive path.
        config: Equation codec configuration.
        device: Compute device for curve fitting ("cpu" or "cuda").
        bundle_tokenizer: Embed tokenizer JSON/vocab files inside the .waeq manifest.
        compute_metrics: Measure reconstruction RMSE/cosine/SNR during encoding.
        progress_cb: Optional callback(item_name, completed_items, total_items).
        tensor_filter: Optional predicate selecting which tensors to encode. A filtered
            archive is a measurement artifact: its manifest covers only the selected
            tensors and it cannot be loaded for generation.
        calibration_texts: Texts for error compensation (`config.compensate`); WikiText-103
            validation when None.
        hessian_cache: Directory for the per-layer input statistics; in memory when None.
            They are collected again for every archive unless `keep_hessians` is set.
        calibration_dtype: Dtype the source model runs in while collecting them.
        keep_hessians: Leave the cached statistics in place after encoding, so that a
            directory with every H can be reused for another archive (or removed by hand).
        workers: Worker threads for the per-page codecs' chunked fitting. 1 (the
            default) keeps today's sequential whole-tensor behaviour; 0 or None means
            auto (os.cpu_count() capped at 32). The pool runs torch ops single-threaded
            per worker and the archive bytes are identical for any worker count. An
            archive with error compensation always takes the whole-tensor path (the
            column loop wants all of torch's threads), so `workers` only preloads there.
        prefetch: With workers > 1, load the next trajectory group's tensors in a
            background thread while the current group encodes.
        bit_plan: Mixed precision: {tensor name: bits} for matrices to encode at a width
            other than `config.bits`. Each layer of a trajectory keeps its own width in the
            archive, so nothing else changes. See `waeq.bitplan` for planning one.
        payload_to: A file the payload is written to as it is made, for an archive too large for
            memory; removed once it is in the archive. None holds it in memory until then.

    Returns:
        EncodeReport containing the finalized ModelManifest and per-item metrics.
    """
    t0 = time.perf_counter()
    source = open_model_source(source_path)
    tok_files = encode_tokenizer_files(source.model_dir) if bundle_tokenizer else {}

    use_trajectories = is_trajectory_codec(config.codec)
    shapes = {
        name: shape
        for name, shape in source.tensor_shapes.items()
        if tensor_filter is None or tensor_filter(name)
    }
    config, compensator = _prepare_compensator(
        source, config, list(shapes),
        calibration_texts=calibration_texts, hessian_cache=hessian_cache,
        calibration_dtype=calibration_dtype, keep_hessians=keep_hessians, progress_cb=progress_cb,
    )

    writer = WaeqWriter(
        codec_config=config,
        model_config=source.model_config,
        tokenizer_files=tok_files,
        tied_weights=source.tied_weights,
        payload_to=payload_to,
    )

    if use_trajectories:
        traj_groups, standalone_names = group_layer_tensors(shapes, min_dim=2)
    else:
        traj_groups, standalone_names = {}, sorted(shapes)
    plan = _check_bit_plan(bit_plan, list(shapes)) if bit_plan else {}

    def _config_for(name: str) -> CodecConfig:
        return replace(config, bits=plan[name]) if name in plan else config

    num_workers = resolve_workers(workers)
    prefetcher = _GroupPrefetcher(source, device) if num_workers > 1 and prefetch else None
    # Error compensation picks each weight's level in a Python column loop over the whole
    # matrix; pinning torch to one thread per worker would only slow that down.
    pool_workers = 1 if compensator is not None else num_workers

    total_items = len(traj_groups) + len(standalone_names)
    done = 0
    metrics_list: list[TensorMetrics] = []

    try:
        # 1. Encode cross-layer trajectories W(X) across layer axis X
        group_items = list(traj_groups.items())
        if prefetcher is not None and group_items:
            prefetcher.request([name for _, name in group_items[0][1]])
        for group_i, (group_name, members) in enumerate(group_items):
            layer_indices = [idx for idx, _ in members]
            member_names = tuple(name for _, name in members)
            if prefetcher is not None:
                tensors = prefetcher.take()
                if group_i + 1 < len(group_items):
                    prefetcher.request([name for _, name in group_items[group_i + 1][1]])
            else:
                tensors = [source.get_tensor(name, device=device) for name in member_names]
            sub_configs = [_config_for(n) for n in member_names] if plan else None
            sub_kwargs = (
                compensator.trajectory_kwargs(member_names, tensors, sub_configs) if compensator is not None else None
            )
            with torch_thread_pool(pool_workers) as executor:
                if config.codec == "hybrid":
                    blob = encode_hybrid_trajectory(
                        group_name,
                        tensors,
                        config,
                        layer_indices=layer_indices,
                        sub_kwargs=sub_kwargs,
                        sub_configs=sub_configs,
                        executor=executor,
                    )
                else:
                    blob = encode_trajectory(group_name, tensors, config, layer_indices=layer_indices)
            del sub_kwargs, sub_configs
            writer.add_blob(blob, kind="trajectory", member_names=member_names)

            if compute_metrics:
                recons = decode_trajectory_all(blob, device=device, dtype=torch.float32)
                target_stack = torch.stack([t.float() for t in tensors], dim=0)
                recon_stack = torch.stack(recons, dim=0)
                rmse, rel_l2, max_abs, cos, snr = compute_error_metrics(target_stack, recon_stack)
                metrics_list.append(
                    TensorMetrics(
                        name=group_name,
                        codec=blob.codec,
                        numel=int(target_stack.numel()),
                        source_fp16_bytes=blob.source_fp16_bytes,
                        encoded_bytes=blob.payload_bytes,
                        rmse=rmse,
                        rel_l2=rel_l2,
                        max_abs_err=max_abs,
                        cosine_sim=cos,
                        snr_db=snr,
                    )
                )
            del tensors
            done += 1
            if progress_cb is not None:
                progress_cb(group_name, done, total_items)

        # 2. Encode standalone tensors (embeddings, norms, or all tensors for per-tensor codecs)
        for name in standalone_names:
            tensor = source.get_tensor(name, device=device)
            if _should_passthrough(name, tuple(tensor.shape), config):
                blob = encode_passthrough(name, tensor, config)
            else:
                tensor_config = _config_for(name)
                page_kwargs = (
                    compensator.page_kwargs(name, tensor, tensor_config) if compensator is not None else {}
                )
                with torch_thread_pool(pool_workers) as executor:
                    blob = _encode_page_tensor(name, tensor, tensor_config, executor, **page_kwargs)
            writer.add_blob(blob, kind="tensor")

            if compute_metrics:
                recon = decode_tensor(blob, device=device, dtype=torch.float32)
                rmse, rel_l2, max_abs, cos, snr = compute_error_metrics(tensor, recon)
                metrics_list.append(
                    TensorMetrics(
                        name=name,
                        codec=blob.codec,
                        numel=int(tensor.numel()),
                        source_fp16_bytes=blob.source_fp16_bytes,
                        encoded_bytes=blob.payload_bytes,
                        rmse=rmse,
                        rel_l2=rel_l2,
                        max_abs_err=max_abs,
                        cosine_sim=cos,
                        snr_db=snr,
                    )
                )
            del tensor
            done += 1
            if progress_cb is not None:
                progress_cb(name, done, total_items)
    finally:
        if prefetcher is not None:
            prefetcher.close()

    summary_metrics = summarize_tensor_metrics(metrics_list)
    if compensator is not None:
        summary_metrics["compensation"] = compensator.summary()
    if plan:
        summary_metrics["bit_allocation"] = {
            "bits": dict(sorted(plan.items())),
            "tensors_per_width": {str(b): n for b, n in sorted(Counter(plan.values()).items())},
        }
    manifest = writer.finalize(output_path, summary_metrics=summary_metrics)
    elapsed = time.perf_counter() - t0
    return EncodeReport(
        output_path=str(output_path),
        manifest=manifest,
        tensor_metrics=tuple(metrics_list),
        elapsed_sec=elapsed,
    )


def summarize_tensor_metrics(metrics: list[TensorMetrics]) -> dict[str, float]:
    """Aggregate weighted global reconstruction statistics across all encoded items."""
    if not metrics:
        return {}
    total_params = sum(m.numel for m in metrics)
    total_src_bytes = sum(m.source_fp16_bytes for m in metrics)
    total_enc_bytes = sum(m.encoded_bytes for m in metrics)
    weighted_mse = sum((m.rmse ** 2) * m.numel for m in metrics) / max(1, total_params)
    mean_cos = sum(m.cosine_sim * m.numel for m in metrics) / max(1, total_params)
    max_abs = max(m.max_abs_err for m in metrics)
    return {
        "total_params": float(total_params),
        "source_fp16_bytes": float(total_src_bytes),
        "encoded_payload_bytes": float(total_enc_bytes),
        "compression_ratio": round(total_src_bytes / max(1, total_enc_bytes), 4),
        "bits_per_param": round((total_enc_bytes * 8.0) / max(1, total_params), 4),
        "global_rmse": weighted_mse ** 0.5,
        "weighted_cosine_sim": mean_cos,
        "max_abs_err": max_abs,
    }
