"""Loadable streaming token-generation runtime for .waeq equation models.

Key design goals:
  1. Zero persistent uncompressed FP16 weight tables in RAM/VRAM:
     - Model skeleton is constructed on the `meta` device from the embedded HF config.
     - Every Linear / Embedding weight is replaced with EquationLinear / EquationEmbedding
       backed by EquationWeightStore.
  2. On-demand synthesis & cross-layer interpolation:
     - Weights are synthesized on-device from their compact analytic equations during
       forward() and discarded immediately after the layer finishes.
     - Cross-layer trajectories W(X) support selective basis reads (only decoding active
       basis keyframes with |w_k(x)| > 1e-7) and continuous/time-varying x interpolation
       via layer_x_fn(step, layer_idx) during autoregressive token generation.
  3. Synthesis accounting (SynthesisStats): resident equation bytes consumed vs.
     FP16-equivalent bytes produced. Weights are materialized for every matmul, so this
     is not a per-token device-bandwidth measurement; `set_weight_caching(True)` memoizes
     weights for repeated forwards under a fixed layer schedule.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from waeq.codecs import decode_tensor, decode_trajectory_at
from waeq.codecs.base import resolve_workers, torch_thread_pool
from waeq.codecs.dct_block import decode_dct_block
from waeq.codecs.layer_trajectory import (
    _basis_weights_at_x,
    combine_basis,
    decode_trajectory_basis,
)
from waeq.codecs.quantile_curve import decode_quantile_curve
from waeq.codecs.spline_quantile import decode_spline_quantile
from waeq.container import WaeqReader, extract_tokenizer_files
from waeq.merged_params import MergedParameter, assemble, merge_declarations, plan_merges
from waeq.native import CONTIGUOUS_JOINS, DECODERS, DTYPES as NATIVE_DTYPES, NATIVE_POOL_ELEMENTS
from waeq.native import fill as native_fill
from waeq.native import native_module
from waeq.piece_workers import FORK_AVAILABLE, PieceWorkers, WorkersStalled
from waeq.types import BlobIndexEntry, EncodedBlob, ModelManifest

# Decoders whose per-page independence allows chunked parallel synthesis. Blobs in any
# other codec decode through the whole-tensor decode_tensor path unchanged.
_PAGE_DECODERS = {
    "quantile_curve": decode_quantile_curve,
    "spline_quantile": decode_spline_quantile,
    "dct_block": decode_dct_block,
}


def _decode_page_blob(
    blob: EncodedBlob,
    device: torch.device | str,
    dtype: torch.dtype,
    executor: Executor | None,
) -> torch.Tensor:
    """Decode a blob, using the chunked parallel path when a pool is available."""
    decoder = _PAGE_DECODERS.get(blob.codec)
    if decoder is not None and executor is not None:
        return decoder(blob, device=device, dtype=dtype, executor=executor)
    return decode_tensor(blob, device=device, dtype=dtype)


def _hybrid_sub_blob(blob: EncodedBlob, k: int) -> tuple[str, EncodedBlob]:
    """Build the k-th basis tensor's page-codec blob exactly as decode_trajectory_basis does."""
    sub_codec = str(blob.meta.get("sub_codec", "quantile_curve"))
    if sub_codec not in _PAGE_DECODERS:
        raise ValueError(f"Unknown hybrid sub-codec {sub_codec!r}")
    layer_shape = tuple(int(d) for d in blob.meta["layer_shape"])
    default_keys = ["coeffs", "packed_idx"]
    key_names = blob.meta.get("sub_array_keys", [default_keys] * int(blob.meta["num_basis"]))[k]
    sub_blob = EncodedBlob(
        name=f"{blob.name}.basis_{k}",
        codec=sub_codec,
        shape=layer_shape,
        orig_dtype=blob.orig_dtype,
        meta=blob.meta["sub_metas"][k],
        arrays={an: blob.arrays[f"basis_{k}.{an}"] for an in key_names},
        array_shapes={an: blob.array_shapes[f"basis_{k}.{an}"] for an in key_names},
        array_dtypes={an: blob.array_dtypes[f"basis_{k}.{an}"] for an in key_names},
    )
    return sub_codec, sub_blob


@dataclass
class SynthesisStats:
    """Runtime accounting for on-demand weight synthesis.

    Attributes:
        synthesis_calls: Number of times a weight was synthesized from its equation.
        equation_bytes_read: Payload bytes of compact equation data those calls consumed.
        synthesized_fp16_bytes: FP16-equivalent bytes produced (2 * elements synthesized).
        synthesis_time_sec: Wall time spent inside synthesis calls.

    This is NOT a measurement of device memory bandwidth per token. The runtime
    materializes a full weight for every matmul, so a fused matmul-synthesis kernel
    would be required before any per-token bandwidth saving is realized. The ratio
    reported here is the expansion from resident equation bytes to FP16-equivalent
    output bytes, which mirrors the archive's compression ratio.
    """

    synthesis_calls: int = 0
    equation_bytes_read: int = 0
    synthesized_fp16_bytes: int = 0
    synthesis_time_sec: float = 0.0

    def reset(self) -> None:
        self.synthesis_calls = 0
        self.equation_bytes_read = 0
        self.synthesized_fp16_bytes = 0
        self.synthesis_time_sec = 0.0

    @property
    def fp16_bytes_per_equation_byte(self) -> float:
        return self.synthesized_fp16_bytes / max(1, self.equation_bytes_read)

    def to_dict(self) -> dict[str, Any]:
        return {
            "synthesis_calls": self.synthesis_calls,
            "equation_bytes_read": self.equation_bytes_read,
            "synthesized_fp16_bytes": self.synthesized_fp16_bytes,
            "fp16_bytes_per_equation_byte": round(self.fp16_bytes_per_equation_byte, 4),
            "synthesis_time_sec": round(self.synthesis_time_sec, 6),
        }


@dataclass(frozen=True)
class GenerationResult:
    """Output of EquationCausalLM.generate()."""

    prompt: str
    generated_text: str
    full_text: str
    prompt_tokens: int
    generated_tokens: int
    total_time_sec: float
    tokens_per_sec: float
    synthesis_stats: dict[str, Any]


def _memoized_weight(
    memo: dict[str, tuple[tuple, torch.Tensor]] | None,
    key: tuple,
    synthesize: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Return the memoized weight for `key`, synthesizing and storing it on a miss."""
    if memo is None:
        return synthesize()
    hit = memo.get("weight")
    if hit is not None and hit[0] == key:
        return hit[1]
    weight = synthesize()
    memo["weight"] = (key, weight)
    return weight


class EquationWeightStore:
    """Manages compact equation payloads and synthesizes weights on demand."""

    def __init__(
        self,
        reader: WaeqReader,
        *,
        residency: str = "compact",
        workers: int | None = 1,
        decoder: str = "auto",
    ) -> None:
        if residency not in ("compact", "disk_stream"):
            raise ValueError(f"residency must be 'compact' or 'disk_stream', got {residency!r}")
        if decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {', '.join(DECODERS)}, got {decoder!r}")
        self.reader = reader
        self.residency = residency
        # Who decodes a model's stacked-expert parameters: the Rust module of WoEQ when it is
        # installed ("auto", the default), only it ("native"), or this package ("python").
        self.decoder = decoder
        self.stats = SynthesisStats()
        self._stats_lock = threading.Lock()
        # Model parameter name -> stored tensor name, for checkpoints named differently from
        # the module tree (filled in by stored_name_map; empty means the names coincide).
        self.stored_names: dict[str, str] = {}
        self._cached_blobs: dict[str, EncodedBlob] = {}
        # Worker threads for chunked parallel synthesis of per-page codec tensors.
        # 1 (the default) keeps the sequential whole-tensor decode; 0 or None means auto
        # (os.cpu_count() capped at 32). Results are identical for any worker count.
        self._workers = resolve_workers(workers)
        # Optional float32 cache of each trajectory's decoded basis tensors. A natural
        # spline has non-zero weight on every knot at fractional x, so without this cache a
        # virtual-page sweep re-decodes all K basis tensors per layer for every x.
        self.cache_decoded_basis = False
        self._decoded_basis: dict[str, list[torch.Tensor]] = {}
        # The Rust module's view of the archive, opened the first time it is asked for
        # (see `_native_archive`), and which stored tensors it has said it does not read.
        self._native: Any = None
        self._native_reads: dict[str, bool] = {}

        if residency == "compact":
            for entry in reader.manifest.entries:
                self._cached_blobs[entry.name] = reader.read_blob(entry)

    @property
    def workers(self) -> int:
        """Effective worker thread count for parallel synthesis (1 = sequential)."""
        return self._workers

    def set_workers(self, workers: int | None) -> None:
        """Set the worker thread count for chunked parallel synthesis (0/None = auto)."""
        self._workers = resolve_workers(workers)

    def release_decoded_basis(self) -> None:
        """Drop any cached float32 basis tensors (frees about one fp32 copy of the weights)."""
        self._decoded_basis.clear()

    @property
    def manifest(self) -> ModelManifest:
        return self.reader.manifest

    @property
    def resident_equation_bytes(self) -> int:
        return sum(blob.payload_bytes for blob in self._cached_blobs.values())

    def resolve_name(self, tensor_name: str) -> str:
        """Apply the checkpoint renaming and tied-weight aliases to the canonical stored tensor name."""
        tied = self.reader.manifest.tied_weights
        seen: set[str] = set()
        curr = self.stored_names.get(tensor_name, tensor_name)
        while curr in tied and curr not in seen:
            seen.add(curr)
            curr = tied[curr]
        return curr

    def has_tensor(self, tensor_name: str) -> bool:
        canon = self.resolve_name(tensor_name)
        try:
            self.reader.lookup_member(canon)
            return True
        except KeyError:
            return False

    def lookup(self, tensor_name: str) -> tuple[BlobIndexEntry, int | None]:
        canon = self.resolve_name(tensor_name)
        return self.reader.lookup_member(canon)

    def _active_trajectory_arrays(
        self,
        entry: BlobIndexEntry,
        x: float,
        *,
        extrapolate: str | None = None,
    ) -> tuple[set[str], int]:
        weights = _basis_weights_at_x(entry.meta, x, device="cpu", extrapolate=extrapolate)
        active_names: set[str] = set()
        active_bytes = 0
        for k in range(int(entry.meta["num_basis"])):
            if abs(float(weights[k].item())) < 1e-7:
                continue
            prefix = f"basis_{k}"
            for arr_name, info in entry.arrays.items():
                if arr_name == prefix or arr_name.startswith(prefix + "."):
                    active_names.add(arr_name)
                    active_bytes += int(info["length"])
        return active_names, active_bytes

    def synthesize_trajectory_at(
        self,
        group_name: str,
        x: float,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float16,
        extrapolate: str | None = None,
    ) -> torch.Tensor:
        """Evaluate cross-layer equation W(x) at integer, fractional, or extrapolated x."""
        entry = self.reader.get_entry(group_name)
        return self._synthesize_entry(entry, x, device=device, dtype=dtype, extrapolate=extrapolate, pooled=self._workers > 1)

    def synthesize_tensor(
        self,
        tensor_name: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float16,
        x_override: float | None = None,
        extrapolate: str | None = None,
    ) -> torch.Tensor:
        """Synthesize any model tensor (standalone or member of a cross-layer trajectory)."""
        entry, member_idx = self.lookup(tensor_name)
        if entry.kind == "trajectory":
            if x_override is not None:
                x = float(x_override)
            else:
                x_coords = entry.meta.get("x_coords")
                if x_coords is not None and member_idx is not None:
                    x = float(x_coords[member_idx])
                else:
                    x = float(member_idx or 0)
            return self._synthesize_entry(entry, x, device=device, dtype=dtype, extrapolate=extrapolate, pooled=self._workers > 1)
        return self._synthesize_standalone(entry, device=device, dtype=dtype, pooled=self._workers > 1)

    def synthesize_rows(
        self,
        tensor_name: str,
        rows: torch.Tensor,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Some rows of a two-dimensional tensor stored on pages, as `synthesize_tensor` gives them.

        Only the pages the rows lie on are read and decoded, in runs of neighbouring pages: for
        an embedding too large to hold (Qwen4's n-gram table is 41 GB), the rows a context asks
        for. Anything but a page-coded matrix is decoded whole and indexed.
        """
        entry, member = self.lookup(tensor_name)
        if member is not None or entry.codec != "spline_quantile" or len(entry.shape) != 2:
            return self.synthesize_tensor(tensor_name, device=device, dtype=dtype)[rows.to(device)]
        started = time.perf_counter()
        page, cols = int(entry.meta["page_size"]), entry.shape[1]
        sorted_rows, order = torch.sort(rows.to("cpu", dtype=torch.long))
        first = sorted_rows * cols
        starts, ends = first // page, (first + cols - 1) // page
        pages = torch.unique(torch.cat([starts, ends]))
        values = torch.cat(
            [
                decode_tensor(self.reader.read_pages(entry.name, int(pages[lo]), int(pages[hi - 1]) + 1), device=device, dtype=dtype)
                for lo, hi in _runs(pages)
            ]
        )
        # the page a row starts on is the `rank`-th of those read; a row that runs on past a page
        # has its next pages right behind it, because every page it lies on was read
        position = torch.searchsorted(pages, starts)[:, None] * page + (first % page)[:, None] + torch.arange(cols)[None, :]
        out = values[position.reshape(-1).to(device)].reshape(len(sorted_rows), cols)[order]
        self._account(out, int(pages.numel()) * (page * int(entry.meta["bits"]) // 8 + int(entry.meta["num_knots"]) * 2), started)
        return out

    def synthesize_tensor_sequential(
        self,
        tensor_name: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Synthesize a tensor on the calling thread only, for a caller that spreads pieces over its own threads."""
        entry, member_idx = self.lookup(tensor_name)
        if entry.kind == "trajectory":
            x_coords = entry.meta.get("x_coords")
            if x_coords is not None and member_idx is not None:
                x = float(x_coords[member_idx])
            else:
                x = float(member_idx or 0)
            return self._synthesize_entry(entry, x, device=device, dtype=dtype, extrapolate=None, pooled=False)
        return self._synthesize_standalone(entry, device=device, dtype=dtype, pooled=False)

    def _native_weight(
        self,
        entry: BlobIndexEntry,
        x: float | None,
        *,
        extrapolate: str | None,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """The tensor as WoEQ's Rust module decodes it, or None when this one goes to Python.

        The module computes what the Python decoder computes, so the weights are the same
        bits wherever both can run: on the CPU, in one of the four float dtypes, for a
        codec it reads, and for a trajectory at one of its own knots, where a basis tensor
        is taken as stored. Another depth, an extrapolation, or a chebyshev trajectory is
        left to Python, whose solve its weights come from.
        """
        if extrapolate is not None or torch.device(device).type != "cpu" or dtype not in NATIVE_DTYPES:
            return None
        name = entry.name
        if entry.kind == "trajectory":
            if entry.meta.get("trajectory_mode") != "spline" or x is None:
                return None
            if not any(float(knot) == float(x) for knot in entry.meta.get("x_knots") or []):
                return None
            name = entry.member_names[0]
        archive = _native_archive(self)
        if archive is None:
            return None
        # Whether the module reads an entry is asked once per entry: its codec decides.
        if entry.name not in self._native_reads:
            self._native_reads[entry.name] = not archive.unsupported([name])
        if not self._native_reads[entry.name]:
            return None
        shape = entry.meta["layer_shape"] if entry.kind == "trajectory" else entry.shape
        out = torch.empty(tuple(int(d) for d in shape), dtype=dtype)
        # A small tensor is decoded sooner on the calling thread than on a pool started for it.
        workers = self._workers if out.numel() >= NATIVE_POOL_ELEMENTS else 1
        archive.decode_into(name, out, NATIVE_DTYPES[dtype], workers=workers, x=x)
        return out

    def _account(self, weight: torch.Tensor, equation_bytes: int, started: float) -> None:
        """Count one synthesis; the lock keeps the totals right when pieces are decoded on a pool."""
        with self._stats_lock:
            self.stats.synthesis_calls += 1
            self.stats.equation_bytes_read += equation_bytes
            self.stats.synthesized_fp16_bytes += weight.numel() * 2
            self.stats.synthesis_time_sec += time.perf_counter() - started

    def _synthesize_entry(
        self,
        entry: BlobIndexEntry,
        x: float,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        extrapolate: str | None,
        pooled: bool,
    ) -> torch.Tensor:
        """One member of a trajectory at depth `x`; `pooled` spreads a page-coded tensor over the workers."""
        t0 = time.perf_counter()
        native = self._native_weight(entry, x, extrapolate=extrapolate, device=device, dtype=dtype)
        if native is not None:
            # The bytes of the basis tensors the depth draws on, as the Python path counts them.
            self._account(native, self._active_trajectory_arrays(entry, x, extrapolate=extrapolate)[1], t0)
            return native
        eq_bytes = 0
        if self.cache_decoded_basis:
            cache_key = (entry.name, str(device))
            basis = self._decoded_basis.get(cache_key)
            if basis is None:
                if self.residency == "compact":
                    blob = self._cached_blobs[entry.name]
                else:
                    blob = self.reader.read_blob(entry)
                eq_bytes = blob.payload_bytes
                if pooled:
                    basis = self._decode_all_basis_parallel(blob, device)
                else:
                    basis = [
                        decode_trajectory_basis(blob, k, device)
                        for k in range(int(entry.meta["num_basis"]))
                    ]
                self._decoded_basis[cache_key] = basis
            weights = _basis_weights_at_x(entry.meta, x, extrapolate=extrapolate)
            layer_shape = tuple(int(d) for d in entry.meta["layer_shape"])
            weight = combine_basis(basis.__getitem__, weights, layer_shape, device, dtype)
        else:
            active_arrays, eq_bytes = self._active_trajectory_arrays(entry, x, extrapolate=extrapolate)
            if self.residency == "compact":
                blob = self._cached_blobs[entry.name]
            else:
                blob = self.reader.read_blob(entry, array_filter=active_arrays)
            if pooled and str(blob.meta.get("sub_codec", "quantile_curve")) in _PAGE_DECODERS:
                weight = self._synthesize_trajectory_parallel(blob, x, device, dtype, extrapolate)
            else:
                weight = decode_trajectory_at(blob, x, device=device, dtype=dtype, extrapolate=extrapolate)
        self._account(weight, eq_bytes, t0)
        return weight

    def _decode_basis_parallel(
        self,
        blob: EncodedBlob,
        k: int,
        device: torch.device | str,
        executor: Executor | None,
    ) -> torch.Tensor:
        """Decode the k-th hybrid basis tensor, chunked on the pool when available."""
        _, sub_blob = _hybrid_sub_blob(blob, k)
        return _decode_page_blob(sub_blob, device, torch.float32, executor)

    def _decode_all_basis_parallel(
        self,
        blob: EncodedBlob,
        device: torch.device | str,
    ) -> list[torch.Tensor]:
        """Decode every basis tensor of a hybrid trajectory with chunked parallel jobs."""
        num_basis = int(blob.meta["num_basis"])
        with torch_thread_pool(self._workers) as executor:
            return [self._decode_basis_parallel(blob, k, device, executor) for k in range(num_basis)]

    def _synthesize_trajectory_parallel(
        self,
        blob: EncodedBlob,
        x: float,
        device: torch.device | str,
        dtype: torch.dtype,
        extrapolate: str | None,
    ) -> torch.Tensor:
        """Evaluate W(x) with the active basis tensors decoded in chunked parallel jobs.

        Mirrors decode_trajectory_at exactly, decoding only the basis tensors with
        |w_k(x)| >= 1e-7 on the pool, then combining them on the restored main thread.
        """
        weights = _basis_weights_at_x(blob.meta, x, extrapolate=extrapolate)
        layer_shape = tuple(int(d) for d in blob.meta["layer_shape"])
        decoded: dict[int, torch.Tensor] = {}
        with torch_thread_pool(self._workers) as executor:
            for k in range(int(weights.shape[0])):
                if abs(float(weights[k])) < 1e-7:
                    continue
                decoded[k] = self._decode_basis_parallel(blob, k, device, executor)
        return combine_basis(decoded.__getitem__, weights, layer_shape, device, dtype)

    def _synthesize_standalone(
        self,
        entry: BlobIndexEntry,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        pooled: bool,
    ) -> torch.Tensor:
        """A tensor stored on its own; `pooled` spreads a page-coded tensor over the workers."""
        t0 = time.perf_counter()
        native = self._native_weight(entry, None, extrapolate=None, device=device, dtype=dtype)
        if native is not None:
            self._account(native, sum(a["length"] for a in entry.arrays.values()), t0)
            return native
        if self.residency == "compact":
            blob = self._cached_blobs[entry.name]
        else:
            blob = self.reader.read_blob(entry)
        if pooled and blob.codec in _PAGE_DECODERS:
            with torch_thread_pool(self._workers) as executor:
                weight = _decode_page_blob(blob, device, dtype, executor)
        else:
            weight = decode_tensor(blob, device=device, dtype=dtype)
        self._account(weight, blob.payload_bytes, t0)
        return weight


class EquationLinear(nn.Module):
    """Drop-in nn.Linear replacement that synthesizes weights from equations on forward()."""

    def __init__(
        self,
        store: EquationWeightStore,
        weight_name: str,
        in_features: int,
        out_features: int,
        bias: torch.Tensor | None = None,
        layer_idx: int | None = None,
        compute_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self._store = store
        self.weight_name = weight_name
        self.in_features = in_features
        self.out_features = out_features
        self.layer_idx = layer_idx
        self.x_override: float | None = None
        self.extrapolate_override: str | None = None
        self.compute_dtype = compute_dtype
        self._weight_memo: dict[str, tuple[tuple, torch.Tensor]] | None = None
        if bias is not None:
            self.register_buffer("bias", bias.to(compute_dtype), persistent=False)
        else:
            self.bias = None

    def set_x(self, x: float | None, *, extrapolate: str | None = None) -> None:
        """Override layer interpolation/extrapolation coordinate X for trajectory sampling."""
        self.x_override = x
        self.extrapolate_override = extrapolate

    def set_weight_caching(self, enabled: bool) -> None:
        """Memoize the weight for the current (x, extrapolate, dtype, device), or drop it.

        Enabling when already enabled keeps the existing memo, so repeated forwards under
        the same schedule keep hitting it.
        """
        if enabled and self._weight_memo is None:
            self._weight_memo = {}
        elif not enabled:
            self._weight_memo = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        key = (self.x_override, self.extrapolate_override, x.dtype, x.device)
        w = _memoized_weight(
            self._weight_memo,
            key,
            lambda: self._store.synthesize_tensor(
                self.weight_name,
                device=x.device,
                dtype=x.dtype,
                x_override=self.x_override,
                extrapolate=self.extrapolate_override,
            ),
        )
        b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, weight={self.weight_name!r}"
        )


class EquationEmbedding(nn.Module):
    """Drop-in nn.Embedding replacement that synthesizes embedding weights from equations."""

    def __init__(
        self,
        store: EquationWeightStore,
        weight_name: str,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        compute_dtype: torch.dtype = torch.float16,
        shards: tuple[tuple[str, int], ...] | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self._store = store
        self.weight_name = weight_name
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.compute_dtype = compute_dtype
        self._weight_memo: dict[str, tuple[tuple, torch.Tensor]] | None = None
        # An embedding the checkpoint keeps in row shards: (stored name, rows), in order. The
        # table is never held; each call decodes the rows it asks for.
        self.shards = shards
        self._stand_in = torch.empty((0, embedding_dim), dtype=compute_dtype, device=device)

    @property
    def weight(self) -> torch.Tensor:
        """What the table would be held in, empty: a model may ask its embedding for the device."""
        return self._stand_in

    def set_weight_caching(self, enabled: bool) -> None:
        """Memoize the embedding weight, or drop the memo (no reset when already enabled)."""
        if enabled and self._weight_memo is None:
            self._weight_memo = {}
        elif not enabled:
            self._weight_memo = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.shards is not None:
            return self._from_shards(input_ids)
        key = (self.compute_dtype, input_ids.device)
        w = _memoized_weight(
            self._weight_memo,
            key,
            lambda: self._store.synthesize_tensor(
                self.weight_name,
                device=input_ids.device,
                dtype=self.compute_dtype,
            ),
        )
        return F.embedding(input_ids, w, padding_idx=self.padding_idx)

    def _from_shards(self, input_ids: torch.Tensor) -> torch.Tensor:
        rows, inverse = torch.unique(input_ids.reshape(-1), return_inverse=True)
        table = torch.empty((rows.numel(), self.embedding_dim), device=input_ids.device, dtype=self.compute_dtype)
        base = 0
        for source, count in self.shards:
            here = (rows >= base) & (rows < base + count)
            if here.any():
                table[here] = self._store.synthesize_rows(source, rows[here] - base, device=input_ids.device, dtype=self.compute_dtype)
            base += count
        out = table[inverse.reshape(input_ids.shape)]
        if self.padding_idx is not None:
            out = out.masked_fill((input_ids == self.padding_idx).unsqueeze(-1), 0.0)
        return out

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"weight={self.weight_name!r}"
        )


def _runs(values: torch.Tensor) -> Iterator[tuple[int, int]]:
    """[start, end) of every run of consecutive integers in the sorted 1-D tensor."""
    breaks = (torch.diff(values) != 1).nonzero().flatten().tolist()
    starts = [0, *[int(at) + 1 for at in breaks]]
    return iter(zip(starts, [*starts[1:], len(values)]))


def _set_submodule(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _legacy_checkpoint_key_renamer(model: Any) -> Callable[[str], str]:
    """Checkpoint key -> model key for the `{pattern: replacement}` class attribute of transformers 4.x."""
    patterns = dict(getattr(model, "_checkpoint_conversion_mapping", None) or {})
    fix = getattr(type(model), "_fix_state_dict_key_on_load", None)

    def rename(key: str) -> str:
        for pattern, replacement in patterns.items():
            key = re.sub(pattern, replacement, key, count=1)
        return fix(key)[0] if callable(fix) else key

    return rename


def _checkpoint_key_renamer(model: nn.Module) -> Callable[[str], str]:
    """Checkpoint key -> key of `model`, by the renaming transformers applies when it loads the architecture.

    Checkpoints are not always named like the module tree that loads them (Qwen3.5 text
    checkpoints say `model.language_model.layers...`, the model says `model.layers...`).
    transformers 5 registers per-architecture transforms, 4.x kept a dict on the class; with
    neither, or for an architecture without a mapping, keys come back unchanged.
    """
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightRenaming, rename_source_key
    except ImportError:
        return _legacy_checkpoint_key_renamer(model)
    renamings = [t for t in get_model_conversion_mapping(model) if isinstance(t, WeightRenaming)]
    if not renamings:
        return lambda key: key
    state = dict(model.state_dict())
    return lambda key: rename_source_key(key, renamings, [], model.base_model_prefix, state)[0]


def stored_name_map(model: nn.Module, stored_names: Iterable[str]) -> dict[str, str]:
    """Map each of `model`'s state-dict names to the name the archive stores that tensor under."""
    rename = _checkpoint_key_renamer(model)
    state_keys = set(model.state_dict())
    renamed = ((rename(stored), stored) for stored in stored_names)
    return {key: stored for key, stored in renamed if key in state_keys}


def _reject_unstored_weights(
    model: nn.Module, store: EquationWeightStore, waeq_path: str | os.PathLike[str], merged: Iterable[str] = ()
) -> None:
    """Refuse an archive that leaves a Linear or Embedding weight of `model` without a stored tensor.

    A weight in `merged` is filled from several stored tensors and does not need one of its own.
    """
    assembled = set(merged)
    missing = [
        name
        for mod_name, mod in model.named_modules()
        if isinstance(mod, (nn.Linear, nn.Embedding))
        for name in [f"{mod_name}.weight" if mod_name else "weight"]
        if name not in assembled and not store.has_tensor(name)
    ]
    if not missing:
        return
    stored = store.reader.tensor_names
    named_like = f" named like {stored[0]!r}" if stored else ""
    raise ValueError(
        f"{waeq_path} stores {len(stored)} tensors{named_like}, but {type(model).__name__} looks for "
        f"{len(missing)} of them under other names, starting with {', '.join(missing[:3])}. "
        "A checkpoint named differently from the module tree of this transformers version needs a "
        "renaming it does not provide; try another transformers version."
    )


def _build_hf_config(model_config: dict[str, Any]) -> Any:
    if not model_config or "model_type" not in model_config:
        raise ValueError(
            "Manifest model_config is missing 'model_type'; cannot instantiate HuggingFace model."
        )
    cfg_copy = dict(model_config)
    model_type = cfg_copy.pop("model_type")
    return AutoConfig.for_model(model_type, **cfg_copy)


def _native_archive(store: EquationWeightStore) -> Any | None:
    """The Rust module's view of the archive when this store may use it and it is installed.

    Opened once per store: its manifest takes a moment to read.
    """
    if store.decoder == "python":
        return None
    if store._native is None:
        module = native_module()
        if module is None:
            if store.decoder == "native":
                raise ImportError(
                    "decoder='native' needs the Python module of WoEQ (woeq_native): https://github.com/auRose94/woeq"
                )
            store._native = False
        else:
            store._native = module.Archive(str(store.reader.path))
    return None if store._native is False else store._native


def _merge_plans(model: nn.Module, store: EquationWeightStore) -> list[MergedParameter]:
    """The parameters of `model` that transformers assembles from pieces the archive stores apart.

    How many shards a concatenated one has is read from the model's config when its converter
    names the attribute, on the text config when the model keeps one there.
    """
    declarations = merge_declarations(model)
    if not declarations:
        return []
    rename = _checkpoint_key_renamer(model)
    stored_by_model_name = {rename(stored): stored for stored in store.reader.tensor_names}
    config = model.config

    def counts(declaration: MergedParameter, name: str) -> int | None:
        attribute = declaration.count_attribute
        if attribute is None:
            return None
        for holder in (config, getattr(config, "text_config", None)):
            value = getattr(holder, attribute, None)
            if value is not None:
                return int(value)
        return None

    return plan_merges(
        ((name, param.shape) for name, param in model.named_parameters()), declarations, stored_by_model_name.get, counts
    )


def _materialize_merged_parameters(
    model: nn.Module, store: EquationWeightStore, device: torch.device, dtype: torch.dtype, plans: list[MergedParameter]
) -> int:
    """Fill the parameters transformers assembles from several stored tensors: a layer's stacked
    experts, or a parameter the checkpoint keeps in shards.

    `plans` are the parameters to fill, as `_merge_plans` gives them. Returns how many were
    filled. The Rust module of WoEQ fills the stacked ones when it is installed and reads every
    piece: its threads decode each piece straight into its slot, in this process. Shards are laid
    in this process. Otherwise, with more than one worker, forked processes decode the pieces
    several experts at a time; with one worker, this process does, on one torch thread, because
    the decode's operations are too small for torch's intra-op threads to pay for themselves.
    """
    if not plans:
        return 0

    def install(plan: MergedParameter, value: torch.Tensor) -> None:
        # the skeleton is on the meta device, so the parameter is replaced rather than filled
        owner, _, leaf = plan.target.rpartition(".")
        setattr(model.get_submodule(owner) if owner else model, leaf, nn.Parameter(value, requires_grad=False))

    def piece(name: str) -> torch.Tensor:
        return store.synthesize_tensor_sequential(name, device=device, dtype=dtype)

    def build(plan, workers) -> None:
        value = assemble(plan, model.get_parameter(plan.target).shape, piece, device=device, dtype=dtype, workers=workers)
        install(plan, value)

    stacked = [plan for plan in plans if not plan.concatenated]
    done = 0
    native = _native_archive(store) if device.type == "cpu" and dtype in NATIVE_DTYPES else None
    if native is not None and not all(plan.join_dim in CONTIGUOUS_JOINS for plan in stacked):
        native = None  # a join the Rust module cannot write in place; the Python assembly can
    if native is not None and stacked:
        # asked before anything is decoded, so that a fall-back never wastes a parameter's work
        lacking = native.unsupported([source for plan in stacked for source in plan.sources])
        if lacking:
            warnings.warn(
                f"the Rust decoder does not read {len(lacking)} of the stacked experts' stored pieces, "
                f"{lacking[0]!r} among them; the stacked parameters load in Python",
                stacklevel=2,
            )
        else:
            for plan in stacked:
                shape = model.get_parameter(plan.target).shape
                install(plan, native_fill(plan, shape, native, dtype=dtype, workers=store.workers))
            done = len(stacked)
            plans = [plan for plan in plans if plan.concatenated]
    if not plans:
        return done

    filled = 0
    if store.workers > 1 and FORK_AVAILABLE and device.type == "cpu" and any(not plan.concatenated for plan in plans):
        try:
            # one pool for the whole model, so its processes start once
            with PieceWorkers(piece, store.workers) as workers:
                for plan in plans:
                    build(plan, None if plan.concatenated else workers)
                    filled += 1
            return done + filled
        except WorkersStalled as stalled:
            warnings.warn(f"{stalled}; the remaining stacked parameters load in this process", stacklevel=2)
            workers.abort()
    with _one_torch_thread():
        for plan in plans[filled:]:
            build(plan, None)
    return done + len(plans)


@contextmanager
def _one_torch_thread() -> Iterator[None]:
    """Pin torch's intra-op threads to one: for loops of small operations, where a thread team costs more than it gives."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _materialize_remaining_meta_tensors(
    model: nn.Module,
    store: EquationWeightStore,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Populate remaining small parameters (norms, biases) and rebuild meta rotary buffers."""
    # 1. Populate remaining parameters (1D RMSNorm/LayerNorm weights, biases, etc.)
    for mod_name, mod in list(model.named_modules()):
        for param_name, param in list(mod.named_parameters(recurse=False)):
            full_name = f"{mod_name}.{param_name}" if mod_name else param_name
            if store.has_tensor(full_name):
                val = store.synthesize_tensor(full_name, device=device, dtype=dtype)
                setattr(mod, param_name, nn.Parameter(val, requires_grad=False))
            elif param.is_meta:
                # a zeroed norm or bias does not fail loudly, it just quietly ruins the model
                raise ValueError(f"The archive stores no tensor for the parameter {full_name!r}.")

    # 2. Rebuild any rotary embedding or non-persistent buffers left on meta device
    for mod_name, mod in list(model.named_modules()):
        has_meta_buf = any(b.is_meta for _, b in mod.named_buffers(recurse=False))
        if not has_meta_buf:
            continue
        # Try clean re-instantiation for RotaryEmbedding modules (restores exact inv_freq), on the
        # model's own config: a checkpoint of a vision-language model carries a composite config, whose
        # text part is the one the module was built on (Qwen4's frequencies come out zero otherwise)
        if "rotary" in type(mod).__name__.lower():
            try:
                rebuilt = type(mod)(config=model.config).to(device)
                _set_submodule(model, mod_name, rebuilt)
                continue
            except Exception:
                pass
        # Fallback: load stored buffer from .waeq or allocate on device
        for buf_name, buf in list(mod.named_buffers(recurse=False)):
            if not buf.is_meta:
                continue
            full_name = f"{mod_name}.{buf_name}" if mod_name else buf_name
            if buf.is_floating_point():
                if store.has_tensor(full_name):
                    val = store.synthesize_tensor(full_name, device=device, dtype=buf.dtype)
                else:
                    val = torch.zeros(buf.shape, device=device, dtype=buf.dtype)
            else:
                val = _integer_buffer(model, mod, mod_name, buf_name, buf, store, device=device)
            mod.register_buffer(buf_name, val, persistent=buf_name in mod._buffers)


def _integer_buffer(
    model: nn.Module, mod: nn.Module, mod_name: str, buf_name: str, meta: torch.Tensor, store: EquationWeightStore, *, device: torch.device
) -> torch.Tensor:
    """An integer buffer of the model left on the meta device: the model's own value for it.

    The archive keeps a 1-D tensor as float16, which holds an integer only up to 2048 without
    loss, and the head offsets of Qwen4's n-gram embedding run to 160 million: so a stored copy
    is never rounded back. As for a new model, the model's initializer fills the buffer, with the
    module's parameters kept out of its reach on the meta device. A buffer it leaves alone is
    an exact copy from the archive when there is one, and zeros otherwise.
    """
    full_name = f"{mod_name}.{buf_name}" if mod_name else buf_name

    def initialized(fill: int) -> torch.Tensor:
        mod.register_buffer(buf_name, torch.full(meta.shape, fill, device=device, dtype=meta.dtype), persistent=True)
        with torch.no_grad():
            model._init_weights(mod)
        return getattr(mod, buf_name)

    with _parameters_on_meta(mod):
        fills = [initialized(fill) for fill in (0, 1, 2)]
    if all(torch.equal(fills[0], other) for other in fills[1:]):
        return fills[0]
    if not store.has_tensor(full_name):
        return torch.zeros(meta.shape, device=device, dtype=meta.dtype)
    stored = store.synthesize_tensor(full_name, device=device, dtype=torch.float32)
    if not torch.equal(stored.to(meta.dtype).to(stored.dtype), stored):
        raise ValueError(
            f"{full_name!r} is an integer buffer of {type(model).__name__} that the model does not compute, and the "
            f"archive keeps as float16, which rounds it; it cannot be loaded exactly from {store.reader.path}."
        )
    return stored.to(meta.dtype)


@contextmanager
def _parameters_on_meta(module: nn.Module) -> Iterator[None]:
    """Stand the module's own parameters on the meta device, so that nothing writes them; put them back after."""
    parameters = list(module.named_parameters(recurse=False))
    for name, param in parameters:
        setattr(module, name, nn.Parameter(torch.empty(param.shape, device="meta", dtype=param.dtype), requires_grad=False))
    try:
        yield
    finally:
        for name, param in parameters:
            setattr(module, name, param)


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    do_sample: bool,
    generator: torch.Generator | None,
) -> int:
    """Pure sampling step over 1D vocabulary logits."""
    logits_f = logits.float()
    if not do_sample or temperature <= 0.0:
        return int(torch.argmax(logits_f).item())

    scaled = logits_f / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, top_k)
        cutoff = vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(0, sorted_idx, sorted_logits)

    probs = torch.softmax(scaled, dim=-1)
    idx = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(idx.item())


class EquationCausalLM:
    """Loadable CausalLM backed by analytic weight equations and streaming synthesis."""

    def __init__(
        self,
        *,
        model: nn.Module,
        store: EquationWeightStore,
        reader: WaeqReader,
        tokenizer: Any | None,
        device: torch.device,
        dtype: torch.dtype,
        equation_linears: tuple[EquationLinear, ...],
        temp_tok_dir: Path | None = None,
    ) -> None:
        self.model = model
        self.store = store
        self.reader = reader
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.equation_linears = equation_linears
        self._temp_tok_dir = temp_tok_dir
        self._weight_caching = False
        self.model.eval()

    def set_weight_caching(self, enabled: bool) -> None:
        """Memoize synthesized weights on every equation module, or drop the memos.

        With a fixed layer schedule every forward re-derives identical weights, so the
        first pass pays the synthesis cost and later passes run like a materialized
        model. Costs (numel * dtype itemsize) resident bytes; synthesis stats then only
        count misses.
        """
        self._weight_caching = bool(enabled)
        for module in self.model.modules():
            if isinstance(module, (EquationLinear, EquationEmbedding)):
                module.set_weight_caching(self._weight_caching)

    @classmethod
    def from_waeq(
        cls,
        waeq_path: str | os.PathLike[str],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float16,
        residency: str = "compact",
        tokenizer_path: str | os.PathLike[str] | None = None,
        verify_checksum: bool = False,
        workers: int | None = 1,
        decoder: str = "auto",
    ) -> EquationCausalLM:
        """Load a .waeq archive directly into an executable streaming CausalLM.

        Args:
            workers: Worker threads for chunked parallel weight synthesis (1 = sequential
                default; 0 or None = auto) and, for a stacked-expert model, how many decode
                the experts of a layer at once: threads of the Rust module of WoEQ when it is
                installed, else forked processes (Linux only; elsewhere the experts load in this
                process whatever the count). Identical outputs for any count.
            decoder: Who decodes a stacked-expert model's experts: "auto" uses WoEQ's Python
                module when it is installed and this package otherwise; "native" needs the
                module; "python" never uses it. The weights are the same either way.

        Raises:
            ImportError: decoder="native" without the Python module of WoEQ installed.
        """
        dev = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        # On CPU, float32 matmuls are universally supported and often faster than fp16
        eff_dtype = torch.float32 if (dev.type == "cpu" and dtype == torch.float16) else dtype

        reader = WaeqReader(waeq_path)
        if verify_checksum and not reader.verify_checksum():
            reader.close()
            raise ValueError(f"SHA-256 checksum verification failed for {waeq_path}")

        try:
            store = EquationWeightStore(reader, residency=residency, workers=workers, decoder=decoder)
            hf_config = _build_hf_config(reader.manifest.model_config)

            # Build architecture skeleton on meta device (zero F16 weight allocation)
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(hf_config)
            store.stored_names = stored_name_map(model, reader.tensor_names)
            plans = _merge_plans(model, store)

            # An embedding the checkpoint keeps in row shards is not assembled (Qwen4's n-gram
            # table is 41 GB): the module synthesizes the rows a context asks for.
            shards_by_target: dict[str, tuple[tuple[str, int], ...]] = {}
            kept = []
            for plan in plans:
                owner, _, leaf = plan.target.rpartition(".")
                module = model.get_submodule(owner)
                if plan.concatenated and plan.axis == 0 and leaf == "weight" and isinstance(module, nn.Embedding):
                    shards = tuple((source, store.reader.get_entry(source).shape[0]) for source in plan.sources)
                    held = sum(count for _, count in shards)
                    if held != module.num_embeddings:
                        raise ValueError(
                            f"{plan.target!r} has {module.num_embeddings} rows, and the archive's shards hold {held}"
                        )
                    shards_by_target[plan.target] = shards
                else:
                    kept.append(plan)
            plans = kept
            merged = {plan.target for plan in plans} | set(shards_by_target)
            _reject_unstored_weights(model, store, waeq_path, merged)

            eq_linears: list[EquationLinear] = []
            # Replace nn.Linear and nn.Embedding modules with live equation synthesizers
            for mod_name, mod in list(model.named_modules()):
                w_name = f"{mod_name}.weight" if mod_name else "weight"
                if isinstance(mod, nn.Embedding) and w_name in shards_by_target:
                    _set_submodule(
                        model,
                        mod_name,
                        EquationEmbedding(
                            store,
                            w_name,
                            mod.num_embeddings,
                            mod.embedding_dim,
                            padding_idx=mod.padding_idx,
                            compute_dtype=eff_dtype,
                            shards=shards_by_target[w_name],
                            device=dev,
                        ),
                    )
                    continue
                elif w_name in merged:
                    continue  # assembled from stored pieces below, as one whole parameter
                if isinstance(mod, nn.Linear):
                    b_name = f"{mod_name}.bias" if mod_name else "bias"
                    bias_tensor = (
                        store.synthesize_tensor(b_name, device=dev, dtype=eff_dtype)
                        if mod.bias is not None and store.has_tensor(b_name)
                        else None
                    )
                    _, layer_idx = store.lookup(w_name)
                    eq_mod = EquationLinear(
                        store=store,
                        weight_name=w_name,
                        in_features=mod.in_features,
                        out_features=mod.out_features,
                        bias=bias_tensor,
                        layer_idx=layer_idx,
                        compute_dtype=eff_dtype,
                    )
                    _set_submodule(model, mod_name, eq_mod)
                    eq_linears.append(eq_mod)
                elif isinstance(mod, nn.Embedding):
                    eq_emb = EquationEmbedding(
                        store=store,
                        weight_name=w_name,
                        num_embeddings=mod.num_embeddings,
                        embedding_dim=mod.embedding_dim,
                        padding_idx=mod.padding_idx,
                        compute_dtype=eff_dtype,
                    )
                    _set_submodule(model, mod_name, eq_emb)

            _materialize_merged_parameters(model, store, dev, eff_dtype, plans)
            _materialize_remaining_meta_tensors(model, store, dev, eff_dtype)
            # Reset stats so initialization of 1D norms/biases isn't counted as inference traffic
            store.stats.reset()

            # Load tokenizer (external override or bundled inside .waeq)
            tokenizer = None
            temp_tok_dir: Path | None = None
            if tokenizer_path is not None:
                tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
            elif reader.manifest.tokenizer_files:
                temp_tok_dir = Path(tempfile.mkdtemp(prefix="waeq_tok_"))
                extract_tokenizer_files(reader.manifest.tokenizer_files, temp_tok_dir)
                try:
                    tokenizer = AutoTokenizer.from_pretrained(str(temp_tok_dir))
                except Exception:
                    tokenizer = None

            return cls(
                model=model,
                store=store,
                reader=reader,
                tokenizer=tokenizer,
                device=dev,
                dtype=eff_dtype,
                equation_linears=tuple(eq_linears),
                temp_tok_dir=temp_tok_dir,
            )
        except BaseException:
            reader.close()
            raise

    def close(self) -> None:
        self.reader.close()
        if self._temp_tok_dir is not None and self._temp_tok_dir.exists():
            shutil.rmtree(self._temp_tok_dir, ignore_errors=True)
            self._temp_tok_dir = None

    def __enter__(self) -> EquationCausalLM:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def eval_layer_trajectory(
        self,
        group_name: str,
        x: float,
        *,
        extrapolate: str | None = None,
    ) -> torch.Tensor:
        """Directly evaluate a cross-layer weight equation W(x) at integer, fractional, or extrapolated x."""
        return self.store.synthesize_trajectory_at(
            group_name,
            x,
            device=self.device,
            dtype=self.dtype,
            extrapolate=extrapolate,
        )

    @torch.no_grad()
    def forward_virtual_depth(
        self,
        input_ids: torch.Tensor,
        depth_schedule: list[float],
        *,
        residual_scales: list[float] | None = None,
        extrapolate: str = "linear",
        cache_weights: bool = True,
        cache_basis: bool = True,
    ) -> torch.Tensor:
        """Run a continuous-depth forward pass over arbitrary virtual/interpolated/extrapolated layers.

        For each x_val in depth_schedule:
          - Selects the nearest physical decoder block template (for norms/attention topology).
          - Sets every EquationLinear inside that block to evaluate W(x_val) with `extrapolate`.
          - Applies optional Neural-ODE residual scaling: h = h + scale * (block(h) - h).

        Args:
            cache_weights: Keep the synthesized weights memoized after this pass so repeated
                forwards under the same schedule skip synthesis; release them with
                set_weight_caching(False). Costs one fp32 copy of the weights.
            cache_basis: Decode every trajectory's basis tensors once and combine them per x
                instead of re-decoding all K basis tensors for each layer at each x. Costs a
                second fp32 copy of the weights; release with store.release_decoded_basis().

        Returns:
            Logits tensor of shape (B, T, V).
        """
        if not depth_schedule:
            raise ValueError("depth_schedule cannot be empty")
        if residual_scales is not None and len(residual_scales) != len(depth_schedule):
            raise ValueError("residual_scales must match length of depth_schedule")
        self.store.cache_decoded_basis = cache_basis
        if cache_weights:
            self.set_weight_caching(True)

        # Locate decoder backbone (Llama/Qwen/Mistral use model.model.layers)
        backbone = getattr(self.model, "model", None)
        if backbone is None or not hasattr(backbone, "layers"):
            raise RuntimeError("forward_virtual_depth requires a decoder backbone with .model.layers")
        layers = backbone.layers
        num_phys = len(layers)

        ids = input_ids.to(device=self.device, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        bsz, seq_len = ids.shape
        hidden = backbone.embed_tokens(ids)
        pos_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

        # Build causal additive attention mask (B, 1, T, T)
        causal_mask = torch.full(
            (seq_len, seq_len),
            torch.finfo(hidden.dtype).min,
            device=self.device,
            dtype=hidden.dtype,
        ).triu(1)[None, None, :, :]

        pos_emb = backbone.rotary_emb(hidden, pos_ids) if hasattr(backbone, "rotary_emb") else None

        try:
            for step_i, x_val in enumerate(depth_schedule):
                phys_idx = max(0, min(num_phys - 1, round(float(x_val))))
                block = layers[phys_idx]
                block_eqs = [m for m in block.modules() if isinstance(m, EquationLinear)]
                for eq in block_eqs:
                    eq.set_x(float(x_val), extrapolate=extrapolate)
                kwargs: dict[str, Any] = {"attention_mask": causal_mask, "position_ids": pos_ids}
                if pos_emb is not None:
                    kwargs["position_embeddings"] = pos_emb
                out = block(hidden, **kwargs)
                h_next = out[0] if isinstance(out, tuple) else out
                if residual_scales is not None:
                    sc = float(residual_scales[step_i])
                    hidden = hidden + sc * (h_next - hidden)
                else:
                    hidden = h_next
                for eq in block_eqs:
                    eq.set_x(None)
        finally:
            self._apply_layer_schedule(0, None)

        if hasattr(backbone, "norm"):
            hidden = backbone.norm(hidden)
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is not None:
            return lm_head(hidden)
        return hidden

    def _apply_layer_schedule(
        self,
        step: int,
        layer_x_fn: Callable[[int, int], float] | None,
    ) -> None:
        for eq_lin in self.equation_linears:
            if eq_lin.layer_idx is None:
                continue
            if layer_x_fn is None:
                eq_lin.set_x(None)
            else:
                eq_lin.set_x(float(layer_x_fn(step, eq_lin.layer_idx)))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> Any:
        return self.model(
            input_ids=input_ids.to(self.device),
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

    @torch.no_grad()
    def generate_ids(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
        do_sample: bool = True,
        eos_token_id: int | None = None,
        seed: int | None = None,
        layer_x_fn: Callable[[int, int], float] | None = None,
        token_cb: Callable[[int], None] | None = None,
    ) -> tuple[list[int], float]:
        """KV-cached autoregressive token generation with optional time-varying layer interpolation.

        Args:
            input_ids: Shape (1, T) int64 prompt tokens.
            max_new_tokens: Maximum tokens to generate.
            layer_x_fn: Optional pure function (step, layer_idx) -> float x coordinate
                for interpolating cross-layer weight trajectories over generation time.
            token_cb: Optional callback invoked with each newly generated token ID.

        Returns:
            (generated_token_ids, elapsed_seconds)
        """
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        cur_ids = input_ids.to(device=self.device, dtype=torch.long)

        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        self.store.stats.reset()
        t0 = time.perf_counter()
        past_kv = None
        generated: list[int] = []

        try:
            for step in range(max_new_tokens):
                self._apply_layer_schedule(step, layer_x_fn)
                step_input = cur_ids if past_kv is None else cur_ids[:, -1:]
                out = self.model(
                    input_ids=step_input,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = out.past_key_values
                next_logits = out.logits[0, -1]
                next_id = _sample_next_token(
                    next_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                    generator=gen,
                )
                generated.append(next_id)
                if token_cb is not None:
                    token_cb(next_id)
                if eos_token_id is not None and next_id == eos_token_id:
                    break
                cur_ids = torch.cat(
                    [cur_ids, torch.tensor([[next_id]], device=self.device, dtype=torch.long)],
                    dim=1,
                )
        finally:
            self._apply_layer_schedule(0, None)

        elapsed = time.perf_counter() - t0
        return generated, elapsed

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
        do_sample: bool = True,
        seed: int | None = 0,
        layer_x_fn: Callable[[int, int], float] | None = None,
        token_cb: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        """End-to-end text prompt -> token generation using bundled or supplied tokenizer."""
        if self.tokenizer is None:
            raise RuntimeError(
                "No tokenizer available. Pass tokenizer_path=... or encode with bundle_tokenizer=True."
            )
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        def _on_id(tid: int) -> None:
            if token_cb is not None:
                token_cb(self.tokenizer.decode([tid], skip_special_tokens=False))

        gen_ids, elapsed = self.generate_ids(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            eos_token_id=eos_id,
            seed=seed,
            layer_x_fn=layer_x_fn,
            token_cb=_on_id if token_cb is not None else None,
        )
        gen_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return GenerationResult(
            prompt=prompt,
            generated_text=gen_text,
            full_text=prompt + gen_text,
            prompt_tokens=int(input_ids.shape[1]),
            generated_tokens=len(gen_ids),
            total_time_sec=elapsed,
            tokens_per_sec=len(gen_ids) / max(1e-9, elapsed),
            synthesis_stats=self.store.stats.to_dict(),
        )
