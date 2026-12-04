"""Standalone binary container (.waeq) for equation-quantized models.

Binary layout (little-endian, zero external dependencies):
    [0..8]            Magic header: b"WAEQ0001"
    [8..16]           uint64: manifest JSON byte length M
    [16..16+M]        UTF-8 JSON manifest
    [payload_start..] 8-byte-aligned binary array payloads (offsets relative to payload_start)

Supports O(1) random-access reads of individual tensors or selective basis arrays
for streaming layer-by-layer inference, plus streaming SHA-256 integrity checking.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import struct
import threading
from pathlib import Path
from typing import Any

from waeq.types import BlobIndexEntry, CodecConfig, EncodedBlob, ModelManifest

MAGIC = b"WAEQ0001"
FORMAT_VERSION = "0.2.0"
_ALIGN = 8


def _align_up(offset: int, align: int = _ALIGN) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def encode_tokenizer_files(model_dir: str | os.PathLike[str] | None) -> dict[str, str]:
    """Read standard HuggingFace tokenizer/generation files into a base64 dict for bundling."""
    if model_dir is None:
        return {}
    root = Path(model_dir)
    if not root.is_dir():
        return {}
    # chat_template.jinja is how transformers 5 ships a chat template separately from tokenizer_config.json
    candidates = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "added_tokens.json",
        "chat_template.jinja",
        "generation_config.json",
    )
    bundled: dict[str, str] = {}
    for filename in candidates:
        fp = root / filename
        if fp.is_file():
            bundled[filename] = base64.b64encode(fp.read_bytes()).decode("ascii")
    return bundled


def extract_tokenizer_files(tokenizer_files: dict[str, str], target_dir: str | os.PathLike[str]) -> Path:
    """Materialize bundled tokenizer files into target_dir so AutoTokenizer can load them."""
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    for filename, b64 in tokenizer_files.items():
        safe_name = Path(filename).name
        (out / safe_name).write_bytes(base64.b64decode(b64.encode("ascii")))
    return out


def _strict_json(value: Any) -> Any:
    """The value as strict JSON holds it: a float JSON has no syntax for, infinite or not a number, is None.

    The manifest holds metrics, and one is infinite when a reconstruction is (an integer kept as
    float16 past its range); a strict reader, the Rust module among them, refuses `Infinity`.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json(item) for item in value]
    return value


_BYTES_PER_ELEMENT = {"float16": 2, "float32": 4, "float64": 8, "uint8": 1, "int8": 1, "int32": 4, "int64": 8}


class WaeqWriter:
    """Write encoded equation blobs into a single .waeq archive with SHA-256 verification."""

    def __init__(
        self,
        *,
        codec_config: CodecConfig,
        model_config: dict[str, Any],
        tokenizer_files: dict[str, str] | None = None,
        tied_weights: dict[str, str] | None = None,
    ) -> None:
        self._codec_config = codec_config
        self._model_config = dict(model_config)
        self._tokenizer_files = dict(tokenizer_files or {})
        self._tied_weights = dict(tied_weights or {})
        self._entries: list[BlobIndexEntry] = []
        self._chunks: list[bytes] = []
        self._cursor: int = 0
        self._hasher = hashlib.sha256()
        self._total_params: int = 0
        self._source_fp16_bytes: int = 0

    def add_blob(
        self,
        blob: EncodedBlob,
        *,
        kind: str = "tensor",
        member_names: tuple[str, ...] = (),
    ) -> BlobIndexEntry:
        """Append an EncodedBlob to the payload stream and record its random-access offsets."""
        array_index: dict[str, dict[str, Any]] = {}
        for arr_name, raw in blob.arrays.items():
            aligned = _align_up(self._cursor)
            if aligned > self._cursor:
                pad = b"\x00" * (aligned - self._cursor)
                self._chunks.append(pad)
                self._hasher.update(pad)
                self._cursor = aligned
            offset = self._cursor
            self._chunks.append(raw)
            self._hasher.update(raw)
            self._cursor += len(raw)
            array_index[arr_name] = {
                "offset": offset,
                "length": len(raw),
                "shape": list(blob.array_shapes[arr_name]),
                "dtype": blob.array_dtypes[arr_name],
            }

        entry = BlobIndexEntry(
            name=blob.name,
            kind=kind,
            codec=blob.codec,
            shape=blob.shape,
            orig_dtype=blob.orig_dtype,
            meta=blob.meta,
            arrays=array_index,
            member_names=tuple(member_names),
        )
        self._entries.append(entry)

        numel = 1
        for d in blob.shape:
            numel *= int(d)
        self._total_params += numel
        self._source_fp16_bytes += numel * 2
        return entry

    def finalize(
        self,
        output_path: str | os.PathLike[str],
        *,
        summary_metrics: dict[str, Any] | None = None,
    ) -> ModelManifest:
        """Write header + manifest + aligned payload to output_path and return ModelManifest."""
        sha256_hex = self._hasher.hexdigest()
        manifest = ModelManifest(
            format_version=FORMAT_VERSION,
            codec_config=self._codec_config,
            model_config=self._model_config,
            tokenizer_files=self._tokenizer_files,
            tied_weights=self._tied_weights,
            entries=tuple(self._entries),
            total_params=self._total_params,
            source_fp16_bytes=self._source_fp16_bytes,
            payload_bytes=self._cursor,
            sha256=sha256_hex,
            summary_metrics=dict(summary_metrics or {}),
        )

        manifest_dict = {
            "format_version": manifest.format_version,
            "codec_config": manifest.codec_config.to_dict(),
            "model_config": manifest.model_config,
            "tokenizer_files": manifest.tokenizer_files,
            "tied_weights": manifest.tied_weights,
            "total_params": manifest.total_params,
            "source_fp16_bytes": manifest.source_fp16_bytes,
            "payload_bytes": manifest.payload_bytes,
            "sha256": manifest.sha256,
            "summary_metrics": manifest.summary_metrics,
            "entries": [
                {
                    "name": e.name,
                    "kind": e.kind,
                    "codec": e.codec,
                    "shape": list(e.shape),
                    "orig_dtype": e.orig_dtype,
                    "meta": e.meta,
                    "arrays": e.arrays,
                    "member_names": list(e.member_names),
                }
                for e in manifest.entries
            ],
        }
        manifest_bytes = json.dumps(_strict_json(manifest_dict), separators=(",", ":"), allow_nan=False).encode("utf-8")
        header_len = len(MAGIC) + 8 + len(manifest_bytes)
        header_pad_len = _align_up(header_len) - header_len

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<Q", len(manifest_bytes)))
            f.write(manifest_bytes)
            if header_pad_len:
                f.write(b"\x00" * header_pad_len)
            for chunk in self._chunks:
                f.write(chunk)

        return manifest


class WaeqReader:
    """Random-access streaming reader for .waeq equation archives."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._read_lock = threading.Lock()
        magic = self._file.read(len(MAGIC))
        if magic != MAGIC:
            self._file.close()
            raise ValueError(f"Invalid .waeq magic header in {self.path}: got {magic!r}")

        (manifest_len,) = struct.unpack("<Q", self._file.read(8))
        raw_manifest = self._file.read(manifest_len)
        data = json.loads(raw_manifest.decode("utf-8"))
        self._payload_start = _align_up(len(MAGIC) + 8 + manifest_len)

        entries = tuple(
            BlobIndexEntry(
                name=e["name"],
                kind=e["kind"],
                codec=e["codec"],
                shape=tuple(int(d) for d in e["shape"]),
                orig_dtype=e["orig_dtype"],
                meta=e["meta"],
                arrays=e["arrays"],
                member_names=tuple(e.get("member_names", ())),
            )
            for e in data["entries"]
        )
        self.manifest = ModelManifest(
            format_version=data["format_version"],
            codec_config=CodecConfig.from_dict(data["codec_config"]),
            model_config=data["model_config"],
            tokenizer_files=data.get("tokenizer_files", {}),
            tied_weights=data.get("tied_weights", {}),
            entries=entries,
            total_params=int(data["total_params"]),
            source_fp16_bytes=int(data["source_fp16_bytes"]),
            payload_bytes=int(data["payload_bytes"]),
            sha256=data["sha256"],
            summary_metrics=data.get("summary_metrics", {}),
        )
        self._entry_by_name: dict[str, BlobIndexEntry] = {e.name: e for e in entries}
        self._member_lookup: dict[str, tuple[BlobIndexEntry, int]] = {}
        for e in entries:
            if e.kind == "trajectory":
                for idx, member in enumerate(e.member_names):
                    self._member_lookup[member] = (e, idx)

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> WaeqReader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def get_entry(self, name: str) -> BlobIndexEntry:
        return self._entry_by_name[name]

    @property
    def tensor_names(self) -> list[str]:
        """Every stored tensor: the standalone entries and the members of each trajectory."""
        return [n for e in self.manifest.entries for n in (e.member_names if e.kind == "trajectory" else (e.name,))]

    def lookup_member(self, tensor_name: str) -> tuple[BlobIndexEntry, int | None]:
        """Resolve a model tensor name to either its direct tensor entry or (trajectory_entry, layer_idx)."""
        if tensor_name in self._entry_by_name:
            return self._entry_by_name[tensor_name], None
        if tensor_name in self._member_lookup:
            entry, idx = self._member_lookup[tensor_name]
            return entry, idx
        raise KeyError(f"Tensor {tensor_name!r} not found in {self.path}")

    def read_blob(
        self,
        entry_or_name: BlobIndexEntry | str,
        *,
        array_filter: set[str] | None = None,
    ) -> EncodedBlob:
        """Read an EncodedBlob (or a selective subset of its arrays) via O(1) positional reads."""
        entry = (
            self._entry_by_name[entry_or_name]
            if isinstance(entry_or_name, str)
            else entry_or_name
        )
        arrays: dict[str, bytes] = {}
        shapes: dict[str, tuple[int, ...]] = {}
        dtypes: dict[str, str] = {}
        for arr_name, info in entry.arrays.items():
            if array_filter is not None and arr_name not in array_filter:
                continue
            length = int(info["length"])
            offset = self._payload_start + int(info["offset"])
            data = self._read_at(offset, length)
            if len(data) != length:
                raise ValueError(f"{self.path} ends inside the array {arr_name!r} of {entry.name!r}")
            arrays[arr_name] = data
            shapes[arr_name] = tuple(int(d) for d in info["shape"])
            dtypes[arr_name] = str(info["dtype"])
        return EncodedBlob(
            name=entry.name,
            codec=entry.codec,
            shape=entry.shape,
            orig_dtype=entry.orig_dtype,
            meta=entry.meta,
            arrays=arrays,
            array_shapes=shapes,
            array_dtypes=dtypes,
        )

    def _read_at(self, offset: int, length: int) -> bytes:
        fd = self._file.fileno()
        pread = getattr(os, "pread", None)
        if pread is not None:
            # a positional read leaves the file offset alone, so threads share one open archive
            return pread(fd, length, offset)
        # no positional reads on this platform (Windows): serialize the seek with the read
        with self._read_lock:
            self._file.seek(offset)
            return self._file.read(length)

    def read_pages(self, name: str, first: int, last: int) -> EncodedBlob:
        """The blob of pages [first, last) of a `spline_quantile` tensor, to decode those pages alone.

        A page is decoded from what is its own, its knot values and its coordinates, and the
        coordinates of a page start on a byte of the packed stream; so `decode_tensor` gives for
        these pages what it gives for them in the whole tensor.
        """
        entry = self._entry_by_name[name]
        meta = dict(entry.meta)
        page_len, bits = int(meta["page_size"]), int(meta["bits"])
        knots = int(entry.arrays["y_knots"]["shape"][-1])
        count = last - first
        if entry.codec != "spline_quantile" or not 0 <= first < last <= int(meta["num_pages"]):
            raise ValueError(f"pages [{first}, {last}) of {name!r} ({entry.codec}, {meta.get('num_pages')} pages) are not pages of a page-coded tensor")
        arrays: dict[str, bytes] = {}
        shapes: dict[str, tuple[int, ...]] = {}
        dtypes: dict[str, str] = {}
        for arr_name, info in entry.arrays.items():
            dtype, size = str(info["dtype"]), int(info["length"])
            if arr_name == "y_knots":
                size, offset = count * knots * _BYTES_PER_ELEMENT[dtype], first * knots * _BYTES_PER_ELEMENT[dtype]
                shapes[arr_name] = (count, knots)
            elif arr_name == "packed_idx":
                page_bytes = page_len * bits // 8
                size, offset = count * page_bytes, first * page_bytes
                shapes[arr_name] = (count * page_len,)
            else:
                offset = 0
                shapes[arr_name] = tuple(int(d) for d in info["shape"])
            data = self._read_at(self._payload_start + int(info["offset"]) + offset, size)
            if len(data) != size:
                raise ValueError(f"{self.path} ends inside the array {arr_name!r} of {entry.name!r}")
            arrays[arr_name], dtypes[arr_name] = data, dtype
        meta["num_pages"] = count
        if last != int(entry.meta["num_pages"]):
            meta["pad"] = 0  # only the tensor's last page is short
        return EncodedBlob(
            name=entry.name,
            codec=entry.codec,
            shape=(count * page_len,),
            orig_dtype=entry.orig_dtype,
            meta=meta,
            arrays=arrays,
            array_shapes=shapes,
            array_dtypes=dtypes,
        )

    def verify_checksum(self, chunk_size: int = 4 * 1024 * 1024) -> bool:
        """Verify streaming SHA-256 checksum of the binary payload against the manifest."""
        hasher = hashlib.sha256()
        self._file.seek(self._payload_start)
        remaining = self.manifest.payload_bytes
        while remaining > 0:
            block = self._file.read(min(chunk_size, remaining))
            if not block:
                return False
            hasher.update(block)
            remaining -= len(block)
        return hasher.hexdigest() == self.manifest.sha256
