"""The page equations on the GPU: what a page codec stored for a tensor, to a buffer of its
float16 weights.

An archive's payload is bound whole, and each array is found in it by the byte the manifest
gives, so an archive is uploaded once and every tensor is decoded from where it lies. The
weights are the Python decoders': the same arithmetic in the same precision, and the tests hold
them to the bit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from waeq.container import WaeqReader
from waeq.entropy import canonical_table
from waeq.math_ops import normalize_coords
from waeq.shader.vk import Buffer, Device
from waeq.types import BlobIndexEntry, EncodedBlob

# What the shaders have room for: shared memory a workgroup may use, and the bits of a table.
MAX_KNOTS = 16
MAX_PAGE = 1024
MAX_LEVELS = 256
MAX_CODE_LENGTH = 32

# The sizes the device's float16 weights are written in, two to a 32-bit word.
WORD = 4


@dataclass(frozen=True)
class PageData:
    """What a page codec stored for one tensor, and where each array lies in the payload.

    `arrays` gives the byte of each array. `fetch` reads an array's bytes back for the host,
    which the entropy code needs for its tables and nothing else needs.
    """

    codec: str
    shape: tuple[int, ...]
    meta: dict[str, Any]
    arrays: dict[str, int]
    fetch: Callable[[str], bytes] | None = None


@dataclass(frozen=True)
class Code:
    """The decode tables of an entropy code on the device, and the longest code in it."""

    tables: Buffer
    max_length: int


def _aligned8(offset: int) -> int:
    return (offset + 7) // 8 * 8


def of_blob(blob: EncodedBlob) -> tuple[bytes, PageData]:
    """A standalone blob as the container would lay it out, and its page data over that layout.

    The arrays sit 8-byte aligned and in the blob's order, as `WaeqWriter` places them, so what
    is decoded here is what the same blob decodes to from inside an archive.
    """
    chunks: list[bytes] = []
    offsets: dict[str, int] = {}
    at = 0
    for name, raw in blob.arrays.items():
        # the zero bytes that take an array to its 8-byte boundary, as the container writes them
        chunks.append(bytes(_aligned8(at) - at))
        at = _aligned8(at)
        offsets[name] = at
        chunks.append(raw)
        at += len(raw)
    data = PageData(blob.codec, tuple(blob.shape), dict(blob.meta), offsets, dict(blob.arrays).__getitem__)
    return b"".join(chunks), data


def _fetcher(reader: WaeqReader, entry: BlobIndexEntry, names: dict[str, str]) -> Callable[[str], bytes]:
    def fetch(name: str) -> bytes:
        stored = names[name]
        return reader.read_blob(entry, array_filter={stored}).arrays[stored]

    return fetch


def of_entry(reader: WaeqReader, entry: BlobIndexEntry) -> PageData:
    """A tensor the archive stores on its own. The bytes are from the start of its payload."""
    if entry.kind != "tensor":
        raise ValueError(f"{entry.name!r} is a {entry.kind}, not a tensor on its own")
    return PageData(
        entry.codec,
        tuple(entry.shape),
        dict(entry.meta),
        {name: int(info["offset"]) for name, info in entry.arrays.items()},
        _fetcher(reader, entry, {name: name for name in entry.arrays}),
    )


def of_basis(reader: WaeqReader, entry: BlobIndexEntry, k: int) -> PageData:
    """The k-th basis tensor of a hybrid trajectory: W(x) is a blend of these.

    With one page for every layer, which is every published archive, basis k is layer k's own
    tensor.
    """
    if entry.kind != "trajectory" or entry.codec != "hybrid":
        raise ValueError(f"{entry.name!r} is not a hybrid trajectory")
    sub_codec = str(entry.meta.get("sub_codec", "quantile_curve"))
    keys = entry.meta.get("sub_array_keys", [["coeffs", "packed_idx"]] * int(entry.meta["num_basis"]))[k]
    names = {name: f"basis_{k}.{name}" for name in keys}
    return PageData(
        sub_codec,
        tuple(int(d) for d in entry.meta["layer_shape"]),
        dict(entry.meta["sub_metas"][k]),
        {name: int(entry.arrays[stored]["offset"]) for name, stored in names.items()},
        _fetcher(reader, entry, names),
    )


def weight_bytes(data: PageData) -> int:
    """The bytes a tensor's float16 weights take on the device, padded for what follows."""
    numel = 1
    for d in data.shape:
        numel *= int(d)
    return _aligned8(((numel + 1) // 2) * WORD)


def _numel(data: PageData) -> int:
    numel = 1
    for d in data.shape:
        numel *= int(d)
    return numel


class Equations:
    """The page-equation shaders of a device, and what they share.

    `decode` records its dispatches into the batch being recorded (`device.begin` before,
    `device.submit` after), so that a whole model is decoded in one submit.
    """

    def __init__(self, device: Device) -> None:
        self.device = device
        # Where the levels sit on the u axis for a width of 1 to 8 bits, as the encoder's
        # linspace gave them; the curve codecs are evaluated at these and no others.
        self.axis = device.buffer(4 * (2**9 - 2))
        self.axis.write(torch.cat([normalize_coords(1 << bits) for bits in range(1, 9)]).numpy())

    def axis_at(self, bits: int) -> int:
        return 4 * ((1 << bits) - 2)

    def decode(
        self, payload: Buffer, data: PageData, *, out: Buffer | None = None, code: Code | None = None, independent: bool = False
    ) -> Buffer:
        """Record the dispatches that write `data`'s weights as float16, and return the buffer.

        `out` is a buffer of `weight_bytes` bytes, made here unless given. A tensor coded with
        `entropy_levels` needs its decode tables on the device too (`huffman_tables`): made
        here unless given, as a model that decodes the same tensor on every step gives them.

        A decode reads the archive and the tables and writes `out`, and nothing else: with
        `independent` it is not ordered after the dispatch before it, so decodes recorded one
        after another run alongside each other. Whatever reads what they wrote comes after a
        dispatch of its own, which is ordered after them.
        """
        if out is None:
            out = self.device.buffer(weight_bytes(data))
        if data.codec == "passthrough":
            self._passthrough(payload, data, out, independent)
        elif data.codec == "spline_quantile":
            self._spline(payload, data, out, independent)
        elif data.codec == "quantile_curve":
            self._chebyshev(payload, data, out, independent)
        elif data.codec == "entropy_levels":
            self._entropy(payload, data, out, code, independent)
        else:
            raise ValueError(f"the shaders do not read pages of {data.codec!r}")
        return out

    def _at(self, data: PageData, name: str) -> int:
        at = data.arrays[name]
        if at % 4:
            raise ValueError(f"the array {name!r} of a page codec lies at byte {at}, not on a word")
        return at

    def _pages(self, data: PageData) -> tuple[int, int]:
        page_len = int(data.meta["page_size"])
        num_pages = int(data.meta["num_pages"])
        if page_len > MAX_PAGE:
            raise ValueError(f"a page of {page_len} weights is more than the {MAX_PAGE} the shaders have room for")
        return num_pages, page_len

    def _passthrough(self, payload: Buffer, data: PageData, out: Buffer, independent: bool) -> None:
        words = (_numel(data) + 1) // 2
        self.device.dispatch(
            "decode_passthrough",
            (payload, out),
            {"out_words": words, "at": self._at(data, "weights")},
            x=(words + 63) // 64,
            independent=independent,
        )

    def _spline(self, payload: Buffer, data: PageData, out: Buffer, independent: bool) -> None:
        num_pages, page_len = self._pages(data)
        bits = int(data.meta["bits"])
        knots = int(data.meta["num_knots"])
        if page_len % 2:
            raise ValueError(f"a page of {page_len} weights is an odd number, and two go to a word")
        if knots > MAX_KNOTS:
            raise ValueError(f"{knots} knots is more than the {MAX_KNOTS} the shader has room for")
        self.device.dispatch(
            "decode_spline_quantile",
            (payload, out, (self.axis, self.axis_at(bits))),
            {
                "slots": num_pages * page_len,
                "page_len": page_len,
                "num_pages": num_pages,
                "bits": bits,
                "knots": knots,
                "levels": 1 << bits,
                "x_at": self._at(data, "x_knots"),
                "y_at": self._at(data, "y_knots"),
                "idx_at": self._at(data, "packed_idx"),
            },
            x=num_pages,
            independent=independent,
        )

    def _chebyshev(self, payload: Buffer, data: PageData, out: Buffer, independent: bool) -> None:
        num_pages, page_len = self._pages(data)
        bits = int(data.meta["bits"])
        slots = num_pages * page_len
        self.device.dispatch(
            "decode_quantile_curve",
            (payload, out, (self.axis, self.axis_at(bits))),
            {
                "out_words": (slots + 1) // 2,
                "slots": slots,
                "page_len": page_len,
                "bits": bits,
                "count": int(data.meta["degree"]) + 1,
                "coeffs_at": self._at(data, "coeffs"),
                "idx_at": self._at(data, "packed_idx"),
            },
            x=(slots + 127) // 128,
            independent=independent,
        )

    def huffman_tables(self, data: PageData) -> Code:
        """The decode tables of an `entropy_levels` tensor, from its code lengths.

        The tables are those of waeq.entropy.canonical_table, as uint32 under each other:
        per_length[64], first_code[64], first_symbol[64], then order[].
        """
        if data.fetch is None:
            raise ValueError("the entropy code needs its code lengths read back on the host")
        lengths = np.frombuffer(data.fetch("code_lengths"), dtype=np.uint8).astype(np.int64)
        table = canonical_table(lengths)
        if table.max_length > MAX_CODE_LENGTH:
            raise ValueError(f"a code of {table.max_length} bits is longer than the {MAX_CODE_LENGTH} a table holds")
        words = np.concatenate(
            [
                table.per_length,
                np.zeros(64 - table.per_length.size, dtype=np.int64),
                table.first_code,
                np.zeros(64 - table.first_code.size, dtype=np.int64),
                table.first_symbol,
                np.zeros(64 - table.first_symbol.size, dtype=np.int64),
                table.order,
            ]
        ).astype("<u4")
        tables = self.device.buffer(max(256, ((words.nbytes + 255) // 256) * 256))
        tables.write(words)
        return Code(tables, int(table.max_length))

    def _entropy(self, payload: Buffer, data: PageData, out: Buffer, code: Code | None, independent: bool) -> None:
        num_pages, page_len = self._pages(data)
        if page_len % 2:
            raise ValueError(f"a page of {page_len} weights is an odd number, and two go to a word")
        if code is None:
            code = self.huffman_tables(data)
        per_segment = int(data.meta["pages_per_segment"])
        segments = (num_pages + per_segment - 1) // per_segment
        self.device.dispatch(
            "decode_entropy_levels",
            (payload, out, code.tables),
            {
                "slots": num_pages * page_len,
                "page_len": page_len,
                "pages_per_segment": per_segment,
                "segments": segments,
                "stream_at": self._at(data, "stream"),
                "offsets_at": self._at(data, "segment_offsets"),
                "scale_at": self._at(data, "scale"),
                "centroids_at": self._at(data, "centroids"),
                "order_at": 192 * 4,
                "max_length": code.max_length,
            },
            x=(segments + 63) // 64,
            independent=independent,
        )


def weights(buffer: Buffer, data: PageData) -> np.ndarray:
    """A decoded buffer's weights as a float16 array in the tensor's shape, padding dropped."""
    numel = _numel(data)
    words = buffer.read(np.empty((numel + 1) // 2, dtype=np.uint32))
    return words.view(np.uint16)[:numel].view(np.float16).reshape(data.shape)


def decode(device: Device, blob: EncodedBlob, *, equations: Equations | None = None) -> np.ndarray:
    """Decode a standalone blob on the device; its float16 weights, the Python decoder's to the bit.

    For a tensor at a time. A model's tensors are decoded from one uploaded payload in one
    batch by `Equations.decode`.
    """
    raw, data = of_blob(blob)
    equations = equations or Equations(device)
    payload = device.buffer((len(raw) + 255) // 256 * 256 + 256)
    payload.write(raw)
    device.begin()
    out = equations.decode(payload, data)
    device.submit()
    return weights(out, data)
