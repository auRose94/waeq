"""The page equations on the GPU: what a page codec stored for a tensor, to a buffer of its
float16 weights.

An archive's payload is uploaded once, and each array is found in it by the byte the manifest
gives, so every tensor is decoded from where it lies. A device binds so much of a buffer at
once, and an archive can be larger: a tensor past that reach is read from a binding that begins
just before its first array. The weights are the Python decoders': the same arithmetic in the
same precision, and the tests hold them to the bit.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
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

    `arrays` gives the byte of each array, `sizes` the bytes it takes and `shapes` the shape its
    manifest entry says, so a tensor's whole span and layout are known. `fetch` reads an array's
    bytes back for the host, which the entropy code needs for its tables and nothing else needs.
    `name` is the tensor's name in the archive, for the errors.
    """

    codec: str
    shape: tuple[int, ...]
    meta: dict[str, Any]
    arrays: dict[str, int]
    fetch: Callable[[str], bytes] | None = None
    sizes: dict[str, int] = field(default_factory=dict)
    shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    name: str = ""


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
    sizes: dict[str, int] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    at = 0
    for name, raw in blob.arrays.items():
        # the zero bytes that take an array to its 8-byte boundary, as the container writes them
        chunks.append(bytes(_aligned8(at) - at))
        at = _aligned8(at)
        offsets[name] = at
        sizes[name] = len(raw)
        shapes[name] = tuple(int(d) for d in blob.array_shapes[name])
        chunks.append(raw)
        at += len(raw)
    data = PageData(blob.codec, tuple(blob.shape), dict(blob.meta), offsets, dict(blob.arrays).__getitem__, sizes, shapes, blob.name)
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
        {name: int(info["length"]) for name, info in entry.arrays.items()},
        {name: tuple(int(d) for d in info["shape"]) for name, info in entry.arrays.items()},
        entry.name,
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
    members = tuple(entry.member_names)
    return PageData(
        sub_codec,
        tuple(int(d) for d in entry.meta["layer_shape"]),
        dict(entry.meta["sub_metas"][k]),
        {name: int(entry.arrays[stored]["offset"]) for name, stored in names.items()},
        _fetcher(reader, entry, names),
        {name: int(entry.arrays[stored]["length"]) for name, stored in names.items()},
        {name: tuple(int(d) for d in entry.arrays[stored]["shape"]) for name, stored in names.items()},
        members[k] if k < len(members) else entry.name,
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

    def __init__(self, device: Device, max_range: int | None = None) -> None:
        self.device = device
        # how many bytes of a buffer one binding reaches: the device says, and a test may say less
        self.max_range = int(device.max_storage_range if max_range is None else max_range)
        # Where the levels sit on the u axis for a width of 1 to 8 bits, as the encoder's
        # linspace gave them; the curve codecs are evaluated at these and no others.
        self.axis = device.buffer(4 * (2**9 - 2))
        self.axis.write(torch.cat([normalize_coords(1 << bits) for bits in range(1, 9)]).numpy())

    def axis_at(self, bits: int) -> int:
        return 4 * ((1 << bits) - 2)

    def decode(
        self, payload: Buffer, data: PageData, *, out: Buffer | tuple[Buffer, int] | None = None, code: Code | None = None, independent: bool = False
    ) -> Buffer:
        """Record the dispatches that write `data`'s weights as float16, and return the buffer.

        `out` is a buffer of `weight_bytes` bytes, made here unless given, or a buffer and the
        byte in it to write at: the decoders are told where they write as they are told where
        they read, so a layer's experts go side by side into one buffer, which a Godot script
        needs, since it binds whole buffers. A tensor coded with
        `entropy_levels` needs its decode tables on the device too (`huffman_tables`): made
        here unless given, as a model that decodes the same tensor on every step gives them.

        A decode reads the archive and the tables and writes `out`, and nothing else: with
        `independent` it is not ordered after the dispatch before it, so decodes recorded one
        after another run alongside each other. Whatever reads what they wrote comes after a
        dispatch of its own, which is ordered after them.
        """
        if out is None:
            out = self.device.buffer(weight_bytes(data))
        if isinstance(out, tuple):
            # bound whole and told the byte: the buffer is bound the same way wherever it writes
            out, at = out
            if at % 4:
                raise ValueError(f"a decode writes its weights from byte {at}, not on a word")
        else:
            at = 0
        payload, data = self._within_reach(payload, data)
        if data.codec == "passthrough":
            self._passthrough(payload, data, out, at, independent)
        elif data.codec == "spline_quantile":
            self._spline(payload, data, out, at, independent)
        elif data.codec == "quantile_curve":
            self._chebyshev(payload, data, out, at, independent)
        elif data.codec == "entropy_levels":
            self._entropy(payload, data, out, at, code, independent)
        else:
            raise ValueError(f"the shaders do not read pages of {data.codec!r}")
        return out

    def _within_reach(self, payload: Buffer, data: PageData) -> tuple[Buffer | tuple[Buffer, int], PageData]:
        """The payload as a binding reaches the whole of a tensor, and the tensor's arrays as
        bytes into what is bound. Where the tensor lies beyond the reach, the binding begins
        256 bytes before its first array at most, and every array is taken from there."""
        first = min(data.arrays.values())
        last = max(at + data.sizes.get(name, 0) for name, at in data.arrays.items())
        if last <= self.max_range:
            return payload, data
        base = first // 256 * 256
        if last - base > self.max_range:
            raise ValueError(
                f"a tensor's pages take {last - base} bytes of the archive from its byte {base}, and a binding "
                f"on this device reaches {self.max_range}"
            )
        return (payload, base), replace(data, arrays={name: at - base for name, at in data.arrays.items()})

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

    def _passthrough(self, payload: Buffer, data: PageData, out: Buffer, at: int, independent: bool) -> None:
        words = (_numel(data) + 1) // 2
        self.device.dispatch(
            "decode_passthrough",
            (payload, out),
            {"out_words": words, "at": self._at(data, "weights"), "out_at": at},
            x=(words + 63) // 64,
            independent=independent,
        )

    def _spline(self, payload: Buffer, data: PageData, out: Buffer, at: int, independent: bool) -> None:
        num_pages, page_len = self._pages(data)
        bits = int(data.meta["bits"])
        knots = int(data.meta["num_knots"])
        if page_len % 2:
            raise ValueError(f"a page of {page_len} weights is an odd number, and two go to a word")
        if knots > MAX_KNOTS:
            raise ValueError(f"{knots} knots is more than the {MAX_KNOTS} the shader has room for")
        if "curve_record" in data.meta:
            # the knot values come out of the records the blob keeps in y_knots' place
            knots_at = self._record(data, num_pages, knots)
        else:
            knots_at = {"y_at": self._at(data, "y_knots"), "rec_at": 0, "rec_bits": 0, "tpl_at": 0, "steps_at": 0, "curve_bits": 0, "inner_bits": 0}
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
                "idx_at": self._at(data, "packed_idx"),
                "out_at": at,
                **knots_at,
            },
            x=num_pages,
            independent=independent,
        )

    def _record(self, data: PageData, num_pages: int, knots: int) -> dict[str, int]:
        """The push constants a page curve record adds: where the records, the curve templates and
        their step exponents lie, and how wide the fields of a record are.

        The width and the shape of `curve_templates` say everything about the layout: the curve
        index is as wide as the count of curves is bits, and what of the width is left over after
        the 25 bits of the two tails is six residuals of one width.
        """
        rec_bits = int(data.meta["curve_record"])
        if knots != 8:
            raise ValueError(f"a page curve record keeps two tails and six inner knots, and this tensor's pages have {knots} knots")
        templates = data.shapes.get("curve_templates", ())
        if len(templates) != 2 or templates[1] != 6:
            raise ValueError(f"curve_templates of shape {templates} is not one shape of six inner knots a curve")
        curves = int(templates[0])
        if curves < 1 or curves & (curves - 1):
            raise ValueError(f"a page curve record chooses among {curves} curves, and a record's curve index names a power of two")
        steps = data.shapes.get("curve_steps", ())
        if tuple(steps) != (6,):
            raise ValueError(f"curve_steps of shape {steps} is not a step exponent a piece for each of the six inner knots")
        curve_bits = (curves - 1).bit_length()
        rest = rec_bits - 25 - curve_bits
        if rest < 0 or rest % 6:
            raise ValueError(f"a record of {rec_bits} bits is not 25, a curve index of {curve_bits} and six residuals of one width")
        inner_bits = rest // 6
        if inner_bits > 8:
            raise ValueError(f"a residual of {inner_bits} bits is wider than the shader reads one field of a record")
        want = (num_pages * rec_bits + 7) // 8
        if data.sizes.get("knot_records", 0) < want:
            raise ValueError(f"knot_records of {data.sizes.get('knot_records', 0)} bytes holds fewer than the {want} the {num_pages} records of {rec_bits} bits take")
        return {
            "y_at": 0,  # never read where the knots come from the records
            "rec_at": self._at(data, "knot_records"),
            "rec_bits": rec_bits,
            "tpl_at": self._at(data, "curve_templates"),
            "steps_at": self._at(data, "curve_steps"),
            "curve_bits": curve_bits,
            "inner_bits": inner_bits,
        }

    def _chebyshev(self, payload: Buffer, data: PageData, out: Buffer, at: int, independent: bool) -> None:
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
                "out_at": at,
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

    def _entropy(self, payload: Buffer, data: PageData, out: Buffer, at: int, code: Code | None, independent: bool) -> None:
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
                "out_at": at,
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
