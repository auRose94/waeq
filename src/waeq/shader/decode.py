"""The page equations on the GPU: what a page codec stored for a tensor, to a buffer of its
float16 weights, or to its pages' levels alone.

An archive's payload is uploaded once, and each array is found in it by the byte the manifest
gives, so every tensor is decoded from where it lies. A device binds so much of a buffer at
once, and an archive can be larger: a tensor past that reach is read from a binding that begins
just before its first array. The weights are the Python decoders': the same arithmetic in the
same precision, and the tests hold them to the bit.

A page of a curve codec keeps its levels, and a weight is one of them: so a matrix kernel can
read the coordinates from the archive and take each weight from the levels, made once at load
(`Equations.levels`, `Pages`), and the tensor is never expanded. That is the residency `pages`
of waeq.shader.model.
"""
from __future__ import annotations

from collections.abc import Sequence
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


# The page codecs the matrix kernels read as pages: a weight is its page's level at its
# coordinate, and a page keeps its levels (a curve through knots, or a Chebyshev one). The entropy
# code is not among them: its stream is read from a segment's start, a thread a segment.
LEVELS_CODECS = ("spline_quantile", "quantile_curve")


def levels_bytes(data: PageData) -> int:
    """The bytes a tensor's levels take on the device: `2**bits` in float16 for each of its pages,
    padded for what follows."""
    return _aligned8(int(data.meta["num_pages"]) * (1 << int(data.meta["bits"])) * 2)


def readable_as_pages(data: PageData) -> bool:
    """Whether the matrix kernels read a tensor's pages where they lie: a page codec whose levels
    a page keeps, cut into pages whose length is a power of two, so that the page of a weight is
    the top bits of its place in the tensor; and a page whose levels take less room than its
    coordinates, since both are read for every weight: in pages of 512 that is so up to 7 bits,
    and at 8 bits the two together are the float16 they would replace."""
    if data.codec not in LEVELS_CODECS:
        return False
    page_len, bits = int(data.meta["page_size"]), int(data.meta["bits"])
    return page_len >= 2 and page_len & (page_len - 1) == 0 and (1 << (bits + 1)) * 8 < page_len * bits


# What the matrix kernels and the embedding kernel read as a matrix, by the ends of the names of
# the tensors they read through them. Everything else a model keeps is read as the float16 it is
# expanded to, whatever an archive codes it in: a norm's gain, a bias, a router's correction, and
# a linear-attention layer's convolution, decay and step. A linear attention's matrices are named
# another way (in_proj_qkv.weight and the like), so they are said by what they contain.
PAGE_READ = ("_proj.weight", ".mlp.gate.weight", ".mlp.shared_expert_gate.weight", "embed_tokens.weight", "lm_head.weight")
PAGE_INSIDE = (".in_proj_",)


def read_as_pages(name: str, data: PageData) -> bool:
    """Whether a model tensor is read as its pages: a matrix a matrix kernel reads, or the
    embedding, in a page codec they read. The rest is expanded as under `weights`, among it a
    tensor of one dimension where an archive codes those in pages too."""
    if not name.endswith(PAGE_READ) and not (name.endswith(".weight") and any(part in name for part in PAGE_INSIDE)):
        return False
    return readable_as_pages(data)


@dataclass(frozen=True)
class Pages:
    """A page-coded tensor as the matrix kernels read it (`PAGES` in linear.comp and embed.comp):
    the binding its coordinates are read through and the byte they begin at in it, the buffer its
    levels lie in and the byte they begin at, its bits a coordinate, and log2 of its page length.

    The coordinates are bound as the float16 of a matrix would be: the payload, or the payload
    bound from up to 256 bytes before the tensor's first array where the tensor lies past what a
    binding reaches.
    """

    coords: Buffer | tuple[Buffer, int]
    idx_at: int
    levels: Buffer | tuple[Buffer, int]
    levels_at: int
    bits: int
    page_shift: int

    def table(self) -> dict[str, int]:
        """The push constants a matrix kernel takes beyond a float16 matrix's."""
        return {"bits": self.bits, "page_shift": self.page_shift, "idx_at": self.idx_at, "levels_at": self.levels_at}


def pages_of(equations: "Equations", payload: Buffer, data: PageData, levels: Buffer | tuple[Buffer, int]) -> Pages:
    """Where a tensor's pages are read from: its coordinates where `equations.within_reach` binds
    them, and the levels a `Equations.levels` wrote (`levels`, or the buffer and the byte in it)."""
    bound, rebased = equations.within_reach(payload, data)
    page_len = int(data.meta["page_size"])
    at = 0
    if isinstance(levels, tuple):
        levels, at = levels
    return Pages(bound, equations.at(rebased, "packed_idx"), levels, at, int(data.meta["bits"]), page_len.bit_length() - 1)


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
        # An expert's three tensors' share of what every page of a curve keeps, made once for the
        # three (`levels_of_expert`): the basis buffer, and the word each row's share begins at.
        self._expert_basis: dict[tuple, tuple[Buffer, list[int]]] = {}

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
            whole, (out, at) = out, self.from_nearer(out, at)
        else:
            whole, at = out, 0
        payload, data = self.within_reach(payload, data)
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
        return whole

    def levels(
        self, payload: Buffer, data: PageData, *, out: Buffer | tuple[Buffer, int] | None = None, independent: bool = False
    ) -> Buffer:
        """Record the dispatches that write `data`'s pages' levels as float16, two to a word, and
        return the buffer they lie in.

        `out` is a buffer of `levels_bytes` bytes, made here unless given, or a buffer and the byte
        in it to write at, as `decode` takes one. A level is the float16 of the weight that names
        it, what `decode` would write wherever a page's coordinate names it, so a matrix kernel
        that takes a weight from here multiplies what it would have read from the expanded tensor.
        Only the page codecs of `LEVELS_CODECS` keep levels to write.
        """
        if data.codec not in LEVELS_CODECS:
            raise ValueError(f"the page decoders write no levels for {data.codec!r}")
        if out is None:
            out = self.device.buffer(levels_bytes(data))
        whole, at = out, 0
        if isinstance(out, tuple):
            out, at = out
            if at % 4:
                raise ValueError(f"the levels are written from byte {at}, not on a word")
            whole, (out, at) = out, self.from_nearer(out, at)
        payload, data = self.within_reach(payload, data)
        if data.codec == "spline_quantile":
            self._spline(payload, data, out, at, independent, levels_only=True)
        else:
            self._chebyshev(payload, data, out, at, independent, levels_only=True)
        return whole

    def levels_of_expert(
        self,
        parts: Sequence[tuple[Buffer | tuple[Buffer, int], PageData]],
        outs: Sequence[Buffer | tuple[Buffer, int]],
        *,
        independent: bool = False,
    ) -> None:
        """Record the one dispatch that makes an expert's three tensors' pages' levels, where
        three calls to `levels` would make three: a row of the dispatch a tensor, named by the
        second workgroup dimension, a thread a page. Each tensor is bound where its arrays lie
        and where its levels go, as `levels` binds one, and the three need not have anything of
        their layout the same: their bases of coordinates, their records and their counts of
        pages are their own, and so is their width's place on the u axis.

        What every page of a tensor shares is not made a page at a time: the knots' places, and
        at each level's place on the u axis the interval and the four of the Hermite basis there,
        are made once on the host into the buffer of the last binding, in `pchip_eval`'s
        arithmetic, so the kernel makes nothing of a page but what the page's record says. The
        buffer is kept for the three from the first cut that chose them.

        Every tensor of the three must keep its knots in curve records, and its knot positions
        where the host can read them (`fetch`), as the experts a streamed step reads all do;
        anything else goes back to `levels`, a dispatch a tensor. `parts` is three (binding,
        PageData) pairs and `outs` three bindings, as `levels` takes them one at a time.
        """
        if len(parts) != 3 or len(outs) != 3:
            raise ValueError(f"an expert is three tensors, and these are {len(parts)} over {len(outs)}")
        if any(data.codec != "spline_quantile" or "curve_record" not in data.meta or data.fetch is None for _, data in parts):
            for (payload, data), out in zip(parts, outs):
                self.levels(payload, data, out=out, independent=independent)
            return
        # what the three are, said without reading the archive: a tensor's name says it in a
        # model, and the rest is there for a blob that has no name of its own
        key = tuple(
            (data.name, int(data.meta["bits"]), int(data.meta["num_pages"]), data.shape, int(data.arrays.get("x_knots", 0)))
            for _, data in parts
        )
        held = self._expert_basis.get(key)
        if held is None:
            shares = [self._basis_share(data) for _, data in parts]
            basis_at = []
            words = 0
            for share in shares:
                basis_at.append(words)
                words += share.size
            basis = self.device.buffer(max(4 * words, 16))
            basis.write(np.concatenate(shares))
            held = self._expert_basis[key] = (basis, basis_at)
        basis, basis_at = held
        rows = []
        for (payload, data), out in zip(parts, outs):
            payload, data = self.within_reach(payload, data)
            num_pages, _page_len = self._pages(data)
            if isinstance(out, tuple):
                buffer, at = out
                if at % 4:
                    raise ValueError(f"the levels are written from byte {at}, not on a word")
                buffer, at = self.from_nearer(buffer, at)
            else:
                buffer, at = out, 0
            rows.append((payload, buffer, at, num_pages, 1 << int(data.meta["bits"]), self._record(data, num_pages, int(data.meta["num_knots"]))))
        push: dict[str, int] = {}
        for index, (_payload, _buffer, at, num_pages, levels, rec) in enumerate(rows):
            push[f"num_pages{index}"] = num_pages
            push[f"levels{index}"] = levels
            push[f"out_at{index}"] = at
            push[f"rec_at{index}"] = rec["rec_at"]
            push[f"rec_bits{index}"] = rec["rec_bits"]
            push[f"tpl_at{index}"] = rec["tpl_at"]
            push[f"steps_at{index}"] = rec["steps_at"]
            push[f"curve_bits{index}"] = rec["curve_bits"]
            push[f"inner_bits{index}"] = rec["inner_bits"]
            push[f"basis_at{index}"] = basis_at[index]
        self.device.dispatch(
            "levels_expert_record",
            (rows[0][0], rows[1][0], rows[2][0], rows[0][1], rows[1][1], rows[2][1], basis),
            push,
            x=(max(row[3] for row in rows) + 63) // 64,
            y=3,
            independent=independent,
        )

    def _basis_share(self, data: PageData) -> np.ndarray:
        """A tensor's share of what every page of it keeps, as 32-bit words: the knots' places
        float32, then at each level's place on the u axis the interval it falls in and the four of
        the Hermite basis there. It is `pchip_eval`'s arithmetic, float32 and in the order the
        curve kernel evaluates it, a quotient as NumPy divides (`exact_div` is that quotient on
        any conforming device), so the kernel that reads these instead of making them a page at a
        time writes the same level to the bit."""
        bits = int(data.meta["bits"])
        levels = 1 << bits
        knots = int(data.meta["num_knots"])
        x = np.frombuffer(data.fetch("x_knots"), dtype="<f4")[:knots].copy()
        # the places on the u axis, as the axis buffer holds them: the encoder's linspace gave them
        xq = np.clip(normalize_coords(levels).numpy(), x[0], x[knots - 1])
        # the last knot that is not past the place, clamped to the intervals, as the kernel takes it
        j = np.searchsorted(x, xq, side="right").astype(np.int64) - 1
        np.clip(j, 0, knots - 2, out=j)
        x0 = x[j]
        h = x[j + 1] - x0
        t = (xq - x0) / h
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = (t3 - 2.0 * t2 + t) * h
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = (t3 - t2) * h
        # the intervals as float32 words of their own bits, that the whole is one and the same width
        return np.concatenate([x, h00, h10, h01, h11, j.astype(np.uint32).view(np.float32)]).view(np.uint32)

    @staticmethod
    def from_nearer(out: Buffer, at: int) -> tuple[Buffer | tuple[Buffer, int], int]:
        """A buffer and the byte in it a decoder writes at, as its dispatch takes them: the
        buffer whole and the byte told, where a push constant holds the byte, 32 bits of it;
        and where it does not, the buffer bound from 256 bytes before the byte at most and the
        byte told from there. A host that binds whole buffers only, as Godot's does, writes no
        further than 4 GiB into one for that reason."""
        if at < 2**32:
            return out, at
        base = at // 256 * 256
        return (out, base), at - base

    def within_reach(self, payload: Buffer, data: PageData) -> tuple[Buffer | tuple[Buffer, int], PageData]:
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

    def at(self, data: PageData, name: str) -> int:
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
            {"out_words": words, "at": self.at(data, "weights"), "out_at": at},
            x=(words + 63) // 64,
            independent=independent,
        )

    def _spline(self, payload: Buffer, data: PageData, out: Buffer, at: int, independent: bool, levels_only: bool = False) -> None:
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
            knots_at = {"y_at": self.at(data, "y_knots"), "rec_at": 0, "rec_bits": 0, "tpl_at": 0, "steps_at": 0, "curve_bits": 0, "inner_bits": 0}
        if levels_only and "curve_record" in data.meta:
            # a thread a page: the other kernel gives a page a workgroup of 64 threads for the
            # weights it writes, and its barriers cost more than a page's levels' arithmetic
            self.device.dispatch(
                "levels_spline_record",
                (payload, out, (self.axis, self.axis_at(bits))),
                {
                    "num_pages": num_pages,
                    "levels": 1 << bits,
                    "x_at": self.at(data, "x_knots"),
                    "out_at": at,
                    **{key: knots_at[key] for key in ("rec_at", "rec_bits", "tpl_at", "steps_at", "curve_bits", "inner_bits")},
                },
                x=(num_pages + 63) // 64,
                independent=independent,
            )
            return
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
                "x_at": self.at(data, "x_knots"),
                "idx_at": self.at(data, "packed_idx"),
                "out_at": at,
                "levels_only": int(levels_only),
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
            "rec_at": self.at(data, "knot_records"),
            "rec_bits": rec_bits,
            "tpl_at": self.at(data, "curve_templates"),
            "steps_at": self.at(data, "curve_steps"),
            "curve_bits": curve_bits,
            "inner_bits": inner_bits,
        }

    def _chebyshev(self, payload: Buffer, data: PageData, out: Buffer, at: int, independent: bool, levels_only: bool = False) -> None:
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
                "coeffs_at": self.at(data, "coeffs"),
                "idx_at": self.at(data, "packed_idx"),
                "out_at": at,
                "levels_only": int(levels_only),
            },
            # a workgroup takes two weights' worth of slots, or a page when it writes its levels alone
            x=num_pages if levels_only else (slots + 127) // 128,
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
                "stream_at": self.at(data, "stream"),
                "offsets_at": self.at(data, "segment_offsets"),
                "scale_at": self.at(data, "scale"),
                "centroids_at": self.at(data, "centroids"),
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
