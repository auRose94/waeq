"""Entropy-coded levels (`entropy_levels`): one uniform grid per tensor, Huffman-coded.

A tensor is cut into pages as every page codec cuts it. A page stores its RMS in float16 and
nothing else. The tensor stores one uniform grid in units of that RMS, so a weight's cell is
floor(w / (rms * step)); the mean value of each cell; and one Huffman code. The step is chosen
so that the mean code length is the rate asked for (`code_bits`, or `bits` where that is 0), and
the code spends its bits where the weights are: the cells near zero, where most of them sit,
are finer than a fixed-width code of the same rate can afford. Nothing is stored per page but
its scale, so `bits=4` is 4.03 bits a weight where a page curve makes it 4.25.

The stream is cut into byte-aligned segments of 64 pages, each decodable on its own, which is
what lets WoEQ's threads split a tensor as they split the other codecs'. Decoding is one float32
multiply a weight, the cell's mean times the page's scale, so Python and Rust agree by
construction. The format is written out in docs/entropy-levels.md.

Error compensation (waeq.compensate) can choose the cells in place of the codec. It fits the
grid as the codec would and picks cells on it; the codec is handed both, keeps the grid's levels,
and makes the code from the cells it was given.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from waeq.codecs.base import (
    DEFAULT_CHUNK_PAGES,
    array_to_bytes,
    bytes_to_tensor,
    make_blob,
    pad_to_pages,
    torch_dtype_name,
    unpad_from_pages,
)
from waeq.entropy import (
    LevelGrid,
    canonical_codes,
    canonical_table,
    cell_indices,
    decode_stream,
    encode_stream,
    fit_levels,
    huffman_lengths,
    mean_bits,
    segment_offsets,
)
from waeq.types import CodecConfig, EncodedBlob

PAGES_PER_SEGMENT = 64


def target_code_bits(config: CodecConfig) -> float:
    """The mean code length a weight is asked for: `code_bits` where it is set, else `bits`."""
    target = float(config.code_bits) if config.code_bits > 0 else float(config.bits)
    if not target > 0:
        raise ValueError(f"entropy_levels needs a positive code length, got {target}")
    return target


def page_scales(values: np.ndarray) -> np.ndarray:
    """Each page's RMS as it is stored, float16, a column of its own: (pages, page) in, (pages, 1) out.

    The scale is used as it is stored, so the decoder's product is the encoder's.
    """
    rms = np.sqrt(np.square(values.astype(np.float64)).mean(axis=1)).astype(np.float16)
    return rms[:, None]


def unit_values(values: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """A page's weights in units of its own scale, in float32.

    A page whose scale is 0, its weights being zero or too small for float16, keeps its own
    values: they take the cell of value 0, and come back as zeros, which is what a zero scale
    makes of any level.
    """
    return values / np.where(scale > 0, scale, 1).astype(np.float32)


def indices_to_cells(indices: torch.Tensor, slots: int, pad: int, num_cells: int) -> np.ndarray:
    """Cells chosen outside the codec, one to a slot of the tensor's pages.

    They cover the tensor's weights in row-major order, counted from the grid's lowest cell, and
    may already cover the padding. The padding repeats the last of them, as the weights repeat
    their last value, so cells chosen as the nearest ones give the codec what it would have taken.
    """
    cells = indices.detach().reshape(-1).to(torch.int64).cpu().numpy()
    if not slots - pad <= cells.size <= slots:
        raise ValueError(f"got {cells.size} cells for the {slots - pad} weights of the tensor")
    if cells.size and (int(cells.min()) < 0 or int(cells.max()) >= num_cells):
        raise ValueError(f"cells must lie between 0 and {num_cells - 1}, got {int(cells.min())} to {int(cells.max())}")
    if cells.size < slots:
        cells = np.concatenate([cells, np.full(slots - cells.size, cells[-1])])
    return cells


def encode_entropy_levels(
    name: str,
    tensor: torch.Tensor,
    config: CodecConfig,
    *,
    executor: ThreadPoolExecutor | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
    indices: torch.Tensor | None = None,
    grid: LevelGrid | None = None,
) -> EncodedBlob:
    """Encode a tensor as a scale a page, a uniform grid of cells and the Huffman-coded cell of each weight.

    A page whose RMS is zero, or too small for float16, is stored with scale 0 and its weights in
    the cell of value 0; it comes back as zeros.

    `indices` (tensor-shaped cell indices, in row-major order) are cells chosen outside the codec,
    in place of the nearest ones: error compensation hands back these. They are counted from the
    grid's lowest cell and must lie on the grid. `grid` is the grid they were chosen from, where
    the chooser has fitted it; otherwise the codec fits it here, as it does for the nearest cells.
    Either way the levels stored are the grid's, so a weight comes back at the level its cell was
    chosen against; and the code is made from the cells actually stored, so `mean_code_bits` is
    the rate achieved: a chooser that moves weights between cells moves it a little.

    `executor` and `chunk_pages` are taken as every page codec takes them and not used: the step
    and the code belong to the whole tensor, so there is nothing to split, and the bytes are the
    same for any of them.
    """
    flat = tensor.detach().float().reshape(-1).cpu()
    pages, pad = pad_to_pages(flat, config.page_size)
    num_pages = int(pages.shape[0])
    page_len = int(pages.shape[1]) if num_pages else 0
    target = target_code_bits(config)
    scale = np.zeros((num_pages, 1), dtype=np.float16)
    centroids = np.zeros(0, dtype=np.float32)
    lengths = np.zeros(0, dtype=np.uint8)
    stream, offsets, first, rate = b"", np.zeros(0, dtype=np.uint32), 0, 0.0
    if num_pages:
        scale = page_scales(pages.numpy())
        unit = unit_values(pages.numpy(), scale)
        fitted = fit_levels(unit.reshape(-1), target) if grid is None else grid
        first, centroids = fitted.first, fitted.centroids
        # the nearest cells, or the ones chosen on this grid
        cells = (
            cell_indices(unit, fitted.step)[0]
            if indices is None
            else indices_to_cells(indices, num_pages * page_len, pad, centroids.size)
        )
        counts = np.bincount(cells, minlength=centroids.size)
        lengths = huffman_lengths(counts)
        rate = mean_bits(lengths, counts)
        codes = canonical_codes(lengths)
        per = PAGES_PER_SEGMENT * page_len
        pieces = [encode_stream(cells[at:at + per], codes, lengths) for at in range(0, cells.size, per)]
        stream = b"".join(pieces)
        offsets = segment_offsets([len(piece) for piece in pieces])
    return make_blob(
        name=name,
        codec="entropy_levels",
        shape=tuple(tensor.shape),
        orig_dtype=torch_dtype_name(tensor.dtype),
        meta={
            "target_bits": target,
            "mean_code_bits": rate,
            "page_size": page_len,
            "num_pages": num_pages,
            "pad": pad,
            "first_cell": first,
            "pages_per_segment": PAGES_PER_SEGMENT,
        },
        arrays={
            "scale": array_to_bytes(scale, "float16"),
            "centroids": array_to_bytes(centroids, "float32"),
            "code_lengths": array_to_bytes(lengths, "uint8"),
            "stream": (stream, (len(stream),), "uint8"),
            "segment_offsets": array_to_bytes(offsets, "uint32"),
        },
    )


def decode_entropy_levels(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
    *,
    executor: ThreadPoolExecutor | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
) -> torch.Tensor:
    """Synthesize the tensor: each weight is its cell's mean times its page's scale, one float32 multiply.

    `executor` and `chunk_pages` are taken as every page codec takes them and not used: a
    segment's stream is read in order, and waeq.entropy's plain reader is what reads it.
    """
    num_pages = int(blob.meta["num_pages"])
    page_len = int(blob.meta["page_size"])
    if num_pages == 0 or page_len == 0:
        return torch.empty(blob.shape, device=device, dtype=dtype)
    scale = bytes_to_tensor(
        blob.arrays["scale"], blob.array_shapes["scale"], blob.array_dtypes["scale"], device=device
    ).float()
    centroids = bytes_to_tensor(
        blob.arrays["centroids"], blob.array_shapes["centroids"], blob.array_dtypes["centroids"], device=device
    ).float()
    table = canonical_table(np.frombuffer(blob.arrays["code_lengths"], dtype=np.uint8).astype(np.int64))
    offsets = np.frombuffer(blob.arrays["segment_offsets"], dtype="<u4").astype(np.int64)
    stream = blob.arrays["stream"]
    per = int(blob.meta["pages_per_segment"]) * page_len
    cells = np.empty(num_pages * page_len, dtype=np.int64)
    at = 0
    for segment, start in enumerate(offsets.tolist()):
        stop = offsets[segment + 1] if segment + 1 < offsets.size else len(stream)
        count = min(per, cells.size - at)
        cells[at:at + count] = decode_stream(stream[start:stop], table, count)
        at += count
    levels = centroids[torch.from_numpy(cells).to(device).reshape(num_pages, page_len)]
    return unpad_from_pages(levels * scale, blob.shape).to(dtype)
