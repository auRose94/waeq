"""Entropy coding for level indices: a Huffman code per tensor, and the search for its step.

The page codec `entropy_levels` (docs/entropy-levels.md) stores a weight's level with a Huffman
code instead of a fixed width: one table per tensor, assigned in the canonical order (shortest
code first, then by cell number) and written most significant bit first. That is the other way
round from the fixed-width coordinates of `pack_bits`, which fill a byte from its low end: a
canonical code is read from its first bit.

Every function here is pure and takes and gives numpy arrays. The search for the step reads the
values it is given and nothing else, so the same values give the same archive on any machine.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

# Bisection stops on its own when the geometric mean of its ends rounds to one of them; this is
# only a backstop against a loop that somehow does not.
_MAX_BISECTIONS = 128


def huffman_lengths(counts: np.ndarray) -> np.ndarray:
    """Code length of each symbol of a Huffman code for `counts`; 0 where nothing falls.

    Of two nodes of the same weight the older one is taken first, so the same counts always give
    the same lengths. A single used symbol gets one bit: a length of 0 says a symbol is unused,
    and one bit a value is the least any code here takes.
    """
    weights = [int(w) for w in np.asarray(counts).reshape(-1)]
    if any(w < 0 for w in weights):
        raise ValueError("counts must not be negative")
    lengths = [0] * len(weights)
    heap = [(w, i) for i, w in enumerate(weights) if w > 0]
    if not heap:
        return np.zeros(len(weights), dtype=np.int64)
    if len(heap) == 1:
        lengths[heap[0][1]] = 1
        return np.asarray(lengths, dtype=np.int64)
    heapq.heapify(heap)
    # Node numbers from len(weights) up are the joins of two earlier nodes; leaves keep their own.
    joins: list[tuple[int, int]] = []
    next_node = len(weights)
    while len(heap) > 1:
        left, right = heapq.heappop(heap), heapq.heappop(heap)
        joins.append((left[1], right[1]))
        heapq.heappush(heap, (left[0] + right[0], next_node))
        next_node += 1
    stack = [(heap[0][1], 0)]
    while stack:
        node, depth = stack.pop()
        if node < len(weights):
            lengths[node] = depth
        else:
            left, right = joins[node - len(weights)]
            stack.append((left, depth + 1))
            stack.append((right, depth + 1))
    return np.asarray(lengths, dtype=np.int64)


def mean_bits(lengths: np.ndarray, counts: np.ndarray) -> float:
    """The mean length in bits of a code over the symbols it counts; 0 where nothing falls."""
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    total = int(counts.sum())
    return int((lengths * counts).sum()) / total if total else 0.0


def canonical_order(lengths: np.ndarray) -> np.ndarray:
    """The symbols that have a code, shortest code first and then by symbol number."""
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    used = np.flatnonzero(lengths > 0)
    return used[np.lexsort((used, lengths[used]))]


def canonical_codes(lengths: np.ndarray) -> np.ndarray:
    """The code of each symbol, right-aligned in an integer, for code lengths in canonical order:
    the first is 0, and each is the one before plus one, shifted up whenever the code grows."""
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    longest = int(lengths.max()) if lengths.size else 0
    if longest > 63:
        raise ValueError(f"a code of {longest} bits does not fit the 63 bits an integer holds here")
    codes = np.zeros(lengths.size, dtype=np.uint64)
    code, previous = 0, 0
    for at, symbol in enumerate(canonical_order(lengths)):
        if at:
            code = (code + 1) << (int(lengths[symbol]) - previous)
        previous = int(lengths[symbol])
        codes[symbol] = code
    return codes


@dataclass(frozen=True)
class CanonicalTable:
    """What reads a stream written with one set of code lengths.

    `first_code`, `first_symbol` and `per_length` are indexed by code length: the smallest code
    of that length, where its symbols begin in `order`, and how many there are.
    """

    lengths: np.ndarray
    order: np.ndarray
    first_code: np.ndarray
    first_symbol: np.ndarray
    per_length: np.ndarray
    max_length: int


def canonical_table(lengths: np.ndarray) -> CanonicalTable:
    """The decode tables of a canonical code, from its lengths alone."""
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    order = canonical_order(lengths)
    max_length = int(lengths[order].max()) if order.size else 0
    first_code = np.zeros(max_length + 1, dtype=np.uint64)
    first_symbol = np.zeros(max_length + 1, dtype=np.int64)
    per_length = np.bincount(lengths[order], minlength=max_length + 1).astype(np.int64)
    if order.size:
        codes = canonical_codes(lengths)
        at = 0
        for length in range(1, max_length + 1):
            first_symbol[length] = at
            if per_length[length]:
                first_code[length] = codes[order[at]]
            at += int(per_length[length])
    return CanonicalTable(lengths, order, first_code, first_symbol, per_length, max_length)


def encode_stream(symbols: np.ndarray, codes: np.ndarray, lengths: np.ndarray) -> bytes:
    """Each symbol's code in order, most significant bit first; the last byte's spare bits are 0."""
    symbols = np.asarray(symbols, dtype=np.int64).reshape(-1)
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    codes = np.asarray(codes, dtype=np.uint64).reshape(-1)
    if symbols.size and (int(symbols.min()) < 0 or int(symbols.max()) >= lengths.size):
        raise ValueError(f"symbols must lie in [0, {lengths.size - 1}]")
    lens = lengths[symbols]
    total = int(lens.sum())
    bits = np.zeros(((total + 7) // 8) * 8, dtype=np.uint8)
    starts = np.cumsum(lens) - lens
    for length in np.unique(lens):
        if length == 0:
            continue
        here = np.flatnonzero(lens == length)
        shifts = np.arange(int(length) - 1, -1, -1, dtype=np.uint64)
        places = starts[here][:, None] + np.arange(int(length), dtype=np.int64)[None, :]
        bits[places] = ((codes[symbols[here]][:, None] >> shifts) & 1).astype(np.uint8)
    return np.packbits(bits).tobytes()


def decode_stream(data: bytes | np.ndarray, table: CanonicalTable, count: int) -> np.ndarray:
    """The first `count` symbols of a stream; the bits after them are padding and are not read.

    Raises when the stream ends before `count` symbols have been read.
    """
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}")
    out = np.empty(count, dtype=np.int64)
    if count == 0:
        return out
    if table.order.size == 0:
        raise ValueError("a table with no used symbol decodes nothing")
    order = table.order.tolist()
    first_code = table.first_code.tolist()
    first_symbol = table.first_symbol.tolist()
    per_length = table.per_length.tolist()
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big").tolist()
    at = 0
    for i in range(count):
        code = 0
        for length in range(1, table.max_length + 1):
            if at == len(bits):
                raise ValueError(f"the stream ends after {i} of {count} symbols")
            code = (code << 1) | bits[at]
            at += 1
            if first_code[length] <= code < first_code[length] + per_length[length]:
                out[i] = order[first_symbol[length] + code - first_code[length]]
                break
        else:
            raise ValueError(f"bits that are no code: the symbol {i} runs past every code in the table")
    return out


def segment_offsets(lengths: np.ndarray) -> np.ndarray:
    """Where each segment of a stream starts, in bytes, given the bytes its segments take.

    Segments lie end to end and each starts on a byte, so a decoder can begin at any of them.
    """
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    if lengths.size and (int(lengths.min()) < 0 or int(lengths.sum()) > np.iinfo(np.uint32).max):
        raise ValueError("the segments of a stream must take at least 0 and at most 2^32 - 1 bytes in all")
    if not lengths.size:
        return np.zeros(0, dtype=np.uint32)
    return np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.uint32)


def cell_indices(unit: np.ndarray, step: float) -> tuple[np.ndarray, int]:
    """The cell of each of `unit`, counted from the lowest one, and that lowest cell's number.

    A value's cell is floor(unit / step): the grid starts at 0, so a cell never spans zero. The
    first cell is the lowest one a value falls in, negative when values do. The division is made
    in the values' own precision, so an encoder that uses this gives the cells the rate was
    found on.
    """
    if not step > 0:
        raise ValueError(f"step must be positive, got {step}")
    cells = np.floor(np.asarray(unit).reshape(-1) / step)
    if not cells.size:
        return np.zeros(0, dtype=np.int64), 0
    if not np.isfinite(cells).all() or float(np.abs(cells).max()) >= 2.0 ** 62:
        raise ValueError("the values span more cells than a 64-bit integer counts at this step")
    cells = cells.astype(np.int64)
    first = int(cells.min())
    return cells - first, first


def cell_counts(unit: np.ndarray, step: float) -> tuple[np.ndarray, int]:
    """How many of `unit` fall in each cell of a uniform grid of width `step`, and the first cell's number."""
    cells, first = cell_indices(unit, step)
    return np.bincount(cells), first


def _coarsest(counts: np.ndarray, first: int) -> bool:
    """Whether a wider step merges nothing more: one cell is left, or the two that touch zero."""
    return counts.size == 1 or (counts.size == 2 and first == -1)


def find_step(unit: np.ndarray, target_bits: float) -> float:
    """The smallest step of a uniform grid over `unit` whose Huffman-coded cells take `target_bits`
    a value at most.

    The finer the grid the more bits a value takes, so the answer is the edge where the rate
    drops through the target: found by halving or doubling from a step of 1 until the target is
    bracketed, then by bisection to the last bit of a float. Two targets cannot be met, and the
    search stops where the grid can do no better: one at or above what the values' own entropy
    needs (every step fits; the first that gives each distinct value a cell is returned), and
    one below the one bit a value always takes (a wider step merges values no further than the
    two cells that touch zero). Every rate costs a pass over the values.
    """
    if not target_bits > 0:
        raise ValueError(f"target_bits must be positive, got {target_bits}")
    unit = np.asarray(unit).reshape(-1)
    if unit.size == 0:
        raise ValueError("find_step needs at least one value")
    if not np.isfinite(unit).all():
        raise ValueError("find_step needs finite values")

    def rate(step: float) -> tuple[float, np.ndarray, int]:
        counts, first = cell_counts(unit, step)
        return mean_bits(huffman_lengths(counts), counts), counts, first

    bits, counts, _ = rate(1.0)
    if bits > target_bits:
        low, high = 1.0, 2.0
        while True:
            bits, counts, first = rate(high)
            if bits <= target_bits:
                break
            if _coarsest(counts, first):
                return high
            low, high = high, high * 2.0
    else:
        distinct = np.unique(unit).size
        if counts.size == distinct:
            return 1.0
        low, high = 0.5, 1.0
        while True:
            bits, counts, _ = rate(low)
            if bits > target_bits:
                break
            if counts.size == distinct:
                return low
            low, high = low / 2.0, low
    for _ in range(_MAX_BISECTIONS):
        mid = math.sqrt(low * high)
        if not low < mid < high:
            break
        if rate(mid)[0] > target_bits:
            low = mid
        else:
            high = mid
    return high


@dataclass(frozen=True)
class LevelGrid:
    """One uniform grid over a tensor's values, and the level of each of its cells.

    `first` is the number of the lowest cell a value falls in; cells are counted from it.
    `centroids` holds a cell's level in the values' own units: the mean of the values that fall
    in the cell.
    """

    step: float
    first: int
    centroids: np.ndarray  # float32, one a cell


def fit_levels(unit: np.ndarray, target_bits: float) -> LevelGrid:
    """The grid of the step `find_step` gives `unit` at `target_bits`, with the level of each cell.

    A cell's level is the mean of the values that fall in it, the level of least squared error
    within the cell. A cell nothing falls in takes the middle of its own run of the grid, so the
    table stays finite and monotone: there is a level for any cell a weight may be moved to.
    """
    unit = np.asarray(unit).reshape(-1)
    step = find_step(unit, target_bits)
    cells, first = cell_indices(unit, step)
    counts = np.bincount(cells)
    sums = np.bincount(cells, weights=unit.astype(np.float64))
    centroids = np.where(counts > 0, sums / np.maximum(counts, 1), (np.arange(counts.size) + first + 0.5) * step)
    return LevelGrid(step=step, first=first, centroids=centroids.astype(np.float32))
