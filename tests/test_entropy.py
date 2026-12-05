"""Unit tests for the entropy coding of level indices in waeq.entropy."""
from __future__ import annotations

import math

import numpy as np
import pytest

from waeq.entropy import (
    canonical_codes,
    canonical_order,
    canonical_table,
    cell_counts,
    cell_indices,
    decode_stream,
    encode_stream,
    find_step,
    huffman_lengths,
    mean_bits,
    segment_offsets,
)


def _optimal_mean_length(weights: list[int]) -> float:
    """The least mean code length over every binary prefix code, found by trying every tree.

    A prefix code splits the symbols between its root's two branches, and each side again.
    """
    if len(weights) <= 1:
        return 0.0
    total = sum(weights)
    best = math.inf
    for mask in range(1, 1 << (len(weights) - 1)):  # each split once: the sets with or without the first symbol
        left = [w for i, w in enumerate(weights) if mask >> i & 1]
        right = [w for i, w in enumerate(weights) if not mask >> i & 1]
        best = min(best, (sum(left) * _optimal_mean_length(left) + sum(right) * _optimal_mean_length(right)) / total)
    return 1.0 + best  # the bit that chooses the branch, for every symbol


def _a_code_and_symbols(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A Huffman code over some symbols, unused ones among them, and symbols drawn to a skewed law."""
    size = int(rng.integers(1, 40))
    counts = rng.integers(0, 50, size) ** int(rng.integers(1, 5))
    counts[0] += 1  # at least one symbol is used
    lengths = huffman_lengths(counts)
    weights = np.arange(1, size + 1) ** -float(rng.uniform(0.0, 2.5)) * (counts > 0)
    symbols = rng.choice(size, size=int(rng.integers(0, 5000)), p=weights / weights.sum())
    return lengths, symbols


def _decode_by_hand(data: bytes, lengths: np.ndarray, count: int) -> list[int]:
    """The symbols read by matching code words a bit at a time: the slow, obvious decoder."""
    words = {format(int(code), f"0{int(length)}b"): symbol
             for symbol, (code, length) in enumerate(zip(canonical_codes(lengths), lengths)) if length}
    bits = "".join(f"{byte:08b}" for byte in data)
    out, at = [], 0
    while len(out) < count:
        for length in range(1, int(lengths.max()) + 1):
            if bits[at:at + length] in words:
                out.append(words[bits[at:at + length]])
                at += length
                break
        else:
            raise AssertionError("the bits match no code")
    return out


def _rate(unit: np.ndarray, step: float) -> float:
    counts, _ = cell_counts(unit, step)
    return mean_bits(huffman_lengths(counts), counts)


@pytest.mark.parametrize("weights", [
    [1, 1], [1, 1, 1], [1, 1, 1, 1], [8, 4, 2, 1, 1], [5, 1, 1, 1, 1, 1], [3, 3, 3, 1, 1],
    [10, 0, 7, 0, 2], [1, 2, 4, 8, 16, 32], [1, 1, 2, 3, 5, 8], [100, 1, 1], [4, 4, 4, 4, 1],
])
def test_huffman_lengths_give_the_shortest_mean_code_of_any_prefix_code(weights: list[int]) -> None:
    lengths = huffman_lengths(weights)
    used = [w for w in weights if w]
    shortest = 1.0 if len(used) == 1 else _optimal_mean_length(used)  # one symbol alone still takes a bit
    assert math.isclose(mean_bits(lengths, weights), shortest, rel_tol=1e-12)


def test_huffman_lengths_spend_exactly_the_bits_of_a_complete_code() -> None:
    rng = np.random.default_rng(0)
    for size in (2, 3, 8, 40):
        for _ in range(20):
            counts = rng.integers(0, 10 ** int(rng.integers(0, 9)), size)  # scales apart, ties, zeros
            used = huffman_lengths(counts)
            used = used[used > 0]
            if not used.size:
                continue
            longest = int(used.max())
            spent = sum(1 << (longest - int(length)) for length in used)  # the sum of 2^-length
            assert spent == (1 << longest if used.size >= 2 else 1 << longest - 1)  # 1, or one code of one bit


def test_huffman_lengths_are_the_same_for_the_same_counts_and_nothing_for_unused_symbols() -> None:
    assert np.array_equal(huffman_lengths([8, 4, 2, 1, 1]), [1, 2, 3, 4, 4])
    assert np.array_equal(huffman_lengths([1, 1]), [1, 1])
    assert np.array_equal(huffman_lengths([1, 1, 1, 1]), [2, 2, 2, 2])
    assert sorted(huffman_lengths([1, 1, 1]).tolist()) == [1, 2, 2]
    assert np.array_equal(huffman_lengths([0, 9, 0]), [0, 1, 0])  # one used symbol takes one bit
    assert np.array_equal(huffman_lengths([0, 0, 0]), [0, 0, 0])
    assert huffman_lengths([]).size == 0
    assert np.array_equal(huffman_lengths([3, 1, 1]), huffman_lengths([3, 1, 1, 0, 0])[:3])
    with pytest.raises(ValueError, match="negative"):
        huffman_lengths([1, -1])


def test_mean_bits_counts_the_code_of_what_falls() -> None:
    assert mean_bits([1, 2, 3, 3], [8, 4, 2, 1]) == (8 + 8 + 6 + 3) / 15
    assert mean_bits([5, 5], [0, 0]) == 0.0


def test_canonical_codes_follow_the_deflate_convention() -> None:
    # lengths 1, 2, 3, 3: the codes are 0, 10, 110 and 111; a symbol without a code keeps 0
    assert np.array_equal(canonical_codes(np.array([1, 2, 3, 3, 0])), [0b0, 0b10, 0b110, 0b111, 0])
    # an unused symbol is passed over: codes follow the lengths, then the symbol numbers
    assert np.array_equal(canonical_codes(np.array([2, 0, 2, 1])), [0b10, 0, 0b11, 0b0])
    assert np.array_equal(canonical_order(np.array([3, 1, 0, 2])), [1, 3, 0])
    with pytest.raises(ValueError, match="63 bits"):
        canonical_codes(np.array([64]))


def test_canonical_codes_are_a_prefix_code() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        lengths = huffman_lengths(rng.integers(0, 1000, int(rng.integers(2, 50))))
        words = [format(int(code), f"0{int(length)}b")
                 for code, length in zip(canonical_codes(lengths), lengths) if length]
        assert all(not other.startswith(word) for word in words for other in words if other != word)


def test_encode_stream_writes_each_code_most_significant_bit_first() -> None:
    lengths = np.array([1, 2, 2])
    codes = canonical_codes(lengths)  # 0, 10, 11
    assert encode_stream([0, 2, 1], codes, lengths) == bytes([0b0111_0000])
    assert encode_stream([2, 0, 1, 2, 0, 2, 1], codes, lengths) == bytes([0b1101_0110, 0b1110_0000])  # 12 bits
    assert encode_stream([], codes, lengths) == b""
    with pytest.raises(ValueError, match="symbols must lie"):
        encode_stream([3], codes, lengths)


def test_encode_stream_takes_exactly_the_codes_in_bytes_and_pads_with_zeros() -> None:
    rng = np.random.default_rng(2)
    for _ in range(50):
        lengths, symbols = _a_code_and_symbols(rng)
        data = encode_stream(symbols, canonical_codes(lengths), lengths)
        written = int(lengths[symbols].sum())
        assert len(data) == (written + 7) // 8
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")
        assert not bits[written:].any()


@pytest.mark.parametrize("seed", range(6))
def test_encode_then_decode_gives_the_symbols_back(seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(25):
        lengths, symbols = _a_code_and_symbols(rng)
        table = canonical_table(lengths)
        back = decode_stream(encode_stream(symbols, canonical_codes(lengths), lengths), table, symbols.size)
        np.testing.assert_array_equal(back, symbols)


def test_decode_stream_reads_what_the_bit_by_bit_decoder_reads() -> None:
    rng = np.random.default_rng(7)
    for _ in range(50):
        lengths, _ = _a_code_and_symbols(rng)
        used = lengths[lengths > 0]
        if used.size < 2:
            continue
        # random bytes, not only what the encoder writes
        data = rng.integers(0, 256, 400, dtype=np.uint8).tobytes()
        count = 1000 // int(used.max())
        np.testing.assert_array_equal(decode_stream(data, canonical_table(lengths), count),
                                      _decode_by_hand(data, lengths, count))


def test_decode_stream_reads_a_prefix_and_refuses_a_stream_that_ends_early() -> None:
    lengths = np.array([1, 2, 3, 3])
    table = canonical_table(lengths)
    symbols = np.array([3, 2, 1, 0, 3, 2, 1, 0])  # 3, 3, 2, 1, 3, 3, 2, 1 bits: 18, in 3 bytes
    data = encode_stream(symbols, canonical_codes(lengths), lengths)
    np.testing.assert_array_equal(decode_stream(data, table, 5), symbols[:5])
    assert decode_stream(data, table, 0).size == 0
    with pytest.raises(ValueError, match="ends after 6 of 8"):  # 16 bits in two: the seventh starts, not finishes
        decode_stream(data[:-1], table, 8)
    with pytest.raises(ValueError, match="ends after 3 of 8"):  # one byte: the first three fill it, 3 + 3 + 2 bits
        decode_stream(data[:1], table, 8)
    with pytest.raises(ValueError, match="negative"):
        decode_stream(data, table, -1)


def test_one_used_symbol_takes_one_bit_and_none_at_all_decodes_nothing() -> None:
    lengths = huffman_lengths([0, 12, 0])
    assert encode_stream(np.full(1000, 1), canonical_codes(lengths), lengths) == bytes(125)
    np.testing.assert_array_equal(decode_stream(bytes(125), canonical_table(lengths), 1000), np.ones(1000))
    with pytest.raises(ValueError, match="no used symbol"):
        decode_stream(b"", canonical_table(np.zeros(3, dtype=np.int64)), 1)


def test_segment_offsets_start_each_segment_where_the_one_before_ends() -> None:
    assert np.array_equal(segment_offsets([3, 0, 5, 2]), [0, 3, 3, 8])
    assert segment_offsets([1, 2]).dtype == np.uint32
    assert segment_offsets([]).size == 0
    with pytest.raises(ValueError, match="at most"):
        segment_offsets([2 ** 31, 2 ** 31, 1])
    with pytest.raises(ValueError, match="at least"):
        segment_offsets([-1])


def test_cell_counts_bucket_negative_values_downwards_from_zero() -> None:
    counts, first = cell_counts(np.array([-1.2, -0.3, 0.0, 0.7, 1.9]), 0.5)
    assert first == -3 and np.array_equal(counts, [1, 0, 1, 1, 1, 0, 1])
    assert cell_counts(np.zeros(10), 0.25)[0].tolist() == [10]
    assert cell_counts([], 0.25)[0].size == 0
    with pytest.raises(ValueError, match="step must be positive"):
        cell_counts(np.ones(10), 0.0)
    with pytest.raises(ValueError, match="more cells"):
        cell_counts(np.array([1e300, -1e300]), 1.0)


def test_cell_indices_count_from_the_lowest_cell_and_say_which_it_is() -> None:
    values = np.array([-1.2, -0.3, 0.0, 0.7, 1.9])
    cells, first = cell_indices(values, 0.5)
    assert first == -3 and np.array_equal(cells, [0, 2, 3, 4, 6])
    empty, first = cell_indices([], 0.5)
    assert empty.size == 0 and first == 0
    with pytest.raises(ValueError, match="step must be positive"):
        cell_indices(values, -0.5)
    # the counts are the same cells counted
    np.testing.assert_array_equal(np.bincount(cells), cell_counts(values, 0.5)[0])


@pytest.mark.parametrize("target", [2.0, 3.0, 4.0, 4.219, 5.5])
def test_find_step_gives_the_finest_grid_whose_rate_is_within_the_target(target: float) -> None:
    rng = np.random.default_rng(3)
    unit = (rng.standard_normal(200_000) * 1.7).astype(np.float32)
    step = find_step(unit, target)
    assert _rate(unit, step) <= target
    assert _rate(unit, step * (1 - 1e-6)) > target  # anything finer is over
    assert target - _rate(unit, step) < 0.01  # and it is the edge, not somewhere short of it
    assert find_step(unit, target) == step


def test_find_step_brackets_its_target_from_both_sides_of_a_step_of_one() -> None:
    rng = np.random.default_rng(4)
    unit = rng.standard_normal(50_000)
    wide = find_step(unit, 8.0)  # more than a step of 1 takes: halved until the rate is over
    narrow = find_step(unit, 1.2)  # less: doubled until it is under
    assert wide < 0.5 and 7.99 < _rate(unit, wide) <= 8.0
    assert narrow > 1.0 and _rate(unit, narrow) <= 1.2
    assert _rate(unit, narrow * (1 - 1e-6)) > 1.2


def test_find_step_stops_where_no_grid_can_do_better() -> None:
    rng = np.random.default_rng(5)
    # Below one bit: values on either side of zero always take two cells, and one bit a value is the floor.
    unit = rng.standard_normal(20_000)
    step = find_step(unit, 0.5)
    counts, first = cell_counts(unit, step)
    assert step > 1.0 and counts.size == 2 and first == -1 and _rate(unit, step) > 0.5
    # At or above the entropy of the values: every step fits; the first to give each its own cell is taken.
    unit = rng.integers(0, 7, 20_000) / 4.0
    step = find_step(unit, 4.0)
    assert cell_counts(unit, step)[0].size == np.unique(unit).size and _rate(unit, step) <= 4.0
    assert find_step(np.zeros(100), 4.0) == 1.0  # every step fits a constant, even at its one bit
    assert find_step(np.zeros(100), 0.25) == 2.0  # a target below one bit cannot be met
    assert _rate(np.zeros(100), 2.0) == 1.0


def test_find_step_refuses_what_it_cannot_size() -> None:
    for unit, target in (([], 4.0), ([1.0, 2.0], 0.0), ([1.0, np.nan], 4.0), ([1.0, np.inf], 4.0)):
        with pytest.raises(ValueError):
            find_step(unit, target)


def test_a_tensor_round_trips_through_its_cells_at_the_rate_asked_for() -> None:
    rng = np.random.default_rng(6)
    unit = (rng.standard_normal(100_000) / 10).astype(np.float32)
    step = find_step(unit, 4.0)
    counts, first = cell_counts(unit, step)
    lengths = huffman_lengths(counts)
    cells = np.floor(unit / step).astype(np.int64) - first
    data = encode_stream(cells, canonical_codes(lengths), lengths)
    rate = mean_bits(lengths, counts)
    assert rate <= 4.0 and len(data) * 8 - 7 <= unit.size * rate <= len(data) * 8  # the stream is its code lengths
    np.testing.assert_array_equal(decode_stream(data, canonical_table(lengths), cells.size), cells)
