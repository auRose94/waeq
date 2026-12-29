"""The Rust decoder of WoEQ in place of the Python one for a model's stacked-expert parameters.

WoEQ (https://github.com/auRose94/woeq) is an optional companion: its Python module `woeq_native`
decodes the pieces of a merged parameter on threads of one process, straight into their slots in
the parameter. The Python package works without it. When the module is installed, the loader uses
it for those parameters and gets the same weights, because both decoders compute the same
arithmetic in the same order; `EquationCausalLM.from_waeq(..., decoder="python")` opts out.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

import torch

from waeq.merged_params import MergedParameter, pattern_width, piece_width

DECODERS = ("auto", "native", "python")
# A piece's slot is one run of elements only when the joined axis is the first axis of the
# piece (gate before up) or there is none (a stack): anywhere else the rows of a piece are
# interleaved with those of the pattern beside it. Those the Python assembly places instead.
CONTIGUOUS_JOINS = (None, 1)
# The dtypes the module decodes to, by the names it gives them.
DTYPES = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
}
# From this many elements on, a tensor is worth the pool of workers the module starts;
# below it the pool costs more than the decode.
NATIVE_POOL_ELEMENTS = 1 << 20


def native_module() -> ModuleType | None:
    """The `woeq_native` module, or None when WoEQ is not installed."""
    try:
        import woeq_native
    except ImportError:  # the usual case: this package does not depend on the Rust one
        return None
    return woeq_native


def slot_offset(shape: torch.Size, join_dim: int | None, expert: int, offset: int) -> int:
    """Index of the first element of one piece's slot in the merged parameter (row-major).

    For a join of `CONTIGUOUS_JOINS`, the slot spans whole trailing axes, so the piece's
    elements are contiguous from there.
    """
    strides, run = [], 1
    for size in reversed(shape):
        strides.append(run)
        run *= size
    index = [0] * len(shape)
    index[0] = expert
    if join_dim is not None:
        index[join_dim] = offset
    return sum(i * stride for i, stride in zip(index, reversed(strides)))


def plan_pieces(
    merged: MergedParameter,
    shape: torch.Size,
    stored_shape: Callable[[str], Sequence[int]],
) -> list[tuple[str, int]]:
    """(stored name, element offset) of every piece of the parameter, in the order `assemble` places them.

    The checks of `assemble`, on the stored shapes instead of the decoded ones: a piece has one axis
    fewer than the parameter and fits it, the pieces of a pattern share a width along the joined
    axis, and the patterns fill that axis exactly. A decoder that writes straight into the slots
    never sees a piece's shape, so this is where a mismatch has to be caught. Only a
    join of `CONTIGUOUS_JOINS` is placed: see `slot_offset`.
    """
    if merged.join_dim not in CONTIGUOUS_JOINS:
        raise ValueError(f"the pieces of {merged.target!r} are joined along axis {merged.join_dim}, which does not place them contiguously")
    pieces = []
    count, offset = merged.group_size, 0
    for group, pattern in enumerate(merged.patterns):
        sources = merged.sources[group * count : (group + 1) * count]
        widths = {}
        for expert, source in enumerate(sources):
            piece = torch.Size(stored_shape(source))
            try:
                found = piece_width(piece, shape, merged.join_dim, offset)
            except ValueError as error:
                raise ValueError(f"the stored pieces of {merged.target!r} do not fit it: {error}") from None
            pieces.append((source, slot_offset(shape, merged.join_dim, expert, offset)))
            widths[expert] = found
        offset += pattern_width(widths, merged, pattern)
    if merged.join_dim is not None and offset != shape[merged.join_dim]:
        raise ValueError(
            f"the stored pieces of {merged.target!r} fill {offset} of axis {merged.join_dim}, which holds {shape[merged.join_dim]}"
        )
    return pieces


def fill(merged: MergedParameter, shape: torch.Size, archive: Any, *, dtype: torch.dtype, workers: int) -> torch.Tensor:
    """The parameter of `shape`, with every piece decoded into its slot by the Rust module."""
    # the module places pieces by byte; the plan counts elements
    pieces = [(name, offset * dtype.itemsize) for name, offset in plan_pieces(merged, shape, archive.shape)]
    out = torch.empty(shape, dtype=dtype)
    archive.decode_into_many(pieces, out, DTYPES[dtype], workers=workers)
    return out
