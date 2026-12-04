"""Model parameters that transformers assembles from several stored tensors.

Some architectures keep every expert of a layer in one stacked parameter: Qwen3-MoE and Flint
have `mlp.experts.gate_up_proj` of shape [num_experts, 2 * moe_intermediate, hidden] and
`mlp.experts.down_proj`. The checkpoint, and so an archive, holds one tensor per expert.
transformers declares the assembly as a `WeightConverter`: source patterns with a `*` for the
expert index, one target pattern, and operations, a stack along a new first axis and, when
several patterns share a target, a join along an axis. Qwen4 keeps the n-gram embedding of its
peripheral vocabulary as shards, which its converter concatenates along an axis. This module
reads such a declaration, plans every merged parameter of a model and assembles each one piece
by piece into a tensor allocated once, so a model never holds two copies of a layer.

Only those shapes of declaration are carried out. Any other converter is left alone: a
parameter it would have filled stays on the meta device, and the loader refuses it there.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from waeq.piece_workers import PieceWorkers


@dataclass(frozen=True)
class MergeDeclaration:
    """How one kind of parameter is assembled.

    `patterns` are stacked per expert, then joined along `join_dim`; or, with `axis` set, the
    pieces of one pattern are laid end to end along it, `count_attribute` naming the config
    attribute that counts them when the converter does.
    """

    patterns: tuple[str, ...]
    target: str
    join_dim: int | None
    axis: int | None = None
    count_attribute: str | None = None

    @property
    def concatenated(self) -> bool:
        """Whether the pieces are shards laid end to end rather than stacks of experts."""
        return self.axis is not None


@dataclass(frozen=True)
class MergedParameter:
    """One parameter of the model and the stored tensors it is assembled from."""

    target: str
    sources: tuple[str, ...]
    patterns: tuple[str, ...]
    join_dim: int | None
    axis: int | None = None

    @property
    def group_size(self) -> int:
        """Stored tensors per pattern: the number of experts, or 1 for shards."""
        return len(self.sources) // len(self.patterns)

    @property
    def concatenated(self) -> bool:
        """Whether the pieces are shards laid end to end rather than stacks of experts."""
        return self.axis is not None


def read_declaration(converter: Any) -> MergeDeclaration | None:
    """The stacked-expert or sharded declaration a converter makes, or None for a converter of another shape."""
    operations = list(getattr(converter, "operations", None) or [])
    sources = converter.source_patterns
    targets = converter.target_patterns
    sources = (sources,) if isinstance(sources, str) else tuple(sources)
    targets = (targets,) if isinstance(targets, str) else tuple(targets)
    if not operations or len(targets) != 1 or not sources or "*" in targets[0] or any(p.count("*") != 1 for p in sources):
        return None
    first, rest = operations[0], operations[1:]
    if type(first).__name__ == "Concatenate" and not rest and len(sources) == 1:
        # The shards of one tensor, laid end to end: how Qwen4 keeps its n-gram embedding.
        count = getattr(first, "num_shards_attribute", None)
        return MergeDeclaration(
            patterns=sources,
            target=targets[0],
            join_dim=None,
            axis=int(first.dim),
            count_attribute=count if isinstance(count, str) else None,
        )
    stack, join = first, rest[0] if len(rest) == 1 else None
    if type(stack).__name__ != "MergeModulelist" or getattr(stack, "dim", None) != 0:
        return None
    if len(operations) not in (1, 2) or (join is not None and type(join).__name__ != "Concatenate"):
        return None
    if (join is None) != (len(sources) == 1):
        return None
    return MergeDeclaration(patterns=sources, target=targets[0], join_dim=None if join is None else int(join.dim))


def merge_declarations(model: Any) -> list[MergeDeclaration]:
    """The stacked-expert declarations of the checkpoint conversion transformers applies to `model`."""
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightConverter
    except ImportError:
        return []
    out = []
    for transform in get_model_conversion_mapping(model):
        if isinstance(transform, WeightConverter):
            declaration = read_declaration(transform)
            if declaration is not None:
                out.append(declaration)
    return out


def _prefix_for(name: str, target: str) -> str | None:
    if name == target:
        return ""
    if name.endswith("." + target):
        return name[: len(name) - len(target)]
    return None


def _shards(
    prefix: str,
    declaration: MergeDeclaration,
    name: str,
    shape: torch.Size,
    resolve: Callable[[str], str | None],
    counts: Callable[[MergeDeclaration, str], int | None] | None,
) -> list[str]:
    """The names of a concatenated parameter's shards: as many as `counts` says, else as many as are stored."""
    if not 0 <= declaration.axis < len(shape):
        raise ValueError(f"{name!r} has {len(shape)} axes; its shards would be laid along axis {declaration.axis}")
    pattern = prefix + declaration.patterns[0]
    count = counts(declaration, name) if counts is not None else None
    if count is not None:
        if count < 1:
            raise ValueError(f"{name!r} is said to be assembled from {count} shards")
        return [pattern.replace("*", str(i)) for i in range(count)]
    wanted = []
    while resolve(pattern.replace("*", str(len(wanted)))):
        wanted.append(pattern.replace("*", str(len(wanted))))
    return wanted


def plan_merges(
    parameters: Iterable[tuple[str, torch.Size]],
    declarations: Iterable[MergeDeclaration],
    resolve: Callable[[str], str | None],
    counts: Callable[[MergeDeclaration, str], int | None] | None = None,
) -> list[MergedParameter]:
    """Every parameter a declaration fills from pieces the archive stores apart, with their stored names.

    `parameters` are the model's (name, shape). A stacked parameter takes one piece an expert,
    the first axis of its shape. A concatenated one takes as many shards as `counts(declaration,
    name)` says, and when that is None as many as the archive has: shard 0, 1, ... until one is
    lacking. `resolve` maps a name in the model's own terms to the name the archive stores it
    under, or to None when the archive does not have it; a parameter the archive stores whole is
    not merged, whatever a declaration says of it. Anything false counts as None, so a set's
    membership does for `resolve`.
    """
    plans = []
    for name, shape in parameters:
        if resolve(name):
            continue
        for declaration in declarations:
            prefix = _prefix_for(name, declaration.target)
            if prefix is None or shape[0] == 0:
                continue
            if declaration.concatenated:
                wanted = _shards(prefix, declaration, name, shape, resolve, counts)
                beyond = prefix + declaration.patterns[0].replace("*", str(len(wanted)))
                if wanted and resolve(beyond):
                    raise ValueError(
                        f"{name!r} is assembled from {len(wanted)} shards, and the archive has one more, {beyond!r}"
                    )
            else:
                wanted = [prefix + pattern.replace("*", str(i)) for pattern in declaration.patterns for i in range(shape[0])]
            if not wanted:
                raise ValueError(f"{name!r} is assembled from shards of {prefix + declaration.patterns[0]!r}, and the archive has none")
            stored = [resolve(piece) for piece in wanted]
            lacking = [piece for piece, found in zip(wanted, stored) if not found]
            if lacking:
                raise ValueError(
                    f"{name!r} is assembled from {len(wanted)} stored tensors, and the archive lacks "
                    f"{len(lacking)} of them, starting with {', '.join(lacking[:3])}."
                )
            plans.append(MergedParameter(name, tuple(stored), declaration.patterns, declaration.join_dim, declaration.axis))
            break
    return plans


def piece_width(piece: torch.Size, shape: torch.Size, join_dim: int | None, offset: int) -> int:
    """The piece's width along the joined axis, after checking that it fits the parameter.

    A piece has one axis fewer than the parameter; along the joined axis it fills
    `shape[join_dim]` from `offset` onwards.
    """
    if len(piece) != len(shape) - 1:
        raise ValueError(f"a piece has shape {tuple(piece)}, the parameter has {len(shape)} axes")
    for axis, size in enumerate(piece):
        if join_dim is not None and axis == join_dim - 1:
            if offset + size > shape[join_dim]:
                raise ValueError(f"pieces fill {offset + size} of axis {join_dim}, which holds {shape[join_dim]}")
        elif size != shape[axis + 1]:
            raise ValueError(f"a piece is {tuple(piece)}, the parameter expects {shape[axis + 1]} along axis {axis + 1}")
    return piece[join_dim - 1] if join_dim is not None else 0


def piece_span(piece: torch.Size, shape: torch.Size, axis: int, offset: int) -> int:
    """The shard's width along `axis`, after checking that it fits the parameter.

    A shard has the parameter's shape, and along `axis` it fills `shape[axis]` from `offset`
    onwards.
    """
    if len(piece) != len(shape):
        raise ValueError(f"a shard has shape {tuple(piece)}, the parameter has {len(shape)} axes")
    for dim, size in enumerate(piece):
        if dim == axis:
            if offset + size > shape[axis]:
                raise ValueError(f"shards fill {offset + size} of axis {axis}, which holds {shape[axis]}")
        elif size != shape[dim]:
            raise ValueError(f"a shard is {tuple(piece)}, the parameter expects {shape[dim]} along axis {dim}")
    return piece[axis]


def place_shard(out: torch.Tensor, shard: torch.Tensor, merged: MergedParameter, shape: torch.Size, offset: int) -> int:
    """Copy one shard into the parameter at `offset` along the axis; returns the shard's width there."""
    shard = shard.to(device=out.device, dtype=out.dtype)
    try:
        found = piece_span(shard.shape, shape, merged.axis, offset)
    except ValueError as error:
        raise ValueError(f"the stored shards of {merged.target!r} do not fit it: {error}") from None
    index = [slice(None)] * shard.dim()
    index[merged.axis] = slice(offset, offset + found)
    out[tuple(index)].copy_(shard)
    return found


def place(
    out: torch.Tensor,
    piece: torch.Tensor,
    expert: int,
    merged: MergedParameter,
    shape: torch.Size,
    pattern: str,
    offset: int,
) -> int:
    """Copy one piece into the slot of its expert; returns its width along the joined axis, 0 when there is none."""
    piece = piece.to(device=out.device, dtype=out.dtype)
    try:
        found = piece_width(piece.shape, shape, merged.join_dim, offset)
    except ValueError as error:
        raise ValueError(f"the stored pieces of {merged.target!r} do not fit it: {error}") from None
    if merged.join_dim is None:
        out[expert].copy_(piece)
    else:
        index = [slice(None)] * piece.dim()
        index[merged.join_dim - 1] = slice(offset, offset + found)
        out[(expert, *index)].copy_(piece)
    return found


def pattern_width(widths: dict[int, int], merged: MergedParameter, pattern: str) -> int:
    """The width a pattern's pieces share along the joined axis, in expert order; refuses pieces that disagree."""
    order = sorted(widths)
    width = widths[order[0]]
    for expert in order:
        if widths[expert] != width:
            raise ValueError(
                f"the stored pieces of {merged.target!r} do not fit it: pieces of {pattern} differ in width "
                f"along axis {merged.join_dim}: {width} and {widths[expert]}"
            )
    return width


def assemble(
    merged: MergedParameter,
    shape: torch.Size,
    synthesize: Callable[[str], torch.Tensor],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    workers: PieceWorkers | None = None,
) -> torch.Tensor:
    """Build the parameter of `shape` from its stored pieces, one piece in memory at a time per process.

    A concatenated parameter is its shards laid end to end along its axis, in order. Otherwise
    each pattern's pieces are stacked along the first axis in expert order; the pattern groups
    are joined along `join_dim`, gate before up for `gate_up_proj`. The patterns stay in order,
    because the second one starts where the first one's pieces end along the joined axis. With
    `workers` the parameter lives in shared memory while forked processes fill it, a range of
    experts each, and is copied into private memory at the end; shards are laid in this process.
    """
    if merged.concatenated:
        out = torch.empty(shape, device=device, dtype=dtype)
        offset = 0
        for source in merged.sources:
            offset += place_shard(out, synthesize(source), merged, shape, offset)
        if offset != shape[merged.axis]:
            raise ValueError(
                f"the stored shards of {merged.target!r} fill {offset} of axis {merged.axis}, which holds {shape[merged.axis]}"
            )
        return out
    out = torch.empty(shape, device=device, dtype=dtype)
    if workers is not None:
        out = out.share_memory_()
    count, offset = merged.group_size, 0
    for group, pattern in enumerate(merged.patterns):
        sources = merged.sources[group * count : (group + 1) * count]
        if workers is None:
            widths = {expert: place(out, synthesize(source), expert, merged, shape, pattern, offset) for expert, source in enumerate(sources)}
        else:
            widths = workers.fill(out, sources, merged, shape, pattern, offset)
        offset += pattern_width(widths, merged, pattern)
    if merged.join_dim is not None and offset != shape[merged.join_dim]:
        raise ValueError(
            f"the stored pieces of {merged.target!r} fill {offset} of axis {merged.join_dim}, which holds {shape[merged.join_dim]}"
        )
    return out.clone() if workers is not None else out
