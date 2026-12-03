"""Model parameters that transformers assembles from several stored tensors.

Some architectures keep every expert of a layer in one stacked parameter: Qwen3-MoE and Flint
have `mlp.experts.gate_up_proj` of shape [num_experts, 2 * moe_intermediate, hidden] and
`mlp.experts.down_proj`. The checkpoint, and so an archive, holds one tensor per expert.
transformers declares the assembly as a `WeightConverter`: source patterns with a `*` for the
expert index, one target pattern, and operations, a stack along a new first axis and, when
several patterns share a target, a join along an axis. This module reads such a declaration,
plans every merged parameter of a model and assembles each one piece by piece into a tensor
allocated once, so a model never holds two copies of a layer.

Only that shape of declaration is carried out. Any other converter is left alone: a parameter
it would have filled stays on the meta device, and the loader refuses it there.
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
    """How one kind of parameter is assembled: `patterns` stacked per expert, then joined along `join_dim`."""
    patterns: tuple[str, ...]
    target: str
    join_dim: int | None


@dataclass(frozen=True)
class MergedParameter:
    """One parameter of the model and the stored tensors it is assembled from."""
    target: str
    sources: tuple[str, ...]
    patterns: tuple[str, ...]
    join_dim: int | None

    @property
    def group_size(self) -> int:
        """Stored tensors per pattern: the number of experts."""
        return len(self.sources) // len(self.patterns)


def read_declaration(converter: Any) -> MergeDeclaration | None:
    """The stacked-expert declaration a converter makes, or None for a converter of another shape."""
    operations = list(getattr(converter, "operations", None) or [])
    if not operations:
        return None
    stack, join = operations[0], operations[1] if len(operations) == 2 else None
    if type(stack).__name__ != "MergeModulelist" or getattr(stack, "dim", None) != 0:
        return None
    if len(operations) not in (1, 2) or (join is not None and type(join).__name__ != "Concatenate"):
        return None
    sources = converter.source_patterns
    targets = converter.target_patterns
    sources = (sources,) if isinstance(sources, str) else tuple(sources)
    targets = (targets,) if isinstance(targets, str) else tuple(targets)
    if len(targets) != 1 or not sources or "*" in targets[0] or any(p.count("*") != 1 for p in sources):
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


def plan_merges(
    parameters: Iterable[tuple[str, torch.Size]],
    declarations: Iterable[MergeDeclaration],
    resolve: Callable[[str], str | None],
) -> list[MergedParameter]:
    """Every parameter a declaration fills, with the stored names of its pieces.

    `parameters` are the model's (name, shape); the number of pieces is the first axis of the
    shape. `resolve` maps a name in the model's own terms to the name the archive stores it
    under, or to None when the archive does not have it.
    """
    plans = []
    for name, shape in parameters:
        for declaration in declarations:
            prefix = _prefix_for(name, declaration.target)
            if prefix is None or shape[0] == 0:
                continue
            wanted = [prefix + pattern.replace("*", str(i)) for pattern in declaration.patterns for i in range(shape[0])]
            stored = [resolve(piece) for piece in wanted]
            lacking = [piece for piece, found in zip(wanted, stored) if found is None]
            if lacking:
                raise ValueError(
                    f"{name!r} is assembled from {len(wanted)} stored tensors, and the archive lacks "
                    f"{len(lacking)} of them, starting with {', '.join(lacking[:3])}."
                )
            plans.append(MergedParameter(name, tuple(stored), declaration.patterns, declaration.join_dim))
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

    Each pattern's pieces are stacked along the first axis in expert order; the pattern groups
    are joined along `join_dim`, gate before up for `gate_up_proj`. The patterns stay in order,
    because the second one starts where the first one's pieces end along the joined axis. With
    `workers` the parameter lives in shared memory while forked processes fill it, a range of
    experts each, and is copied into private memory at the end.
    """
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
