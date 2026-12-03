"""Check that a .waeq archive still matches the checkpoint it was encoded from.

Every trajectory page is located on the depth axis by a search for the x whose W(x) best
matches the source tensor. A page that lands on its own layer index with a high cosine (and,
for lossless codecs, the same fp16 SHA-256) belongs to that checkpoint; a page that is not
found near its expected x is searched for over the whole trajectory and reported with
wherever it does match. Standalone tensors have no x and are compared by cosine alone.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from waeq.codecs import calibrate_trajectory_x_spots, decode_tensor
from waeq.codecs.layer_trajectory import _basis_weights_at_x, combine_basis, decode_trajectory_basis
from waeq.container import WaeqReader
from waeq.math_ops import compute_error_metrics, find_best_x_for_target, tensor_fp16_sha256
from waeq.safetensors_io import SafeTensorsModelSource


@dataclass(frozen=True)
class GroupVerification:
    """Outcome of checking one archive entry (a trajectory group or a standalone tensor)."""

    name: str
    kind: str  # "trajectory" or "tensor"
    pages: int
    hash_matches: int  # bit-exact pages; always 0 for a lossy codec
    max_abs_dx: float  # largest |found x - expected x| in pages; 0 for standalone tensors
    min_cosine: float
    # Members that fail: (member index, x found by the whole-trajectory search, cosine there).
    # Empty when every member passes.
    misplaced: tuple[tuple[int, float, float], ...] = ()
    skipped_reason: str = ""
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.skipped_reason and not self.misplaced


def sample_entries(entries: list, limit: int | None) -> list:
    """Return at most `limit` entries spread evenly over `entries` (all of them if limit is None)."""
    if limit is None or limit <= 0 or limit >= len(entries):
        return list(entries)
    step = len(entries) / limit
    return [entries[min(len(entries) - 1, int(i * step))] for i in range(limit)]


def verify_archive_against_source(
    reader: WaeqReader,
    source: SafeTensorsModelSource,
    *,
    max_groups: int | None = None,
    window: float = 0.5,
    min_cosine: float = 0.98,
    max_dx: float = 0.01,
    basis_budget_bytes: int = 8 << 30,
    device: torch.device | str = "cpu",
) -> list[GroupVerification]:
    """Check a sample of the archive's entries against the tensors of `source`.

    Args:
        max_groups: check at most this many trajectories (and this many standalone tensors),
            spread evenly over each list.
        window: search each page within +/- window pages of its expected x first.
        min_cosine: a page whose best match has a lower cosine counts as not from this source.
        max_dx: a page found further than this from its expected x counts as misplaced.
        basis_budget_bytes: skip a trajectory whose decoded basis would need more than this;
            the basis is K float32 copies of one layer tensor (entry.shape is the stacked trajectory).

    Returns:
        One GroupVerification per checked entry, trajectories first.
    """
    source_names = set(source.tensor_names)
    results: list[GroupVerification] = []
    trajectories = [e for e in reader.manifest.entries if e.kind == "trajectory"]
    for entry in sample_entries(trajectories, max_groups):
        t0 = time.perf_counter()
        num_basis = int(entry.meta["num_basis"])
        numel = 1
        for d in entry.meta["layer_shape"]:  # per page; entry.shape is the whole stacked trajectory
            numel *= int(d)
        missing = [n for n in entry.member_names if n not in source_names]
        if missing:
            results.append(GroupVerification(entry.name, "trajectory", len(entry.member_names), 0, 0.0, 0.0,
                                             skipped_reason=f"{len(missing)} member tensor(s) not in source"))
            continue
        need = num_basis * numel * 4
        if need > basis_budget_bytes:
            results.append(GroupVerification(
                entry.name, "trajectory", len(entry.member_names), 0, 0.0, 0.0,
                skipped_reason=f"decoded basis needs {need / 2**30:.1f} GiB, over the "
                               f"{basis_budget_bytes / 2**30:.1f} GiB budget"))
            continue
        blob = reader.read_blob(entry)
        basis = [decode_trajectory_basis(blob, k, device) for k in range(num_basis)]
        targets = [source.get_tensor(n, device=device) for n in entry.member_names]
        spots = calibrate_trajectory_x_spots(blob, targets, device=device, basis=basis, window=window)

        layer_shape = tuple(int(d) for d in entry.shape)
        eval_at = _basis_evaluator(blob.meta, basis, layer_shape, device)
        x_coords = blob.meta.get("x_coords", [float(i) for i in range(len(targets))])
        misplaced: list[tuple[int, float, float]] = []
        for i, spot in enumerate(spots):
            if spot.cosine_sim >= min_cosine and abs(spot.delta_x) <= max_dx:
                continue
            # Not at its own spot: search the whole trajectory so the report can say where it is.
            found_x, _, cosine, _ = find_best_x_for_target(
                eval_at, targets[i], float(blob.meta.get("x_min", x_coords[0])),
                float(blob.meta.get("x_max", x_coords[-1])),
                coarse_steps=max(41, 4 * int(blob.meta["num_layers"])),
            )
            misplaced.append((i, found_x, cosine))
        results.append(GroupVerification(
            name=entry.name,
            kind="trajectory",
            pages=len(spots),
            hash_matches=sum(s.exact_hash_match for s in spots),
            max_abs_dx=max(abs(s.delta_x) for s in spots),
            min_cosine=min(s.cosine_sim for s in spots),
            misplaced=tuple(misplaced),
            seconds=time.perf_counter() - t0,
        ))
        del basis, targets, blob

    for entry in sample_entries([e for e in reader.manifest.entries if e.kind == "tensor"], max_groups):
        t0 = time.perf_counter()
        if entry.name not in source_names:
            results.append(GroupVerification(entry.name, "tensor", 1, 0, 0.0, 0.0, skipped_reason="not in source"))
            continue
        target = source.get_tensor(entry.name, device=device)
        recon = decode_tensor(reader.read_blob(entry), device=device, dtype=torch.float32)
        _, _, _, cosine, _ = compute_error_metrics(target, recon)
        results.append(GroupVerification(
            name=entry.name,
            kind="tensor",
            pages=1,
            hash_matches=int(tensor_fp16_sha256(target) == tensor_fp16_sha256(recon)),
            max_abs_dx=0.0,
            min_cosine=cosine,
            misplaced=((0, 0.0, cosine),) if cosine < min_cosine else (),
            seconds=time.perf_counter() - t0,
        ))
    return results


def _basis_evaluator(meta: dict, basis: list[torch.Tensor], layer_shape: tuple[int, ...],
                     device: torch.device | str) -> Callable[[float], torch.Tensor]:
    """Return x -> W(x) as a float32 combination of already decoded basis tensors."""

    def eval_at(x: float) -> torch.Tensor:
        weights = _basis_weights_at_x(meta, x)
        return combine_basis(basis.__getitem__, weights, layer_shape, device, torch.float32)

    return eval_at
