"""Forked processes that decode the pieces of a stacked-expert parameter several at a time.

Why processes and not threads: a piece's page decode is many small tensor operations with Python
between them, so threads spend their time handing the interpreter lock to one another. On the
Flint-1.1 archive four threads take 1.5x longer than one (RESEARCH_LOG Session 28 E); separate
processes have no lock to hand around.

Each child inherits the open archive and the piece function through the fork, is pinned to one
torch thread (a forked child's OpenMP runtime starts over from the environment, and a team of
spinning threads makes a 2 MB copy take 10 ms), and writes its pieces straight into the
parameter, which the parent has put in shared memory. Nothing travels between the processes but
the job lists and the parameter's handle. Linux only; elsewhere the stage runs in the parent.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import warnings
from collections.abc import Callable

import torch
import torch.multiprocessing  # noqa: F401  (registers the reducer that sends a shared tensor's handle, not its bytes)

from waeq.merged_params import MergedParameter, place

FORK_AVAILABLE = sys.platform.startswith("linux") and "fork" in mp.get_all_start_methods()

# Set by the parent just before it forks; the children see the function through the fork, so it is never pickled.
_piece: Callable[[str], torch.Tensor] | None = None


class WorkersStalled(RuntimeError):
    """The forked processes did not finish a parameter within the time allowed for it."""


def _pin_to_one_torch_thread() -> None:
    torch.set_num_threads(1)


def _fill(job: tuple) -> dict[int, int]:
    """In a child: decode and place a range of a pattern's pieces; returns the width each one took."""
    out, sources, first, merged, shape, pattern, offset = job
    return {
        first + expert: place(out, _piece(source), first + expert, merged, shape, pattern, offset)
        for expert, source in enumerate(sources)
    }


class PieceWorkers:
    """`workers` forked processes that fill stacked-expert parameters through `piece`."""

    def __init__(self, piece: Callable[[str], torch.Tensor], workers: int) -> None:
        global _piece
        if not FORK_AVAILABLE:
            raise RuntimeError("the forked piece workers need a platform with fork()")
        _piece = piece
        self.workers = workers
        self._context = mp.get_context("fork")
        with warnings.catch_warnings():
            # Python warns because the parent carries torch's thread pool. The children run tensor
            # operations and nothing of the parent's other threads, as PyTorch's own loader workers do;
            # a child that does hang is a WorkersStalled, and the loader finishes in the parent.
            warnings.filterwarnings("ignore", message=".*multi-threaded, use of fork.*", category=DeprecationWarning)
            self._pool = self._context.Pool(workers, initializer=_pin_to_one_torch_thread)

    def fill(
        self,
        out: torch.Tensor,
        sources: tuple[str, ...],
        merged: MergedParameter,
        shape: torch.Size,
        pattern: str,
        offset: int,
    ) -> dict[int, int]:
        """Place a pattern's pieces, one contiguous range of experts per process; expert -> width.

        Whatever a process raises comes back raised here. A process that stops answering is a
        `WorkersStalled`, after which the pool is no longer usable and `abort` ends it.
        """
        workers = min(self.workers, len(sources))
        bounds = [(i * len(sources) // workers, (i + 1) * len(sources) // workers) for i in range(workers)]
        jobs = [(out, sources[lo:hi], lo, merged, shape, pattern, offset) for lo, hi in bounds]
        # one process decodes a piece in about 6 ms, 26 with the machine busy: allow 100 ms each, and a margin to start
        allowed = 60 + 0.1 * len(sources)
        try:
            placed = self._pool.map_async(_fill, jobs).get(timeout=allowed)
        except self._context.TimeoutError:
            raise WorkersStalled(f"no result from {workers} processes in {allowed:.0f} s for {merged.target!r}") from None
        widths: dict[int, int] = {}
        for part in placed:
            widths.update(part)
        return widths

    def abort(self) -> None:
        """End the processes at once, after a stall."""
        self._pool.terminate()
        self._pool.join()
        _forget_piece()

    def close(self) -> None:
        """End the processes once their work is done."""
        self._pool.close()
        self._pool.join()
        _forget_piece()

    def __enter__(self) -> PieceWorkers:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _forget_piece() -> None:
    global _piece
    _piece = None
