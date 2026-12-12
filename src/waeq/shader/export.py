"""What a Godot project takes from this package to run a model: built SPIR-V, and the curve axis.

``shader/build.sh`` builds the host's library as well as the shaders, and Godot needs none of it:
``export_godot`` copies the SPIR-V of every shader and writes the axis the curve codecs are
evaluated at, into a directory of a Godot project. The axis is torch's float32 ``linspace`` as it
is, since a script that only does double arithmetic could not be held to make it to the bit.
"""
from __future__ import annotations

import shutil
from os import PathLike
from pathlib import Path

import torch

from waeq.math_ops import normalize_coords
from waeq.shader.build import SHADERS, build as _build, spirv_path

SPIRV = "spirv"
AXIS = "axis.bin"


def export_godot(directory: str | PathLike[str]) -> list[str]:
    """Build what is stale, then write `directory`/spirv/*.spv and `directory`/axis.bin; the files written.

    The axis is the levels' places on u for 1 to 8 bits, one float32 each, end to end: the
    place of the first level of a width is 4 * (2**bits - 2) bytes into the file.
    """
    _build()
    root, written = Path(directory), []
    (root / SPIRV).mkdir(parents=True, exist_ok=True)
    for name in SHADERS:
        target = root / SPIRV / f"{name}.spv"
        shutil.copyfile(spirv_path(name), target)
        written.append(str(target))
    axis = root / AXIS
    axis.write_bytes(torch.cat([normalize_coords(1 << bits) for bits in range(1, 9)]).contiguous().numpy().tobytes())
    written.append(str(axis))
    return written


def axis_at(bits: int) -> int:
    """The byte in axis.bin where the levels of a width of `bits` bits begin."""
    return 4 * ((1 << bits) - 2)
