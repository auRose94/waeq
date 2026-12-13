"""What a Godot project takes from this package to run a model: built SPIR-V, the curve axis, and NFC.

``shader/build.sh`` builds the host's library as well as the shaders, and Godot needs none of it:
``export_godot`` copies the SPIR-V of every shader and writes the axis the curve codecs are
evaluated at, into a directory of a Godot project. The axis is torch's float32 ``linspace`` as it
is, since a script that only does double arithmetic could not be held to make it to the bit.

The third file is the tables a tokenizer needs to normalise its text to NFC: Godot has no
normalisation of its own, and tokenizers such as Qwen's compose their text before splitting it.
"""
from __future__ import annotations

import json
import shutil
import unicodedata
from os import PathLike
from pathlib import Path

import torch

from waeq.math_ops import normalize_coords
from waeq.shader.build import SHADERS, build as _build, spirv_path

SPIRV = "spirv"
AXIS = "axis.bin"
NFC = "nfc.json"
SYLLABLES = range(0xAC00, 0xAC00 + 11172)  # the Hangul syllables, which come apart and together again by rule


def nfc_tables() -> dict[str, object]:
    """What a script needs to bring text to NFC, as Python's `unicodedata` has them.

    ``apart`` is what a character is made of, down to the last: its full canonical decomposition as
    code points. ``classes`` is the combining class of every mark that has one. ``pairs`` is which
    two characters make a third, written ``"a b"``, and only where NFC makes the third: a
    composition that NFC leaves apart, a Tibetan vowel sign for one, is in ``apart`` and not here.
    No pair begins with a mark, so a script can take the last character of class zero as the one
    that marks join. A Hangul syllable is left whole: it only ever comes apart to go back
    together the same way, and two syllables or jamo side by side join by rule, not by table.
    """
    apart, classes, pairs = {}, {}, {}
    for point in range(0x110000):
        char = chr(point)
        if combining := unicodedata.combining(char):
            classes[point] = combining
        if point in SYLLABLES:
            continue
        full = [ord(part) for part in unicodedata.normalize("NFD", char)]
        if full == [point]:
            continue
        apart[point] = full
        # the one step, not the whole way: a letter made in two steps joins the second from the first
        direct = unicodedata.decomposition(char)
        if direct.startswith("<"):
            continue
        parts = [int(part, 16) for part in direct.split()]
        if unicodedata.normalize("NFC", "".join(map(chr, parts))) == char:
            pairs[f"{parts[0]} {parts[1]}"] = point
    return {"unicode": unicodedata.unidata_version, "apart": apart, "classes": classes, "pairs": pairs}


def export_godot(directory: str | PathLike[str]) -> list[str]:
    """Build what is stale, then write `directory`/spirv/*.spv, axis.bin and nfc.json; the files written.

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
    nfc = root / NFC
    nfc.write_text(json.dumps(nfc_tables(), separators=(",", ":")))
    written.append(str(nfc))
    return written


def axis_at(bits: int) -> int:
    """The byte in axis.bin where the levels of a width of `bits` bits begin."""
    return 4 * ((1 << bits) - 2)
