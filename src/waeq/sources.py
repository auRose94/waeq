"""Unified checkpoint source dispatcher for SafeTensors and GGUF models."""
from __future__ import annotations

import os
from pathlib import Path

from waeq.gguf import GGUF_MAGIC, GgufModelSource
from waeq.safetensors_io import SafeTensorsModelSource

ModelSource = SafeTensorsModelSource | GgufModelSource


def is_gguf_path(path: str | os.PathLike[str]) -> bool:
    """Return True if path is an existing file with .gguf suffix or GGUF magic header."""
    p = Path(path)
    if not p.is_file():
        return False
    if p.suffix.lower() == ".gguf":
        return True
    try:
        with p.open("rb") as f:
            return f.read(len(GGUF_MAGIC)) == GGUF_MAGIC
    except OSError:
        return False


def open_model_source(source_path: str | os.PathLike[str]) -> ModelSource:
    """Open a SafeTensors directory/file or a GGUF file behind the common source interface."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Model source not found: {path}")
    if is_gguf_path(path):
        return GgufModelSource(path)
    return SafeTensorsModelSource(path)
