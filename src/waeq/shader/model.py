"""A language model on a device, whole: the archive's page equations made weights by the
equation shaders, and the forward pass in the compute shaders of ``shader/glsl``.

The layers are the Llama family's, an RMSNorm, attention with grouped queries and a gated MLP,
which is what Llama, Mistral, Qwen2 and Qwen3, SmolLM and Phi are, or that MLP a mixture of
experts, as Qwen2-MoE, Qwen3-MoE, GLM's and Flint's are. How each layer attends and
where it places its queries is its own, read from the archive's config: full or behind a sliding
window, turned by one of the tables of ``waeq.shader.rope`` or by none. Qwen3.5 keeps three
layers in four from attending at all: a linear-attention layer, which holds what it has read in
a state of its own, by a gated delta rule, and the fourth's attention output goes under a gate.
A decoder step is
recorded once as a batch of dispatches and run again for every token: it reads where it is from a
small block of parameters that its last kernel advances, and writes the token it chose where its
first kernel reads, so between two tokens the host only submits.

Where the weights are is chosen at load. ``weights`` evaluates every page equation once, and a
step reads float16. ``equations`` keeps each layer's tensors off the device, and a step evaluates
that layer's equations into scratch before it uses them: a slower token for a model that takes
little more room than the file it came in. ``pages`` keeps them as the archive keeps them: the
levels of every page are made once, and the matrix kernels read the coordinates where they lie
and a weight from its level, so the device holds the archive and the levels and a token reads
fewer bytes than float16 would. ``stream`` is ``pages`` for all but a layer's experts, which
the device does not hold: a step is recorded again as it runs, ends after each layer's router,
the experts its rows chose are read from the archive into one buffer with room for a layer's
worth, and the batch goes on. A model far larger than the device runs so, a token reading the
few of its experts the token's rows chose.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import torch

from waeq.container import WaeqReader, extract_tokenizer_files
from waeq.shader import rope
from waeq.shader.glm5 import FAMILY as GLM5, SAID, Glm5, read_glm5
from waeq.shader.decode import (
    Code,
    Equations,
    PageData,
    Pages,
    levels_bytes,
    of_basis,
    of_entry,
    pages_of,
    read_as_pages,
    readable_as_pages,
    weight_bytes,
)
from waeq.shader.spirv import float_bits
from waeq.shader.vk import Buffer, Device, HostError, Pieces, open_device

# The rows a chunk of a prompt has room for, the outputs a matrix kernel gives a wave of threads,
# and the slots the three batches live in; a fourth for what goes on after a cut under ``stream``.
ROWS = 16
WAVE_OUTPUTS = 4
PREFILL, SCORE, DECODE, STREAM = 0, 1, 2, 3

RESIDENCIES = ("weights", "equations", "pages", "stream")

# A cache for the model's `max_position_embeddings` and no more than this, unless asked for.
DEFAULT_POSITIONS = 4096

FULL, SLIDING, LINEAR = "full_attention", "sliding_attention", "linear_attention"
SPARSE = "sparse_attention"  # a latent attention over the positions an indexer picks, GLM-5.3-Flash's

# What a layer's attention keeps, by the ends of its names, as a release of GLM-5.3-Flash stores
# them under `self_attn`: Kimi's delta attention, then the latent attention with its indexer.
KDA_TENSORS = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "b_proj.weight", "f_a_proj.weight", "f_b_proj.weight",
    "g_a_proj.weight", "g_b_proj.weight", "o_proj.weight", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
    "A_log", "dt_bias", "o_norm.weight",
)
SPARSE_TENSORS = (
    "q_a_proj.weight", "q_b_proj.weight", "kv_a_proj_with_mqa.weight", "kv_b_proj.weight", "o_proj.weight",
    "q_a_layernorm.weight", "kv_a_layernorm.weight", "indexer.wq_b.weight", "indexer.wk.weight", "indexer.weights_proj.weight",
    "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.index_kpool_compress_ape", "indexer.index_kpool_compress_gate",
)

# The families whose every norm adds one to its gain before it multiplies by it.
PLUS_ONE = ("qwen3_5_text", "qwen3_5", "qwen3_5_moe_text", "qwen3_5_moe")
PARTS = ("gate", "up", "down")  # an expert's three matrices
LEAST_PIECE = 1 << 20  # a read is cut no finer than this: a piece so small is done before the thread it asked for has paid

# The bytes a piece of a payload holds where a device makes no buffer of the whole of it: 2 GiB,
# which the Radeon 8060S's Windows driver makes where it makes none of 4 GiB. A piece is cut
# where an entry begins, so nothing a kernel binds lies across two.
PIECE = 2 << 30


def _spans(begins: list[int], end: int) -> list[tuple[int, int]]:
    """The payload's bytes from 0 to `end` as the spans of buffers holding at most ``PIECE``
    bytes each: a span ends at the last of the entries' `begins` that lies before it would. An
    entry past the size alone is a span of its own, whole as it is."""
    spans, start = [], 0
    while end - start > PIECE:
        cut = max((begin for begin in begins if start < begin <= start + PIECE), default=None)
        if cut is None:
            break
        spans.append((start, cut - start))
        start = cut
    spans.append((start, end - start))
    return spans


def chosen_experts(picks: np.ndarray, count: int) -> list[int]:
    """The experts a step's rows chose, each once, in the order of the first row that chose it.
    A pick outside the layer's `count` is refused: the router chooses among them."""
    experts: list[int] = []
    for pick in picks.reshape(-1).tolist():
        if not 0 <= pick < count:
            raise ValueError(f"a row chose expert {pick} of the layer's {count}")
        if pick not in experts:
            experts.append(pick)
    return experts


def placed(data: PageData, by: int) -> PageData:
    """A tensor's page data with its arrays `by` bytes from where they were: in another buffer,
    or at another byte of the same."""
    return replace(data, arrays={name: at + by for name, at in data.arrays.items()})


@dataclass(frozen=True)
class Room:
    """Where a cut puts an expert its rows chose: the expert, the room it lies in, counted among
    the layer's kept ones or among the step's own; whether the layer keeps that room after the
    step, and whether the archive is read into it."""

    expert: int
    at: int
    kept: bool
    read: bool


class Kept:
    """The experts each layer keeps on the device from step to step, a layer's own apart from the
    others', the least recently chosen the first out.

    A chosen expert that is kept is read by nothing: its pages lie where the step that read them
    put them, with the levels made then. One that is not kept is read into a kept room that is
    free, or into that of the least recently chosen expert the cut does not itself hold. A cut
    that chooses more than the layer could spare, as the rows of a prompt do between them, keeps
    what the layer has and puts nothing out: every expert it chooses that is not kept goes to a
    room of the step's own, read and left behind. So goes one that finds every kept room held by
    an expert of the same cut.
    """

    def __init__(self, layers: Iterable[int], size: int) -> None:
        if int(size) < 1:
            raise ValueError(f"a layer would keep {size} experts, and none")
        self.size = int(size)
        self.held: dict[int, list[int]] = {layer: [] for layer in layers}  # a layer's kept experts, the least recently chosen first
        self.slots: dict[int, list[int | None]] = {layer: [None] * self.size for layer in self.held}  # the expert in each of a layer's kept rooms

    def plan(self, layer: int, chosen: Sequence[int], rooms: int) -> list[Room]:
        """A room for each expert of `chosen`, in their order, and the layer's kept ones as they
        stand after the cut. `rooms` is how many rooms of the step's own there are."""
        held, slots = self.held[layer], self.slots[layer]
        missing = [expert for expert in chosen if expert not in held]
        # the kept rooms the cut may read into: the free ones, then those of the least recently chosen it does not hold itself
        filling = [at for at, expert in enumerate(slots) if expert is None]
        filling += [slots.index(expert) for expert in held if expert not in chosen][: max(0, len(missing) - len(filling))]
        if 2 * len(missing) > self.size:
            filling = []  # more than the layer could spare: nothing kept, nothing put out
        plan: list[Room] = []
        spare = iter(range(rooms))
        for expert in chosen:
            if expert in held:
                plan.append(Room(expert, slots.index(expert), True, False))
            elif filling:
                plan.append(Room(expert, filling.pop(0), True, True))
            else:
                plan.append(Room(expert, next(spare), False, True))
        read_into = {room.at: room.expert for room in plan if room.kept and room.read}
        self.slots[layer] = [read_into.get(at, expert) for at, expert in enumerate(slots)]
        # what stands after the cut: those kept and not chosen, in their order, then this cut's own in theirs
        self.held[layer] = [expert for expert in held if expert not in chosen and expert in self.slots[layer]] + [room.expert for room in plan if room.kept]
        return plan


def read_into(target: memoryview, fd: int, offset: int) -> None:
    """A file's bytes into `target` from its byte `offset`, with no copy on the host's side: a
    positional read, which leaves the file offset alone, so threads share the file."""
    if sys.platform == "win32":
        _read_into_windows(target, fd, offset)
        return
    done = 0
    while done < len(target):
        got = os.preadv(fd, [target[done:]], offset + done)
        if not got:
            raise ValueError(f"the file ends {len(target) - done} bytes short of its byte {offset + done}")
        done += got


if sys.platform == "win32":
    # Windows has no pread. ReadFile given an OVERLAPPED reads at the offset in it, not at the
    # file pointer's, which is the positional read preadv is: a thread's read is of the bytes it
    # asked for whoever else is reading the file. How much it read is taken from
    # GetOverlappedResult, which returns at once for a handle that waits for nothing, as one
    # Python opened does, and waits for one opened overlapped. Such a handle takes one read at a
    # time, the pool's threads waiting on each other's where preadv's ran side by side: a thread
    # reads through a handle of its own of the same file, opened on its first read and closed with it.
    import ctypes
    import msvcrt
    import threading
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE),
        ]

    class _FileInfo(ctypes.Structure):
        _fields_ = [
            ("attributes", wintypes.DWORD), ("created", wintypes.FILETIME), ("accessed", wintypes.FILETIME), ("written", wintypes.FILETIME),
            ("volume", wintypes.DWORD), ("size_high", wintypes.DWORD), ("size_low", wintypes.DWORD), ("links", wintypes.DWORD),
            ("index_high", wintypes.DWORD), ("index_low", wintypes.DWORD),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_Overlapped)]
    _kernel32.ReadFile.restype = wintypes.BOOL
    _kernel32.GetOverlappedResult.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Overlapped), ctypes.POINTER(wintypes.DWORD), wintypes.BOOL]
    _kernel32.GetOverlappedResult.restype = wintypes.BOOL
    _kernel32.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    _kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    _kernel32.GetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.POINTER(_FileInfo)]
    _kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    _kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _IO_PENDING = 997  # ERROR_IO_PENDING: the read in flight on a handle opened overlapped, not failed
    _GENERIC_READ, _FILE_SHARE_READ, _OPEN_EXISTING, _FILE_ATTRIBUTE_NORMAL = 0x80000000, 1, 3, 0x80
    _INVALID_HANDLE = wintypes.HANDLE(-1).value
    _own_handles = threading.local()  # a thread's handles of the files it reads, by the descriptor each was opened from

    def _file_id(handle) -> tuple[int, int]:
        """Which file a handle is of: its volume and its index there, which a descriptor's number
        does not say, the numbers coming round as files are closed and others opened."""
        info = _FileInfo()
        if not _kernel32.GetFileInformationByHandle(handle, ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        return info.volume, (info.index_high << 32) | info.index_low

    class _OwnHandle:
        """A handle a thread reads a file through, closed with the thread: of the file a descriptor
        is, found by the descriptor."""

        def __init__(self, fd: int, file_id: tuple[int, int]) -> None:
            self.file_id = file_id
            path = ctypes.create_unicode_buffer(32768)
            if not _kernel32.GetFinalPathNameByHandleW(msvcrt.get_osfhandle(fd), path, len(path), 0):
                raise ctypes.WinError(ctypes.get_last_error())
            self.value = _kernel32.CreateFileW(path.value, _GENERIC_READ, _FILE_SHARE_READ, None, _OPEN_EXISTING, _FILE_ATTRIBUTE_NORMAL, None)
            if self.value == _INVALID_HANDLE:
                raise ctypes.WinError(ctypes.get_last_error())

        def __del__(self) -> None:
            try:
                _kernel32.CloseHandle(self.value)
            except Exception:  # noqa: BLE001 - nothing can be done with it at interpreter shutdown
                pass

    def _read_into_windows(target: memoryview, fd: int, offset: int) -> None:
        handles = getattr(_own_handles, "of", None)
        if handles is None:
            handles = _own_handles.of = {}
        file_id = _file_id(msvcrt.get_osfhandle(fd))
        if getattr(handles.get(fd), "file_id", None) != file_id:  # a descriptor's number is another file's now
            handles[fd] = _OwnHandle(fd, file_id)
        handle = handles[fd].value
        done = 0
        while done < len(target):
            at = offset + done
            overlapped, got = _Overlapped(Offset=at & 0xFFFFFFFF, OffsetHigh=at >> 32), wintypes.DWORD()
            read = _kernel32.ReadFile(handle, ctypes.byref(ctypes.c_char.from_buffer(target), done), len(target) - done, None, ctypes.byref(overlapped))
            if not (read or ctypes.get_last_error() == _IO_PENDING) or not _kernel32.GetOverlappedResult(handle, ctypes.byref(overlapped), ctypes.byref(got), True):
                raise ctypes.WinError(ctypes.get_last_error())
            if not got.value:
                raise ValueError(f"the file ends {len(target) - done} bytes short of its byte {at}")
            done += got.value


def spread(reads: Sequence[tuple[int, int, int]], workers: int, least: int = LEAST_PIECE) -> list[tuple[int, int, int]]:
    """A cut's reads as pieces for the pool's workers, a piece the shape of a read: the byte of
    the archive it begins at, the bytes it takes, and the byte of the room it goes to.

    A cut whose reads are fewer than the workers has each read cut into its share of them, that
    the threads in flight during the cut are as many as the copy needs to reach what the memory
    gives; the pieces of a read lie in the room from where the read began, side by side as the
    read's bytes lie in the archive, each beginning a page on. A read whose pieces would come out
    under `least` bytes is left whole, a piece that small winning nothing from the thread it
    asked for; its spare workers go to a read that has room for them. Reads as many as the
    workers need no spreading, and neither do fewer workers than two.
    """
    if workers < 2 or not reads or len(reads) >= workers:
        return list(reads)
    count = len(reads)
    shares = [workers // count] * count
    for at in range(workers % count):
        shares[at] += 1
    # a read too small for its share keeps one piece: the workers it cannot use go to the first
    # read that still has room for them, until none is left or none has
    caps = [max(1, size // least) for _, size, _ in reads]
    shares = [min(share, cap) for share, cap in zip(shares, caps)]
    short = workers - sum(shares)
    while short > 0 and any(share < cap for share, cap in zip(shares, caps)):
        for at in range(count):
            if short and shares[at] < caps[at]:
                shares[at] += 1
                short -= 1
    pieces: list[tuple[int, int, int]] = []
    for (first, size, at), share in zip(reads, shares):
        edge = 0
        for piece in range(1, share + 1):
            end = size if piece == share else min(size, size * piece // share // 4096 * 4096)
            pieces.append((first + edge, end - edge, at + edge))
            edge = end
    return pieces




@dataclass(frozen=True)
class Layer:
    """What one decoder layer is: how it attends, and where its rotary table is among the model's."""

    attention: str  # FULL, SLIDING behind a window, or LINEAR, which turns nothing and keeps a state
    window: int  # the keys a sliding layer sees, 0 for another
    rope: int  # its table among the Shape's, or -1 for a layer that turns nothing


@dataclass(frozen=True)
class Delta:
    """A linear-attention layer's dimensions: the heads its state keeps a matrix for, and the
    convolution at its door."""

    key_heads: int
    key_dim: int
    value_heads: int
    value_dim: int
    kernel: int  # the width of the convolution

    @property
    def key_width(self) -> int:
        return self.key_heads * self.key_dim

    @property
    def value_width(self) -> int:
        return self.value_heads * self.value_dim

    @property
    def conv_width(self) -> int:
        """The channels of the convolution: a row's queries, then its keys, then its values."""
        return 2 * self.key_width + self.value_width


@dataclass(frozen=True)
class Experts:
    """The mixture of experts of a layer: how many there are, how a token is routed among them,
    and what stands beside them."""

    count: int  # the experts
    taken: int  # the ones a token goes to
    intermediate: int
    sigmoid: bool  # a score is its logit's sigmoid, Flint's and GLM's, and not a share of a softmax
    normalise: bool  # the scores of the chosen are shared out among them
    epsilon: bool  # with 1e-20 kept in what they add up to, GLM's way
    scale: float  # what the weights are multiplied by
    groups: int  # the experts come in so many groups, and only the best are chosen from
    keep: int  # this many of them
    shared: int  # the intermediate size of an expert every token goes to, 0 for none
    gated: bool  # under the sigmoid of a gate of its own, Qwen2's way


@dataclass(frozen=True)
class Shape:
    """What the model is: the config's hyperparameters, the sizes its tensors have, and its layers."""

    hidden: int
    intermediate: int  # the width of a dense layer's gated MLP, 0 where the model has none
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    vocab: int  # the tokens there are, and the width of the logits
    eps: float
    plan: tuple[Layer, ...]  # a layer each, in order
    ropes: tuple[rope.Rope, ...]  # the rotary tables its layers turn by, one a kind of layer
    fused: bool  # the queries, keys and values come from one matrix
    fused_feed: bool  # and the gate and the up of the MLP from one
    qk_norm: bool  # the queries and the keys are normalised, a head at a time, before they turn
    gated: bool  # a layer's attention output is multiplied by the sigmoid of a gate its query matrix made, Qwen3.5's
    plus_one: bool  # every norm adds one to its gain, Qwen3.5's
    experts: tuple[Experts | None, ...]  # a layer's mixture of experts, None where its MLP is one for every token
    delta: Delta | None  # the linear-attention layers' dimensions, None where the model has none
    glm5: Glm5 | None = None  # GLM-5.3-Flash's: its residual in streams, and each layer's kind of attention

    @property
    def streams(self) -> int:
        """The streams the residual is kept in: one, where there is no hyper-connection."""
        return self.glm5.streams if self.glm5 is not None else 1

    @property
    def limit(self) -> float:
        """Where the gated MLP is clamped, 0 for nowhere."""
        return self.glm5.limit if self.glm5 is not None else 0.0

    @property
    def q_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim


@dataclass
class _Tensor:
    """A model tensor: the pages the archive keeps it in, and where the device holds its float16.

    `resident` is where they always lie: plain float16 in the payload itself, or a buffer its
    equations were evaluated into at load. `scratch` is where a step evaluates them first, when
    the archive is all the device keeps. `pages` is where the matrix kernels read it without its
    ever being expanded, under ``pages``.
    """

    data: PageData
    code: Code | None = None
    resident: Buffer | tuple[Buffer, int] | None = None
    scratch: Buffer | None = None
    pages: Pages | None = None

    def binding(self) -> Buffer | tuple[Buffer, int]:
        if self.scratch is not None:
            return self.scratch
        if self.resident is None:
            raise RuntimeError("a tensor that no step evaluates has nowhere to be read from")
        return self.resident


@dataclass(frozen=True)
class _ExpertPages:
    """The experts of a layer as the matrix kernels read them under ``pages``: where their
    coordinates are bound, the levels of all their pages side by side, and a table for each of
    their three matrices that says of every expert where its pages begin.

    A slot reads the pages of the expert it chose through the table, as under ``weights`` it
    reads the float16 of the expert it chose out of one buffer.
    """

    coords: Buffer | tuple[Buffer, int]
    levels: Buffer | tuple[Buffer, int]
    tables: dict[str, Buffer]  # the end of a matrix's name (`gate_proj`) to its table

    def as_pages(self) -> Pages:
        """The same as one tensor's pages, for a kernel that takes each slot's from the table."""
        return Pages(self.coords, 0, self.levels, 0, 0, 0)


# A name under the tree a checkpoint keeps its layers in: everything before the first `layers.N.`,
# and what follows the layer's number.
_LAYERED = re.compile(r"(?P<prefix>.*?)layers\.\d+\.(?P<rest>.+)")
_LAYER = re.compile(r"layers\.(\d+)\.")


def _where(reader: WaeqReader) -> dict[str, str]:
    """The model's tensors by the end of their names: `layers.0.self_attn.q_proj.weight`,
    `embed_tokens.weight`, `lm_head.weight`.

    A checkpoint names its tensors by its own tree, which is not always the tree a model is built
    with (a Qwen3.5 text checkpoint says `model.language_model.layers...`), and some keep more
    than one set of layers (the same checkpoint keeps a layer that predicts a second token, under
    `model.mtp`). So the end of a name is what is read, under the one prefix that the most layers
    have; anything kept under another is not the model's.
    """
    layers: dict[str, set[int]] = {}
    for name in reader.tensor_names:
        found = _LAYERED.fullmatch(name)
        if found:
            layers.setdefault(found["prefix"], set()).add(int(_LAYER.search(name).group(1)))
    if not layers:
        raise ValueError(f"{reader.path} keeps no layer: no tensor of it is named like layers.0...")
    counts = sorted(len(found) for found in layers.values())
    if len(counts) > 1 and counts[-1] == counts[-2]:
        raise ValueError(f"{reader.path} keeps two trees of {counts[-1]} layers, and which is the model's is not said")
    prefix = max(layers, key=lambda found: len(layers[found]))
    return {
        name[len(prefix):]: name
        for name in reader.tensor_names
        if name.startswith(prefix) or not _LAYERED.fullmatch(name)
    }


def _entry_of(reader: WaeqReader, name: str) -> tuple[Any, int | None]:
    """Where an archive keeps a model tensor: its entry, and which basis of a trajectory.
    A tied tensor is kept under the name it is tied to."""
    tied = reader.manifest.tied_weights
    seen: set[str] = set()
    while name in tied and name not in seen:
        seen.add(name)
        name = tied[name]
    return reader.lookup_member(name)


def _pages_of(reader: WaeqReader, name: str) -> PageData:
    entry, k = _entry_of(reader, name)
    return of_entry(reader, entry) if k is None else of_basis(reader, entry, k)


def _text(config: dict) -> dict:
    """The config of the text of a model. One with a vision tower keeps it apart under
    `text_config` and says nothing of it at the top, as the released Qwen3.5 checkpoints do:
    there the text's own config is laid over the whole's."""
    kept = config.get("text_config")
    return {**config, **kept} if isinstance(kept, dict) else dict(config)


def _kinds(config: dict, layers: int) -> list[str]:
    """How each layer attends, from the config: FULL, SLIDING or LINEAR. Anything else is refused."""
    model = config.get("model_type")
    types = list(config.get("layer_types") or [])
    if not types and model == "gemma3_text":
        # Gemma 3 says it by a pattern instead: a full layer every `sliding_window_pattern` layers
        pattern = int(config.get("sliding_window_pattern", 6))
        types = [SLIDING if (i + 1) % pattern else FULL for i in range(layers)]
    if not types:
        # a config that kinds no layer has every one of them in full attention
        types = [FULL] * layers
    if len(types) != layers:
        raise ValueError(f"the config kinds {len(types)} layers and the archive keeps {layers}")
    unknown = sorted(set(types) - {FULL, SLIDING, LINEAR})
    if unknown:
        raise NotImplementedError(f"the shaders know a layer in full attention, behind a sliding window, and Qwen3.5's linear attention, and these layers are {unknown}")
    if SLIDING in types and not (config.get("sliding_window") and (model != "smollm3" or config.get("use_sliding_window"))):
        raise ValueError("a layer behind a sliding window needs the width of it, sliding_window, in the config")
    return types


def _unplaced(config: dict, layer: int) -> bool:
    """Whether a layer turns its queries and keys by no table at all. SmolLM3 says one layer in
    four by a list of flags, Flint says the layers by their numbers."""
    if config.get("model_type") == "smollm3":
        return not config.get("no_rope_layers", [1] * (layer + 1))[layer]
    return layer in (config.get("no_rope_layer_indices") or [])


def _normalises(at: str, names: dict[str, str]) -> bool:
    """Whether a family normalises its queries and its keys, a head at a time, before it turns
    them: read from what the first layer that attends keeps, since Qwen3, GLM where its config
    says so, and Flint all do, and each says it another way."""
    return f"{at}.self_attn.q_norm.weight" in names


def _shared(at: str, names: dict[str, str]) -> str | None:
    """Where a layer keeps the expert every token goes to, by the ends of its tensors' names, or
    None where it has none. GLM names it in the plural."""
    for end in ("mlp.shared_experts", "mlp.shared_expert"):
        if f"{at}.{end}.gate_proj.weight" in names:
            return f"{at}.{end}"
    return None


def _delta(reader: WaeqReader, names: dict[str, str], config: dict, linear: list[int], hidden: int) -> Delta:
    """What the linear-attention layers of a model are, read from the first of them: the widths
    from the tensors, which are the truth of a checkpoint, and the count of key heads from the
    config, which no shape says. Every other such layer is held to the first's widths."""
    at = f"layers.{linear[0]}.linear_attn"
    shapes = {}
    for part in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight"):
        if f"{at}.{part}" not in names:
            raise ValueError(f"{reader.path} does not keep {at}.{part!r}")
        shapes[part] = tuple(int(n) for n in _pages_of(reader, names[f"{at}.{part}"]).shape)
    if any(f"layers.{layer}.linear_attn.conv1d.bias" in names for layer in linear):
        raise NotImplementedError("the shaders read a linear attention's convolution without a bias")
    conv_width, value_width, value_heads, kernel = shapes["in_proj_qkv.weight"][0], shapes["out_proj.weight"][1], shapes["in_proj_b.weight"][0], shapes["conv1d.weight"][-1]
    try:
        key_heads = int(config["linear_num_key_heads"])
    except KeyError:
        raise ValueError(f"{reader.path} keeps a linear attention whose config does not say how many key heads it has") from None
    value_dim, key_width = value_width // value_heads, (conv_width - value_width) // 2
    key_dim = key_width // key_heads
    if value_heads % key_heads or value_width % value_heads or (conv_width - value_width) % 2 or key_width % key_heads or kernel < 1:
        raise ValueError(f"{reader.path} keeps a linear attention of {value_heads} value heads over {key_heads} key heads, {conv_width} channels of convolution and a kernel of {kernel}, which make no whole heads")
    wanted = {
        "in_proj_qkv.weight": (conv_width, hidden),
        "in_proj_z.weight": (value_width, hidden),
        "in_proj_b.weight": (value_heads, hidden),
        "in_proj_a.weight": (value_heads, hidden),
        "conv1d.weight": (conv_width, 1, kernel),
        "A_log": (value_heads,),
        "dt_bias": (value_heads,),
        "norm.weight": (value_dim,),
        "out_proj.weight": (hidden, value_width),
    }
    for part, shape in wanted.items():
        if shapes[part] != shape:
            raise ValueError(f"{reader.path} keeps {at}.{part} as {shapes[part]}, not {shape}")
    for layer in linear[1:]:
        other = f"layers.{layer}.linear_attn"
        for part, axis, width in (("in_proj_qkv.weight", 0, conv_width), ("out_proj.weight", 1, value_width)):
            if f"{other}.{part}" not in names or int(_pages_of(reader, names[f"{other}.{part}"]).shape[axis]) != width:
                raise NotImplementedError(f"the shaders keep one width for every linear-attention layer, and layer {layer}'s {part} is not layer {linear[0]}'s")
    return Delta(key_heads, key_dim, value_heads, value_dim, kernel)


def _experts(reader: WaeqReader, names: dict[str, str], config: dict, layer: int) -> Experts:
    """The mixture of experts of a layer: what there is from the archive, and what is done with
    it from the config. A router of a family the shaders do not know is refused here."""
    at = f"layers.{layer}"
    count = 0
    while f"{at}.mlp.experts.{count}.gate_proj.weight" in names:
        count += 1
    if count < 2:
        raise ValueError(f"{reader.path} routes layer {layer} among {count} experts")
    for index in range(count):
        kept = [f"{at}.mlp.experts.{index}.{part}_proj.weight" in names for part in ("gate", "up", "down")]
        if not all(kept):
            raise ValueError(f"{reader.path} keeps expert {index} of layer {layer} without its matrices")
        if f"{at}.mlp.experts.{index}.gate_proj.bias" in names:
            raise NotImplementedError("the shaders read an expert without biases")
    width = int(_pages_of(reader, names[f"{at}.mlp.experts.0.gate_proj.weight"]).shape[0])
    taken = int(config.get("num_experts_per_tok", SAID["num_experts_per_tok"]))
    if not 1 <= taken <= 64 or taken > count:
        raise ValueError(f"the config sends a token to {taken} of layer {layer}'s {count} experts")
    shared_at = _shared(at, names)
    shared = int(_pages_of(reader, names[f"{shared_at}.gate_proj.weight"]).shape[0]) if shared_at else 0
    gated = f"{at}.mlp.shared_expert_gate.weight" in names
    declared = {"qwen3_moe": config.get("num_experts"), "qwen3_5_moe_text": config.get("num_experts"), "qwen2_moe": config.get("num_experts"), "flint": config.get("num_experts")}
    declared["glm4_moe"] = config.get("num_local_experts", config.get("n_routed_experts"))
    declared[GLM5] = config.get("n_routed_experts")
    if declared.get(config.get("model_type")) not in (None, count):
        raise ValueError(f"the config counts {declared[config['model_type']]} experts and the archive keeps {count} in layer {layer}")
    ways = {
        "qwen3_moe": dict(sigmoid=False, epsilon=False, scale=1.0, groups=1, keep=1),
        # Qwen3.5's mixture: a softmax, the best few shared out again, beside a shared expert under a gate
        "qwen3_5_moe_text": dict(sigmoid=False, epsilon=False, scale=1.0, groups=1, keep=1),
        "qwen2_moe": dict(sigmoid=False, epsilon=False, scale=1.0, groups=1, keep=1),
        "flint": dict(sigmoid=True, epsilon=False, scale=1.0, groups=1, keep=1),
        "glm4_moe": dict(
            sigmoid=True,
            epsilon=True,
            scale=float(config.get("routed_scaling_factor", 1.0)),
            groups=int(config.get("n_group") or 1),
            keep=int(config.get("topk_group") or 1),
        ),
        # GLM-5.3-Flash chooses as GLM-4 does: by a sigmoid and a correction, in groups, shared out and scaled
        GLM5: dict(
            sigmoid=True,
            epsilon=True,
            scale=float(config.get("routed_scaling_factor", SAID["routed_scaling_factor"])),
            groups=int(config.get("n_group") or 1),
            keep=int(config.get("topk_group") or 1),
        ),
    }
    kind = config.get("model_type")
    if kind not in ways:
        raise NotImplementedError(f"the shaders know the routers of Qwen2, Qwen3, Qwen3.5's, GLM and Flint, and this model's is {kind!r}")
    if kind == "flint" and config.get("router_score_function", "sigmoid") != "sigmoid":
        raise NotImplementedError(f"the shaders know Flint's sigmoid router, and this one's is {config['router_score_function']!r}")
    way = ways[kind]
    if not 1 <= way["groups"] <= 64 or count % way["groups"] or not 1 <= way["keep"] <= way["groups"]:
        raise NotImplementedError(f"the experts of layer {layer} come in {way['groups']} groups of which {way['keep']} are kept, which is not read")
    return Experts(
        count=count,
        taken=taken,
        intermediate=width,
        normalise=bool(config.get("norm_topk_prob", True)),
        shared=shared,
        gated=gated,
        **way,
    )


def prompt_chunks(tokens: Sequence[int], rows: int = ROWS) -> list[Sequence[int]]:
    """The chunks a prompt is prefilled in: every token but its last, which the decode step takes,
    `rows` at a time. A chunk that would reach that token is cut short of it, since a
    linear-attention layer keeps what it reads and would read the token twice. Attention alone hid
    that for every family before one kept a state: a position is the same however many times its
    key and value are written."""
    return [tokens[at : min(at + rows, len(tokens) - 1)] for at in range(0, len(tokens) - 1, rows)]


def _read_glm5(reader: WaeqReader, names: dict[str, str], config: dict) -> Shape:
    """GLM-5.3-Flash's shape, from its config and its tensors.

    The attention fields of a Shape are the Llama family's words for what this model has not, and
    none of them is read for it: its layers' attention is its own block's (``glm5_linear``,
    ``glm5_sparse``), which takes its dimensions from ``glm5``. What the rest of the runtime reads
    of a Shape is as for any family: the hidden size, the layers, the vocabulary, the epsilon, the
    dense layers' width, and the experts.
    """
    embedding = _pages_of(reader, names["embed_tokens.weight"])
    layers = 0
    while f"layers.{layers}.input_layernorm.weight" in names:  # the first norm of a layer, which every family keeps
        layers += 1
    glm5 = read_glm5(config, layers)
    for layer, kind in enumerate(glm5.kinds):
        # a linear attention keeps a step for every channel and a gated norm; a latent one a norm of its rank
        linear = f"layers.{layer}.self_attn.dt_bias" in names
        if linear != (kind == LINEAR):
            raise ValueError(
                f"the config kinds layer {layer} as {kind} and the archive keeps it as "
                f"{'a linear attention' if linear else 'a latent attention'}"
            )
    routed = [f"layers.{layer}.mlp.gate.weight" in names for layer in range(layers)]
    dense = [layer for layer in range(layers) if not routed[layer]]
    intermediate = 0
    if dense:
        intermediate = int(_pages_of(reader, names[f"layers.{dense[0]}.mlp.gate_proj.weight"]).shape[0])
    experts = tuple(_experts(reader, names, config, layer) if routed[layer] else None for layer in range(layers))
    hidden = int(embedding.shape[1])
    kda, latent = glm5.kda, glm5.latent
    for width in (
        hidden, intermediate, *(e.shared for e in experts if e is not None), *(e.intermediate for e in experts if e is not None),
        *((kda.width,) if kda is not None else ()), *((latent.heads * latent.qk_dim, latent.heads * latent.v_dim) if latent is not None else ()),
    ):
        if width % 2:
            raise NotImplementedError(f"a tensor {width} wide puts a weight across the edge of a word, which the shaders do not read")
    rows = int(embedding.shape[0])
    vocab = int(config.get("vocab_size") or rows)
    if vocab > rows:
        raise ValueError(f"the config counts {vocab} tokens and the embedding has {rows} rows")
    heads = int(config.get("num_attention_heads", SAID["num_attention_heads"]))
    return Shape(
        hidden=hidden,
        intermediate=intermediate,
        heads=heads,
        kv_heads=heads,
        head_dim=latent.v_dim if latent is not None else kda.dim,
        layers=layers,
        vocab=vocab,
        eps=float(config.get("rms_norm_eps", SAID["rms_norm_eps"])),
        plan=tuple(Layer(LINEAR if kind == LINEAR else SPARSE, 0, -1) for kind in glm5.kinds),
        ropes=(),
        fused=False,
        fused_feed=False,
        qk_norm=False,
        gated=False,
        plus_one=False,
        experts=experts,
        delta=None,
        glm5=glm5,
    )


def read_shape(reader: WaeqReader, positions: int = DEFAULT_POSITIONS) -> Shape:
    """What the model in an archive is, from its config and the shapes of its tensors.

    Only what the shaders know how to run is taken: a gated MLP with silu, or a mixture of experts
    whose router is one the shaders know; attention in full or behind a sliding window, turned as
    one of the tables of ``waeq.shader.rope`` say; Qwen3.5's linear attention. Anything else is
    refused here, before a device is touched.
    """
    config = _text(dict(reader.manifest.model_config))
    if config.get("hidden_act", "silu") != "silu":
        raise NotImplementedError(f"the shaders know silu, and this model's activation is {config['hidden_act']!r}")
    names = _where(reader)
    if config.get("model_type") == GLM5:
        return _read_glm5(reader, names, config)
    heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    embedding = _pages_of(reader, names["embed_tokens.weight"])
    layers = 0
    while f"layers.{layers}.input_layernorm.weight" in names:  # the first norm of a layer, which every family keeps
        layers += 1
    # which layers keep a linear attention, and which an attention over a cache: one of the two
    linear = [layer for layer in range(layers) if f"layers.{layer}.linear_attn.out_proj.weight" in names]
    attending = [layer for layer in range(layers) if f"layers.{layer}.self_attn.o_proj.weight" in names]
    for layer in range(layers):
        if layer in linear and layer in attending:
            raise ValueError(f"{reader.path} keeps layer {layer} with both a linear attention and a self-attention")
        if layer not in linear and layer not in attending:
            raise ValueError(f"{reader.path} keeps layer {layer} with neither a linear attention nor a self-attention")
    if not attending:
        raise NotImplementedError("the shaders run no model whose every layer is a linear attention")
    first_at = f"layers.{attending[0]}"
    fused = f"{first_at}.self_attn.qkv_proj.weight" in names
    # which layers route their tokens among experts, and which feed every token alike
    routed = [f"layers.{layer}.mlp.gate.weight" in names for layer in range(layers)]
    dense = [layer for layer in range(layers) if not routed[layer]]
    first = f"layers.{dense[0]}" if dense else "layers.0"
    fused_feed = f"{first}.mlp.gate_up_proj.weight" in names
    if fused_feed and f"{first}.mlp.gate_up_proj.bias" in names:
        raise NotImplementedError("the shaders read a fused gate and up without a bias")
    head_dim = rope.head_dim(config)
    gated = False
    if fused:
        q_width, kv_width = heads * head_dim, kv_heads * head_dim
        kept = int(_pages_of(reader, names[f"{first_at}.self_attn.qkv_proj.weight"]).shape[0])
        if kept != q_width + 2 * kv_width:
            raise ValueError(f"{heads} heads of {head_dim} over {kv_heads} and one matrix of {kept} rows do not meet")
    else:
        kept = int(_pages_of(reader, names[f"{first_at}.self_attn.q_proj.weight"]).shape[0])
        # a query matrix twice the width of the queries makes a gate beside each head's: Qwen3.5's
        gated = kept == 2 * heads * head_dim
        q_width = kept // 2 if gated else kept
        kv_width = int(_pages_of(reader, names[f"{first_at}.self_attn.k_proj.weight"]).shape[0])
        if gated and any(f"layers.{layer}.self_attn.q_proj.bias" in names for layer in attending):
            raise NotImplementedError("the shaders read no bias beside a gated layer's queries")
    intermediate = 0
    if dense:
        if fused_feed:
            kept = int(_pages_of(reader, names[f"{first}.mlp.gate_up_proj.weight"]).shape[0])
            if kept % 4:
                raise NotImplementedError(f"a fused gate and up of {kept} rows does not split into two widths a word can hold")
            intermediate = kept // 2
        else:
            intermediate = int(_pages_of(reader, names[f"{first}.mlp.gate_proj.weight"]).shape[0])
    experts = tuple(_experts(reader, names, config, layer) if routed[layer] else None for layer in range(layers))
    delta = _delta(reader, names, config, linear, int(embedding.shape[1])) if linear else None
    hidden = int(embedding.shape[1])
    for width in (hidden, q_width, kv_width, intermediate, *(e.shared for e in experts if e is not None), *((delta.conv_width, delta.value_width, delta.key_width) if delta else ())):
        if width % 2:
            raise NotImplementedError(
                f"a tensor {width} wide puts a weight across the edge of a word, which the shaders do not read"
            )
    if heads % kv_heads or q_width % heads or kv_width != q_width // heads * kv_heads:
        raise ValueError(f"{heads} heads over {kv_width} keys do not make whole heads")
    if not fused:
        head_dim = q_width // heads
    if head_dim % 2:
        raise NotImplementedError(f"rotary attention with a head {head_dim} wide has no halves")

    rows = int(embedding.shape[0])
    vocab = int(config.get("vocab_size") or rows)
    if vocab > rows:
        raise ValueError(f"the config counts {vocab} tokens and the embedding has {rows} rows")

    tables: dict[str, rope.Rope] = {}
    plan = []
    for layer, kind in enumerate(_kinds(config, layers)):
        if (kind == LINEAR) != (layer in linear):
            raise ValueError(f"the config kinds layer {layer} as {kind} and the archive keeps it as {'self_attn' if layer in attending else 'linear_attn'}")
        index = -1
        if kind != LINEAR and not _unplaced(config, layer):
            if kind not in tables:
                tables[kind] = rope.rotary(rope.parameters(config, kind), config, positions)
            index = list(tables).index(kind)
            width = tables[kind].width
            if width > head_dim:
                raise ValueError(f"a table of {width} coordinates does not fit a head {head_dim} wide")
        plan.append(Layer(kind, int(config["sliding_window"]) if kind == SLIDING else 0, index))
    return Shape(
        hidden=hidden,
        intermediate=intermediate,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        layers=layers,
        vocab=vocab,
        eps=float(config.get("rms_norm_eps", 1e-6)),
        plan=tuple(plan),
        ropes=tuple(tables.values()),
        fused=fused,
        fused_feed=fused_feed,
        qk_norm=_normalises(first_at, names),
        gated=gated,
        plus_one=config.get("model_type") in PLUS_ONE,
        experts=experts,
        delta=delta,
    )


class ShaderCausalLM:
    """A ``.waeq`` archive on a Vulkan device, generating tokens from its equations."""

    def __init__(
        self,
        reader: WaeqReader,
        device: Device,
        *,
        residency: str = "weights",
        max_positions: int | None = None,
        kept: int = 0,
    ) -> None:
        if residency not in RESIDENCIES:
            raise ValueError(f"residency is one of {RESIDENCIES}, not {residency!r}")
        if int(kept) < 0:
            raise ValueError(f"a layer would keep {kept} experts, and no negative number of them")
        if int(kept) and residency != "stream":
            raise ValueError(f"a layer keeps experts from step to step under stream, not under {residency!r}")
        self.kept = int(kept)
        self._kept: Kept | None = None
        self._kept_of: dict[int, int] = {}
        self._kept_total = 0
        self.reader = reader
        self.device = device
        self.residency = residency
        config = _text(dict(reader.manifest.model_config))
        if max_positions is None:
            max_positions = min(int(config.get("max_position_embeddings", DEFAULT_POSITIONS)), DEFAULT_POSITIONS)
        if int(max_positions) < 1:
            raise ValueError(f"a cache of {max_positions} positions holds no token")
        self.max_positions = int(max_positions)
        self.shape = read_shape(reader, self.max_positions)
        s = self.shape
        self._names = _where(reader)
        self._norm_name = next((key for key in ("norm.weight", "final_layernorm.weight") if key in self._names), None)
        if self._norm_name is None:
            raise ValueError(f"{reader.path} keeps no final norm: neither norm.weight nor final_layernorm.weight")
        self._eps_bits = float_bits(np.float32(s.eps))
        self._tokenizer = None
        self._tokenizer_dir: Path | None = None
        self._sample: tuple[float, int, int] | None = None
        self._own_device = False

        self.equations = Equations(device)
        if residency == "equations" and any(e is not None for e in s.experts):
            raise NotImplementedError(
                "a mixture of experts is held as float16 weights or as pages, not as equations: under equations "
                "every expert of a layer "
                "would be evaluated at every token, where a token goes to a few of them"
            )
        self._tensors: dict[str, _Tensor] = {}
        self._corrections: dict[str, Buffer] = {}  # a router's correction, as float
        self._scratch: dict[tuple[str, int], Buffer] = {}
        self._expert_weights: list[tuple[Buffer, Buffer] | None] = []
        self._expert_pages: list[_ExpertPages | None] = []
        # under ``stream``: how far each entry moved into the payload the device holds, the room a
        # step's experts are read into, and the threads that read them
        self._moved: dict[str, int] | None = None
        self._staged: _ExpertPages | None = None
        self._staging: Buffer | Pieces | None = None
        self._staging_view: memoryview | None = None
        self._staging_mapped = False
        self._kept_staged: dict[int, _ExpertPages] = {}
        self._cut_groups: list[_ExpertPages] = []  # under `stream`, the blocks of the experts a pass computes
        self._stream_pool: ThreadPoolExecutor | None = None
        self._reading: list = []  # a cut's reads, in the pool
        self._cut_open = False  # a cut's experts are placed and its reads not yet waited for
        self._cut_layer = 0
        self._cut_placed: dict[int, tuple] = {}
        self._cut_count = 0
        self._cut_narrow: dict[int, bool] = {}  # a block's experts of this cut, by identity: all of them pages of four bits and 512
        self._expert_said: dict[tuple[int, int], tuple] = {}  # an expert's matrices, made once for each a cut chooses
        self._workers = 0
        self._room_bytes = self._rooms = self._level_bytes = self._parts_bytes = self._own = 0
        # the linear-attention layers, and the place each one's states have, which the load needs
        # to tell what a layer is made of
        self._linear_at = [None] * s.layers
        for layer, kind in enumerate(s.plan):
            if kind.attention == LINEAR:
                self._linear_at[layer] = sum(earlier.attention == LINEAR for earlier in s.plan[:layer])
        self._load(residency)

        self.params = device.buffer(32)
        self.tokens = device.buffer(4 * ROWS)
        self.x, self.normed = self._f32(ROWS, s.hidden), self._f32(ROWS, s.hidden)
        # room for the widest MLP a token goes through: a dense layer's or a shared expert's. A
        # model may have neither, and a buffer is still made, of one
        room = max([s.intermediate, *(e.shared for e in s.experts if e is not None)]) or 1
        self.gate, self.up = self._f32(ROWS, room), self._f32(ROWS, room)
        self.gate_up = self._f32(ROWS, 2 * room) if s.fused_feed else None
        self._logits = self._f32(ROWS, s.vocab)
        self.conv_state = self.delta_state = None
        self.rope_tables = []
        if s.glm5 is None:
            self._alloc_attending()
        else:
            self._alloc_glm5()
        self._none = device.buffer(16)  # bound where a kernel may select an expert's matrix and does not
        self._counts: dict[int, Buffer] = {}  # [1] a number of rows, for a kernel that takes it from its first buffer
        mixtures = [e for e in s.experts if e is not None]
        taken = max((e.taken for e in mixtures), default=0)
        width = max((e.intermediate for e in mixtures), default=0)
        most = max((e.count for e in mixtures), default=1)
        slots = ROWS * taken  # a row a slot for each expert its token goes to
        self.chosen = device.buffer(4 * slots) if mixtures else self._none
        self.router = self._f32(ROWS, most) if mixtures else None  # a token's score for each expert
        self.routing = self._f32(ROWS, taken) if mixtures else None
        self.expert_feed = self._f32(slots, 2 * width) if mixtures else None  # a slot's gate, then its up
        self.expert_up, self.expert_act = ((self._f32(slots, width), self._f32(slots, width)) if mixtures else (None, None))  # a slot's up, and its gate as it comes in, the activation as it goes out
        self.expert_out = self._f32(slots, s.hidden) if mixtures else None
        self.shared_out, self.shared_logit = (self._f32(ROWS, s.hidden), self._f32(ROWS, 1)) if mixtures else (None, None)
        self._no_correction = device.buffer(4 * most)  # zeros: no bias to choose experts by
        self._no_correction.write(np.zeros(most, np.float32))
        self._no_sink = device.buffer(2 * s.heads)  # zeros: no logit attending to nothing
        self._no_sink.write(np.zeros(s.heads, np.float16))
        if s.glm5 is not None:
            # what attends in each of its layers, made now that every buffer a block may hold is
            self._attention = [self._attention_block(layer) for layer in range(s.layers)]
        # The batches recorded from here are run once as they are recorded, on whatever the
        # parameters and the tokens hold, and a driver's fresh memory is not promised to be zero:
        # a position, a count of rows or a token read from it unzeroed takes a kernel past the
        # ends of the cache and of the embedding. So both are zeroed, as `reset` leaves them.
        self.reset()
        self.tokens.write(np.zeros(ROWS, np.uint32))

        self._decode: dict[str, Any] = {}  # what the step's batch is, recorded again as it runs under ``stream``
        if self._staged is None:
            self._record(PREFILL, wide=True, head=False, sample=None)
            self._record(SCORE, wide=True, head=True, sample=None)
            self._record_decode(0.0, 0, 0)
        self.reset()

    def _alloc_attending(self) -> None:
        """What a model of the Llama family's layers needs: its attention's buffers and the cache,
        the rotary tables of its layers, and what a linear-attention layer keeps."""
        s, device = self.shape, self.device
        self.q, self.qrot, self.attn = self._f32(ROWS, s.q_width), self._f32(ROWS, s.q_width), self._f32(ROWS, s.q_width)
        self.k, self.v = self._f32(ROWS, s.kv_width), self._f32(ROWS, s.kv_width)
        self.qn, self.kn = self._f32(ROWS, s.q_width), self._f32(ROWS, s.kv_width)  # the queries and keys, normalised
        self.qkv = self._f32(ROWS, s.q_width + 2 * s.kv_width) if s.fused else None  # the queries, then the keys, then the values
        self.qg = self._f32(ROWS, 2 * s.q_width) if s.gated else None  # what a gated layer's query matrix makes: a head's queries, then its gate
        # the gain of a query or key norm a checkpoint does not keep: transformers leaves it at one
        self._ones = device.buffer(2 * s.head_dim)
        self._ones.write(np.full(s.head_dim, 0x3C00, np.uint16))
        self.scores = self._f32(ROWS, s.heads, self.max_positions)
        # the layers that attend over a cache, and where each one's begins in it. A linear-attention
        # layer keeps a state of its own instead, and takes no room of the cache
        self._cache_layer = 4 * self.max_positions * s.kv_width
        self._cache_at = [None] * s.layers
        place = 0
        for layer, kind in enumerate(s.plan):
            if kind.attention != LINEAR:
                self._cache_at[layer] = place
                place += self._cache_layer
        self.cache_k = device.buffer(place)
        self.cache_v = device.buffer(place)
        # what the linear-attention layers hold: each one's convolution, the last inputs of a
        # channel, and its delta rule's state, a matrix a value head
        d = s.delta
        self.conv_state = self.delta_state = None
        if d is not None:
            place = sum(k.attention == LINEAR for k in s.plan)
            self._conv_layer = 4 * d.conv_width * d.kernel
            self._state_layer = 4 * d.value_heads * d.key_dim * d.value_dim
            self.conv_state, self.delta_state = device.buffer(place * self._conv_layer), device.buffer(place * self._state_layer)
        # each of these a buffer of its own: a kernel reads what the one before it wrote
        self.mixed = self._f32(ROWS, d.conv_width) if d is not None else None  # what goes into the convolution
        self.conv_out = self._f32(ROWS, d.conv_width) if d is not None else None  # and what it leaves
        self.dz = self._f32(ROWS, d.value_width) if d is not None else None  # the gate of the layer's norm
        self.db = self._f32(ROWS, d.value_heads) if d is not None else None  # a token's share
        self.da = self._f32(ROWS, d.value_heads) if d is not None else None  # and its step
        self.core = self._f32(ROWS, d.value_width) if d is not None else None  # what the delta rule made
        self.normed_core = self._f32(ROWS, d.value_width) if d is not None else None  # and what it is under the layer's norm
        # a table a kind of layer: the rows of its LongRoPE table, where it has one, after its own
        self.rope_tables = []
        for table in s.ropes:
            buffer = device.buffer(table.buffer_bytes())
            buffer.write(table.short)
            if table.long is not None:
                buffer.write(table.long, offset=table.short.nbytes)
            self.rope_tables.append(buffer)
        self._no_table = device.buffer(16)  # bound by a layer that turns nothing, and never read

    def _alloc_glm5(self) -> None:
        """What a model that keeps its residual in streams needs (GLM-5.3-Flash): the streams, what
        a hyper-connection makes of them, and a block's row. Its attention is each layer's block of
        its own, which holds its buffers and its state."""
        s, device = self.shape, self.device
        n = s.streams
        self.conv_state = self.delta_state = None
        self.streams = self._f32(ROWS, n * s.hidden)  # the residual: a stream a row of `hidden`
        self.flat = self._f32(ROWS, n * s.hidden)  # the streams, normalised over the whole of them
        self.hc_made = self._f32(ROWS, (2 + n) * n)  # what a hyper-connection's function made of them
        self.hc_pre, self.hc_post = self._f32(ROWS, n), self._f32(ROWS, n)  # what a stream gives a block, and what it takes back
        self.hc_comb = self._f32(ROWS, n * n)  # how the streams are mixed
        self.block_out = self._f32(ROWS, s.hidden)  # a block's row, before it goes back into the streams
        # the gain of the norm over the streams, which has none: one
        self._ones_streams = device.buffer(2 * n * s.hidden)
        self._ones_streams.write(np.full(n * s.hidden, 0x3C00, np.uint16))

    def _attention_block(self, layer: int):
        """The block that attends for a layer of GLM-5.3-Flash, by its kind: Kimi's delta attention,
        a linear one, or a latent attention over the positions an indexer picks. The block takes this
        model for its host, and is promised: `x`, the block's input, a row normed; `out`, where it
        writes its row; `matmul`, a matrix kernel; `binding`, a tensor of one dimension; `chosen`
        and `params`, bound by every kernel."""
        kind = self.shape.plan[layer].attention
        if kind == LINEAR:
            from waeq.shader.glm5_linear import LinearAttention

            kda = self.shape.glm5.kda
            return LinearAttention(self, layer, self.shape.hidden, kda.heads, kda.dim, kda.kernel, kda.lower_bound, self.shape.eps)
        from waeq.shader.glm5_sparse import SparseAttention

        return SparseAttention(self, layer, self.max_positions, latent=self.shape.glm5.latent, eps=self.shape.eps)

    @property
    def out(self) -> Buffer:
        """Where a block writes the row it made, in a model whose residual is not the row a block
        wrote onto."""
        return self.block_out

    def matmul(self, kernel: str, x: Buffer, weight: str, out: Buffer, *, inputs: int, outputs: int, rows: int = 1) -> None:
        """What a block asks its host for a matrix: the rows of `out` are those of `x` under the
        tensor's float16, read as pages where the residency does."""
        self._linear(kernel, x, weight, out, inputs=inputs, outputs=outputs)

    def binding(self, name: str) -> Buffer | tuple[Buffer, int]:
        """What a block asks its host for a tensor of one dimension."""
        return self._binding(name)

    # Loading

    def _layer_tensors(self, layer: int) -> list[str]:
        """The tensors a layer is made of, by the ends of their names: its weights, and the biases
        the archive may or may not keep."""
        if self.shape.glm5 is not None:
            return self._glm5_tensors(layer)
        at = f"layers.{layer}"
        names = [f"{at}.input_layernorm.weight", f"{at}.post_attention_layernorm.weight"]
        if self._linear_at[layer] is not None:
            # a linear-attention layer: four matrices, its convolution, its decay and its step, a
            # norm, and its way out
            inner = f"{at}.linear_attn"
            names += [f"{inner}.{part}" for part in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight")]
        else:
            if self.shape.fused:
                names.append(f"{at}.self_attn.qkv_proj.weight")
            else:
                names += [f"{at}.self_attn.{part}_proj.{kind}" for part in ("q", "k", "v") for kind in ("weight", "bias")]
            names += [f"{at}.self_attn.o_proj.{part}" for part in ("weight", "bias")]
            names += [f"{at}.self_attn.{part}_norm.weight" for part in ("q", "k")] + [f"{at}.self_attn.softmax_offset"]
        if self.shape.experts[layer] is not None:
            # an expert's matrices are not among them: a layer's experts are read together
            names += [f"{at}.mlp.gate.weight", f"{at}.mlp.gate.e_score_correction_bias", f"{at}.mlp.shared_expert_gate.weight"]
            shared = _shared(at, self._names)
            names += [] if shared is None else [f"{shared}.{part}_proj.{kind}" for part in ("gate", "up", "down") for kind in ("weight", "bias")]
        elif self.shape.fused_feed:
            names += [f"{at}.mlp.gate_up_proj.weight"] + [f"{at}.mlp.down_proj.{kind}" for kind in ("weight", "bias")]
        else:
            names += [f"{at}.mlp.{part}_proj.{kind}" for part in ("gate", "up", "down") for kind in ("weight", "bias")]
        return names

    def _load(self, residency: str) -> None:
        """Every tensor of the model on the device, as the residency asks."""
        names = ["embed_tokens.weight", self._norm_name, "lm_head.weight", "lm_head.bias"]
        names += [name for layer in range(self.shape.layers) for name in self._layer_tensors(layer)]
        self._hold_payload(names)
        by_entry: dict[tuple[str, int | None], _Tensor] = {}
        to_decode: list[_Tensor] = []
        to_levels: list[_Tensor] = []
        for name in names:
            try:
                # a tied head is kept under no name of its own: the tie says where
                full = self._names.get(name, name)
                entry, k = _entry_of(self.reader, full)
            except KeyError:
                # a family keeps the biases or not, a query or key norm's gain or not, a sink, a
                # router's correction, and a shared expert or not
                optional = name.endswith((".bias", "_norm.weight", "softmax_offset", "e_score_correction_bias")) or ".mlp.shared_expert" in name
                if optional:
                    continue
                raise ValueError(f"{self.reader.path} does not keep {name!r}") from None
            if (entry.name, k) in by_entry:
                # tied: the head reads the embedding's buffer, not a second copy of it
                self._tensors[name] = by_entry[(entry.name, k)]
                continue
            data = _pages_of(self.reader, full)
            if self._moved is not None:
                data = placed(data, self._moved[entry.name])  # in the payload the device holds
            tensor = _Tensor(data)
            by_entry[(entry.name, k)] = tensor
            if tensor.data.codec == "passthrough":
                # plain float16, read where it lies in the payload
                tensor.resident = (self.payload, int(tensor.data.arrays["weights"]))
            else:
                if tensor.data.codec == "entropy_levels":
                    tensor.code = self.equations.huffman_tables(tensor.data)
                role = name.split(".", 2)[2] if name.startswith("layers.") else None
                if residency in ("pages", "stream") and read_as_pages(name, tensor.data):
                    # read from its pages: only its levels are made, below
                    to_levels.append(tensor)
                elif residency != "equations" or role is None:
                    # expanded once at load; under `pages`, what its kernels cannot read as pages
                    tensor.resident = self.device.buffer(weight_bytes(tensor.data))
                    to_decode.append(tensor)
                else:
                    # a place the layer's equations are evaluated into, one a kind of tensor
                    key = (role, weight_bytes(tensor.data))
                    tensor.scratch = self._scratch.setdefault(key, self.device.buffer(key[1]))
            self._tensors[name] = tensor
        pieces: list[tuple[PageData, tuple[Buffer, int], Code | None]] = []
        levels_of_experts: list[tuple[PageData, tuple[Buffer, int]]] = []
        for layer, experts in enumerate(self.shape.experts):
            held = None if experts is None else self._hold_experts(layer, experts, residency)
            self._expert_weights.append(None if held is None else held[0])
            self._expert_pages.append(None if held is None else held[1])
            pieces += [] if held is None else held[2]
            levels_of_experts += [] if held is None else held[3]
        if residency == "stream" and any(e is not None for e in self.shape.experts):
            self._hold_staging()
        self.device.begin()
        # Each decode writes a buffer of its own and reads the archive alone, so they all run
        # alongside each other: one after another, a model's entropy-coded tensors take seconds
        # in the one submit, which is long enough for a driver to take the GPU for hung.
        for tensor in to_levels:
            tensor.pages = pages_of(
                self.equations, self.payload, tensor.data, self.equations.levels(self.payload, tensor.data, independent=True)
            )
        for data, out in levels_of_experts:
            self.equations.levels(self.payload, data, out=out, independent=True)
        for tensor in to_decode:
            self.equations.decode(self.payload, tensor.data, out=tensor.resident, code=tensor.code, independent=True)
        for data, out, code in pieces:
            self.equations.decode(self.payload, data, out=out, code=code, independent=True)
        self.device.submit()
        # a router's correction is what the experts are chosen by. It is decoded into half like
        # every other weight, and held again as it was decoded, in float: a kernel that read the
        # halves as floats would take two of them for one number.
        for name, tensor in self._tensors.items():
            if name.endswith(".mlp.gate.e_score_correction_bias"):
                # plain float16 where it lies in the payload, where an archive keeps it so; else a
                # buffer it was decoded into, or a layer's scratch
                held = tensor.binding()
                buffer, at = held if isinstance(held, tuple) else (held, 0)
                halves = np.empty(int(np.prod(tensor.data.shape)), np.float16)
                buffer.read(halves, at)
                exact = self.device.buffer(4 * halves.size)
                exact.write(halves.astype(np.float32))
                self._corrections[name] = exact

    def _hold_experts(
        self, layer: int, experts: Experts, residency: str
    ) -> tuple[
        tuple[Buffer, Buffer] | None,
        _ExpertPages | None,
        list[tuple[PageData, tuple[Buffer, int], Code | None]],
        list[tuple[PageData, tuple[Buffer, int]]],
    ]:
        """The experts of a layer as the residency holds them.

        Under ``weights`` and ``equations`` they are side by side in float16: their gates and ups
        in one buffer, an expert's rows together, and their downs in another, with what evaluates
        each. Under ``pages`` they stay where they lie, and what is made is the levels of their
        pages, with the places to write them at. A layer whose experts are not all pages the
        matrix kernels read (the entropy code has no levels to keep) is held in float16 under
        either.

        One buffer a layer, and not one an expert: a model of Flint's size keeps 36,000 of them,
        more than a device has allocations for, and a kernel reads any of them by the one it chose.
        """
        s = self.shape
        count, width = experts.count, experts.intermediate
        datas: dict[tuple[int, str], PageData] = {}
        for index in range(count):
            for part in ("gate", "up", "down"):
                end = f"layers.{layer}.mlp.experts.{index}.{part}_proj.weight"
                data = _pages_of(self.reader, self._names.get(end, end))
                wanted = (s.hidden, width) if part == "down" else (width, s.hidden)
                if tuple(int(n) for n in data.shape) != wanted:
                    raise ValueError(f"the expert {index} of layer {layer} keeps its {part} as {tuple(data.shape)}, not {wanted}")
                datas[(index, part)] = data
        if residency == "stream":
            return None, None, [], []  # not held: read from the archive by `_cut`, a layer's chosen few at a time
        if residency == "pages" and all(readable_as_pages(data) for data in datas.values()):
            pages, to_write = self._plan_expert_pages(datas)
            return None, pages, [], to_write
        gate_up = self.device.buffer(count * 2 * width * s.hidden * 2)
        down = self.device.buffer(count * s.hidden * width * 2)
        for buffer in (gate_up, down):
            if buffer.size > self.device.max_storage_range:
                place = f"the gate and up of layer {layer}'s experts" if buffer is gate_up else f"the down of layer {layer}'s experts"
                raise NotImplementedError(
                    f"{place} take {buffer.size / 2**30:.1f} GiB in float16, and this device binds "
                    f"{self.device.max_storage_range / 2**30:.2f} GiB of a buffer at once"
                )
        pieces: list[tuple[PageData, tuple[Buffer, int], Code | None]] = []
        for index in range(count):
            for part, target, row in (("gate", gate_up, index * 2 * width), ("up", gate_up, index * 2 * width + width), ("down", down, index * s.hidden)):
                data = datas[(index, part)]
                code = self.equations.huffman_tables(data) if data.codec == "entropy_levels" else None
                pieces.append((data, (target, row * data.shape[1] * 2), code))
        return (gate_up, down), None, pieces, []

    def _plan_expert_pages(self, datas: dict[tuple[int, str], PageData]) -> tuple[_ExpertPages, list[tuple[PageData, tuple[Buffer, int]]]]:
        """Where the matrix kernels read a layer's experts from under ``pages``, and where each
        one's levels are to be written.

        The coordinates stay in the payload, bound once from up to 256 bytes before the first of
        the layer's arrays so that one binding reaches them all. The levels go side by side into
        one buffer a layer, in the order of `datas`, and a table for each of the three matrices
        says of every expert where its coordinates and its levels begin.
        """
        parts = ("gate", "up", "down")
        first = min(min(data.arrays.values()) for data in datas.values())
        last = max(max(at + data.sizes.get(name, 0) for name, at in data.arrays.items()) for data in datas.values())
        base = first // 256 * 256
        if last - base > self.device.max_storage_range:
            raise ValueError(
                f"a layer's experts take {last - base} bytes of the archive from its byte {base}, and a binding "
                f"on this device reaches {self.device.max_storage_range}"
            )
        if isinstance(self.payload, Pieces) and self.payload.at(base)[0] is not self.payload.at(last - 1)[0]:
            # one binding reaches one piece: the payload's pieces are cut where no expert's arrays
            # begin, and a layer's experts are whole in one where a piece holds them
            raise NotImplementedError(
                f"a layer's experts take {last - base} bytes of the archive from its byte {base}, across pieces of a "
                f"payload this device holds in pieces of {PIECE} bytes, and one binding reaches one piece under pages"
            )
        coords = (self.payload, base)
        sizes = [levels_bytes(data) for data in datas.values()]
        levels = self.device.buffer(sum(sizes))
        tables = {part: self.device.buffer(16 * len(datas) // 3) for part in parts}
        words: dict[str, list[int]] = {part: [] for part in parts}
        to_write: list[tuple[PageData, tuple[Buffer, int]]] = []
        at = 0
        for (index, part), data, size in zip(datas, datas.values(), sizes):
            to_write.append((data, (levels, at)))
            page_len = int(data.meta["page_size"])
            words[part] += [
                self.equations.at(data, "packed_idx") - base,
                at,
                int(data.meta["bits"]),
                page_len.bit_length() - 1,
            ]
            at += size
        for part in parts:
            tables[part].write(np.array(words[part], dtype="<u4"))
        return _ExpertPages(coords, levels, tables), to_write

    def _hold_payload(self, names: list[str]) -> None:
        """The archive's payload on the device: all of it; or under ``stream`` only what is not a
        layer's experts, an entry's bytes with the next beginning 256 bytes on, each read as one
        straight into the buffer where the host can write it so. `self._moved` then says how far
        each entry's arrays moved by. The experts are read from the archive by ``_cut``, the few a
        layer's rows choose at a time.

        A device may make no buffer of the whole, and says so by refusing it: the payload is then
        held in pieces, each cut where a tensor that is no expert's begins, so nothing a kernel
        binds lies across two, a layer's experts among them."""
        if self.residency != "stream":
            payload = self.reader.read_payload()
            size = (len(payload) + 255) // 256 * 256 + 256
            try:
                self.payload = self.device.buffer(size)
                self.payload.write(payload)
                return
            except HostError:
                pass  # no buffer of the whole: its bytes go up in pieces, cut where a tensor that is no expert's begins
            experts = {
                self._names.get(self._expert_name(layer, index, part), self._expert_name(layer, index, part))
                for layer, e in enumerate(self.shape.experts)
                if e is not None
                for index in range(e.count)
                for part in PARTS
            }
            begins = sorted(
                min(int(info["offset"]) for info in entry.arrays.values()) for entry in self.reader.manifest.entries if entry.name not in experts
            )
            spans = _spans(begins, size)
            self.payload = Pieces(self.device, spans)
            for start, length in spans:
                self.payload.write(payload[start : start + length], start)
            return
        self._moved, pieces, spans = self._layout(names, None)
        try:
            self.payload = self.device.buffer(spans[0][1])
        except HostError:
            # no buffer of the whole: the same entries in pieces, a piece begun where the entry
            # that would reach past its end begins
            self._moved, pieces, spans = self._layout(names, PIECE)
            self.payload = Pieces(self.device, spans)
        through = False
        for first, size, start in pieces:
            buffer, at = self.payload.at(start) if isinstance(self.payload, Pieces) else (self.payload, start)
            view = buffer.view()
            if view is None:
                buffer.write(self.reader.read_span(first, size), at)
            else:
                read_into(view[at : at + size], self.reader.fileno, self.reader.payload_start + first)
                through = True
        if through:
            self.payload.flush(0, self.payload.size)

    def _layout(self, names: list[str], piece: int | None) -> tuple[dict[str, int], list[tuple[int, int, int]], list[tuple[int, int]]]:
        """Under ``stream``, the payload the device holds laid out: how far each entry's arrays
        moved by, the reads (the byte in the archive, the bytes, the byte they go to), and the
        spans of its buffers, one whole unless no buffer may hold more than `piece` bytes, when the
        entry that would reach past a piece's end begins the next."""
        reader, moved, pieces, starts = self.reader, {}, [], [0]
        seen: set[str] = set()
        cursor = 0
        for name in names:
            try:
                entry, _ = _entry_of(reader, self._names.get(name, name))
            except KeyError:
                continue  # one the family keeps or does not, and this archive does not: said below
            if entry.name in seen:
                continue  # tied to one before it: its arrays are that one's
            seen.add(entry.name)
            first = min(int(info["offset"]) for info in entry.arrays.values())
            size = max(int(info["offset"]) + int(info["length"]) for info in entry.arrays.values()) - first
            start = (cursor + 255) // 256 * 256
            if piece is not None and start > starts[-1] and start + size > starts[-1] + piece:
                starts.append(start)
            pieces.append((first, size, start))
            moved[entry.name] = start - first
            cursor = start + size
        starts.append((cursor + 255) // 256 * 256 + 256)
        return moved, pieces, [(start, following - start) for start, following in zip(starts, starts[1:])]

    def _arrays_of(self, name: str) -> tuple[int, int]:
        """Where a tensor's arrays lie together in the archive's payload: the byte they begin at
        and the bytes they take, with what lies between them. A tensor on its own is its entry's
        whole; a layer of a trajectory is that basis' arrays of its entry's."""
        entry, k = _entry_of(self.reader, self._names.get(name, name))
        stored = list(entry.arrays) if k is None else [f"basis_{k}.{key}" for key in entry.meta["sub_array_keys"][k]]
        first = min(int(entry.arrays[s]["offset"]) for s in stored)
        last = max(int(entry.arrays[s]["offset"]) + int(entry.arrays[s]["length"]) for s in stored)
        return first, last - first

    def _expert_name(self, layer: int, expert: int, part: str) -> str:
        return f"layers.{layer}.mlp.experts.{expert}.{part}_proj.weight"

    def _expert_layout(self, layer: int, expert: int) -> tuple[list[tuple[int, int, int]], dict[str, int], int]:
        """How an expert's matrices are staged. The reads, each the byte in the archive it begins
        at, the bytes it takes and the byte of the room it goes to; where each matrix then lies in
        the room; and the room's bytes. Matrices that lie together in the archive, as a release
        keeps them that stores a tensor an entry, are read as one and lie together in the room as
        they do there; the others, a layer of a trajectory among them, get a place of their own,
        to 256 bytes."""
        spans = sorted((*self._arrays_of(self._expert_name(layer, expert, part)), part) for part in PARTS)
        groups: list[list[tuple[int, int, str]]] = []
        for span in spans:
            if groups and span[0] <= groups[-1][-1][0] + groups[-1][-1][1] + 8:  # the last byte's padding at most between them
                groups[-1].append(span)
            else:
                groups.append([span])
        reads: list[tuple[int, int, int]] = []
        where: dict[str, int] = {}
        room = 0
        for group in groups:
            base, extent = group[0][0], group[-1][0] + group[-1][1] - group[0][0]
            reads.append((base, extent, room))
            for first, _, part in group:
                where[part] = room + first - base
            room = (room + extent + 255) // 256 * 256
        return reads, where, room

    def _hold_staging(self) -> None:
        """Under ``stream``, the room a step's rows choose into, a layer at a time: an expert's
        room, holding its matrices' pages as they were read from the archive; the levels of their
        pages, made as the batch that reads them is recorded; and a table a matrix, saying of
        every expert where its own begin. One of each for the whole model: a layer's experts are
        read, used and left behind before the next layer's router has said which of its own to
        read. A room for every pick of a chunk's rows, so no chunk wants more than there are.
        Where a layer keeps experts (`kept`), its kept rooms are a block of their own."""
        layers = [layer for layer, e in enumerate(self.shape.experts) if e is not None]
        taken = max(self.shape.experts[layer].taken for layer in layers)
        count = max(self.shape.experts[layer].count for layer in layers)
        room = levels = 0
        for layer in layers:
            room = max(room, self._expert_layout(layer, 0)[2])
            for part in PARTS:
                end = self._expert_name(layer, 0, part)
                levels = max(levels, levels_bytes(_pages_of(self.reader, self._names.get(end, end))))
        self._room_bytes = room
        self._level_bytes = (levels + 255) // 256 * 256
        self._rooms = ROWS * taken
        self._kept = Kept(layers, self.kept) if self.kept else None
        self._room_bytes = room
        self._level_bytes = (levels + 255) // 256 * 256
        self._parts_bytes = len(PARTS) * self._level_bytes  # the levels of all an expert's matrices
        self._rooms = ROWS * taken
        self._kept = Kept(layers, self.kept) if self.kept else None
        self._kept_total = len(layers) * self.kept

        # A block of rooms is their pages, then the levels of them all: the matrix kernels are bound
        # at its byte, and a table says of an expert where its pages begin from there, so a block is
        # what a binding reaches, 4 GiB. A layer's kept rooms are a block, a layer's after the one
        # before's, and the rooms of a step's own come after every layer's.
        kept_block = self.kept * (self._room_bytes + self._parts_bytes)
        self._kept_of = {layer: index * kept_block for index, layer in enumerate(layers)}
        self._own = len(layers) * kept_block
        own = self._rooms * (self._room_bytes + self._parts_bytes)
        try:
            self._staging = self.device.buffer(self._own + own)
        except HostError:
            # no buffer of the whole: a block a buffer, as each is bound on its own
            self._staging = Pieces(self.device, [(at, kept_block) for at in self._kept_of.values() if kept_block] + [(self._own, own)])
        whole = self._staging.buffers[0] if isinstance(self._staging, Pieces) else self._staging
        self._staging_view = None if isinstance(self._staging, Pieces) else whole.view()
        self._staging_mapped = whole.view() is not None

        def block(at: int, rooms: int) -> _ExpertPages:
            return _ExpertPages((self._staging, at), (self._staging, at + rooms * self._room_bytes), {part: self.device.buffer(16 * count) for part in PARTS})

        self._staged = block(self._own, self._rooms)
        self._kept_staged = {layer: block(at, self.kept) for layer, at in self._kept_of.items()}
        self._cut_groups = [self._staged]
        # the threads a cut's reads run on. Eight is where the copy of them stops gaining, the
        # memory's bandwidth being the end of it whether eight or thirty-two read; the reads a cut
        # has fewer than this, `spread` cuts into pieces that keep the workers to their work
        self._workers = min(8, self._rooms)
        self._stream_pool = ThreadPoolExecutor(max_workers=self._workers)

    def _where(self, layer: int, expert: int) -> tuple:
        """An expert's matrices as the archive keeps them, made once for an expert the first time a
        cut chooses it: the reads, each the byte in the archive it begins at, the bytes it takes and
        the byte of the room it goes to; where each matrix then lies in the room; and for each of
        the three its pages as a cut binds them, with the byte of its first coordinate from its
        first byte, its bits a coordinate and its log2 of the weights a page holds."""
        said = self._expert_said.get((layer, expert))
        if said is None:
            reads, where, _ = self._expert_layout(layer, expert)
            parts = []
            for part in PARTS:
                end = self._expert_name(layer, expert, part)
                first = self._arrays_of(end)[0]
                data = placed(_pages_of(self.reader, self._names.get(end, end)), -first)  # its arrays from its first byte
                parts.append((data, self.equations.at(data, "packed_idx"), int(data.meta["bits"]), int(data.meta["page_size"]).bit_length() - 1))
            said = self._expert_said[(layer, expert)] = (reads, where, parts)
        return said

    def _said(self, block: _ExpertPages, placed_: dict[int, tuple], here) -> None:
        """Write a block's tables under ``stream``: of each expert of the cut that lies in the block
        and of which `here` says yes, where its pages begin from the block's start, and of every
        other expert that its pages are not there, the top bit of its width's word."""
        room = self._room_bytes
        said = {part: np.zeros((self._cut_count, 4), "<u4") for part in PARTS}
        lies = np.zeros(self._cut_count, bool)
        narrow = True  # whether every expert the pass reads from the block has pages of four bits and 512
        for expert, (its, index, where, was_read, parts) in placed_.items():
            if its is not block or not here(was_read):
                continue
            lies[expert] = True
            narrow = narrow and all(bits == 4 and shift == 9 for _data, _packed, bits, shift in parts)
            for matrix, (part, (_data, packed, bits, shift)) in enumerate(zip(PARTS, parts)):
                # the coordinates from the block's start, as the table is read against it
                said[part][expert] = (index * room + where[part] + packed, index * self._parts_bytes + matrix * self._level_bytes, bits, shift)
        self._cut_narrow[id(block)] = narrow
        for part, table in block.tables.items():
            said[part][~lies, 2] = np.uint32(1) << np.uint32(31)
            table.write(said[part].reshape(-1))

    def _cut(self, layer: int, rows: int) -> None:
        """After a layer's router chose and before its experts are read. Where the residency
        records once, the batch goes on as it was. Under ``stream`` the batch ends here and is
        run; the experts the rows chose are handed to the pool, the reads fewer than its workers
        spread over them a piece a thread by `spread`, but those a layer keeps, which lie where
        the step that read them put them. What lies already is `_cut_groups`: the pass that goes
        on from here computes those while the reads are made, and ends in a submit of its own;
        `_settled` waits for the reads, and in the batch that goes on from there the levels of
        the pages read are made before the matrices read them, and the tables say of every expert
        where its pages begin."""
        if self._staged is None:
            return
        self._cut_groups, self._reading, self._cut_open = [], [], False
        e = self.shape.experts[layer]
        self.device.submit()
        # the rows the router wrote: a chunk's own, not the room a batch is launched for
        written = int(self.params.read(np.empty(8, np.uint32))[1])
        picks = self.chosen.read(np.empty((min(rows, written), e.taken), np.uint32))
        chosen = chosen_experts(picks, e.count)
        self.device.begin(STREAM)
        if not chosen:
            return
        view, room, base = self._staging_view, self._room_bytes, self.reader.payload_start
        plan = self._kept.plan(layer, chosen, self._rooms) if self._kept is not None else [Room(expert, at, False, True) for at, expert in enumerate(chosen)]
        reads: list[tuple[int, int, int]] = []  # a read: the byte in the archive, the bytes, the byte of the staging it goes to
        # an expert chosen: the block its room is in, its room among the block's, where its matrices lie in it, whether read, and its pages
        placed_: dict[int, tuple[_ExpertPages, int, dict[str, int], bool, list]] = {}
        for place in plan:
            block = self._kept_staged[layer] if place.kept else self._staged
            expert_reads, where, parts = self._where(layer, place.expert)
            placed_[place.expert] = (block, place.at, where, place.read, parts)
            if place.read:
                reads += [(first, size, block.coords[1] + place.at * room + at) for first, size, at in expert_reads]

        def one(read: tuple[int, int, int]) -> None:
            first, size, at = read
            if isinstance(self._staging, Pieces):
                buffer, at = self._staging.at(at)
                view = buffer.view()
            else:
                view = self._staging_view
            if view is None:
                self._staging.write(self.reader.read_span(first, size), read[2])
            else:
                read_into(view[at : at + size], self.reader.fileno, base + first)

        # the reads are the pool's from here, and `_settled` waits for them
        self._reading = [self._stream_pool.submit(one, piece) for piece in spread(reads, self._workers)]
        self._cut_layer, self._cut_placed, self._cut_count, self._cut_open = layer, placed_, e.count, True

        # the experts that lie already are a kept block's: its table says of those where their pages
        # begin, and of every other expert that its pages are not there
        kept = self._kept_staged.get(layer)
        if kept is not None and any(block is kept and not was_read for block, _at, _where, was_read, _parts in placed_.values()):
            self._said(kept, placed_, lambda was_read: not was_read)
            self._cut_groups = [kept]

    def _settled(self) -> None:
        """The rest of a cut under ``stream``, in the batch that goes on once its reads are made:
        the levels of the pages read, before the matrices read them, and the tables as they stand
        with them. `_cut_groups` are then the blocks whose experts the cut read, each with a table
        that leaves to the other the slots whose experts lie there."""
        if not self._cut_open:
            return
        self._cut_open = False
        for future in self._reading:
            future.result()  # what a read could not do is raised here, as the pool's own map raised it
        self._reading = []
        layer, placed_, view, room = self._cut_layer, self._cut_placed, self._staging_mapped, self._room_bytes
        read_blocks: set[int] = set()  # the blocks read into, by identity
        for expert, (block, index, where, was_read, parts) in placed_.items():
            if not was_read:
                continue
            for matrix, (part, (data, _packed, _bits, _shift)) in enumerate(zip(PARTS, parts)):
                coords_at, levels_at = index * room + where[part], index * self._parts_bytes + matrix * self._level_bytes
                self.equations.levels((self._staging, block.coords[1] + coords_at), data, out=(self._staging, block.levels[1] + levels_at), independent=True)
            read_blocks.add(id(block))
        if view:
            for block in (self._staged, self._kept_staged.get(layer)):
                if block is None or id(block) not in read_blocks:
                    continue
                rooms = self._rooms if block is self._staged else self.kept
                self._staging.flush(block.coords[1], rooms * room)
                self._staging.flush(block.levels[1], rooms * self._parts_bytes)
        # the blocks an expert of the cut was read into, each with a table that says of every other
        # expert that its pages are not there
        self._cut_groups = []
        for block in (self._staged, self._kept_staged.get(layer)):
            if block is not None and any(its is block and was_read for its, _at, _where, was_read, _parts in placed_.values()):
                self._said(block, placed_, lambda was_read: was_read)
                self._cut_groups.append(block)

    # The batches

    def _f32(self, *dims: int) -> Buffer:
        size = 4
        for d in dims:
            size *= d
        return self.device.buffer(size)

    def _binding(self, name: str) -> Buffer | tuple[Buffer, int]:
        return self._tensors[name].binding()

    def _bias(self, name: str) -> str | None:
        """The name of a bias the archive keeps, or None: a family has them or has them not."""
        return name if name in self._tensors else None

    def _norm(self, gain: str, x: Buffer, y: Buffer, *, rows: int = ROWS) -> None:
        self.device.dispatch(
            "rmsnorm",
            (self.params, x, self._binding(gain), y),
            {"hidden": self.shape.hidden, "stride": self.shape.hidden, "eps_bits": self._eps_bits, "flags": int(self.shape.plus_one)},
            x=rows,
        )

    def _linear(
        self,
        kernel: str,
        x: Buffer,
        weight: str,
        y: Buffer,
        *,
        inputs: int,
        outputs: int,
        bias: str | None = None,
        residual: bool = False,
        matrix: Buffer | None = None,
        select: int = 0,
        per_row: int = 0,
        slots: int | None = None,
        params: Buffer | None = None,
        alongside: bool = False,
        pages: Pages | None = None,
        table: Buffer | None = None,
        narrow: bool = False,
    ) -> None:
        """One matrix over `x`: a tensor's by name, or an expert's out of `matrix`, where each row
        of `y` is a slot that chose its own. `select` is the words one expert's matrix takes, and
        `per_row` the slots a row of x has: a token's row goes to each of the experts it chose,
        and a slot's own row, an activation, to one. A kernel that selects is run over `slots`
        rows, and is the one for a token. `params` is the block it takes its rows from: the
        counted one, where x has a row a slot and the rows are slots. `residual` adds what y
        holds already, which the kernel reads through y's own binding. `alongside` is for a matrix
        that needs nothing the dispatch before it wrote, and is left to run alongside it.

        Under ``pages`` a tensor the kernel reads as pages needs no float16 (`matrix` is left
        out): the kernel of the same name over pages takes its coordinates where they lie, by the
        tensor's own `pages` or by `pages` given, and where each slot selects, `table` says of
        every expert where its own begin. Pages of four bits a coordinate and 512 weights go to
        the kernel built for them, where the two are constants: a tensor's from what its `pages`
        say, and, where each slot selects and `pages` says nothing, where `narrow` says so of
        them all."""
        flags = (1 if bias is not None else 0) | (2 if residual else 0)
        # a wave of 64 threads takes WAVE_OUTPUTS outputs, a token's kernel and a chunk's alike
        groups = (outputs + WAVE_OUTPUTS - 1) // WAVE_OUTPUTS
        if pages is None and weight is not None and weight in self._tensors:
            pages = self._tensors[weight].pages
        push = {"inputs": inputs, "outputs": outputs, "x_stride": inputs, "y_stride": outputs, "flags": flags, "select": select, "per_row": per_row}
        # a tensor read as pages binds its coordinates where the float16 would be, and its levels
        # and a table of experts after the chosen
        bound = [
            self.params if params is None else params,
            x,
            pages.coords if pages is not None else (matrix if matrix is not None else self._binding(weight)),
            y,
            self._binding(bias) if bias else None,
            self.chosen,
        ]
        if pages is not None:
            # only a token's kernel is built for four bits and 512; the chunk's reads them as it finds them
            narrow = kernel == "linear" and (narrow or (pages.bits, pages.page_shift) == (4, 9))
            kernel = kernel + ("_pages4" if narrow else "_pages")
            bound += [pages.levels, table]
            push |= pages.table()
        self.device.dispatch(
            kernel,
            bound,
            push,
            x=groups,
            y=1 if slots is None else slots,
            independent=alongside,
        )

    def _counted(self, rows: int) -> Buffer:
        """A block of parameters whose [1] says `rows` rows, for a kernel that takes the number
        from its first buffer and is run over slots rather than tokens."""
        if rows not in self._counts:
            self._counts[rows] = self.device.buffer(32)
            self._counts[rows].write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
        return self._counts[rows]

    def _slice(self, source: Buffer, target: Buffer, width: int, stride: int, skip: int, rows: int) -> None:
        """Copy `width` floats of each row of `source`, from `skip` into the row, into `target`,
        where a kernel that binds whole buffers can read them as rows of their own."""
        self.device.dispatch("slice", (self.params, source, target), {"width": width, "stride": stride, "skip": skip}, x=(width + 63) // 64, y=rows)

    def _evaluate(self, layer: int) -> None:
        """Record the equations of a layer's tensors, as far as a step evaluates them itself.

        The first waits for the layer before, whose kernels read these scratch buffers. The
        others write buffers of their own and read the archive alone, so they run alongside it.
        """
        first = True
        for name in self._layer_tensors(layer):
            tensor = self._tensors.get(name)
            if tensor is not None and tensor.scratch is not None:
                self.equations.decode(self.payload, tensor.data, out=tensor.scratch, code=tensor.code, independent=not first)
                first = False

    def _layer(self, layer: int, kernel: str, rows: int) -> None:
        """A decoder layer over `rows` rows: its first norm; the way it mixes what came before,
        attention over the cache or Qwen3.5's linear attention, added to what came in; its second
        norm; and its MLP."""
        if self.shape.glm5 is not None:
            self._glm5_layer(layer, kernel, rows)
            return
        at = f"layers.{layer}"
        self._evaluate(layer)
        self._norm(f"{at}.input_layernorm.weight", self.x, self.normed)
        if self._linear_at[layer] is None:
            self._attend(layer, kernel, rows)
        else:
            self._delta(layer, kernel, rows)
        self._norm(f"{at}.post_attention_layernorm.weight", self.x, self.normed)
        if self.shape.experts[layer] is not None:
            self._experts(layer, kernel, rows)
        else:
            self._feed(layer, kernel, rows)

    def _attend(self, layer: int, kernel: str, rows: int) -> None:
        """The attention of a layer over the cache: its queries, keys and values, normalised and
        turned where the layer does, the keys and values into the cache, every row against all
        that came before it, and the output, under a gate where the family keeps one, through the
        output matrix and onto the residual."""
        s = self.shape
        at = f"layers.{layer}"
        d = self.device
        if s.fused:
            fused = s.q_width + 2 * s.kv_width  # a row holds the queries, then the keys, then the values
            self._linear(kernel, self.normed, f"{at}.self_attn.qkv_proj.weight", self.qkv, inputs=s.hidden, outputs=fused)
            # a row of the one output is the queries, then the keys, then the values: each comes out
            # into a buffer of its own, where the next kernels read rows at their own stride
            self._slice(self.qkv, self.q, s.q_width, fused, 0, rows)
            self._slice(self.qkv, self.k, s.kv_width, fused, s.q_width, rows)
            self._slice(self.qkv, self.v, s.kv_width, fused, s.q_width + s.kv_width, rows)
        elif s.gated:
            # the query matrix makes a head's queries and, after them, a gate of its own: the
            # queries come out into a buffer of their own, and the gate is read where it was left
            self._linear(kernel, self.normed, f"{at}.self_attn.q_proj.weight", self.qg, inputs=s.hidden, outputs=2 * s.q_width)
            # a head's queries are not one run of the row: each is the first half of what the
            # matrix made for that head. So a row of the head's width is cut for every head of
            # every row, and the block that says how many is the counted one
            self.device.dispatch(
                "slice",
                (self._counted(rows * s.heads), self.qg, self.q),
                {"width": s.head_dim, "stride": 2 * s.head_dim, "skip": 0},
                x=(s.head_dim + 63) // 64,
                y=rows * s.heads,
            )
            # the keys and the values need nothing the queries or their cutting wrote
            for name, out in (("k", self.k), ("v", self.v)):
                self._linear(
                    kernel,
                    self.normed,
                    f"{at}.self_attn.{name}_proj.weight",
                    out,
                    inputs=s.hidden,
                    outputs=s.kv_width,
                    bias=self._bias(f"{at}.self_attn.{name}_proj.bias"),
                    alongside=True,
                )
        else:
            # the keys and the values need nothing the queries wrote, so each runs alongside the
            # dispatch before it: small matrices alone leave most of the device idle
            for index, (name, out, width) in enumerate((("q", self.q, s.q_width), ("k", self.k, s.kv_width), ("v", self.v, s.kv_width))):
                self._linear(
                    kernel,
                    self.normed,
                    f"{at}.self_attn.{name}_proj.weight",
                    out,
                    inputs=s.hidden,
                    outputs=width,
                    bias=self._bias(f"{at}.self_attn.{name}_proj.bias"),
                    alongside=index > 0,
                )
        if s.qk_norm:
            # a head at a time, over its own coordinates, before anything is turned. Into buffers
            # of their own: a kernel that wrote over what it read would have one buffer bound as
            # read-only and as writable at once, which Vulkan leaves undefined, and a device may
            # then read what was written: Godot's did, and gave another answer every run.
            for values, heads, out, part in ((self.q, s.heads, self.qn, "q"), (self.k, s.kv_heads, self.kn, "k")):
                gain = f"{at}.self_attn.{part}_norm.weight"
                d.dispatch(
                    "rmsnorm",
                    (self.params, values, self._binding(gain) if gain in self._tensors else self._ones, out),
                    {"hidden": s.head_dim, "stride": s.head_dim, "eps_bits": self._eps_bits, "flags": int(s.plus_one)},
                    x=heads * rows,
                )
            q, k = self.qn, self.kn
        else:
            q, k = self.q, self.k
        cache_at = self._cache_at[layer]
        table, turn = self._no_table, {"rotary_dim": 0, "long_at": 0, "original": 0}
        if s.plan[layer].rope >= 0:
            rope_table = s.ropes[s.plan[layer].rope]
            table = self.rope_tables[s.plan[layer].rope]
            turn = {
                "rotary_dim": rope_table.width,
                "long_at": self.max_positions * rope_table.width if rope_table.has_long else 0,
                "original": rope_table.original,
            }
        d.dispatch(
            "rope",
            (self.params, q, k, self.v, self.qrot, (self.cache_k, cache_at), (self.cache_v, cache_at), table),
            {
                "heads": s.heads,
                "kv_heads": s.kv_heads,
                "head_dim": s.head_dim,
                "cache_stride": s.kv_width,
                **turn,
            },
            x=s.heads,
            y=rows,
        )
        sinks = f"{at}.self_attn.softmax_offset"
        has_sink = sinks in self._tensors  # Flint: a learned logit a head, in the softmax and attending to nothing
        d.dispatch(
            "attention",
            (self.params, self.qrot, (self.cache_k, cache_at), (self.cache_v, cache_at), self.scores, self.attn, self._binding(sinks) if has_sink else self._no_sink),
            {
                "heads": s.heads,
                "kv_heads": s.kv_heads,
                "head_dim": s.head_dim,
                "cache_stride": s.kv_width,
                "score_stride": self.max_positions,
                "scale_bits": float_bits(np.float32(s.head_dim**-0.5)),
                "window": s.plan[layer].window,
                "sink": int(has_sink),
            },
            x=s.heads,
            y=rows,
        )
        if s.gated:
            # each coordinate of the output under the sigmoid of the gate its head made
            d.dispatch("gate", (self.params, self.attn, self.qg), {"heads": s.heads, "head_dim": s.head_dim}, x=(s.q_width + 63) // 64, y=rows)
        self._linear(
            kernel,
            self.attn,
            f"{at}.self_attn.o_proj.weight",
            self.x,
            inputs=s.q_width,
            outputs=s.hidden,
            bias=self._bias(f"{at}.self_attn.o_proj.bias"),
            residual=True,
        )

    def _delta(self, layer: int, kernel: str, rows: int) -> None:
        """The linear attention of a layer, Qwen3.5's: four matrices over the rows, the queries,
        keys and values through the layer's convolution, the gated delta rule over the state the
        layer keeps, its norm under the gate of its own, and out onto the residual."""
        s, d, w = self.shape, self.device, self.shape.delta
        inner, place = f"layers.{layer}.linear_attn", self._linear_at[layer]
        self._linear(kernel, self.normed, f"{inner}.in_proj_qkv.weight", self.mixed, inputs=s.hidden, outputs=w.conv_width)
        d.dispatch(
            "conv",
            (self.params, self.mixed, (self.conv_state, place * self._conv_layer), self.conv_out, self._binding(f"{inner}.conv1d.weight")),
            {"conv_dim": w.conv_width, "kernel": w.kernel},
            x=(w.conv_width + 63) // 64,
        )
        for index, (name, out, width) in enumerate((("z", self.dz, w.value_width), ("b", self.db, w.value_heads), ("a", self.da, w.value_heads))):
            self._linear(kernel, self.normed, f"{inner}.in_proj_{name}.weight", out, inputs=s.hidden, outputs=width, alongside=index > 0)
        d.dispatch(
            "delta",
            (
                self.params,
                self.conv_out,
                self.db,
                self.da,
                self._binding(f"{inner}.A_log"),
                self._binding(f"{inner}.dt_bias"),
                (self.delta_state, place * self._state_layer),
                self.core,
            ),
            {
                "key_heads": w.key_heads,
                "key_dim": w.key_dim,
                "value_heads": w.value_heads,
                "value_dim": w.value_dim,
                "conv_dim": w.conv_width,
                "scale_bits": float_bits(np.float32(w.key_dim**-0.5)),
            },
            x=(w.value_width + 63) // 64,
        )
        d.dispatch(
            "gnorm",
            (self.params, self.core, self.dz, self._binding(f"{inner}.norm.weight"), self.normed_core),
            {"width": w.value_dim, "stride": w.value_width, "eps_bits": self._eps_bits},
            x=w.value_heads,
            y=rows,
        )
        self._linear(kernel, self.normed_core, f"{inner}.out_proj.weight", self.x, inputs=w.value_width, outputs=s.hidden, residual=True)

    def _glm5_tensors(self, layer: int) -> list[str]:
        """The tensors a layer of GLM-5.3-Flash is made of, by the ends of their names: its two
        norms; the function, the base and the scale of each of its hyper-connections; its attention's;
        and its MLP's, or its router's and the shared expert's."""
        at = f"layers.{layer}"
        attention = f"{at}.self_attn"
        names = [f"{at}.input_layernorm.weight", f"{at}.post_attention_layernorm.weight"]
        # a hyper-connection's three, by the underscore and not under a module of their own
        names += [f"{at}.hc_{block}_{part}" for block in ("attn", "ffn") for part in ("fn", "base", "scale")]
        if self.shape.plan[layer].attention == LINEAR:
            names += [f"{attention}.{part}" for part in KDA_TENSORS]
        else:
            names += [f"{attention}.{part}" for part in SPARSE_TENSORS]
        if self.shape.experts[layer] is not None:
            # an expert's matrices are not among them: a layer's experts are read together
            names += [f"{at}.mlp.gate.weight", f"{at}.mlp.gate.e_score_correction_bias"]
            shared = _shared(at, self._names)
            names += [] if shared is None else [f"{shared}.{part}_proj.{kind}" for part in ("gate", "up", "down") for kind in ("weight", "bias")]
        else:
            names += [f"{at}.mlp.{part}_proj.{kind}" for part in ("gate", "up", "down") for kind in ("weight", "bias")]
        return names

    def _glm5_layer(self, layer: int, kernel: str, rows: int) -> None:
        """A layer of GLM-5.3-Flash over `rows` rows. Its residual is in several streams. Each of its
        two blocks, the attention and the MLP, takes the streams as they are: normalised over the
        whole of them and put through the block's hyper-connection's function, they say what each
        stream gives the block (pre), what the block gives each back (post), and how the streams are
        mixed (comb). The block reads the streams collapsed under pre, normed, and its row is written
        into each stream under post, beside the streams mixed by comb."""
        s, d, g = self.shape, self.device, self.shape.glm5
        at = f"layers.{layer}"
        n = s.streams
        wide = (2 + n) * n
        for block, norm in (("attn", "input_layernorm"), ("ffn", "post_attention_layernorm")):
            hc = f"{at}.hc_{block}"
            d.dispatch(
                "rmsnorm", (self.params, self.streams, self._ones_streams, self.flat),
                {"hidden": n * s.hidden, "stride": n * s.hidden, "eps_bits": self._eps_bits, "flags": 0}, x=rows,
            )
            self._linear(kernel, self.flat, f"{hc}_fn", self.hc_made, inputs=n * s.hidden, outputs=wide)
            d.dispatch(
                "hc_gates",
                (self.params, self.hc_made, self._binding(f"{hc}_base"), self._binding(f"{hc}_scale"), self.hc_pre, self.hc_post, self.hc_comb),
                {"streams": n, "iters": g.sinkhorn, "eps_bits": float_bits(np.float32(g.hc_eps))}, x=rows,  # a workgroup a row
            )
            d.dispatch("hc_collapse", (self.params, self.streams, self.hc_pre, self.normed), {"hidden": s.hidden, "count": n}, x=(s.hidden + 63) // 64, y=rows)
            self._norm(f"{at}.{norm}.weight", self.normed, self.x, rows=rows)
            if block == "attn":
                if self._attention[layer] is None:
                    raise NotImplementedError(f"the block that attends for layer {layer} of this model is not written yet")
                self._attention[layer].step(kernel, rows)
            elif s.experts[layer] is not None:
                self._experts(layer, kernel, rows, inp=self.x, out=self.out, onto=False)
            else:
                self._feed(layer, kernel, rows, inp=self.x, out=self.out, onto=False)
            d.dispatch("hc_write", (self.params, self.streams, self.hc_post, self.hc_comb, self.out), {"hidden": s.hidden, "count": n}, x=(s.hidden + 63) // 64, y=rows)

    def _feed(self, layer: int, kernel: str, rows: int, *, inp: Buffer | None = None, out: Buffer | None = None, onto: bool = True) -> None:
        """The gated MLP of a layer, the same one for every token: its gate and its up, silu of the
        gate by the up, and through the down matrix onto the residual.

        `inp` is what the block reads and `out` what it writes, the normed row and the residual
        where neither is given. `onto` says whether the down matrix adds to what `out` holds: a model
        that keeps its residual in streams takes the block's row by itself and writes it back elsewhere."""
        s, d, at = self.shape, self.device, f"layers.{layer}"
        inp = self.normed if inp is None else inp
        out = self.x if out is None else out
        if s.fused_feed:
            self._linear(kernel, inp, f"{at}.mlp.gate_up_proj.weight", self.gate_up, inputs=s.hidden, outputs=2 * s.intermediate)
            # a row of the one output is the gate, then the up
            self._slice(self.gate_up, self.gate, s.intermediate, 2 * s.intermediate, 0, rows)
            self._slice(self.gate_up, self.up, s.intermediate, 2 * s.intermediate, s.intermediate, rows)
        else:
            for name, target in (("gate", self.gate), ("up", self.up)):
                self._linear(
                    kernel,
                    inp,
                    f"{at}.mlp.{name}_proj.weight",
                    target,
                    inputs=s.hidden,
                    outputs=s.intermediate,
                    bias=self._bias(f"{at}.mlp.{name}_proj.bias"),
                )
        self._swiglu(self.up, self.gate, s.intermediate, rows)
        self._linear(
            kernel,
            self.gate,
            f"{at}.mlp.down_proj.weight",
            out,
            inputs=s.intermediate,
            outputs=s.hidden,
            bias=self._bias(f"{at}.mlp.down_proj.bias"),
            residual=onto,
        )

    def _swiglu(self, up: Buffer, gate: Buffer, width: int, rows: int, *, counted: Buffer | None = None) -> None:
        """silu of the gate by the up, in the gate's buffer, clamped where the model names a limit.
        A kernel run over slots takes their number from `counted`."""
        limit = self.shape.limit
        if limit > 0.0:
            self.device.dispatch(
                "swiglu_limit", (self.params if counted is None else counted, up, gate),
                {"width": width, "limit_bits": float_bits(np.float32(limit))}, x=(width + 63) // 64, y=rows,
            )
        else:
            self.device.dispatch("swiglu", (self.params if counted is None else counted, up, gate), {"width": width}, x=(width + 63) // 64, y=rows)

    def _experts(self, layer: int, kernel: str, rows: int, *, inp: Buffer | None = None, out: Buffer | None = None, onto: bool = True) -> None:
        """The MLP of a layer of a mixture: a row's token goes to the experts its router picks,
        each under its weight, beside the expert every token goes to, where the model has one.
        `inp`, `out` and `onto` are as in `_feed`."""
        s, d, at = self.shape, self.device, f"layers.{layer}"
        e = s.experts[layer]
        inp = self.normed if inp is None else inp
        out = self.x if out is None else out
        gate_up, down = self._expert_weights[layer] or (None, None)  # none of it under `pages`
        pages = self._staged if self._staged is not None else self._expert_pages[layer]
        slots = rows * e.taken
        counted = self._counted(slots)  # what runs over slots takes their number from its first buffer
        self._linear(kernel, inp, f"{at}.mlp.gate.weight", self.router, inputs=s.hidden, outputs=e.count)
        correction = f"{at}.mlp.gate.e_score_correction_bias"
        d.dispatch(
            "route",
            (self.params, self.router, self._corrections.get(correction, self._no_correction), self.chosen, self.routing),
            {
                "experts": e.count,
                "taken": e.taken,
                "flags": (1 if e.sigmoid else 0) | (2 if e.normalise else 0) | (4 if e.epsilon else 0),
                "groups": e.groups,
                "keep": e.keep,
                "scale_bits": float_bits(np.float32(e.scale)),
            },
            y=rows,
        )
        self._cut(layer, rows)
        # a slot: its expert's gate and up, what they make, and its expert's down. Over pages, the
        # experts of the cut lie in a block of a step's own rooms or, kept, in the layer's own: a
        # block a group, bound on its own, and a table in each that leaves to the other the slots
        # whose experts lie there
        under_stream = pages is not None and self._staged is not None
        groups = self._cut_groups if under_stream else [pages]

        def fed(blocks: list) -> None:
            for group in blocks:
                # each read from the pages of the expert the slot chose: the gate into the buffer the
                # activation comes out by, and the up into one beside it, with nothing to cut out after
                for index, (target, part) in enumerate(((self.expert_act, "gate"), (self.expert_up, "up"))):
                    self._linear(
                        "linear", inp, None, target, inputs=s.hidden, outputs=e.intermediate,
                        pages=group.as_pages(), table=group.tables[part], select=1, per_row=e.taken, slots=slots, alongside=index > 0,
                        narrow=self._cut_narrow.get(id(group), False),
                    )

        def lowered(blocks: list) -> None:
            # each slot's activation is a row of x of its own, read by its own expert: so a row has
            # one slot, and the rows are the slots
            for group in blocks:
                self._linear(
                    "linear", self.expert_act, None, self.expert_out, inputs=e.intermediate, outputs=s.hidden,
                    pages=group.as_pages(), table=group.tables["down"], select=1, per_row=1, slots=slots, params=counted,
                    narrow=self._cut_narrow.get(id(group), False),
                )

        # the expert every token goes to, which needs nothing of the cut's own, and the flags moe_sum
        # is given for it
        shared = _shared(at, self._names) if e.shared else None

        def shared_() -> int:
            said = 0
            if e.shared:
                for name, target in (("gate", self.gate), ("up", self.up)):
                    self._linear(
                        kernel, inp, f"{shared}.{name}_proj.weight", target, inputs=s.hidden, outputs=e.shared,
                        bias=self._bias(f"{shared}.{name}_proj.bias"),
                    )
                self._swiglu(self.up, self.gate, e.shared, rows)
                self._linear(kernel, self.gate, f"{shared}.down_proj.weight", self.shared_out, inputs=e.shared, outputs=s.hidden, bias=self._bias(f"{shared}.down_proj.bias"))
                said |= 1
                if e.gated:
                    self._linear(kernel, inp, f"{at}.mlp.shared_expert_gate.weight", self.shared_logit, inputs=s.hidden, outputs=1)
                    said |= 2
            return said

        if under_stream:
            # under `stream`, the experts that lie already are computed from here with the expert every
            # token goes to, and that batch is run beside the reads; those the cut reads follow once the
            # reads are made. The activation of every slot is made in both passes, as a kernel runs
            # over all of them: a slot's own is written again with what its own gate and up made
            if groups:
                fed(groups)
                self._swiglu(self.expert_up, self.expert_act, e.intermediate, slots, counted=counted)
                lowered(groups)
            flags = (0 if onto else 4) | shared_()
            if groups:
                self.device.submit()
                self.device.begin(STREAM)
            self._settled()
            if self._cut_groups:
                fed(self._cut_groups)
                self._swiglu(self.expert_up, self.expert_act, e.intermediate, slots, counted=counted)
                lowered(self._cut_groups)
        else:
            if pages is not None:
                fed(groups)
            else:
                self._linear(
                    "linear", inp, None, self.expert_feed, inputs=s.hidden, outputs=2 * e.intermediate,
                    matrix=gate_up, select=e.intermediate * s.hidden, per_row=e.taken, slots=slots,
                )
                # the gate into the buffer the activation comes out by, the up into one beside it
                for target, skip in ((self.expert_act, 0), (self.expert_up, e.intermediate)):
                    d.dispatch("slice", (counted, self.expert_feed, target), {"width": e.intermediate, "stride": 2 * e.intermediate, "skip": skip}, x=(e.intermediate + 63) // 64, y=slots)
            self._swiglu(self.expert_up, self.expert_act, e.intermediate, slots, counted=counted)
            if pages is not None:
                lowered(groups)
            else:
                self._linear(
                    "linear", self.expert_act, None, self.expert_out, inputs=e.intermediate, outputs=s.hidden,
                    matrix=down, select=s.hidden * e.intermediate // 2, per_row=1, slots=slots, params=counted,
                )
            flags = (0 if onto else 4) | shared_()
        d.dispatch(
            "moe_sum",
            (self.params, self.expert_out, self.routing, self.shared_out, self.shared_logit, out),
            {"hidden": s.hidden, "taken": e.taken, "flags": flags},
            x=(s.hidden + 63) // 64,
            y=rows,
        )

    def _record(self, slot: int, *, wide: bool, head: bool, sample: dict[str, int] | None, rows: int = ROWS) -> None:
        """Record a batch in a slot: the layers over `rows` rows of a prompt, and what follows them.

        `rows` is how many rows the batch is launched for, ROWS for a chunk of a prompt or 1 for
        a token. A batch is run once as it is recorded, so one for a token is launched for a row
        and no more whatever the parameters say: its matrix kernel computes the first row alone,
        and a second row of it would write what was never computed into the cache.
        """
        s = self.shape
        d = self.device
        d.begin(slot)
        embedding = self._tensors["embed_tokens.weight"]
        if embedding.pages is not None:
            # the rows the tokens name are read from the embedding's pages
            pages = embedding.pages
            d.dispatch(
                "embed_pages",
                (self.params, self.tokens, pages.coords, self.x, None, None, pages.levels),
                {"hidden": s.hidden, "rows": int(embedding.data.shape[0]), **pages.table()},
                x=rows,
            )
        else:
            d.dispatch("embed", (self.params, self.tokens, embedding.binding(), self.x), {"hidden": s.hidden}, x=rows)
        if s.glm5 is not None:
            # a residual in several streams begins with the embedding's row in each of them
            d.dispatch("hc_spread", (self.params, self.x, self.streams), {"hidden": s.hidden, "count": s.streams}, x=(s.hidden + 63) // 64, y=rows)
        kernel = "linear16" if wide else "linear"
        for layer in range(s.layers):
            self._layer(layer, kernel, rows)
        if head:
            if s.glm5 is not None:
                # and ends in the mean of its streams
                d.dispatch("hc_head", (self.params, self.streams, self.x), {"hidden": s.hidden, "count": s.streams}, x=(s.hidden + 63) // 64, y=rows)
            self._norm(self._norm_name, self.x, self.normed, rows=rows)
            self._linear(kernel, self.normed, "lm_head.weight", self._logits, inputs=s.hidden, outputs=s.vocab, bias=self._bias("lm_head.bias"))
        if sample is not None:
            d.dispatch("sample", (self.params, self._logits, self.tokens), sample)
        d.submit()

    def _record_decode(self, temperature: float, top_k: int, seed: int) -> None:
        """The decoder step, with how it chooses its token: recorded again when that changes."""
        settings = (float(temperature), int(top_k), int(seed) % 2**32)
        if self._sample == settings:
            return
        self._sample = settings
        self._decode = dict(
            wide=False,
            head=True,
            sample={
                "vocab": self.shape.vocab,
                "temperature_bits": float_bits(np.float32(settings[0])),
                "top_k": settings[1] % 2**32,
                "seed": settings[2],
            },
            rows=1,
        )
        if self._staged is None:
            self._record(DECODE, **self._decode)

    # Running

    def _run(self, slot: int, *, wide: bool, head: bool, sample: dict[str, int] | None, rows: int) -> None:
        """Run a batch: the one recorded in `slot`, where the residency records once; or, under
        ``stream``, recorded again as it runs, since the experts a step reads are those its rows
        choose as it goes."""
        if self._staged is None:
            self.device.replay(slot)
        else:
            self._record(slot, wide=wide, head=head, sample=sample, rows=rows)

    def reset(self) -> None:
        """Before a prompt: position 0, no rows, the step counter the sampler is seeded by, and
        nothing held in what a linear-attention layer keeps, where the cache needs no clearing:
        its positions say what was never written."""
        self.params.write(np.zeros(8, np.uint32))
        for held in (self.conv_state, self.delta_state):
            if held is not None:
                held.write(np.zeros(held.size // 4, np.float32))
        for block in getattr(self, "_attention", ()):
            if block is not None:
                block.reset()

    def _place(self, position: int, chunk: Sequence[int], length: int) -> None:
        """Put a chunk of a prompt of `length` tokens before the batch: its first position, its
        rows, and the prompt's length, which a LongRoPE table is chosen by."""
        self.params.write(np.array([position, len(chunk), length, 0, 0], np.uint32))
        self.tokens.write(np.array(list(chunk) + [0] * (ROWS - len(chunk)), np.uint32))

    def _prompt(self, token_ids: Iterable[int]) -> list[int]:
        tokens = [int(t) for t in token_ids]
        if not tokens:
            raise ValueError("a prompt has at least one token")
        if any(t < 0 or t >= self.shape.vocab for t in tokens):
            raise ValueError(f"the model has tokens 0 to {self.shape.vocab - 1}")
        if len(tokens) > self.max_positions:
            raise ValueError(f"a prompt of {len(tokens)} tokens does not fit the cache of {self.max_positions} positions")
        return tokens

    def logits(self, token_ids: Iterable[int]) -> np.ndarray:
        """The logits of a prompt, a row a token: ``[len(token_ids), vocab]`` of float32."""
        tokens = self._prompt(token_ids)
        self.reset()
        rows = []
        for at in range(0, len(tokens), ROWS):
            chunk = tokens[at : at + ROWS]
            self._place(at, chunk, len(tokens))
            self._run(SCORE, wide=True, head=True, sample=None, rows=ROWS)
            rows.append(self._logits.read(np.empty((len(chunk), self.shape.vocab), np.float32)))
        return rows[0] if len(rows) == 1 else np.concatenate(rows)

    def generate(
        self,
        token_ids: Iterable[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        seed: int = 0,
        stop: Iterable[int] = (),
    ) -> list[int]:
        """Generate from a prompt of tokens: the prompt and what followed it.

        A temperature of 0 takes the most likely token every step. Above it the token is sampled
        from the `top_k` most likely (all of them when 0), under softmax(logits / temperature),
        from a draw a `seed` replays exactly. Generation ends at `max_new_tokens`, at a token in
        `stop`, or when the cache runs out of positions.
        """
        tokens = self._prompt(token_ids)
        if int(max_new_tokens) < 1:
            raise ValueError(f"{max_new_tokens} new tokens is none")
        room = self.max_positions - len(tokens) + 1
        self.reset()
        # the step is recorded before anything is in the cache: recording it runs it once
        self._record_decode(temperature, top_k, seed)
        # all of the prompt but its last token, a chunk at a time: the decode step takes that one
        at = 0
        for chunk in prompt_chunks(tokens):
            self._place(at, chunk, len(tokens))
            self._run(PREFILL, wide=True, head=False, sample=None, rows=ROWS)
            at += len(chunk)
        self._place(len(tokens) - 1, tokens[-1:], len(tokens))
        stopping = {int(t) for t in stop}
        one = np.empty(1, np.uint32)
        for _ in range(min(int(max_new_tokens), room)):
            self._run(DECODE, **self._decode)
            token = int(self.tokens.read(one)[0])
            tokens.append(token)
            if token in stopping:
                break
        return tokens

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """`generate` on text, with the archive's own tokenizer; returns what followed the prompt."""
        tokenizer = self.tokenizer()
        ids = tokenizer(prompt)["input_ids"]
        return tokenizer.decode(self.generate(ids, **kwargs)[len(ids) :], skip_special_tokens=True)

    def tokenizer(self):
        """The tokenizer the archive carries, as transformers reads it. Transformers is not a
        dependency of waeq: it has to be installed apart."""
        if self._tokenizer is None:
            files = self.reader.manifest.tokenizer_files
            if not files:
                raise RuntimeError(f"{self.reader.path} carries no tokenizer files")
            from transformers import AutoTokenizer

            self._tokenizer_dir = Path(tempfile.mkdtemp(prefix="waeq_shader_tok_"))
            extract_tokenizer_files(files, self._tokenizer_dir)
            self._tokenizer = AutoTokenizer.from_pretrained(str(self._tokenizer_dir))
        return self._tokenizer

    @property
    def weights_bytes(self) -> int:
        """The bytes the device holds apart from the archive: the float16 of the tensors it
        expanded, and under ``pages`` the levels of the rest, a page's `2**bits` in float16."""
        held = sum(t.resident.size for t in {id(t): t for t in self._tensors.values()}.values() if isinstance(t.resident, Buffer))
        levels = {
            id(t.pages.levels): t.pages.levels
            for t in self._tensors.values()
            if t.pages is not None and isinstance(t.pages.levels, Buffer)
        }
        experts = [p for p in self._expert_pages if p is not None]
        held += (
            sum(buffer.size for buffer in levels.values())
            + sum(gate_up.size + down.size for gate_up, down in (w for w in self._expert_weights if w is not None))
            + sum(p.levels.size + sum(t.size for t in p.tables.values()) for p in experts)
        )
        if self._staged is not None:
            held += self._staging.size + sum(t.size for t in self._staged.tables.values())
            held += sum(sum(t.size for t in block.tables.values()) for block in self._kept_staged.values())
        return held

    def close(self) -> None:
        if self._stream_pool is not None:
            self._stream_pool.shutdown(wait=True)
            self._stream_pool = None
        self.reader.close()
        device, self._own_device = self.device if self._own_device else None, False
        if device is not None:
            device.close()
        if self._tokenizer_dir is not None:
            shutil.rmtree(self._tokenizer_dir, ignore_errors=True)
            self._tokenizer_dir = None

    def __enter__(self) -> ShaderCausalLM:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        s = self.shape
        return (
            f"ShaderCausalLM({s.layers} layers, hidden {s.hidden}, {s.vocab} tokens, "
            f"{self.device.name!r}, {self.residency})"
        )

    @classmethod
    def from_waeq(
        cls,
        path: str | PathLike[str],
        *,
        device: Device | int | str | None = None,
        residency: str = "weights",
        max_positions: int | None = None,
        verify_checksum: bool = False,
        kept: int = 0,
    ) -> ShaderCausalLM:
        """Load an archive onto a device: one given, one by index or name, or the best there is.

        A ``Device`` given is the caller's to close. One opened here goes with the model, and the
        device closes when the model does.
        """
        reader = WaeqReader(path)
        try:
            if verify_checksum and not reader.verify_checksum():
                raise ValueError(f"SHA-256 checksum verification failed for {path}")
            own = not isinstance(device, Device)
            opened = open_device(device) if own else device
            try:
                model = cls(reader, opened, residency=residency, max_positions=max_positions, kept=kept)
            except BaseException:
                if own:
                    opened.close()
                raise
            model._own_device = own
            return model
        except BaseException:
            reader.close()
            raise
