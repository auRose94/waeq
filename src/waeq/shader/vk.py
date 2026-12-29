"""The shaders' compute host: ``shader/host/waeq_vk.c`` through ctypes.

One ``Device`` is one Vulkan device. It makes buffers, builds the SPIR-V of ``shader/glsl`` into
pipelines and runs batches of dispatches. Every signature is declared in ``library``: ctypes
passes an argument it has not been told about as a 32-bit integer, which truncates the handle
of the device and crashes inside the library.
"""
from __future__ import annotations

import bisect
import ctypes
from collections.abc import Sequence

import numpy as np

from waeq.shader.build import build as _build, library_path, spirv_path
from waeq.shader.spirv import pack, push_constant_bytes, push_constant_layout

BINDINGS = 8


class HostError(RuntimeError):
    """A call into the host was refused; the message says which and why."""


_library = None


def library() -> ctypes.CDLL:
    """The compiled host, built first when it is missing or stale."""
    global _library
    if _library is None:
        _build()
        lib = ctypes.CDLL(str(library_path()))
        c = ctypes
        lib.wq_devices.argtypes = [c.c_char_p, c.c_size_t]
        lib.wq_devices.restype = c.c_int
        lib.wq_create.argtypes = [c.c_int]
        lib.wq_create.restype = c.c_void_p
        lib.wq_destroy.argtypes = [c.c_void_p]
        lib.wq_destroy.restype = None
        lib.wq_error.argtypes = []
        lib.wq_error.restype = c.c_char_p
        lib.wq_info.argtypes = [
            c.c_void_p,
            c.c_char_p,
            c.c_size_t,
            c.POINTER(c.c_int),
            c.POINTER(c.c_uint64),
            c.POINTER(c.c_uint64),
        ]
        lib.wq_info.restype = c.c_int
        lib.wq_buffer.argtypes = [c.c_void_p, c.c_uint64, c.c_int]
        lib.wq_buffer.restype = c.c_uint32
        lib.wq_free.argtypes = [c.c_void_p, c.c_uint32]
        lib.wq_free.restype = None
        lib.wq_size.argtypes = [c.c_void_p, c.c_uint32]
        lib.wq_size.restype = c.c_uint64
        lib.wq_map.argtypes = [c.c_void_p, c.c_uint32]
        lib.wq_map.restype = c.c_void_p
        lib.wq_flush.argtypes = [c.c_void_p, c.c_uint32, c.c_uint64, c.c_uint64]
        lib.wq_flush.restype = c.c_int
        lib.wq_write.argtypes = [c.c_void_p, c.c_uint32, c.c_uint64, c.c_void_p, c.c_uint64]
        lib.wq_write.restype = c.c_int
        lib.wq_read.argtypes = [c.c_void_p, c.c_uint32, c.c_uint64, c.c_void_p, c.c_uint64]
        lib.wq_read.restype = c.c_int
        lib.wq_pipeline.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint32]
        lib.wq_pipeline.restype = c.c_uint32
        lib.wq_begin.argtypes = [c.c_void_p, c.c_int]
        lib.wq_begin.restype = c.c_int
        lib.wq_dispatch.argtypes = [
            c.c_void_p,
            c.c_uint32,
            c.POINTER(c.c_uint32),
            c.POINTER(c.c_uint64),
            c.c_void_p,
            c.c_uint32,
            c.c_uint32,
            c.c_uint32,
            c.c_uint32,
        ]
        lib.wq_dispatch.restype = c.c_int
        lib.wq_dispatch_independent.argtypes = list(lib.wq_dispatch.argtypes)
        lib.wq_dispatch_independent.restype = c.c_int
        lib.wq_submit.argtypes = [c.c_void_p]
        lib.wq_submit.restype = c.c_int
        lib.wq_replay.argtypes = [c.c_void_p, c.c_int]
        lib.wq_replay.restype = c.c_int
        lib.wq_batch_length.argtypes = [c.c_void_p, c.c_int]
        lib.wq_batch_length.restype = c.c_uint32
        _library = lib
    return _library


def devices() -> list[tuple[int, str, str]]:
    """The devices a ``Device`` can open: (index, name, kind), hardware first."""
    lib = library()
    names = ctypes.create_string_buffer(8192)
    if not lib.wq_devices(names, len(names)):
        raise HostError(lib.wq_error().decode())
    rows = [line.split("\t") for line in names.value.decode().splitlines() if line]
    return [(int(row[0]), row[1], row[2]) for row in rows]


def _checked(ok, what: str) -> None:
    if not ok:
        raise HostError(f"{what}: {library().wq_error().decode()}")


def _live(buffer: "Buffer"):
    """The host call that frees a buffer, made only while its device is open and the buffer alive.

    Python may drop a buffer after its device, or while shutting the interpreter down, and a
    call into a closed device would crash rather than fail.
    """
    try:
        lib, device = _library, buffer._device
        if lib is not None and buffer.id and device is not None and device._handle:
            lib.wq_free(device._handle, buffer.id)
            buffer.id = 0
    except Exception:  # noqa: BLE001 - nothing can be done with it at interpreter shutdown
        pass


class Buffer:
    """A device buffer. Its bytes move with ``write`` and ``read``: nothing in Python sees the
    GPU's memory in place, so a buffer in device memory and one the host maps read alike."""

    def __init__(self, device: "Device", size: int, device_local: bool) -> None:
        self._device = device
        self.size = int(size)
        self.id = library().wq_buffer(device._handle, self.size, int(device_local))
        _checked(self.id, f"a buffer of {size} bytes")
        self.mapped = bool(library().wq_map(device._handle, self.id))

    def __repr__(self) -> str:
        return f"Buffer({self.size} bytes, {'mapped' if self.mapped else 'device memory'})"

    def write(self, data, offset: int = 0) -> None:
        """Copy ``data``, bytes or a contiguous NumPy array, into the buffer at ``offset``."""
        if isinstance(data, bytes):
            pointer, size = data, len(data)
        else:
            array = np.ascontiguousarray(data)
            pointer, size = array.ctypes.data, array.nbytes
        _checked(library().wq_write(self._device._handle, self.id, offset, pointer, size), f"a write at byte {offset}")

    def read(self, out, offset: int = 0):
        """Read into the NumPy array ``out`` from ``offset``; returns ``out``."""
        out = np.ascontiguousarray(out)
        _checked(
            library().wq_read(self._device._handle, self.id, offset, out.ctypes.data, out.nbytes),
            f"a read at byte {offset}",
        )
        return out

    def view(self, offset: int = 0, size: int | None = None) -> memoryview | None:
        """`size` bytes of the buffer's mapping from `offset`, writable: where the host may put bytes
        itself, a file's among them, before ``flush`` makes them the device's. None for a buffer in
        device memory, which the host reaches only through ``write``."""
        size = self.size - offset if size is None else int(size)
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError(f"bytes {offset} to {offset + size} lie outside a buffer of {self.size} bytes")
        pointer = library().wq_map(self._device._handle, self.id)
        if not pointer:
            return None
        return memoryview((ctypes.c_char * size).from_address(pointer + offset)).cast("B")

    def flush(self, offset: int = 0, size: int | None = None) -> None:
        """Make what was written through ``view`` from `offset`, `size` bytes of it, the device's."""
        size = self.size - offset if size is None else int(size)
        _checked(library().wq_flush(self._device._handle, self.id, offset, size), f"a flush at byte {offset}")

    def close(self) -> None:
        _live(self)

    def __del__(self) -> None:
        _live(self)


class Pieces:
    """The bytes of one buffer in as many buffers as a device makes of them.

    A device may make no buffer past a size, and say so only by refusing one: the Radeon 8060S's
    Windows driver makes none of 4 GiB, where under RADV it makes them. What would be one buffer
    is then held in pieces, a span of ``spans`` a buffer: its byte among all of them, and the
    bytes it takes. The spans are cut where nothing a kernel binds lies across two, so what is
    bound is bound by its byte among all of them as a ``Buffer`` is by its byte in it, and read,
    written, viewed and flushed the same.
    """

    def __init__(self, device: "Device", spans: Sequence[tuple[int, int]]) -> None:
        if not spans:
            raise ValueError("a buffer in pieces has at least one piece")
        self.buffers = [device.buffer(size) for _, size in spans]
        self.starts = [start for start, _ in spans]
        self.size = spans[-1][0] + spans[-1][1]

    def __repr__(self) -> str:
        return f"Pieces({self.size} bytes in {len(self.buffers)})"

    def at(self, offset: int) -> tuple[Buffer, int]:
        """The piece the byte `offset` lies in, and its byte there."""
        piece = bisect.bisect_right(self.starts, offset) - 1
        if not 0 <= piece < len(self.buffers):
            raise ValueError(f"byte {offset} lies outside a buffer of {self.size} bytes in pieces")
        return self.buffers[piece], offset - self.starts[piece]

    def _whole(self, offset: int, size: int) -> tuple[Buffer, int]:
        """The piece the bytes `offset` to `offset + size` lie in whole, and their byte in it."""
        buffer, at = self.at(offset)
        if size < 0 or at + size > buffer.size:
            raise ValueError(f"bytes {offset} to {offset + size} do not lie whole in one piece of a buffer of {self.size} bytes")
        return buffer, at

    def write(self, data, offset: int = 0) -> None:
        """Copy ``data``, bytes or a contiguous NumPy array, into the bytes from `offset`, a piece at a time."""
        data = memoryview(data) if isinstance(data, bytes) else memoryview(np.ascontiguousarray(data)).cast("B")
        if offset < 0 or offset + len(data) > self.size:
            raise ValueError(f"bytes {offset} to {offset + len(data)} lie outside a buffer of {self.size} bytes")
        for buffer, start in zip(self.buffers, self.starts):
            first, last = max(start, offset), min(start + buffer.size, offset + len(data))
            if first < last:
                buffer.write(data[first - offset : last - offset], first - start)

    def read(self, out, offset: int = 0):
        """Read into the NumPy array ``out`` from `offset`, which lies with the whole of it in one piece; returns ``out``."""
        out = np.ascontiguousarray(out)
        buffer, at = self._whole(offset, out.nbytes)
        buffer.read(out, at)
        return out

    def view(self, offset: int = 0, size: int | None = None) -> memoryview | None:
        """As ``Buffer.view`` of the piece the bytes lie whole in; the size is the piece's rest where None."""
        buffer, at = self.at(offset)
        return buffer.view(at, None if size is None else size)

    def flush(self, offset: int = 0, size: int | None = None) -> None:
        """Make what was written through ``view`` from `offset`, `size` bytes of it or to the end, the device's."""
        end = self.size if size is None else offset + size
        for buffer, start in zip(self.buffers, self.starts):
            first, last = max(start, offset), min(start + buffer.size, end)
            if first < last:
                buffer.flush(first - start, last - first)

    def close(self) -> None:
        for buffer in self.buffers:
            buffer.close()


class Pipeline:
    """One compiled shader, and the push constants its dispatches take, by name."""

    def __init__(self, device: "Device", name: str) -> None:
        self.name = name
        spirv = spirv_path(name).read_bytes()
        self.push_layout: dict[str, int] = push_constant_layout(spirv)
        self.push_bytes = push_constant_bytes(spirv)
        self.id = library().wq_pipeline(device._handle, spirv, len(spirv), self.push_bytes)
        _checked(self.id, f"the shader {name}")

    def __repr__(self) -> str:
        return f"Pipeline({self.name!r})"

    def pack(self, **values: int) -> bytes:
        """The push constants of one dispatch, one value for each member the shader reads."""
        return pack(self.push_layout, values)


class Device:
    """A Vulkan device: buffers, pipelines and batches. As a context manager it closes on exit."""

    def __init__(self, index: int = -1) -> None:
        lib = library()
        self._handle = lib.wq_create(index)
        self._closed = False
        if not self._handle:
            raise HostError(lib.wq_error().decode())
        name = ctypes.create_string_buffer(256)
        kind, shared, reach = ctypes.c_int(), ctypes.c_uint64(), ctypes.c_uint64()
        lib.wq_info(self._handle, name, len(name), ctypes.byref(kind), ctypes.byref(shared), ctypes.byref(reach))
        self.name: str = name.value.decode()
        self.kind: int = kind.value
        self.max_shared_memory: int = shared.value
        self.max_storage_range: int = reach.value
        self._pipelines: dict[str, Pipeline] = {}

    def __repr__(self) -> str:
        return f"Device({self.name!r})"

    def close(self) -> None:
        handle, self._handle = getattr(self, "_handle", None), None
        if _library is not None and handle:
            _library.wq_destroy(handle)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - nothing can be done with it at interpreter shutdown
            pass

    def __enter__(self) -> "Device":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def is_software(self) -> bool:
        """A device that is a CPU running the shaders in software, as the CI's is."""
        return self.kind == 0

    def buffer(self, size: int, *, device_local: bool = False) -> Buffer:
        return Buffer(self, size, device_local)

    def pipeline(self, name: str) -> Pipeline:
        if name not in self._pipelines:
            self._pipelines[name] = Pipeline(self, name)
        return self._pipelines[name]

    def begin(self, slot: int = 0) -> None:
        """Start a batch in slot ``slot`` (0 to 7): dispatches are recorded until ``submit`` and
        not run before it. Any batch recorded in that slot before is dropped."""
        _checked(library().wq_begin(self._handle, slot), "begin")

    def dispatch(
        self,
        pipeline: str | Pipeline,
        buffers=(),
        push=None,
        *,
        x: int = 1,
        y: int = 1,
        z: int = 1,
        independent: bool = False,
    ) -> None:
        """One dispatch of the batch: ``buffers[i]`` (a Buffer, a Pieces, None, or either bound from
        its byte as (buffer, offset)) goes to binding i, and ``push`` is the shader's push
        constants, packed already or by name. A Pieces is bound by its byte among all of them: the
        piece it lies in, from there to the piece's end.

        A dispatch is ordered after the one before it, so it reads what that wrote. One that
        needs nothing the dispatches before it wrote goes with ``independent``: it is left to run
        alongside them, and the next ordinary dispatch waits for all of them.
        """
        pipeline = self.pipeline(pipeline) if isinstance(pipeline, str) else pipeline
        ids = (ctypes.c_uint32 * BINDINGS)()
        offsets = (ctypes.c_uint64 * BINDINGS)()
        for i, binding in enumerate(buffers):
            offset = 0
            if isinstance(binding, tuple):
                binding, offset = binding
            if isinstance(binding, Pieces):
                binding, offset = binding.at(offset)
            if binding is not None:
                ids[i] = binding.id
                offsets[i] = offset
        raw = pipeline.pack(**push) if isinstance(push, dict) else bytes(push or b"")
        if len(raw) != pipeline.push_bytes:
            raise HostError(f"{pipeline.name} takes {pipeline.push_bytes} bytes of push constants, not {len(raw)}")
        record = library().wq_dispatch if not independent else library().wq_dispatch_independent
        _checked(record(self._handle, pipeline.id, ids, offsets, raw, len(raw), x, y, z), f"dispatch of {pipeline.name}")

    def submit(self) -> None:
        """End the batch, run it and wait for it. It stays recorded in its slot for ``replay``."""
        _checked(library().wq_submit(self._handle), "submit")

    def replay(self, slot: int = 0) -> None:
        """Run the batch recorded in ``slot`` again, as it was recorded, and wait for it."""
        _checked(library().wq_replay(self._handle, slot), "replay")

    @property
    def batch_length(self) -> int:
        """How many dispatches the batch in slot 0 holds."""
        return self.batch_length_in(0)

    def batch_length_in(self, slot: int) -> int:
        """How many dispatches the batch recorded in ``slot`` holds."""
        return int(library().wq_batch_length(self._handle, slot))


def open_device(device: int | str | None = None) -> Device:
    """Open a device: by index, by a part of its name, or the best one there is.

    WQ_VK_DEVICE in the environment is honoured by the host itself and overrides all three.
    """
    if device is None:
        return Device(-1)
    if isinstance(device, int):
        return Device(device)
    for index, name, _kind in devices():
        if device.lower() in name.lower():
            return Device(index)
    raise HostError(f"no device is named like {device!r}: " + ", ".join(name for _, name, _ in devices()))
