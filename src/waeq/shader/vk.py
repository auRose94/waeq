"""The shaders' compute host: ``shader/host/waeq_vk.c`` through ctypes.

One ``Device`` is one Vulkan device. It makes buffers, builds the SPIR-V of ``shader/glsl`` into
pipelines and runs batches of dispatches. Every signature is declared in ``library``: ctypes
passes an argument it has not been told about as a 32-bit integer, which truncates the handle
of the device and crashes inside the library.
"""
from __future__ import annotations

import ctypes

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
        lib.wq_submit_later.argtypes = [c.c_void_p]
        lib.wq_submit_later.restype = c.c_int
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
        not run before it. Any batch recorded in that slot before is dropped, what it queued on
        the device waited for first. A batch being recorded in another slot refuses it; the slot
        that is recording may be begun again, which drops what was recorded of it and not
        submitted."""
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
        """One dispatch of the batch: ``buffers[i]`` (a Buffer, None or (Buffer, offset)) goes to
        binding i, and ``push`` is the shader's push constants, packed already or by name.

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
            if binding is not None:
                ids[i] = binding.id
                offsets[i] = offset
        raw = pipeline.pack(**push) if isinstance(push, dict) else bytes(push or b"")
        if len(raw) != pipeline.push_bytes:
            raise HostError(f"{pipeline.name} takes {pipeline.push_bytes} bytes of push constants, not {len(raw)}")
        record = library().wq_dispatch if not independent else library().wq_dispatch_independent
        _checked(record(self._handle, pipeline.id, ids, offsets, raw, len(raw), x, y, z), f"dispatch of {pipeline.name}")

    def submit(self, wait: bool = True) -> None:
        """End the batch, run it and wait for it. It stays recorded in its slot for ``replay``.

        With ``wait=False`` the stretch recorded since the last submit is only queued, and the
        host goes on: the device runs it while the next stretch of the same slot is recorded,
        the stretches running in the order they were queued, one reading what the one before it
        wrote. The device's idle hour is the host's to spend; a want of it is a submit that
        waits, or a read or a write, which waits for everything queued, or a ``begin``, which
        waits for its slot's own, or a ``replay``, which runs the slot's stretches in order and
        waits."""
        if wait:
            _checked(library().wq_submit(self._handle), "submit")
        else:
            _checked(library().wq_submit_later(self._handle), "submit")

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
