"""What a shader declares, read from its SPIR-V.

Python packs a dispatch's push constants, and a field in the wrong place would be read as
another one without a word of complaint. The names and offsets of the push block are in the
compiled shader, so they are read from there: a dispatch is packed by name against the block
the shader really has. A shader drops the members it never reads, which is why the layout is
not written down anywhere else: what the SPIR-V holds is what the shader reads, and nothing
more can be passed to it.
"""
from __future__ import annotations

import struct

_MAGIC = 0x07230203

OP_NAME = 5
OP_MEMBER_NAME = 6
OP_TYPE_INT = 21
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_VARIABLE = 59
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72

_BLOCK = 2
_OFFSET = 35
_PUSH_CONSTANT = 9
_MODELS = {0: "vertex", 4: "fragment", 5: "compute"}


def _string(words) -> str:
    """A literal string of SPIR-V: whole 32-bit words, read a byte at a time up to a zero.

    A word may end exactly at the string's last letter with no zero in it, so the end is a zero
    byte and nothing else.
    """
    out = bytearray()
    for word in words:
        for _ in range(4):
            byte = word & 0xFF
            word >>= 8
            if not byte:
                return out.decode()
            out.append(byte)
    return out.decode()


def _instructions(spirv: bytes):
    """Every instruction of a module: its opcode and the words after it."""
    if len(spirv) % 4 or len(spirv) < 20:
        raise ValueError("SPIR-V is a header of five words and then whole 32-bit words")
    words = struct.unpack(f"<{len(spirv) // 4}I", spirv)
    if words[0] != _MAGIC:
        raise ValueError("not SPIR-V: the magic number is missing")
    at = 5
    while at < len(words):
        count, opcode = words[at] >> 16, words[at] & 0xFFFF
        if count == 0 or at + count > len(words):
            raise ValueError(f"an instruction at word {at} runs past the end of the module")
        yield opcode, words[at + 1 : at + count]
        at += count


def entry_point(spirv: bytes) -> tuple[str, str]:
    """The shader's execution model and the name of its entry point."""
    for opcode, words in _instructions(spirv):
        if opcode == 15:  # OpEntryPoint: model, the entry point's id, its name, then its interface
            return _MODELS[words[0]], _string(words[2:])
    raise ValueError("SPIR-V without an entry point")


def _blocks(spirv: bytes):
    """Yield every block a variable of the given storage class points to, with its members.

    A member is (name, offset, width in bytes); width is 0 for a member that is not a scalar.
    """
    types: dict[int, tuple] = {}
    names: dict[int, str] = {}
    member_names: dict[tuple[int, int], str] = {}
    blocks: set[int] = set()
    offsets: dict[tuple[int, int], int] = {}
    variables: list[tuple[int, int]] = []  # (pointer type, storage class) of every OpVariable
    for opcode, words in _instructions(spirv):
        if opcode == OP_NAME:
            names[words[0]] = _string(words[1:])
        elif opcode == OP_MEMBER_NAME:
            member_names[(words[0], words[1])] = _string(words[2:])
        elif opcode in (OP_TYPE_INT, OP_TYPE_FLOAT):
            types[words[0]] = ("scalar", words[1] // 8)
        elif opcode == OP_TYPE_VECTOR:
            types[words[0]] = ("vector", 4 * words[2])
        elif opcode == OP_TYPE_STRUCT:
            types[words[0]] = ("struct", tuple(words[1:]))
        elif opcode == OP_TYPE_POINTER:
            types[words[0]] = ("pointer", words[2])
        elif opcode == OP_DECORATE and words[1] == _BLOCK:
            blocks.add(words[0])
        elif opcode == OP_MEMBER_DECORATE and words[2] == _OFFSET:
            offsets[(words[0], words[1])] = words[3]
        elif opcode == OP_VARIABLE:
            variables.append((words[0], words[2]))
    for pointer, storage in variables:
        pointee = types.get(pointer, (None, None))[1]
        if pointee not in blocks or types.get(pointee, (None,))[0] != "struct":
            continue
        members = []
        for index, member in enumerate(types[pointee][1]):
            name = member_names.get((pointee, index), names.get(member, f"member{index}"))
            width = types.get(member, (None, 0))[1]
            members.append((name, offsets.get((pointee, index), 0), width))
        yield storage, members


def push_constant_layout(spirv: bytes) -> dict[str, int]:
    """The push constants a compute shader takes: each member's name and its byte offset.

    Every member must be a 32-bit scalar, an int, a uint or a float, which is what `struct`
    packs one format character. Nothing is yielded for a shader that takes none.
    """
    layout: dict[str, int] = {}
    for storage, members in _blocks(spirv):
        if storage != _PUSH_CONSTANT:
            continue
        for name, offset, width in members:
            if width != 4:
                raise ValueError(f"push constant {name!r} is {width or 'not a'} byte scalar: it must be one of 32 bits")
            layout[name] = offset
    return layout


def push_constant_bytes(spirv: bytes) -> int:
    """How many bytes of push constants the compute shader takes; 0 when it takes none."""
    return max((offset + 4 for offset in push_constant_layout(spirv).values()), default=0)


def pack(layout: dict[str, int], values: dict[str, int]) -> bytes:
    """The push constants of one dispatch, each value in the place the shader's block gives it.

    Every member of the block must be given and nothing else may be: a value for a member the
    shader does not have would be dropped on the floor, and a member left without one would be
    read as whatever the block held before. A float member is given as its bits.
    """
    if set(layout) != set(values):
        raise ValueError(f"the shader takes the push constants {sorted(layout)} and was given {sorted(values)}")
    raw = bytearray(max((offset + 4 for offset in layout.values()), default=0))
    for name, offset in layout.items():
        struct.pack_into("<I", raw, offset, int(values[name]) & 0xFFFFFFFF)
    return bytes(raw)


def float_bits(value: float) -> int:
    """A float32 as the bits a float member of the push constants takes."""
    return struct.unpack("<I", struct.pack("<f", value))[0]
