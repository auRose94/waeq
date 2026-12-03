"""Base utilities and helpers for pure equation codecs."""
from __future__ import annotations

import numpy as np
import torch

from waeq.types import EncodedBlob

_DTYPE_TO_NP: dict[str, np.dtype] = {
    "float16": np.dtype("<f2"),
    "float32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
    "int8": np.dtype("i1"),
    "uint8": np.dtype("u1"),
    "int16": np.dtype("<i2"),
    "uint16": np.dtype("<u2"),
    "int32": np.dtype("<i4"),
    "uint32": np.dtype("<u4"),
}


def torch_dtype_name(dtype: torch.dtype) -> str:
    """Return canonical string name for a torch dtype."""
    mapping = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
        torch.float64: "float64",
    }
    return mapping.get(dtype, str(dtype).replace("torch.", ""))


def parse_torch_dtype(name: str) -> torch.dtype:
    """Parse canonical dtype string back to torch.dtype."""
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported torch dtype name: {name!r}")
    return mapping[name]


def array_to_bytes(arr: np.ndarray | torch.Tensor, dtype_name: str) -> tuple[bytes, tuple[int, ...], str]:
    """Serialize a tensor or ndarray to canonical little-endian bytes."""
    if isinstance(arr, torch.Tensor):
        # numpy has no bfloat16, so convert through float32 (exact for every bf16 value).
        if arr.dtype == torch.bfloat16:
            arr = arr.detach().float()
        np_arr = arr.detach().cpu().numpy()
    else:
        np_arr = np.asarray(arr)
    target_dt = _DTYPE_TO_NP[dtype_name]
    casted = np.ascontiguousarray(np_arr.astype(target_dt, copy=False))
    return casted.tobytes(), tuple(int(s) for s in casted.shape), dtype_name


def bytes_to_tensor(
    data: bytes,
    shape: tuple[int, ...],
    dtype_name: str,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Deserialize canonical little-endian bytes back into a torch Tensor."""
    np_dt = _DTYPE_TO_NP[dtype_name]
    arr = np.frombuffer(data, dtype=np_dt).reshape(shape).copy()
    return torch.from_numpy(arr).to(device)


def pad_to_pages(flat: torch.Tensor, page_size: int) -> tuple[torch.Tensor, int]:
    """Pad a 1D tensor to a multiple of page_size and reshape to (num_pages, page_size).

    Pads with the last element value (edge padding) rather than zero so curve
    endpoints stay smooth and don't create artificial discontinuities.
    """
    n = flat.numel()
    if n == 0:
        return flat.reshape(0, page_size), 0
    g = max(1, min(int(page_size), n))
    rem = n % g
    pad = (g - rem) % g
    if pad > 0:
        tail = flat[-1:].expand(pad)
        padded = torch.cat([flat, tail], dim=0)
    else:
        padded = flat
    return padded.reshape(-1, g), pad


def unpad_from_pages(pages: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    """Flatten pages back to orig_shape, dropping any trailing edge padding."""
    numel = 1
    for d in orig_shape:
        numel *= d
    return pages.reshape(-1)[:numel].reshape(orig_shape)


def indices_to_pages(indices: torch.Tensor, num_pages: int, page_size: int) -> torch.Tensor:
    """Reshape level indices given in tensor order (any shape) to (num_pages, page_size) uint8.

    Indices produced outside the codec (error compensation) cover the tensor's elements in
    row-major order; trailing padding elements are set to level 0.
    """
    flat = indices.detach().reshape(-1).to(torch.uint8)
    total = num_pages * page_size
    if flat.numel() > total:
        raise ValueError(f"got {flat.numel()} indices for {total} page slots")
    if flat.numel() < total:
        flat = torch.cat([flat, torch.zeros(total - flat.numel(), dtype=torch.uint8, device=flat.device)])
    return flat.reshape(num_pages, page_size)


def column_weights_to_pages(column_weights: torch.Tensor, tensor: torch.Tensor, page_size: int) -> torch.Tensor | None:
    """Spread per-input-channel importance (cols,) of a 2D tensor over its pages (P, G)."""
    if column_weights is None or tensor.ndim != 2:
        return None
    cols = int(tensor.shape[1])
    pages, pad = pad_to_pages(tensor.detach().float().reshape(-1), page_size)
    col_of_element = torch.arange(pages.numel(), device=tensor.device) % cols
    return column_weights.to(tensor.device)[col_of_element].reshape(pages.shape).contiguous()


def make_blob(
    *,
    name: str,
    codec: str,
    shape: tuple[int, ...],
    orig_dtype: str,
    meta: dict,
    arrays: dict[str, tuple[bytes, tuple[int, ...], str]],
) -> EncodedBlob:
    """Build an immutable EncodedBlob from serialized array tuples."""
    return EncodedBlob(
        name=name,
        codec=codec,
        shape=tuple(int(d) for d in shape),
        orig_dtype=orig_dtype,
        meta=dict(meta),
        arrays={k: v[0] for k, v in arrays.items()},
        array_shapes={k: v[1] for k, v in arrays.items()},
        array_dtypes={k: v[2] for k, v in arrays.items()},
    )
