"""Lossless FP16 passthrough codec (for 1D norms, biases, or optional embeddings)."""
from __future__ import annotations

import torch

from waeq.codecs.base import array_to_bytes, bytes_to_tensor, make_blob, torch_dtype_name
from waeq.types import CodecConfig, EncodedBlob


def encode_passthrough(name: str, tensor: torch.Tensor, config: CodecConfig | None = None) -> EncodedBlob:
    """Store tensor directly in float16 without lossy compression."""
    orig_dtype = torch_dtype_name(tensor.dtype)
    data = array_to_bytes(tensor.detach().float(), "float16")
    return make_blob(
        name=name,
        codec="passthrough",
        shape=tuple(tensor.shape),
        orig_dtype=orig_dtype,
        meta={},
        arrays={"weights": data},
    )


def decode_passthrough(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Restore passthrough tensor onto target device and dtype."""
    t = bytes_to_tensor(
        blob.arrays["weights"],
        blob.array_shapes["weights"],
        blob.array_dtypes["weights"],
        device=device,
    )
    return t.to(dtype)
