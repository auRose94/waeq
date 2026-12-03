"""Pluggable equation codec registry for Weights-as-Equations."""
from __future__ import annotations

from collections.abc import Callable

import torch

from waeq.codecs.chebyshev import decode_chebyshev, encode_chebyshev
from waeq.codecs.dct import decode_dct, encode_dct
from waeq.codecs.dct_block import decode_dct_block, encode_dct_block
from waeq.codecs.layer_trajectory import (
    calibrate_trajectory_x_spots,
    decode_trajectory_all,
    decode_trajectory_at,
    encode_hybrid_trajectory,
    encode_layer_chebyshev,
    encode_layer_spline,
)
from waeq.codecs.passthrough import decode_passthrough, encode_passthrough
from waeq.codecs.quantile_curve import decode_quantile_curve, encode_quantile_curve
from waeq.codecs.spline import decode_spline, encode_spline
from waeq.codecs.spline_quantile import decode_spline_quantile, encode_spline_quantile
from waeq.types import CodecConfig, EncodedBlob

TensorEncoder = Callable[[str, torch.Tensor, CodecConfig], EncodedBlob]
TensorDecoder = Callable[[EncodedBlob, torch.device | str, torch.dtype], torch.Tensor]
TrajectoryEncoder = Callable[..., EncodedBlob]

TENSOR_CODECS: dict[str, tuple[TensorEncoder, TensorDecoder]] = {
    "passthrough": (encode_passthrough, decode_passthrough),
    "chebyshev": (encode_chebyshev, decode_chebyshev),
    "spline": (encode_spline, decode_spline),
    "dct": (encode_dct, decode_dct),
    "quantile_curve": (encode_quantile_curve, decode_quantile_curve),
    "spline_quantile": (encode_spline_quantile, decode_spline_quantile),
    "dct_block": (encode_dct_block, decode_dct_block),
}

TRAJECTORY_CODECS: dict[str, TrajectoryEncoder] = {
    "layer_chebyshev": encode_layer_chebyshev,
    "layer_spline": encode_layer_spline,
    "hybrid": encode_hybrid_trajectory,
}

ALL_CODECS: tuple[str, ...] = tuple(TENSOR_CODECS.keys()) + tuple(TRAJECTORY_CODECS.keys())


def is_trajectory_codec(codec_name: str) -> bool:
    """Return True if codec operates across a stack of layer tensors W(x)."""
    return codec_name in TRAJECTORY_CODECS


def encode_tensor(name: str, tensor: torch.Tensor, config: CodecConfig) -> EncodedBlob:
    """Dispatch single-tensor encoding to the registered codec."""
    codec_name = config.codec
    if codec_name == "hybrid":
        codec_name = config.hybrid_sub_codec
    elif codec_name in ("layer_chebyshev", "layer_spline"):
        codec_name = "passthrough"
    if codec_name not in TENSOR_CODECS:
        raise ValueError(f"Unknown tensor codec: {codec_name!r}. Available: {list(TENSOR_CODECS)}")
    encoder, _ = TENSOR_CODECS[codec_name]
    return encoder(name, tensor, config)


def decode_tensor(
    blob: EncodedBlob,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dispatch single-tensor decoding to the registered codec."""
    if blob.codec not in TENSOR_CODECS:
        raise ValueError(f"Unknown tensor codec in blob: {blob.codec!r}")
    _, decoder = TENSOR_CODECS[blob.codec]
    return decoder(blob, device, dtype)


def encode_trajectory(
    group_name: str,
    tensors: list[torch.Tensor],
    config: CodecConfig,
    *,
    layer_indices: list[int] | None = None,
) -> EncodedBlob:
    """Dispatch cross-layer trajectory encoding to the registered trajectory codec."""
    if config.codec not in TRAJECTORY_CODECS:
        raise ValueError(
            f"Unknown trajectory codec: {config.codec!r}. Available: {list(TRAJECTORY_CODECS)}"
        )
    return TRAJECTORY_CODECS[config.codec](group_name, tensors, config, layer_indices=layer_indices)


__all__ = [
    "ALL_CODECS",
    "TENSOR_CODECS",
    "TRAJECTORY_CODECS",
    "calibrate_trajectory_x_spots",
    "decode_tensor",
    "decode_trajectory_all",
    "decode_trajectory_at",
    "encode_tensor",
    "encode_trajectory",
    "is_trajectory_codec",
]
