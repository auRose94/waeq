"""Pluggable equation codec registry for Weights-as-Equations."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

from waeq.codecs.chebyshev import decode_chebyshev, encode_chebyshev
from waeq.codecs.dct import decode_dct, encode_dct
from waeq.codecs.dct_block import decode_dct_block, encode_dct_block
from waeq.codecs.entropy_levels import decode_entropy_levels, encode_entropy_levels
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
    "entropy_levels": (encode_entropy_levels, decode_entropy_levels),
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


def encode_tensor(
    name: str,
    tensor: torch.Tensor,
    config: CodecConfig,
    **encoder_kwargs: Any,
) -> EncodedBlob:
    """Dispatch single-tensor encoding to the registered codec.

    `encoder_kwargs` are passed to the page codec; today that is `indices` (level indices
    chosen by error compensation) and `column_weights` (importance of each input channel).
    """
    codec_name = config.codec
    if codec_name == "hybrid":
        codec_name = config.hybrid_sub_codec
    elif codec_name in ("layer_chebyshev", "layer_spline"):
        codec_name = "passthrough"
    if codec_name not in TENSOR_CODECS:
        raise ValueError(f"Unknown tensor codec: {codec_name!r}. Available: {list(TENSOR_CODECS)}")
    encoder, _ = TENSOR_CODECS[codec_name]
    if encoder_kwargs and codec_name not in ("quantile_curve", "spline_quantile"):
        raise ValueError(f"{codec_name} cannot take level indices or column weights")
    return encoder(name, tensor, config, **encoder_kwargs)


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
    sub_kwargs: Callable[[int], dict[str, Any]] | None = None,
    sub_configs: Sequence[CodecConfig] | None = None,
    executor: "ThreadPoolExecutor | None" = None,
) -> EncodedBlob:
    """Dispatch cross-layer trajectory encoding to the registered trajectory codec.

    `sub_kwargs(k)` returns extra keyword arguments for the page codec of basis tensor k
    (level indices from error compensation) and `sub_configs[k]` its configuration (mixed
    precision); only the identity spline hybrid supports them. `executor` is the worker
    pool of the page codecs.
    """
    if config.codec not in TRAJECTORY_CODECS:
        raise ValueError(
            f"Unknown trajectory codec: {config.codec!r}. Available: {list(TRAJECTORY_CODECS)}"
        )
    encoder = TRAJECTORY_CODECS[config.codec]
    if config.codec != "hybrid":
        if sub_kwargs is not None or sub_configs is not None or executor is not None:
            raise ValueError(f"{config.codec} has no page codec to compensate")
        return encoder(group_name, tensors, config, layer_indices=layer_indices)
    return encoder(group_name, tensors, config, layer_indices=layer_indices, sub_kwargs=sub_kwargs,
                   sub_configs=sub_configs, executor=executor)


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
