"""Rotary position for the shaders, as transformers makes it.

The cosines and sines that turn a layer's queries and keys are a table the host makes once, a
row a position. Transformers has a way of the table for each of several kinds of position
embedding, and keeps the parameters of each kind of layer apart. These functions read the same
parameters from the config an archive keeps, so that the table is the model's own with nothing of
transformers at run time, in Python as in a game engine.

Every function here is pure. ``tests/test_shader_rope.py`` holds each to transformers running the
same config: its frequencies to the bit, and its cosines and sines to the bit.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

# The kinds of rotary position the shaders make a table for. "dynamic" is not among them: its
# frequencies change with the length of the sequence, so no one table is the model's.
KINDS = ("default", "linear", "llama3", "yarn", "longrope")

DEFAULT_THETA = 10_000.0

Config = Mapping[str, Any]

# Gemma 3 and Olmo 3 scale the positions of their full-attention layers alone, and turn their
# sliding layers by a base period of their own: their config classes part the parameters by kind
# of layer where other families keep one dictionary. Gemma 3 keeps the sliding period in the
# config as rope_local_base_freq; these are the periods each family takes where it says none.
LOCAL_THETA = {"gemma3_text": 10_000.0, "olmo3": 500_000.0}
FULL_THETA = {"gemma3_text": 10_000_000.0, "olmo3": 500_000.0}


def _base(config: Config, model: str | None, sliding: bool) -> float:
    if sliding and model in LOCAL_THETA:
        return config.get("rope_local_base_freq") or LOCAL_THETA[model]
    return config.get("rope_theta") or FULL_THETA.get(model, DEFAULT_THETA)


def parameters(config: Config, layer_type: str | None = None) -> dict[str, Any]:
    """What one kind of layer's rotary position is, from the config as an archive keeps it.

    It is what a transformers config keeps as ``rope_parameters`` once it has read the config:
    the old ``rope_scaling`` by its new name, a kind where the key said ``type``, and the base
    period and the length the model was trained on where the kind needs them. A config that
    keeps a dictionary a kind of layer has transformers give the parameters of each kind apart.
    A base period the config does not state is the one transformers gives a family that says
    none: these families all rotate positions.
    """
    model = config.get("model_type")
    stored = config.get("rope_scaling")
    stored = dict(stored) if stored is not None else dict(config.get("rope_parameters") or {})
    types = config.get("layer_types") or config.get("_rope_type_labels")
    if model in LOCAL_THETA:
        stored = {kind: dict(params) for kind, params in (config.get("rope_parameters") or {}).items()}
        stored.setdefault("full_attention", {"rope_type": "default"})
        if config.get("rope_scaling") is not None:
            stored["full_attention"].update(config["rope_scaling"])
        stored.setdefault("sliding_attention", {"rope_type": "default"})
    apart = model in LOCAL_THETA or bool(types and stored and set(stored) <= set(types))
    if apart and layer_type in stored:
        mine = dict(stored[layer_type])
    else:
        mine = stored
    mine.setdefault("rope_type", mine.pop("type", "default"))
    if mine.get("rope_theta") is None:
        mine["rope_theta"] = _base(config, model, apart and layer_type == "sliding_attention")
    if config.get("partial_rotary_factor") is not None:
        mine["partial_rotary_factor"] = config["partial_rotary_factor"]
    if mine["rope_type"] in ("llama3", "yarn", "longrope"):
        # the length the model was trained on, which the config keeps outside the parameters too
        if not apart and "original_max_position_embeddings" in config:
            mine["original_max_position_embeddings"] = config["original_max_position_embeddings"]
        else:
            mine.setdefault("original_max_position_embeddings", config["max_position_embeddings"])
    return mine


def head_dim(config: Config) -> int:
    """A head's width, which is the hidden size over the heads unless the config says it."""
    return int(config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"])


def width(params: Mapping[str, Any], config: Config) -> int:
    """The coordinates of a head that rotate: all of them, or the first part of them where the
    model rotates only a part.

    A table has a cosine and a sine to every frequency, and a `dim` that is odd has one more than
    half of itself, so the width is even where dim is not: transformers turns that many of a head's
    coordinates, the odd one of the model's count with them.
    """
    full = head_dim(config)
    dim = full if params["rope_type"] == "default" and "partial_rotary_factor" not in params else int(full * params.get("partial_rotary_factor", 1.0))
    return 2 * ((dim + 1) // 2)


def _mscale(scale: float, mscale: float = 1.0) -> float:
    return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0


def frequencies(
    params: Mapping[str, Any], config: Config, *, long: bool = False
) -> tuple[torch.Tensor, float]:
    """The inverse frequencies of a rotary table, and the factor its cosines and sines are
    scaled by (1.0 where the kind has none). ``long`` is the LongRoPE table, the one a sequence
    has once it is longer than the model was trained on.

    As transformers computes them, in float32, operation for operation.
    """
    kind = params["rope_type"]
    if kind not in KINDS:
        raise NotImplementedError(f"the shaders make the tables of {KINDS}, and this model's rotary position is {kind!r}")
    base = params["rope_theta"]
    dim = width(params, config)
    positions = config["max_position_embeddings"]
    original = params.get("original_max_position_embeddings", positions)

    if kind == "default":
        return 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)), 1.0

    steps = torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim
    if kind == "linear":
        # every angle a `factor` of what it was, over a longer range
        return 1.0 / (base**steps) / params["factor"], 1.0

    if kind == "llama3":
        # the slow angles are scaled, the fast ones kept, and a band between them smoothed
        factor, low, high = params["factor"], params["low_freq_factor"], params["high_freq_factor"]
        inv_freq = 1.0 / (base**steps)
        wavelen = 2 * math.pi / inv_freq
        scaled = torch.where(wavelen > original / low, inv_freq / factor, inv_freq)
        smooth = (original / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = ~(wavelen < original / high) * ~(wavelen > original / low)
        return torch.where(medium, smoothed, scaled), 1.0

    factor = params.get("factor")
    if factor is None:
        factor = positions / original

    if kind == "yarn":
        attention = params.get("attention_factor")
        if attention is None:
            mscale, mscale_all_dim = params.get("mscale"), params.get("mscale_all_dim")
            if mscale and mscale_all_dim:
                attention = float(_mscale(factor, mscale) / _mscale(factor, mscale_all_dim))
            else:
                attention = _mscale(factor)
        beta_fast, beta_slow = params.get("beta_fast") or 32, params.get("beta_slow") or 1

        def correction_dim(rotations: float) -> float:
            return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low, high = correction_dim(beta_fast), correction_dim(beta_slow)
        if params.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, dim - 1)
        if low == high:
            high += 0.001
        # a ramp from 1 where the frequencies interpolate to 0 where they extrapolate, computed as
        # transformers does from what is left of 1, so that every rounding is the same
        extrapolation = 1 - torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
        pos_freqs = base ** (torch.arange(0, dim, 2).to(dtype=torch.float) / dim)
        extrapolated, interpolated = 1.0 / pos_freqs, 1.0 / (factor * pos_freqs)
        return interpolated * (1 - extrapolation) + extrapolated * extrapolation, attention

    if kind == "longrope":
        attention = params.get("attention_factor")
        if attention is None:
            attention = 1.0 if factor <= 1.0 else math.sqrt(1 + math.log(factor) / math.log(original))
        ext_factors = torch.tensor(params["long_factor"] if long else params["short_factor"], dtype=torch.float32)
        return 1.0 / (ext_factors * base**steps), attention

    raise NotImplementedError(kind)  # unreachable: the kinds are checked above


def table(params: Mapping[str, Any], config: Config, positions: int, *, long: bool = False) -> torch.Tensor:
    """A rotary table: ``[positions, width]`` of float32, a row a position, the cosines of its
    angles and then its sines, each scaled by the factor the kind gives them."""
    inv_freq, attention = frequencies(params, config, long=long)
    angles = torch.outer(torch.arange(positions, dtype=torch.float32), inv_freq.to(torch.float32))
    return torch.cat([angles.cos(), angles.sin()], dim=1) * attention


@dataclass(frozen=True)
class Rope:
    """The tables of one kind of layer, as a step reads them.

    ``width`` is the coordinates of a head that rotate; the rest of a head passes as it is.
    Where a model has a LongRoPE table, the rows of the short one come first and the rows of
    the long one after them, and ``original`` is the first position that uses the long one: zero
    where there is none.
    """

    width: int
    short: np.ndarray
    long: np.ndarray | None
    original: int

    @property
    def has_long(self) -> bool:
        return self.long is not None

    def buffer_bytes(self) -> int:
        return 4 * self.width * self.short.shape[0] * (2 if self.long is not None else 1)


def rotary(params: Mapping[str, Any], config: Config, positions: int) -> Rope:
    """The tables a step binds for a kind of layer that rotates as `params` says, each with
    `positions` rows."""
    short = table(params, config, positions).contiguous().numpy()
    long = table(params, config, positions, long=True).contiguous().numpy() if params["rope_type"] == "longrope" else None
    return Rope(
        width(params, config),
        short,
        long,
        int(params.get("original_max_position_embeddings", 0)) if long is not None else 0,
    )
