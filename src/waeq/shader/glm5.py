"""GLM-5.3-Flash's text model for the compute shaders: what its config says of it.

The family is not the Llama family's layer over again. It keeps its residual in several streams, a
hyper-connection: every block collapses them to one row under gates that say what each stream
gives, and writes its own row back into each under others, beside the streams as they were, mixed
by a matrix. A layer attends by Kimi's delta attention, a linear attention whose forget gate is a
channel's own, or by a latent attention over the positions an indexer picks, with nothing turned by
a rotary embedding. Its gated MLP is clamped where the model names a limit, and its MLP is a
mixture of experts beside one every token goes to.

Here is what the config says and nothing of the device: the kinds of its layers and their sizes,
read before one is touched. The blocks are ``glm5_linear.LinearAttention`` and
``glm5_sparse.SparseAttention``; the streams, the mixture and the wiring are in ``model``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# The config's words for a layer's attention
LINEAR_ATTENTION = "linear_attention"
SPARSE_ATTENTION = "deepseek_sparse_attention"  # as the released checkpoint's config says it
# ... and as transformers' own config class says it, where a checkpoint of it is remade in the small
SPARSE_WORDS = (SPARSE_ATTENTION, "indexed_attention", "full_attention")

FAMILY = "glm5_next_text"
MOST_STREAMS = 8  # what the kernels of a hyper-connection have room for
LINEAR_KEYS = ("linear_num_heads", "linear_head_dim", "linear_conv_kernel_dim", "linear_lower_bound")  # the class's flat fields of a linear attention


@dataclass(frozen=True)
class Kda:
    """Kimi's delta attention: the heads a state keeps a matrix for, the convolution at its door,
    and the bound its forget gate keeps above."""

    heads: int
    dim: int
    kernel: int
    lower_bound: float | None  # the gate's lower bound, None where the gate is a softplus

    @property
    def width(self) -> int:
        return self.heads * self.dim


@dataclass(frozen=True)
class Latent:
    """The latent attention: queries, keys and values through a low rank, and the indexer that
    picks the positions attended."""

    heads: int
    q_rank: int
    kv_rank: int
    qk_dim: int
    v_dim: int
    index_heads: int
    index_dim: int
    index_topk: int
    pool: int  # the positions a compressed pool stands for
    compress: bool
    tail: bool  # the last pool is always attended
    interleave: bool  # the indexer turns its queries and keys, interleaved


@dataclass(frozen=True)
class Glm5:
    streams: int  # what the residual is kept in
    hc_eps: float
    sinkhorn: int  # the steps that keep the mixing matrix near doubly stochastic
    limit: float  # where the gated MLP is clamped
    kinds: tuple[str, ...]  # a layer's attention each: LINEAR_ATTENTION or SPARSE_ATTENTION
    kda: Kda | None
    latent: Latent | None


# What transformers' own config class (`Glm5NextTextConfig`) gives a field that a config leaves
# out: what each is in a model made without it. The release's config leaves the `linear_*` four
# out, and says its linear attention in a dict of its own instead; an archive reads the same
# from a config that says a field as from one that leaves it to the class.
SAID = {
    "hidden_act": "silu",
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_sinkhorn_iters": 20,
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-5,
    "linear_num_heads": 64,
    "linear_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "linear_lower_bound": -5.0,
    "num_attention_heads": 64,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 0,
    "qk_nope_head_dim": 256,
    "v_head_dim": 256,
    "index_topk": 2048,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_kpool": 16,
    "index_kpool_always_select_tail": True,
    "routed_scaling_factor": 2.5,
    "n_group": 1,
    "topk_group": 1,
    "num_experts_per_tok": 8,
    "norm_topk_prob": True,
}


def read_glm5(config: dict[str, Any], layers: int) -> Glm5:
    """What the config says of the model, checked against the `layers` it has.

    A field the config leaves out is the class's own (`SAID`). The release's config says its
    linear attention in a dict of its own, `linear_attn_config`, which is read as transformers'
    class reads it: its word for each of the flat fields, and its safe gate for a gate left
    unbound.

    Refused here, before a device is touched: anything turned by a rotary embedding in the
    attention (the model has none, and the shaders turn nothing in it), an indexer a layer shares
    with another's selection, more streams than the kernels have room for, and an activation that
    is not silu.
    """

    def said(key: str):
        return config.get(key, SAID[key])

    if said("hidden_act") != "silu":
        raise NotImplementedError(f"the shaders know silu, and this model's activation is {config['hidden_act']!r}")
    if int(said("qk_rope_head_dim") or 0) != 0:
        raise NotImplementedError("the shaders turn nothing in this model's attention, and its queries and keys keep a rotary width")
    kinds = tuple(SPARSE_ATTENTION if kind in SPARSE_WORDS else kind for kind in config.get("layer_types") or ())
    if len(kinds) != layers or any(kind not in (LINEAR_ATTENTION, SPARSE_ATTENTION) for kind in kinds):
        raise ValueError(f"the config kinds {len(kinds)} layers, of {sorted(set(kinds))}, and the archive keeps {layers}")
    indexer = tuple(config.get("indexer_types") or ())
    if any(kind != "full" for kind in indexer):
        raise NotImplementedError("the shaders run no layer that attends over the positions another layer's indexer picked")
    streams = int(said("hc_mult"))
    if not 1 <= streams <= MOST_STREAMS:
        raise NotImplementedError(f"the kernels of a hyper-connection have room for {MOST_STREAMS} streams, and this model keeps {streams}")
    kda = None
    if LINEAR_ATTENTION in kinds:
        heads, dim, kernel, bound = (said(key) for key in LINEAR_KEYS)
        linear = config.get("linear_attn_config")
        if linear is not None:
            heads = linear.get("num_heads", heads)
            dim = linear.get("head_dim", dim)
            kernel = linear.get("short_conv_kernel_size", kernel)
            bound = linear.get("gate_lower_bound", bound)
            if linear.get("safe_gate", True) and bound is None:
                bound = -5.0  # the class's own safe gate
        kda = Kda(heads=int(heads), dim=int(dim), kernel=int(kernel), lower_bound=float(bound) if bound is not None else None)
    latent = None
    if SPARSE_ATTENTION in kinds:
        latent = Latent(
            heads=int(said("num_attention_heads")),
            q_rank=int(said("q_lora_rank")),
            kv_rank=int(said("kv_lora_rank")),
            qk_dim=int(said("qk_nope_head_dim")),
            v_dim=int(said("v_head_dim")),
            index_heads=int(said("index_n_heads")),
            index_dim=int(said("index_head_dim")),
            index_topk=int(said("index_topk")),
            pool=int(said("index_kpool")),
            compress=bool(config.get("index_kpool_compress", False)),  # read by nothing in transformers: the pooling is unconditional there
            tail=bool(said("index_kpool_always_select_tail")),
            interleave=bool(config.get("indexer_rope_interleave", False)),
        )
    return Glm5(
        streams=streams,
        hc_eps=float(said("hc_eps")),
        sinkhorn=int(said("hc_sinkhorn_iters")),
        limit=float(said("swiglu_limit")),
        kinds=kinds,
        kda=kda,
        latent=latent,
    )
