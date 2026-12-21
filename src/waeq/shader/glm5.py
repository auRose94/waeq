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


def read_glm5(config: dict[str, Any], layers: int) -> Glm5:
    """What the config says of the model, checked against the `layers` it has.

    Refused here, before a device is touched: anything turned by a rotary embedding in the
    attention (the model has none, and the shaders turn nothing in it), an indexer a layer shares
    with another's selection, more streams than the kernels have room for, and an activation that
    is not silu.
    """
    if config.get("hidden_act", "silu") != "silu":
        raise NotImplementedError(f"the shaders know silu, and this model's activation is {config['hidden_act']!r}")
    if int(config.get("qk_rope_head_dim") or 0) != 0:
        raise NotImplementedError("the shaders turn nothing in this model's attention, and its queries and keys keep a rotary width")
    kinds = tuple(SPARSE_ATTENTION if kind in SPARSE_WORDS else kind for kind in config.get("layer_types") or ())
    if len(kinds) != layers or any(kind not in (LINEAR_ATTENTION, SPARSE_ATTENTION) for kind in kinds):
        raise ValueError(f"the config kinds {len(kinds)} layers, of {sorted(set(kinds))}, and the archive keeps {layers}")
    indexer = tuple(config.get("indexer_types") or ())
    if any(kind != "full" for kind in indexer):
        raise NotImplementedError("the shaders run no layer that attends over the positions another layer's indexer picked")
    streams = int(config.get("hc_mult") or 1)
    if not 1 <= streams <= MOST_STREAMS:
        raise NotImplementedError(f"the kernels of a hyper-connection have room for {MOST_STREAMS} streams, and this model keeps {streams}")
    kda = None
    if LINEAR_ATTENTION in kinds:
        bound = config.get("linear_lower_bound")
        kda = Kda(
            heads=int(config["linear_num_heads"]),
            dim=int(config["linear_head_dim"]),
            kernel=int(config["linear_conv_kernel_dim"]),
            lower_bound=float(bound) if bound is not None else None,
        )
    latent = None
    if SPARSE_ATTENTION in kinds:
        latent = Latent(
            heads=int(config["num_attention_heads"]),
            q_rank=int(config["q_lora_rank"]),
            kv_rank=int(config["kv_lora_rank"]),
            qk_dim=int(config["qk_nope_head_dim"]),
            v_dim=int(config["v_head_dim"]),
            index_heads=int(config["index_n_heads"]),
            index_dim=int(config["index_head_dim"]),
            index_topk=int(config["index_topk"]),
            pool=int(config.get("index_kpool") or 1),
            compress=bool(config.get("index_kpool_compress", False)),
            tail=bool(config.get("index_kpool_always_select_tail", True)),
            interleave=bool(config.get("indexer_rope_interleave", False)),
        )
    return Glm5(
        streams=streams,
        hc_eps=float(config.get("hc_eps", 1e-6)),
        sinkhorn=int(config.get("hc_sinkhorn_iters", 1)),
        limit=float(config.get("swiglu_limit") or 0.0),
        kinds=kinds,
        kda=kda,
        latent=latent,
    )
