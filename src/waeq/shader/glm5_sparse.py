"""One sparse-attention decoder layer of GLM-5.3-Flash on the device: multi-head latent
attention with no rotary embedding, over the positions a learned indexer selects.

The layer is DeepSeek-V3.2's DSA as transformers' ``Glm5NextTextAttention`` keeps it. Its
projections are low-rank: queries through ``q_a_proj`` and an RMSNorm to ``q_b_proj``, the keys
and values through ``kv_a_proj_with_mqa`` and an RMSNorm, whose normed latent is what the cache
holds and what ``kv_b_proj`` turns into a head's key and value, side by side. The indexer
compresses each group of ``index_kpool`` tokens into one pooled key, scores its queries against
the pool under a relu, and takes the best ``index_topk`` positions group by group, adding the
unfinished group's tokens as a tail. Its scores decide only which positions are attended; the
attention itself weights by the plain softmax. All of it is the kernels ``dsa_*`` of
``shader/glsl``, recorded as dispatches by ``step``.

Nothing of a step is baked into what it writes: the cache's count of positions is on the device,
and the kernels that write or read the cache take a position from it, so a recorded batch runs
again for the next token, as the runtime's own step does. A token's step and a chunk's take the
same dispatches, every kernel taking its rows from the runtime's parameter block. Seventeen
dispatches a step: nine matrices the host's ``linear`` or ``linear16`` makes (the projections,
and the indexer's queries, keys, gates and head weights), two RMSNorms of the runtime's own, and
six ``dsa`` ones of the layer's own between them.
"""
from __future__ import annotations

import numpy as np

from waeq.shader.spirv import float_bits
from waeq.shader.vk import Buffer

# The rows a step may take, the same room the runtime's ``host.x`` and ``host.out`` have.
ROWS = 16


class SparseAttention:
    """One layer's buffers, cache and dispatches. ``host`` is duck-typed as ``ShaderCausalLM``'s
    step is: ``host.device`` the ``Device``, ``host.matmul`` a matrix by the runtime's kernels,
    ``host.binding`` a tensor's float16 on the device, ``host.params`` the parameter block every
    kernel reads its rows from, ``host.x`` the normed input rows, ``host.out`` where ``o_proj``
    writes for the caller to add to the residual, ``host.chosen`` what the matrix kernel wants
    bound and does not read.

    The tensors it asks the host for, as an archive of the release names them:
    ``layers.{layer}.self_attn.{q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj}.weight``,
    ``...q_a_layernorm.weight``, ``...kv_a_layernorm.weight``, and under ``...indexer.``:
    ``wq_b.weight``, ``wk.weight``, ``weights_proj.weight``, ``k_norm.weight``, ``k_norm.bias``,
    ``index_kpool_compress_gate``, ``index_kpool_compress_ape``.
    """

    def __init__(
        self,
        host,
        layer: int,
        positions: int,
        *,
        latent,  # the model's Latent: the layer's dimensions, read before a device is touched
        eps: float = 1e-5,
        index_eps: float = 1e-6,  # the indexer's LayerNorm keeps its own, as transformers' does
        rows: int = ROWS,
    ) -> None:
        if latent.index_topk % latent.pool:
            raise ValueError(f"index_topk ({latent.index_topk}) must be a multiple of index_kpool ({latent.pool})")
        self.host = host
        self.layer = layer
        self.positions = int(positions)
        self.hidden = int(host.shape.hidden)  # the one dimension the Latent does not carry
        self.heads = int(latent.heads)
        self.q_lora_rank, self.kv_lora_rank = int(latent.q_rank), int(latent.kv_rank)
        self.qk_head_dim, self.v_head_dim = int(latent.qk_dim), int(latent.v_dim)
        self.index_heads, self.index_dim = int(latent.index_heads), int(latent.index_dim)
        self.index_topk, self.index_kpool = int(latent.index_topk), int(latent.pool)
        self.select_tail = bool(latent.tail)
        self.rows = int(rows)
        self.eps_bits = float_bits(np.float32(eps))
        self.index_eps_bits = float_bits(np.float32(index_eps))
        self.qk_width = self.heads * self.qk_head_dim
        self.kv_width = self.heads * (self.qk_head_dim + self.v_head_dim)
        # the groups the pool has room for, and the indices a row holds: the budget's groups
        # expanded, and the unfinished group's tail after them where the model keeps one
        self.pool_groups = (self.positions + self.rows + self.index_kpool - 1) // self.index_kpool
        self.pool_step = (self.rows + self.index_kpool - 1) // self.index_kpool
        self.index_stride = self.index_topk + (self.index_kpool - 1 if self.select_tail else 0)
        at = f"layers.{layer}.self_attn"
        self._at = at
        device = host.device

        def f32(*dims: int) -> Buffer:
            size = 4
            for d in dims:
                size *= d
            return device.buffer(size)

        # the count of cached positions, on the device where the kernels read it: the pool and
        # the selection take their places from it, and the attention advances it
        self.state = device.buffer(16)
        # a row's scratch, through the projections and the indexer
        self.qa = f32(self.rows, self.q_lora_rank)  # q_a_proj's output
        self.q_resid = f32(self.rows, self.q_lora_rank)  # under its RMSNorm
        self.latent_raw = f32(self.rows, self.kv_lora_rank)  # kv_a_proj_with_mqa's output
        self.latent = f32(self.rows, self.kv_lora_rank)  # under its RMSNorm: what the cache holds
        self.q = f32(self.rows, self.qk_width)  # q_b_proj's queries
        self.attn = f32(self.rows, self.qk_width)  # the attention's output, o_proj's input
        self.keys_raw = f32(self.rows, self.index_dim)  # the indexer's wk output
        self.gates_new = f32(self.rows, self.index_dim)  # its gates, where their matrix leaves them
        self.kv_new = f32(self.rows, self.kv_width)  # a row's keys and values, where their matrix leaves them
        self.index_q = f32(self.rows, self.index_heads * self.index_dim)  # wq_b's queries
        self.index_weights = f32(self.rows, self.index_heads)  # weights_proj's shares of the heads
        self.index_scores = f32(self.rows, self.pool_groups)  # a score a group, before the selection
        self.indices = device.buffer(4 * self.rows * self.index_stride)  # int32, a position or -1
        self.attend_scores = f32(self.rows, self.heads, self.index_stride)
        # what the layer keeps: a position's keys and values, the indexer's keys and gates a
        # position, and the pooled key of every whole group of kpool. The rows past the count are
        # what a ragged tail's kernels write, reading them before they are written is never done
        held = self.positions + self.rows
        self.cache_kv = f32(held, self.kv_width)
        self.index_keys = f32(held, self.index_dim)
        self.index_gates = f32(held, self.index_dim)
        self.pool = f32(self.pool_groups, self.index_dim)
        self.reset()

    def reset(self) -> None:
        """Empty the cache: the count of positions is zero, and every position's keys, values and
        indexer states are what the first step of the next sequence writes. The pooled keys are
        read only where whole groups stand, which the count says, so they need no clearing."""
        self.count = 0
        self.state.write(np.zeros(4, np.uint32))

    def step(self, kernel: str, rows: int) -> None:
        """Record the layer over ``rows`` rows of ``host.x``, into the batch being recorded, and
        append the rows to the cache. ``kernel`` is ``"linear"`` where the rows are one and
        ``"linear16"`` where they are more. ``host.params[1]`` must hold ``rows``, as the
        runtime's parameter block does for its own kernels."""
        if rows > self.rows:
            raise ValueError(f"a step of {rows} rows, and the layer has room for {self.rows}")
        if self.count + rows > self.positions:
            raise ValueError(f"{self.count + rows} positions, and the cache holds {self.positions}")
        host, d = self.host, self.host.device
        p = host.params
        at, s = self._at, self
        count = self.count

        # the queries: q_a_proj, under its RMSNorm, then q_b_proj; the indexer's queries leave
        # from the same normed rows
        host.matmul(kernel, host.x, f"{at}.q_a_proj.weight", s.qa, inputs=self.hidden, outputs=self.q_lora_rank, rows=rows)
        d.dispatch(
            "rmsnorm",
            (p, s.qa, host.binding(f"{at}.q_a_layernorm.weight"), s.q_resid),
            {"hidden": self.q_lora_rank, "stride": self.q_lora_rank, "eps_bits": self.eps_bits, "flags": 0},
            x=rows,
        )
        host.matmul(kernel, s.q_resid, f"{at}.q_b_proj.weight", s.q, inputs=self.q_lora_rank, outputs=self.qk_width, rows=rows)
        # the indexer's queries read the normed rank too, and nothing of the queries' matrix
        host.matmul(kernel, s.q_resid, f"{at}.indexer.wq_b.weight", s.index_q, inputs=self.q_lora_rank, outputs=self.index_heads * self.index_dim, rows=rows, alongside=True)

        # the latent: kv_a_proj_with_mqa under its RMSNorm; kv_b_proj makes a position's keys and
        # values from it, and the attention reads this chunk's own from where they land. The
        # indexer's keys, under their LayerNorm, and its gates, go where the cache keeps them,
        # at the count the kernels read. The matrices that read the block's input alone, writing
        # a buffer of their own, run alongside what stands before them: the two that read what
        # another wrote (the latent under its norm, the indexer's keys raw) are waited for.
        host.matmul(kernel, host.x, f"{at}.kv_a_proj_with_mqa.weight", s.latent_raw, inputs=self.hidden, outputs=self.kv_lora_rank, rows=rows, alongside=True)
        d.dispatch(
            "rmsnorm",
            (p, s.latent_raw, host.binding(f"{at}.kv_a_layernorm.weight"), s.latent),
            {"hidden": self.kv_lora_rank, "stride": self.kv_lora_rank, "eps_bits": self.eps_bits, "flags": 0},
            x=rows,
        )
        host.matmul(kernel, s.latent, f"{at}.kv_b_proj.weight", s.kv_new, inputs=self.kv_lora_rank, outputs=self.kv_width, rows=rows)
        host.matmul(kernel, host.x, f"{at}.indexer.wk.weight", s.keys_raw, inputs=self.hidden, outputs=self.index_dim, rows=rows, alongside=True)
        d.dispatch(
            "dsa_norm",
            (p, s.state, s.keys_raw, host.binding(f"{at}.indexer.k_norm.weight"), host.binding(f"{at}.indexer.k_norm.bias"), s.index_keys),
            {"width": self.index_dim, "stride": self.index_dim, "out_stride": self.index_dim, "eps_bits": self.index_eps_bits},
            x=rows,
        )
        host.matmul(kernel, host.x, f"{at}.indexer.weights_proj.weight", s.index_weights, inputs=self.hidden, outputs=self.index_heads, rows=rows, alongside=True)
        host.matmul(kernel, host.x, f"{at}.indexer.index_kpool_compress_gate", s.gates_new, inputs=self.hidden, outputs=self.index_dim, rows=rows, alongside=True)

        # the pool: workgroup 0 files the chunk's gates into the cache, the others pool the groups
        # the chunk completes; then the scores and the positions they pick. The score dispatch
        # stands even where no group is whole yet, its kernels reading the count and stepping
        # over nothing: a recorded batch is replayed at a count this recording never saw
        d.dispatch(
            "dsa_pool",
            (p, s.index_keys, s.index_gates, s.gates_new, host.binding(f"{at}.indexer.index_kpool_compress_ape"), s.pool, s.state),
            {"dim": self.index_dim, "kpool": self.index_kpool},
            x=1 + self.pool_step,
        )
        d.dispatch(
                "dsa_score",
                (p, s.index_q, s.pool, s.index_weights, s.index_scores, s.state),
                {
                    "heads": self.index_heads,
                    "dim": self.index_dim,
                    "kpool": self.index_kpool,
                    "q_stride": self.index_heads * self.index_dim,
                    "g_stride": self.pool_groups,
                    "scale_bits": float_bits(np.float32(self.index_dim**-0.5)),
                    "weight_bits": float_bits(np.float32(self.index_heads**-0.5)),
                },
                x=self.pool_groups,
                y=self.rows,
            )
        d.dispatch(
            "dsa_select",
            (p, s.index_scores, s.state, s.indices),
            {
                "kpool": self.index_kpool,
                "budget": self.index_topk // self.index_kpool,
                "g_stride": self.pool_groups,
                "out_stride": self.index_stride,
                "tail": int(self.select_tail),
            },
            x=self.rows,
        )
        d.dispatch(
            "dsa_attend",
            (p, s.q, s.cache_kv, s.kv_new, s.indices, s.attend_scores, s.attn, s.state),
            {
                "heads": self.heads,
                "qk_dim": self.qk_head_dim,
                "v_dim": self.v_head_dim,
                "kv_stride": self.kv_width,
                "stride": self.index_stride,
                "scale_bits": float_bits(np.float32(self.qk_head_dim**-0.5)),
            },
            x=self.heads,
            y=self.rows,
        )
        # the chunk's own keys and values into the cache, at the count the kernel reads, and the
        # count advanced after them: a dispatch of its own, for the attention's workgroups were
        # still reading the count while they gathered, and one that wrote it would race them
        d.dispatch("dsa_advance", (p, s.kv_new, s.cache_kv, s.state), {"kv_width": self.kv_width}, x=1)
        # the output matrix reads the attention's row, which stood before the advance, and the
        # cache and the count it writes are nothing it reads
        host.matmul(kernel, s.attn, f"{at}.o_proj.weight", host.out, inputs=self.qk_width, outputs=self.hidden, rows=rows, alongside=True)
        self.count = count + rows
