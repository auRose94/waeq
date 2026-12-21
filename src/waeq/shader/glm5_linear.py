"""GLM-5.3-Flash's linear attention, a layer on the device: the runtime's next family.

One ``LinearAttention`` holds one decoder layer's buffers and state and records its dispatches
into the batch being recorded, as ``ShaderCausalLM._delta`` does for Qwen3.5's linear attention.
A token's step is twelve dispatches: the three projections into one buffer, the convolution at
the door, the gate's and the output gate's narrow matrices, the delta rule over the state, the
norm under its gate, and the output matrix.

The layer is transformers' ``Glm5NextTextLinearAttention``: Kimi's KDA. What a released
checkpoint names, the module asks for by the same names under ``layers.{layer}.self_attn``:
``q_proj``, ``k_proj``, ``v_proj``, ``b_proj``, ``f_a_proj``, ``f_b_proj``, ``g_a_proj``,
``g_b_proj``, ``o_proj``, each ``.weight``; ``q_conv1d``, ``k_conv1d``, ``v_conv1d``, the
convolution's weights as the release keeps them, three tensors of ``[heads * head_dim, 1,
kernel]`` beside the projections they belong to, where the module of transformers keeps one
``conv1d`` concatenated of them; and ``A_log``, ``dt_bias`` and ``o_norm.weight``. Every
binding is float16, whatever an archive codes it in, and the kernels read it so.
"""
from __future__ import annotations

import numpy as np

from waeq.shader.spirv import float_bits

ROWS = 16  # the rows a chunk of a prompt takes, as the runtime's own


class LinearAttention:
    """One KDA layer: its matrices through the host, its convolution, delta rule and gated norm
    through kernels of its own, and what it keeps between tokens.

    ``step(kernel, rows)`` reads the block's input from ``host.x``, float32, ``rows`` rows of
    ``hidden``, already normed by the caller, and writes the block's output to ``host.out``,
    float32, ``rows`` by ``hidden``, to be added to the residual by the caller. Of ``host`` it
    assumes no more than:

    - ``host.device``, the ``Device``, whose ``params`` every kernel binds first, with ``[1]``
      saying ``rows``;
    - ``host.matmul(kernel, x, weight, out, *, inputs, outputs, rows)``, one dispatch of
      ``out[:rows, :outputs] = x[:rows, :inputs] @ W.T``, float32 in and out, ``W`` the float16
      of the tensor ``weight`` names; ``kernel`` is ``"linear"`` where ``rows`` is 1 and
      ``"linear16"`` where it is more. ``out`` may be a ``(Buffer, offset)`` as a binding may:
      the three projections write their blocks of one buffer;
    - ``host.binding(name)``, the float16 of a tensor, a ``Buffer`` or ``(Buffer, offset)``;
    - ``host.chosen``, which the plain matrix kernel binds and does not read;
    - ``host.params``, the runtime's block of parameters, which the layer's own kernels read
      their rows from.

    A matrix is read by the host, where a residency keeps it as it keeps it; the bindings of the
    convolution's weights, of ``A_log``, ``dt_bias`` and ``o_norm.weight`` are read as they lie
    at every step, so a residency that evaluates them into scratch a step at a time is read fresh.

    ``reset`` empties the convolution's state and the delta rule's, which a prompt starts from
    empty; the layer's buffers of scratch are made for the widest chunk they have seen, and are
    made again when a wider one comes.
    """

    def __init__(
        self,
        host,
        layer: int,
        hidden: int,
        heads: int,
        head_dim: int,
        kernel: int,
        lower_bound: float | None,
        eps: float,
    ) -> None:
        self.host = host
        self.layer = layer
        self.hidden = hidden
        self.heads = heads
        self.head_dim = head_dim
        self.qkv = heads * head_dim
        self.conv_dim = 3 * self.qkv
        self.conv_kernel = kernel
        self.lower_bound = lower_bound
        self.eps = eps
        self._tree = f"layers.{layer}.self_attn"
        self._eps_bits = float_bits(np.float32(eps))
        self._scale_bits = float_bits(np.float32(head_dim**-0.5))
        self._mode = 0 if lower_bound is not None else 1
        self._bound_bits = float_bits(np.float32(lower_bound if lower_bound is not None else 0.0))
        self._bindings = {name: host.binding(f"{self._tree}.{name}") for name in (
            "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "A_log", "dt_bias", "o_norm.weight",
        )}
        # what the layer keeps between tokens, empty to begin: a driver's fresh memory is neither
        # zero nor always a number, and a channel's convolution and a head's state start at nothing
        device = host.device
        self._state_layer = 4 * self.qkv * head_dim
        self._conv_layer = 4 * self.conv_dim * kernel
        self.state = device.buffer(self._state_layer)
        self.conv_state = device.buffer(self._conv_layer)
        self._rows = None
        self.reset()

    def reset(self) -> None:
        """Before a sequence: nothing in what the layer keeps, which a prompt starts from empty."""
        self.state.write(np.zeros(self._state_layer // 4, np.float32))
        self.conv_state.write(np.zeros(self._conv_layer // 4, np.float32))

    def _room(self, rows: int) -> int:
        """The rows of scratch, made for a wider chunk when one comes, before anything is recorded
        into the batch."""
        if self._rows is not None and rows <= self._rows:
            return self._rows
        self._rows = rows
        device = self.host.device
        f32 = lambda *shape: device.buffer(int(np.prod(shape)) * 4)  # noqa: E731 - a buffer of floats, the shapes are literals
        # the three projections write their blocks of one buffer, a part `part_stride` floats apart
        self._part_stride = rows * self.qkv
        self.mixed = f32(3 * rows * self.qkv)
        self.conv_out = f32(rows, self.conv_dim)
        self.f_a = f32(rows, self.head_dim)
        self.b = f32(rows, self.heads)
        self.g_a = f32(rows, self.head_dim)
        self.f_b = f32(rows, self.qkv)
        self.g_b = f32(rows, self.qkv)
        self.core = f32(rows, self.qkv)
        self.normed = f32(rows, self.qkv)
        return rows

    def step(self, kernel: str, rows: int) -> None:
        """Record the layer over ``rows`` rows into the batch being recorded, the matmuls through
        the host by ``kernel``, the layer's own kernels beside them."""
        self._room(rows)
        host, device = self.host, self.host.device
        qkv, dim, heads = self.qkv, self.head_dim, self.heads

        # the queries, keys and values, into their blocks of one buffer: the three read the
        # block's input alone, and the convolution waits for the last of them
        host.matmul(kernel, host.x, f"{self._tree}.q_proj.weight", (self.mixed, 0), inputs=self.hidden, outputs=qkv, rows=rows)
        host.matmul(kernel, host.x, f"{self._tree}.k_proj.weight", (self.mixed, 4 * self._part_stride), inputs=self.hidden, outputs=qkv, rows=rows, alongside=True)
        host.matmul(kernel, host.x, f"{self._tree}.v_proj.weight", (self.mixed, 8 * self._part_stride), inputs=self.hidden, outputs=qkv, rows=rows, alongside=True)
        # the convolution at the door, over what the state holds, and its silu
        device.dispatch(
            "kda_conv",
            (host.params, self.mixed, self.conv_state, self.conv_out,
             self._bindings["q_conv1d.weight"], self._bindings["k_conv1d.weight"], self._bindings["v_conv1d.weight"]),
            {"qkv": qkv, "part_stride": self._part_stride, "conv_dim": self.conv_dim, "kernel": self.conv_kernel},
            x=(self.conv_dim + 63) // 64,
        )
        # the forget gate's two, a head's share, and the norm's gate: narrow matrices of their
        # own, which read the block's input alone, as the wide one of each pair reads what its
        # narrow one wrote and is waited for
        host.matmul(kernel, host.x, f"{self._tree}.f_a_proj.weight", self.f_a, inputs=self.hidden, outputs=dim, rows=rows, alongside=True)
        host.matmul(kernel, host.x, f"{self._tree}.b_proj.weight", self.b, inputs=self.hidden, outputs=heads, rows=rows, alongside=True)
        host.matmul(kernel, host.x, f"{self._tree}.g_a_proj.weight", self.g_a, inputs=self.hidden, outputs=dim, rows=rows, alongside=True)
        host.matmul(kernel, self.f_a, f"{self._tree}.f_b_proj.weight", self.f_b, inputs=dim, outputs=qkv, rows=rows)
        host.matmul(kernel, self.g_a, f"{self._tree}.g_b_proj.weight", self.g_b, inputs=dim, outputs=qkv, rows=rows, alongside=True)
        # the rule over the state, a row at a time, and the output under its norm and its gate
        device.dispatch(
            "kda_step",
            (host.params, self.conv_out, self.f_b, self.b, self._bindings["A_log"], self._bindings["dt_bias"], self.state, self.core),
            {"heads": heads, "dim": dim, "conv_dim": self.conv_dim, "scale_bits": self._scale_bits,
             "mode": self._mode, "bound_bits": self._bound_bits},
            x=(qkv + 63) // 64,
        )
        device.dispatch(
            "kda_gnorm",
            (host.params, self.core, self.g_b, self._bindings["o_norm.weight"], self.normed),
            {"width": dim, "stride": qkv, "eps_bits": self._eps_bits},
            x=heads,
            y=rows,
        )
        host.matmul(kernel, self.normed, f"{self._tree}.o_proj.weight", host.out, inputs=qkv, outputs=self.hidden, rows=rows)
