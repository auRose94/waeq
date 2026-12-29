"""GLM-5.3-Flash's pieces that are no attention, in the compute shaders: the hyper-connection that
keeps a model's residual in several streams, and the clamped gated activation of its MLP. Each is
held to transformers' own module in float32, on every Vulkan device.

The attention of a layer, linear or sparse, is tested where it is written (`tests/test_shader_glm5_linear.py`,
`tests/test_shader_glm5_sparse.py`), and the whole model in `tests/test_shader_models.py`.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextHyperConnection

from test_shader import device, requires_vulkan  # noqa: F401  (the fixture, on every device)
from waeq.shader.spirv import float_bits
from waeq.shader.vk import Device

# the real model's numbers, in the small: four streams, 20 Sinkhorn steps, a clamped SwiGLU at 10
HIDDEN, STREAMS, ITERS, LIMIT = 64, 4, 20, 10.0
EPS, HC_EPS = 1e-5, 1e-6


def _f32(device: Device, values: torch.Tensor) -> object:
    out = device.buffer(4 * values.numel())
    out.write(np.ascontiguousarray(values.detach().numpy(), np.float32))
    return out


def _f16(device: Device, values: torch.Tensor) -> object:
    # to a whole number of words: a word cut by the end of its buffer comes back as nothing on llvmpipe
    out = device.buffer((2 * values.numel() + 7) // 8 * 8)
    out.write(np.ascontiguousarray(values.detach().half().numpy(), np.float16))
    return out


def _read(device: Device, buffer: object, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.from_numpy(buffer.read(np.empty(shape, np.float32))).clone()


def _rows(device: Device, rows: int) -> object:
    """The runtime's block of parameters, saying `rows` rows."""
    out = device.buffer(32)
    out.write(np.array([0, rows, 0, 0, 0, 0, 0, 0], np.uint32))
    return out


def _ones(device: Device, width: int) -> object:
    out = device.buffer(2 * width)
    out.write(np.full(width, 0x3C00, np.uint16))
    return out


def _connection(seed: int = 7) -> tuple[Glm5NextTextHyperConnection, torch.nn.Module]:
    """A hyper-connection with weights of its own, of the size of a real one's in the small."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig

    config = Glm5NextTextConfig(hidden_size=HIDDEN, hc_mult=STREAMS, hc_sinkhorn_iters=ITERS, hc_eps=HC_EPS, rms_norm_eps=EPS)
    torch.manual_seed(seed)
    connection = Glm5NextTextHyperConnection(config).float()
    with torch.no_grad():
        # a gate's logit is the size a trained one's is, not the size of a fresh network's
        connection.fn.normal_(std=0.05)
        connection.base.normal_(std=0.5)
        connection.scale.normal_(mean=1.0, std=0.1)
        # an archive keeps these in float16, and the kernels read them so: the reference runs in
        # float32 on what the kernels read
        for parameter in connection.parameters():
            parameter.copy_(parameter.half().float())
    return connection, config


@requires_vulkan
def test_a_hyper_connection_s_gates_are_transformers_s(device) -> None:
    """The streams, normalised over the whole of them and put through the function, give what each
    stream gives the block, what the block gives each back, and how they are mixed: transformers'
    gates, after Sinkhorn's steps, to the float."""
    connection, config = _connection()
    rows = 5
    torch.manual_seed(3)
    streams = torch.randn(1, rows, STREAMS, HIDDEN) * 2.0
    with torch.no_grad():
        post, comb, collapsed = connection(streams)
    wide = (2 + STREAMS) * STREAMS
    params = _rows(device, rows)
    kept = _f32(device, streams[0].reshape(rows, STREAMS * HIDDEN))
    flat, raw = device.buffer(4 * rows * STREAMS * HIDDEN), device.buffer(4 * rows * wide)
    pre, post_made, comb_made = (device.buffer(4 * rows * STREAMS), device.buffer(4 * rows * STREAMS), device.buffer(4 * rows * STREAMS * STREAMS))
    fallen = device.buffer(4 * rows * HIDDEN)
    device.begin()
    device.dispatch(
        "rmsnorm", (params, kept, _ones(device, STREAMS * HIDDEN), flat),
        {"hidden": STREAMS * HIDDEN, "stride": STREAMS * HIDDEN, "eps_bits": float_bits(np.float32(EPS)), "flags": 0}, x=rows,
    )
    device.dispatch(
        "linear", (params, flat, _f16(device, connection.fn), raw, None, None),
        {"inputs": STREAMS * HIDDEN, "x_stride": STREAMS * HIDDEN, "outputs": wide, "y_stride": wide, "flags": 0, "select": 0, "per_row": 0},
        x=(wide + 3) // 4, y=rows,
    )
    device.dispatch(
        "hc_gates", (params, raw, _f16(device, connection.base), _f16(device, connection.scale), pre, post_made, comb_made),
        {"streams": STREAMS, "iters": ITERS, "eps_bits": float_bits(np.float32(HC_EPS))}, x=rows,  # a workgroup a row, as the model dispatches it
    )
    device.dispatch("hc_collapse", (params, kept, pre, fallen), {"hidden": HIDDEN, "count": STREAMS}, x=(HIDDEN + 63) // 64, y=rows)
    device.submit()
    np.testing.assert_allclose(_read(device, post_made, (rows, STREAMS)).numpy(), post[0].numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_read(device, comb_made, (rows, STREAMS, STREAMS)).numpy(), comb[0].numpy(), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(_read(device, fallen, (rows, HIDDEN)).numpy(), collapsed[0].numpy(), rtol=1e-4, atol=1e-5)


@requires_vulkan
def test_what_a_block_made_goes_back_into_the_streams(device) -> None:
    """A stream's new value is its post gate times the block's row, and, for every stream, what that
    stream gave it: the decoder layer's own arithmetic, on gates transformers' module made."""
    connection, _ = _connection(seed=11)
    rows = 3
    torch.manual_seed(5)
    streams = torch.randn(1, rows, STREAMS, HIDDEN)
    made = torch.randn(1, rows, HIDDEN)
    with torch.no_grad():
        post, comb, _ = connection(streams)
        written = post.unsqueeze(-1) * made.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), streams)
    params = _rows(device, rows)
    kept = _f32(device, streams[0])
    device.begin()
    device.dispatch(
        "hc_write", (params, kept, _f32(device, post[0]), _f32(device, comb[0]), _f32(device, made[0])),
        {"hidden": HIDDEN, "count": STREAMS}, x=(HIDDEN + 63) // 64, y=rows,
    )
    device.submit()
    np.testing.assert_allclose(_read(device, kept, (rows, STREAMS, HIDDEN)).numpy(), written[0].numpy(), rtol=1e-5, atol=1e-5)


@requires_vulkan
def test_the_streams_begin_with_the_embedding_and_end_in_their_mean(device) -> None:
    rows = 7
    torch.manual_seed(13)
    row = torch.randn(rows, HIDDEN)
    params = _rows(device, rows)
    kept = device.buffer(4 * rows * STREAMS * HIDDEN)
    head = device.buffer(4 * rows * HIDDEN)
    device.begin()
    device.dispatch("hc_spread", (params, _f32(device, row), kept), {"hidden": HIDDEN, "count": STREAMS}, x=(HIDDEN + 63) // 64, y=rows)
    device.dispatch("hc_head", (params, kept, head), {"hidden": HIDDEN, "count": STREAMS}, x=(HIDDEN + 63) // 64, y=rows)
    device.submit()
    np.testing.assert_array_equal(_read(device, kept, (rows, STREAMS, HIDDEN)).numpy(), row[:, None, :].expand(rows, STREAMS, HIDDEN).numpy())
    np.testing.assert_array_equal(_read(device, head, (rows, HIDDEN)).numpy(), row.numpy())


@requires_vulkan
@pytest.mark.parametrize("width, rows", [(128, 1), (96, 5), (64, 16)])
def test_the_gated_activation_is_clamped_as_the_model_clamps_it(device, width: int, rows: int) -> None:
    """silu of a gate clamped from above, times an up clamped on both sides, where the model names
    a limit: most of a gate's values are past it here, so that a kernel that forgot it would show."""
    torch.manual_seed(17 + width + rows)
    gate = torch.randn(rows, width) * float(LIMIT)
    up = torch.randn(rows, width) * float(LIMIT)
    want = torch.nn.functional.silu(gate.clamp(max=LIMIT)) * up.clamp(min=-LIMIT, max=LIMIT)
    params = _rows(device, rows)
    activated = _f32(device, gate)
    device.begin()
    device.dispatch("swiglu_limit", (params, _f32(device, up), activated), {"width": width, "limit_bits": float_bits(np.float32(LIMIT))}, x=(width + 63) // 64, y=rows)
    device.submit()
    np.testing.assert_allclose(_read(device, activated, (rows, width)).numpy(), want.numpy(), rtol=1e-5, atol=1e-5)
