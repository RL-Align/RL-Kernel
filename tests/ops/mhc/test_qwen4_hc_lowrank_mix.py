# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
from torch.nn import functional as F

from rl_engine.ops.mhc.qwen4_hc import (
    HIDDEN,
    RANK,
    STREAMS,
    WIDTH,
    qwen4_hc_lowrank_mix,
    qwen4_hc_write_back,
)
from rl_engine.reference.mhc.qwen4_hc import write_back_vjp

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Needs NVIDIA CUDA"
)
DEVICES = ("cpu", pytest.param("cuda", marks=CUDA))


def _inputs(tokens, device, *, inject=True, strided=False):
    rng = torch.Generator(device=device).manual_seed(26)

    def rand(shape, scale=1.0):
        return (torch.randn(shape, generator=rng, device=device) * scale).bfloat16()

    residual = rand((tokens, 2 * WIDTH if strided else WIDTH))
    if strided:
        residual = residual[:, ::2]
    down = rand((RANK + 16 if inject else RANK, WIDTH), WIDTH**-0.5)
    up = rand((WIDTH, RANK), RANK**-0.5)
    return tuple(t.requires_grad_() for t in (residual, down, up))


def _reference(x, w_down, w_up):
    projection = F.linear(x, w_down)
    lowrank = F.silu(projection[:, :RANK].float() * 0.25).bfloat16()
    gates = F.linear(lowrank, w_up).float().reshape(x.shape[0], STREAMS, HIDDEN).sigmoid()
    mixed = (x.float().reshape_as(gates) * gates).mean(dim=1).bfloat16()
    return mixed, projection[:, RANK : RANK + STREAMS]


def _mix_and_write_back(x, down, up, *, launch_pdl=False):
    mixed, injection = qwen4_hc_lowrank_mix(x, down, up, launch_pdl=launch_pdl)
    updated = qwen4_hc_write_back(x, mixed, injection, launch_pdl=launch_pdl)
    return mixed, injection, updated


def _assert_same_bits(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("device", DEVICES)
def test_forward_and_all_parameter_gradients(device):
    inputs = _inputs(5, device, strided=True)
    actual, injection = qwen4_hc_lowrank_mix(*inputs)
    want, want_injection = _reference(*inputs)
    torch.testing.assert_close((actual, injection), (want, want_injection), rtol=1e-2, atol=4e-3)
    grad_y = torch.linspace(-1, 1, 2 * HIDDEN, device=device).bfloat16()[::2].expand_as(actual)
    grad_injection = torch.full_like(injection, 0.25)
    got = torch.autograd.grad((actual, injection), inputs, (grad_y, grad_injection))
    expected = torch.autograd.grad((want, want_injection), inputs, (grad_y, grad_injection))
    torch.testing.assert_close(got, expected, rtol=2e-2, atol=5e-3)
    assert torch.count_nonzero(got[1][RANK + STREAMS :]) == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tokens", [0, 1])
@torch.no_grad()
def test_fp16_autocast_preserves_bf16_contract(device, tokens):
    inputs = _inputs(tokens, device)
    expected = _mix_and_write_back(*inputs)
    with torch.autocast(device, dtype=torch.float16):
        actual = _mix_and_write_back(*inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@CUDA
def test_cuda_uses_tensor_device():
    if torch.cuda.device_count() < 2 or torch.cuda.get_device_capability(1)[0] < 8:
        pytest.skip("Needs a second NVIDIA GPU with SM80+")

    device = torch.device("cuda:1")
    inputs = _inputs(3, device)

    def run():
        _, _, updated = _mix_and_write_back(*inputs)
        return updated, *torch.autograd.grad(updated.sum(), inputs)

    with torch.cuda.device(device):
        expected = run()
    with torch.cuda.device(0):
        actual = run()
        assert torch.cuda.current_device() == 0

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@CUDA
def test_cuda_batch_invariance_on_both_sides_of_m_tile():
    x, down, up = _inputs(33, "cuda", strided=True)
    batch = qwen4_hc_lowrank_mix(x, down, up)
    row = qwen4_hc_lowrank_mix(x[17:18], down, up)
    _assert_same_bits((t[17:18] for t in batch), row)

    # An unrelated row has zero adjoint in this per-token VJP comparison.
    grads = tuple(torch.zeros_like(t) for t in batch)
    single_grads = tuple(torch.ones_like(t) for t in row)
    for full, part in zip(grads, single_grads, strict=True):
        full[17:18].copy_(part)
    dx = torch.autograd.grad(batch, x, grads)[0]
    dx_row = torch.autograd.grad(row, x, single_grads)[0]
    assert torch.equal(dx.view(torch.int16), dx_row.view(torch.int16))


@CUDA
@torch.no_grad()
def test_cuda_graph_and_pdl_preserve_output_bits():
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("PDL needs SM90 or newer")
    x, down, up = _inputs(7, "cuda", strided=True)
    expected = _mix_and_write_back(x, down, up)
    _mix_and_write_back(x, down, up, launch_pdl=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _mix_and_write_back(x, down, up, launch_pdl=True)
    graph.replay()
    _assert_same_bits(captured, expected)
    up.neg_()
    graph.replay()
    _assert_same_bits(captured, _mix_and_write_back(x, down, up))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tokens", [0, 2])
def test_optional_injection_and_write_back(tokens, device):
    x, down, up = _inputs(tokens, device, inject=False)
    y, injection = qwen4_hc_lowrank_mix(x, down, up)
    assert y.shape == (tokens, HIDDEN) and injection is None
    unit_gain = qwen4_hc_write_back(x, y)
    zero_logits = torch.zeros((tokens, STREAMS), dtype=x.dtype, device=device)
    assert torch.equal(unit_gain, qwen4_hc_write_back(x, y, zero_logits))
    (d_block,) = torch.autograd.grad(unit_gain.sum(), y)
    assert torch.equal(d_block, torch.full_like(y, STREAMS))
    logits = (
        torch.arange(STREAMS, device=device, dtype=torch.bfloat16)
        .expand_as(zero_logits)
        .requires_grad_()
    )
    gain = 2 * (logits.float() / STREAMS).sigmoid()
    expected = (
        (x.float().unflatten(1, (STREAMS, HIDDEN)) + gain[..., None] * y[:, None].float())
        .flatten(1)
        .bfloat16()
    )
    updated = qwen4_hc_write_back(x, y, logits)
    torch.testing.assert_close(updated, expected, rtol=1e-2, atol=4e-3)
    got = torch.autograd.grad(updated.sum(), (x, y, logits), retain_graph=True)
    want = torch.autograd.grad(expected.sum(), (x, y, logits), retain_graph=True)
    torch.testing.assert_close(got, want, rtol=1e-2, atol=4e-3)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(updated.sum(), (x, down, up)))


@pytest.mark.parametrize("device", DEVICES)
def test_write_back_vjp_preserves_fp32_cotangent(device):
    grad = torch.zeros((1, WIDTH), dtype=torch.float32, device=device)
    grad[0, 0] = 1 + 2**-9
    grad[0, HIDDEN] = -1
    block = torch.ones((1, HIDDEN), dtype=torch.bfloat16, device=device)
    injection = torch.zeros((1, STREAMS), dtype=torch.bfloat16, device=device)

    actual = write_back_vjp(grad, block, injection, needs_input_grad=(True, True, True))
    d_block = torch.zeros_like(block)
    d_block[0, 0] = 2**-9
    d_injection = (grad.unflatten(1, (STREAMS, HIDDEN)).sum(dim=-1) * 0.125).bfloat16()
    torch.testing.assert_close(actual, (grad.bfloat16(), d_block, d_injection), rtol=0, atol=0)


def test_invalid_shapes_and_dtype_fail_at_entry():
    x, down, up = _inputs(1, "cpu")
    with pytest.raises(ValueError, match="projection shape"):
        qwen4_hc_lowrank_mix(x, down[:-1], up)
    with pytest.raises(ValueError, match="BF16"):
        qwen4_hc_lowrank_mix(x.float(), down, up)
    with pytest.raises(ValueError, match="SM90"):
        qwen4_hc_lowrank_mix(x, down, up, launch_pdl=True)
    with pytest.raises(ValueError, match="output shape"):
        qwen4_hc_write_back(x, x)
    with pytest.raises(ValueError, match="BF16"):
        qwen4_hc_write_back(x, x[:, :HIDDEN], x[:, :STREAMS].float())


@CUDA
def test_virtual_batch_exceeding_gemm_index_range_is_rejected():
    x, down, up = _inputs(1, "cuda")
    with pytest.raises(ValueError, match="index range"):
        qwen4_hc_lowrank_mix(x.expand(2**31 // WIDTH, -1), down, up)


@CUDA
def test_cuda_packed_projection_does_not_depend_on_padding_rows():
    x, padded, up = _inputs(3, "cuda")
    compact = qwen4_hc_lowrank_mix(x, padded[: RANK + STREAMS], up)
    with_padding = qwen4_hc_lowrank_mix(x, padded, up)
    _assert_same_bits(with_padding, compact)
