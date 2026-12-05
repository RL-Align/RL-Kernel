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

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Needs NVIDIA CUDA"
)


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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_forward_and_all_parameter_gradients(device):
    inputs = _inputs(5, device, strided=True)
    actual, injection = qwen4_hc_lowrank_mix(*inputs)
    want, want_injection = _reference(*inputs)
    torch.testing.assert_close(actual, want, rtol=1e-2, atol=4e-3)
    torch.testing.assert_close(injection, want_injection, rtol=1e-2, atol=4e-3)
    grad_y = torch.linspace(-1, 1, HIDDEN, device=device).bfloat16().expand_as(actual)
    grad_injection = torch.full_like(injection, 0.25)
    got = torch.autograd.grad((actual, injection), inputs, (grad_y, grad_injection))
    expected = torch.autograd.grad((want, want_injection), inputs, (grad_y, grad_injection))
    for grad, ref in zip(got, expected, strict=True):
        torch.testing.assert_close(grad, ref, rtol=2e-2, atol=5e-3)
    assert torch.count_nonzero(got[1][RANK + STREAMS :]) == 0


@CUDA
def test_cuda_batch_invariance_on_both_sides_of_m_tile():
    x, down, up = _inputs(33, "cuda", strided=True)
    batch = qwen4_hc_lowrank_mix(x, down, up)
    row = qwen4_hc_lowrank_mix(x[17:18], down, up)
    for a, b in zip(batch, row, strict=True):
        assert torch.equal(a[17:18].view(torch.int16), b.view(torch.int16))

    # An unrelated row has zero adjoint in this per-token VJP comparison.
    grads = tuple(torch.zeros_like(t) for t in batch)
    single_grads = tuple(torch.ones_like(t) for t in row)
    for full, part in zip(grads, single_grads, strict=True):
        full[17:18].copy_(part)
    dx = torch.autograd.grad(batch, x, grads)[0]
    dx_row = torch.autograd.grad(row, x, single_grads)[0]
    assert torch.equal(dx.view(torch.int16), dx_row.view(torch.int16))


@CUDA
def test_cuda_graph_and_pdl_preserve_output_bits():
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("PDL needs SM90 or newer")
    with torch.no_grad():
        x, down, up = _inputs(7, "cuda", strided=True)

        def run(launch_pdl=False):
            mixed, injection = qwen4_hc_lowrank_mix(x, down, up, launch_pdl=launch_pdl)
            updated = qwen4_hc_write_back(x, mixed, injection, launch_pdl=launch_pdl)
            return mixed, injection, updated

        expected = run()
        run(launch_pdl=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(launch_pdl=True)
        graph.replay()
        for actual, want in zip(captured, expected, strict=True):
            assert torch.equal(actual.view(torch.int16), want.view(torch.int16))
        up.neg_()
        graph.replay()
        for actual, want in zip(captured, run(), strict=True):
            assert torch.equal(actual.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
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
    for grad, ref in zip(got, want, strict=True):
        torch.testing.assert_close(grad, ref, rtol=1e-2, atol=4e-3)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(updated.sum(), (x, down, up)))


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
    for actual, expected in zip(with_padding, compact, strict=True):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
