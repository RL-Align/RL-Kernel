# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
from torch.nn import functional as F

from rl_engine.kernels.ops.pytorch.mhc.dsv4_mhc import fma_f32
from rl_engine.ops.mhc.qwen4_hc import (
    HIDDEN,
    RANK,
    STREAMS,
    WIDTH,
    qwen4_hc_lowrank_mix,
    qwen4_hc_write_back,
)
from rl_engine.reference.mhc.qwen4_hc import injection_alpha, write_back_vjp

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
    for result, width in zip(actual, (HIDDEN, STREAMS, WIDTH), strict=True):
        assert result.shape == (tokens, width)
        assert result.dtype == torch.bfloat16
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
@pytest.mark.parametrize("side", [-1, 0])
def test_cuda_batch_invariance_on_both_sides_of_m_tile(side):
    from rl_engine.backends.cuda.mhc.qwen4_hc import _GEMM_TILE_M

    index = _GEMM_TILE_M + side
    target = slice(index, index + 1)
    x, down, up = _inputs(_GEMM_TILE_M + 1, "cuda", strided=True)
    batch = qwen4_hc_lowrank_mix(x, down, up)
    row = qwen4_hc_lowrank_mix(x[target], down, up)
    _assert_same_bits((t[target] for t in batch), row)

    # An unrelated row has zero adjoint in this per-token VJP comparison.
    grads = tuple(torch.zeros_like(t) for t in batch)
    single_grads = tuple(torch.ones_like(t) for t in row)
    for full, part in zip(grads, single_grads, strict=True):
        full[target].copy_(part)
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
    gain = injection_alpha(logits)
    expected = (
        fma_f32(gain[..., None], y[:, None].float(), x.float().unflatten(1, (STREAMS, HIDDEN)))
        .flatten(1)
        .bfloat16()
    )
    updated = qwen4_hc_write_back(x, y, logits)
    explicit = qwen4_hc_write_back(x, y, alpha=gain)
    _assert_same_bits((updated, explicit), (expected, expected))
    got = torch.autograd.grad(updated.sum(), (x, y, logits), retain_graph=True)
    want = torch.autograd.grad(explicit.sum(), (x, y, logits), retain_graph=True)
    _assert_same_bits(got, want)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(updated.sum(), (x, down, up)))


@pytest.mark.parametrize("device", DEVICES)
def test_write_back_vjp_preserves_fp32_cotangent(device):
    grad = torch.zeros((1, WIDTH), dtype=torch.float32, device=device)
    grad[0, 0] = 1 + 2**-9
    grad[0, HIDDEN] = -1
    block = torch.ones((1, HIDDEN), dtype=torch.bfloat16, device=device)
    alpha = torch.ones((1, STREAMS), dtype=torch.float32, device=device)
    actual = write_back_vjp(grad, block, alpha, needs_input_grad=(True, True, True))
    d_block = torch.zeros_like(block)
    d_block[0, 0] = 2**-9
    d_alpha = grad.unflatten(1, (STREAMS, HIDDEN)).sum(dim=-1)
    _assert_same_bits(actual, (grad.bfloat16(), d_block, d_alpha))


@pytest.mark.parametrize("device", DEVICES)
def test_public_write_back_reduces_bf16_cotangents_in_fp32(device):
    residual = torch.zeros((1, WIDTH), dtype=torch.bfloat16, device=device, requires_grad=True)
    block = residual.new_ones((1, HIDDEN), requires_grad=True)
    logits = residual.new_zeros((1, STREAMS), requires_grad=True)
    grad = torch.zeros_like(residual)
    grad[0, :3] = grad.new_tensor([1, 2**-9, -1])
    grad[0, HIDDEN] = 2**-9
    grad[0, 2 * HIDDEN] = -1
    inputs = (residual, block, logits)
    actual = torch.autograd.grad(qwen4_hc_write_back(*inputs), inputs, grad)
    expected_block = torch.zeros_like(block)
    expected_block[0, :3] = grad.new_tensor([2**-9, 2**-9, -1])
    expected_logits = grad.new_tensor([[2**-12, 2**-12, -0.125, 0]])
    torch.testing.assert_close(actual, (grad, expected_block, expected_logits), rtol=0, atol=0)


def test_cpu_write_back_rounds_after_multiply_add():
    residual = torch.zeros((1, WIDTH), dtype=torch.bfloat16)
    block = residual.new_zeros((1, HIDDEN))
    logits = residual.new_zeros((1, STREAMS))
    residual[0, 0], block[0, 0], logits[0, 0] = -2.328125, 1.9609375, 1.515625
    # For the FP32 gain 0x3f97f6c7, rounding the product separately gives 0xb886.
    updated = qwen4_hc_write_back(residual, block, logits)
    assert updated.view(torch.int16)[0, 0].item() & 0xFFFF == 0xB885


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
        qwen4_hc_lowrank_mix(x.expand(2**31 // WIDTH + 1, -1), down, up)


@CUDA
def test_write_back_dispatch_is_independent_of_gemm_index_limit(monkeypatch):
    from rl_engine.ops.mhc import qwen4_hc

    def reject_gemm(*tensors):
        pytest.fail("standalone write-back must not enter the GEMM range check")

    monkeypatch.setattr(qwen4_hc, "_check_gemm_range", reject_gemm)
    residual = torch.zeros((1, WIDTH), dtype=torch.bfloat16, device="cuda")
    block = residual.new_ones((1, HIDDEN))
    assert torch.equal(qwen4_hc_write_back(residual, block), torch.ones_like(residual))


@CUDA
def test_cuda_packed_projection_does_not_depend_on_padding_rows():
    x, padded, up = _inputs(3, "cuda")
    compact = qwen4_hc_lowrank_mix(x, padded[: RANK + STREAMS], up)
    with_padding = qwen4_hc_lowrank_mix(x, padded, up)
    _assert_same_bits(with_padding, compact)


def test_alpha_contract():
    x = torch.zeros((1, WIDTH), dtype=torch.bfloat16)
    block = x[:, :HIDDEN]
    logits = x[:, :STREAMS]
    for bad in (logits, logits.float()[:, :2], logits.float().to("meta")):
        with pytest.raises(ValueError, match="alpha"):
            qwen4_hc_write_back(x, block, alpha=bad)
    with pytest.raises(ValueError, match="only one"):
        qwen4_hc_write_back(x, block, logits, alpha=logits.float())


@pytest.mark.parametrize("device", DEVICES)
def test_explicit_alpha_uses_supplied_bits_in_forward_and_backward(device):
    residual = torch.zeros((1, WIDTH), device=device, dtype=torch.bfloat16)
    block = torch.ones((1, HIDDEN), device=device, dtype=residual.dtype, requires_grad=True)
    alpha = torch.tensor([[0.25, 0.75, 1.25, 1.75]], device=device, requires_grad=True)
    out = qwen4_hc_write_back(residual, block, alpha=alpha)
    expected = alpha.bfloat16().unsqueeze(-1).expand(-1, -1, HIDDEN).reshape_as(out)
    _assert_same_bits((out,), (expected,))
    grad = torch.zeros_like(out)
    grad[:, :HIDDEN] = 1
    db, da = torch.autograd.grad(out, (block, alpha), grad)
    _assert_same_bits(
        (db, da), (torch.full_like(block, 0.25), alpha.new_tensor([[HIDDEN, 0, 0, 0]]))
    )


@pytest.mark.parametrize("device", DEVICES)
def test_qw4_12_combine_write_back_bits(device):
    from rl_engine.models.qwen4.hc import hc_combine_norm

    rng = torch.Generator(device=device).manual_seed(26)

    def rand(width):
        return torch.randn(33, width, generator=rng, device=device).bfloat16().requires_grad_()

    x, pending, logits = rand(WIDTH), rand(HIDDEN), rand(STREAMS)
    alpha = injection_alpha(logits)
    weight = x.new_zeros((STREAMS, HIDDEN))
    output = qwen4_hc_write_back(x, pending, alpha=alpha)
    combined, _ = hc_combine_norm(
        x.view(33, STREAMS, HIDDEN),
        pending,
        alpha,
        weight,
        provider="fused" if device == "cuda" else "unfused",
    )
    combined = combined.flatten(1)
    _assert_same_bits((output,), (combined,))
    grad = rand(WIDTH).detach()
    inputs = (x, pending, alpha)
    _assert_same_bits(
        torch.autograd.grad(output, inputs, grad), torch.autograd.grad(combined, inputs, grad)
    )


@CUDA
@pytest.mark.parametrize("grad_x,grad_logits", [(True, False), (False, True), (True, True)])
def test_gate_mix_cuda_requested_gradients(grad_x, grad_logits):
    from rl_engine.backends.cuda.mhc.qwen4_hc import gate_mix_cuda

    rng = torch.Generator(device="cuda").manual_seed(26)

    def rand(width):
        return torch.randn(5, width, generator=rng, device="cuda").bfloat16()

    x = rand(WIDTH).requires_grad_(grad_x)
    logits = rand(WIDTH).requires_grad_(grad_logits)
    inputs = tuple(t for t in (x, logits) if t.requires_grad)
    grad = rand(HIDDEN)
    actual = torch.autograd.grad(gate_mix_cuda(x, logits), inputs, grad)
    mixed = (x.float() * logits.float().sigmoid()).view(5, STREAMS, HIDDEN).mean(dim=1)
    expected = torch.autograd.grad(mixed.bfloat16(), inputs, grad)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=5e-3)


@CUDA
def test_cuda_lowrank_mix_partial_output_gradients():
    inputs = _inputs(5, "cuda", inject=True)
    mixed, injection = qwen4_hc_lowrank_mix(*inputs)
    want, want_injection = _reference(*inputs)

    got_mix_only = torch.autograd.grad(mixed, inputs, torch.ones_like(mixed), retain_graph=True)
    ref_mix_only = torch.autograd.grad(want, inputs, torch.ones_like(want), retain_graph=True)
    torch.testing.assert_close(got_mix_only, ref_mix_only, rtol=2e-2, atol=5e-3)
    assert torch.count_nonzero(got_mix_only[1][RANK:]) == 0

    got_inj_only = torch.autograd.grad(injection, inputs[:2], torch.ones_like(injection))
    ref_inj_only = torch.autograd.grad(want_injection, inputs[:2], torch.ones_like(want_injection))
    torch.testing.assert_close(got_inj_only, ref_inj_only, rtol=2e-2, atol=5e-3)
    assert torch.count_nonzero(got_inj_only[1][:RANK]) == 0
    assert torch.count_nonzero(got_inj_only[1][RANK + STREAMS :]) == 0
