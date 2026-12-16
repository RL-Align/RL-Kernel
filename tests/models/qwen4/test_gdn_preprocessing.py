# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 V32, QK16 and head dimension 128 on CUDA and ROCm."""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.linear_attn import gdn_gates, gdn_qk_l2norm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or HIP required")

_WS1_CONTRACT = load_contract()


def _assert_vjp(actual, expected, inputs):
    for got, want, operand in zip(actual, expected, inputs, strict=True):
        assert got.dtype == operand.dtype
        tolerance = resolve_tolerance(
            _WS1_CONTRACT, judgment="gradient_accuracy", op_class="reduction", dtype=got.dtype
        )
        torch.testing.assert_close(got.double(), want, rtol=tolerance.rtol, atol=tolerance.atol)


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _fp32_gates(a, b, decay, bias):
    shifted = a + bias
    linear = shifted > 20.0
    exp_input = shifted.masked_fill(linear, 0.0)
    softplus = torch.where(linear, shifted, (1.0 + exp_input.exp()).log())
    return -decay.exp() * softplus, b.sigmoid()


def _fp32_qk(x):
    return x / (x.square().sum(dim=-1, keepdim=True) + 1e-6).sqrt()


def _assert_fp32_reference(ref, inputs, dy, output, gradients):
    with torch.autocast("cpu", enabled=False):
        widened = tuple(value.detach().cpu().float().requires_grad_() for value in inputs)
        gold = ref(*widened)
        gold = (gold,) if isinstance(gold, torch.Tensor) else gold
        vjp = torch.autograd.grad(gold, widened, tuple(t.cpu().float() for t in dy))
    for got, want in zip(output, gold, strict=True):
        bound = resolve_tolerance(
            _WS1_CONTRACT, judgment="forward_accuracy", op_class="reduction", dtype=got.dtype
        )
        torch.testing.assert_close(got.cpu(), want, atol=bound.atol, rtol=bound.rtol)
    _assert_vjp(tuple(t.cpu() for t in gradients), tuple(t.double() for t in vjp), inputs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v32_gates_and_local_vjp_match_cpu_golden(dtype):
    rng = torch.Generator().manual_seed(923)
    inputs = tuple(
        torch.randn(shape, generator=rng).to(dtype) for shape in [(65, 32)] * 2 + [(32,)] * 2
    )
    cotangents = tuple(torch.randn(65, 32, generator=rng) for _ in range(2))
    a, b, A_log, dt_bias = (operand.double().requires_grad_() for operand in inputs)
    golden = (-A_log.exp() * F.softplus(a + dt_bias, threshold=20), b.sigmoid())
    want_vjp = torch.autograd.grad(
        golden, (a, b, A_log, dt_bias), tuple(t.double() for t in cotangents)
    )

    operands = tuple(t.cuda().requires_grad_() for t in inputs)
    gate, beta = gdn_gates(*operands)
    assert gate.dtype == beta.dtype == torch.float32
    assert gate.shape == beta.shape == (65, 32)
    eps = torch.finfo(torch.float32).eps
    gate_ref, beta_ref = (t.detach() for t in golden)
    bound = 8 * eps * gate_ref.abs() + 2 * eps * A_log.detach().exp()
    assert ((gate.cpu().double() - gate_ref).abs() <= bound).all()
    torch.testing.assert_close(beta.cpu().double(), beta_ref, rtol=16 * eps, atol=0)

    actual_vjp = torch.autograd.grad((gate, beta), operands, tuple(t.cuda() for t in cotangents))
    _assert_vjp(tuple(t.cpu() for t in actual_vjp), want_vjp, inputs)
    _assert_fp32_reference(_fp32_gates, inputs, cotangents, (gate, beta), actual_vjp)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qk16_d128_norm_and_local_vjp_match_cpu_golden(dtype):
    rng = torch.Generator().manual_seed(924)
    for scale in (1.0, 1e-5):
        x = (torch.randn(65, 16, 128, generator=rng) * scale).to(dtype)
        dy = torch.randn(x.shape, generator=rng)
        ref = x.double().requires_grad_()
        # Append a constant lane so vector_norm includes epsilon in the sum.
        augmented = torch.cat((ref, torch.full_like(ref[..., :1], 1e-3)), dim=-1)
        golden = ref / torch.linalg.vector_norm(augmented, dim=-1, keepdim=True)
        want_dx = torch.autograd.grad(golden, ref, dy.double())[0]

        operand = x.cuda().requires_grad_()
        actual = gdn_qk_l2norm(operand)
        assert actual.shape == (65, 16, 128)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual.cpu().double(), golden.detach(), rtol=1e-6, atol=1e-7)
        dx = torch.autograd.grad(actual, operand, dy.cuda())[0]
        _assert_vjp((dx.cpu(),), (want_dx,), (x,))
        _assert_fp32_reference(_fp32_qk, (x,), (dy,), (actual,), (dx,))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qk_backward_is_bitwise_invariant_to_layout_and_packing(dtype):
    rng = torch.Generator().manual_seed(923)
    x = torch.randn(128, 1040, generator=rng).to(device="cuda", dtype=dtype).T
    dy = torch.randn(128, 1040, generator=rng).cuda().T
    assert not x.is_contiguous() and not dy.is_contiguous()

    def backward(operand, cotangent):
        operand = operand.detach().requires_grad_()
        return torch.autograd.grad(gdn_qk_l2norm(operand), operand, cotangent)[0]

    xc, dyc = x.contiguous(), dy.contiguous()
    baseline = backward(xc, dyc)
    for operand, cotangent in ((x, dyc), (xc, dy), (x, dy)):
        _assert_same_bits(backward(operand, cotangent), baseline)

    _assert_same_bits(backward(x[:1], dy[:1]), baseline[:1])
    split_dx = torch.cat([backward(a, b) for a, b in zip(x.split(127), dy.split(127), strict=True)])
    _assert_same_bits(split_dx, baseline)

    extra_x = torch.randn(17, 128, generator=rng).to(x)
    extra_dy = torch.randn(17, 128, generator=rng).to(dy)
    packed_dx = backward(torch.cat((x, extra_x)), torch.cat((dy, extra_dy)))
    _assert_same_bits(packed_dx[: len(x)], baseline)

    order = torch.randperm(len(x), generator=rng).cuda()
    _assert_same_bits(backward(x[order], dy[order])[order.argsort()], baseline)

    ref = x.cpu().double().requires_grad_()
    augmented = torch.cat((ref, torch.full_like(ref[..., :1], 1e-3)), dim=-1)
    golden = ref / torch.linalg.vector_norm(augmented, dim=-1, keepdim=True)
    (expected,) = torch.autograd.grad(golden, ref, dy.cpu().double())
    _assert_vjp((baseline.cpu(),), (expected,), (x,))


def test_zero_qk_preserves_epsilon_in_vjp():
    x = torch.zeros(1, 16, 128, device="cuda", requires_grad=True)
    normed = gdn_qk_l2norm(x)
    (dx,) = torch.autograd.grad(normed.sum(), x)
    assert torch.count_nonzero(normed) == 0
    torch.testing.assert_close(dx, torch.full_like(x, 1000.0), rtol=1e-6, atol=0)


def test_bf16_vjp_casts_after_gate_row_fold_and_qk_normalization():
    dtype = torch.bfloat16
    a = torch.full((2, 32), 32, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.zeros_like(a, requires_grad=True)
    A_log, dt_bias = (
        torch.zeros(32, device="cuda", dtype=dtype, requires_grad=True) for _ in range(2)
    )
    # The linear softplus branch gives g=-32 and da=-dg. At b=0 the beta slope
    # is 1/4. With dg=(257/256,-1), storing the rows early loses the residual.
    cotangent = torch.tensor([257 / 256, -1.0], device="cuda").view(2, 1).expand(2, 32)
    gradients = torch.autograd.grad(
        gdn_gates(a, b, A_log, dt_bias), (a, b, A_log, dt_bias), (cotangent, cotangent)
    )
    expected = (
        torch.tensor([-1.0, 1.0], dtype=dtype).view(2, 1).expand(2, 32),
        torch.tensor([0.25, -0.25], dtype=dtype).view(2, 1).expand(2, 32),
        torch.full((32,), -1 / 8, dtype=dtype),
        torch.full((32,), -1 / 256, dtype=dtype),
    )
    for actual, want in zip(gradients, expected, strict=True):
        _assert_same_bits(actual.cpu(), want)

    magnitude = 1.140625 - 1 / 1024
    for value in (magnitude, -magnitude):
        x = torch.zeros(1, 16, 128, device="cuda", dtype=dtype, requires_grad=True)
        # At the origin the Jacobian is 1000 times the identity. Rounding dy
        # early yields +/-1144 instead of +/-1136 after the final cast.
        dy = torch.full(x.shape, value, device=x.device)
        (dx,) = torch.autograd.grad(gdn_qk_l2norm(x), x, dy)
        want = torch.full(x.shape, value * 1000, dtype=dtype)
        _assert_same_bits(dx.cpu(), want)


def test_empty_tokens_have_empty_outputs_and_zero_parameter_vjp():
    a, b = (
        torch.empty(0, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(2)
    )
    A_log = torch.ones(32, device="cuda", dtype=torch.float32, requires_grad=True)
    dt_bias = torch.ones(32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k = (
        torch.empty(0, 16, 128, device="cuda", dtype=a.dtype, requires_grad=True) for _ in range(2)
    )
    outputs = (*gdn_gates(a, b, A_log, dt_bias), gdn_qk_l2norm(q), gdn_qk_l2norm(k))
    for output, operand in zip(outputs, (a, b, q, k), strict=True):
        assert output.shape == operand.shape
        assert output.dtype == torch.float32
    inputs = (a, b, A_log, dt_bias, q, k)
    for grad, operand in zip(
        torch.autograd.grad(tuple(y.sum() for y in outputs), inputs), inputs, strict=True
    ):
        torch.testing.assert_close(grad, torch.zeros_like(operand), rtol=0, atol=0)


def test_gate_softplus_boundary_uses_shifted_logits():
    # Expose loss of log1p precision in the forward while retaining the
    # numerical softplus derivative. The large cotangent keeps it observable.
    shifts = torch.tensor([-30.0, -20.0, -17.0, 0.0, 19.99, 20.0, 20.01, 80.0], device="cuda")
    bias = torch.full((32,), 0.5, device="cuda", requires_grad=True)
    a = (shifts.repeat(4).view(1, 32) - bias.detach()).requires_grad_()
    b = (
        torch.tensor([-100.0, -3.0, 0.0, 100.0], device="cuda")
        .repeat(8)
        .view(1, 32)
        .requires_grad_()
    )
    A_log = torch.zeros_like(bias, requires_grad=True)
    gate, beta = gdn_gates(a, b, A_log, bias)
    assert torch.equal(gate[0, :3], torch.zeros_like(shifts[:3]))
    assert torch.equal(gate[0, 6:8], -shifts[6:8])
    torch.testing.assert_close(gate[0, 3:6], -F.softplus(shifts[3:6]), rtol=1e-6, atol=1e-7)
    assert beta[0, 0].item() == 0.0
    assert beta[0, 3].item() == 1.0

    dg = torch.full_like(gate, 1e8)
    da, db, dA_log, dbias = torch.autograd.grad(
        (gate, beta), (a, b, A_log, bias), (dg, torch.ones_like(beta))
    )
    s64 = shifts.cpu().double().requires_grad_()
    ds = torch.autograd.grad(-F.softplus(s64, threshold=20), s64, torch.full_like(s64, 1e8))[0]
    torch.testing.assert_close(da[0, :8].cpu().double(), ds, rtol=1e-6, atol=0)
    assert torch.equal(dbias, da[0])
    assert torch.equal(dA_log, (dg * gate.detach())[0])
    assert db[0, 0].item() == db[0, 3].item() == 0.0


@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16])
def test_gate_parameter_gradients_left_fold_in_token_order(param_dtype):
    a = torch.full((4, 32), 32.0, device="cuda", dtype=torch.bfloat16)
    A_log, bias = (
        torch.zeros(32, device="cuda", dtype=param_dtype, requires_grad=True) for _ in range(2)
    )
    dg = torch.tensor([2**24, 1.0, -(2**24), 1.0], device="cuda").view(4, 1).expand_as(a)
    for order, factor in (([0, 1, 2, 3], 1), ([0, 2, 1, 3], 2)):
        gate, _ = gdn_gates(a, a, A_log, bias)
        dA_log, dbias = torch.autograd.grad(gate, (A_log, bias), dg[order])
        assert torch.equal(dA_log, torch.full_like(A_log, -32 * factor))
        assert torch.equal(dbias, torch.full_like(bias, -factor))


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 257])
def test_packed_projections_match_contiguous_and_preserve_local_bits(tokens):
    rng = torch.Generator().manual_seed(925)
    packed_qkv = torch.randn(tokens, 64, 128, generator=rng).bfloat16().cuda()
    packed_ab = torch.randn(tokens, 64, generator=rng).bfloat16().cuda()
    packed = (packed_ab[:, ::2], packed_ab[:, 1::2], packed_qkv[:, :16], packed_qkv[:, 16:32])
    params = (
        torch.randn(32, generator=rng).cuda(),
        torch.randn(32, generator=rng).bfloat16().cuda(),
    )
    cotangents = tuple(torch.randn(x.shape, generator=rng).cuda() for x in packed)

    def evaluate(operands, params, cotangents):
        a, b, q, k = (x.detach().requires_grad_() for x in operands)
        params = tuple(x.detach().requires_grad_() for x in params)
        outputs = (*gdn_gates(a, b, *params), gdn_qk_l2norm(q), gdn_qk_l2norm(k))
        gradients = torch.autograd.grad(outputs, (a, b, q, k, *params), cotangents)
        return tuple(out.detach() for out in outputs) + gradients

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = evaluate(packed, params, cotangents)
    torch.cuda.current_stream().wait_stream(stream)
    contiguous = evaluate(tuple(x.contiguous() for x in packed), params, cotangents)
    wide = evaluate(tuple(x.float() for x in packed), tuple(x.float() for x in params), cotangents)
    for got, want, wide_value in zip(actual, contiguous, wide, strict=True):
        _assert_same_bits(got, want)
        _assert_same_bits(got, wide_value.to(got.dtype))

    order = torch.arange(tokens - 1, -1, -1, device="cuda")
    reordered = evaluate(
        tuple(x[order] for x in packed), params, tuple(t[order] for t in cotangents)
    )
    for got, want in zip(actual[:8], reordered[:8], strict=True):
        _assert_same_bits(got, want[order])
    part = evaluate(tuple(x[:1] for x in packed), params, tuple(t[:1] for t in cotangents))
    for got, want in zip(actual[:8], part[:8], strict=True):
        _assert_same_bits(got[:1], want)


@pytest.mark.parametrize("other_device", [False, True], ids=["current", "noncurrent"])
def test_gates_and_qk_use_operand_device_and_selected_stream(other_device):
    current = torch.cuda.current_device()
    if other_device and torch.cuda.device_count() < 2:
        pytest.skip("two physical GPUs required for non-current placement")
    index = (current + 1) % torch.cuda.device_count() if other_device else current
    device = torch.device("cuda", index)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.device(device), torch.cuda.stream(stream):
        a = torch.full((5, 32), 21.0, device=device)
        b = torch.zeros_like(a)
        parameters = torch.zeros(32, device=device)
        x = torch.ones(5, 16, 128, device=device)

    with torch.cuda.stream(stream):
        # torch.cuda.stream selects its stream's device. Override only the active GPU.
        with torch.cuda.device(current):
            g, beta = gdn_gates(a, b, parameters, parameters)
            qk = gdn_qk_l2norm(x)
            assert torch.cuda.current_device() == current
        g, beta, qk = (result.clone() for result in (g, beta, qk))
    stream.synchronize()
    assert all(result.device == device for result in (g, beta, qk))
    torch.testing.assert_close(g.cpu(), torch.full((5, 32), -21.0))
    torch.testing.assert_close(beta.cpu(), torch.full((5, 32), 0.5))
    torch.testing.assert_close(qk.cpu(), _fp32_qk(x.cpu()))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gate_parameter_contributions_follow_canonical_token_keys(dtype):
    from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession
    from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
    from rl_engine.ops.linear_attn._gdn_preprocessing import (
        _decay_gradient_rows,
        _dt_bias_gradient_rows,
    )

    a = torch.full((4, 32), 32.0, device="cuda", dtype=dtype)
    param = torch.zeros(32, device="cuda", dtype=dtype, requires_grad=True)
    bias = param.detach().clone().requires_grad_()
    dy = torch.tensor([2.0**25, -(2.0**25), 1, 0], device="cuda").view(-1, 1).expand_as(a)
    g, _ = gdn_gates(a, torch.zeros_like(a), param, bias)
    expected = torch.autograd.grad(g, (param, bias), dy)
    contributions = (_decay_gradient_rows(g, dy), _dt_bias_gradient_rows(a, param, bias, dy))
    keys = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 3], [-1, 0]], device="cuda")
    for name, rows, want, value in zip(
        ("dA_log", "ddt_bias"), contributions, expected, (-32.0, -1.0), strict=True
    ):
        assert rows.dtype == torch.float32
        session = CanonicalBackwardSession()
        chunks = ([0, 2], [3, 1, 4])
        slots = [session.register(name, keys[chunk]) for chunk in chunks]
        padded = torch.cat((rows, torch.full_like(rows[:1], 1e30)))
        assert session.submit_rows(name, slots[1], padded[chunks[1]], reduce_rows_fp32) is None
        folded = session.submit_rows(name, slots[0], padded[chunks[0]], reduce_rows_fp32)
        session.validate_complete()
        _assert_same_bits(folded, torch.full_like(folded, value))
        _assert_same_bits(folded.to(dtype), want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("op", ["gates", "qk"])
def test_preprocessing_accepts_lazy_negative_views(dtype, op):
    generator = torch.Generator().manual_seed(923)
    shapes = [(3, 32), (3, 32), (32,), (32,)] if op == "gates" else [(3, 16, 128)]
    views = tuple(
        torch._neg_view(torch.randn(shape, generator=generator).to(device="cuda", dtype=dtype))
        for shape in shapes
    )
    dy_shape = shapes[0]
    cotangents = tuple(
        torch._neg_view(torch.randn(dy_shape, generator=generator).cuda())
        for _ in range(2 if op == "gates" else 1)
    )

    results = []
    for inputs, grad in (
        (views, cotangents),
        (tuple(t.resolve_neg() for t in views), tuple(t.resolve_neg() for t in cotangents)),
    ):
        inputs = tuple(t.detach().requires_grad_() for t in inputs)
        outputs = gdn_gates(*inputs) if op == "gates" else (gdn_qk_l2norm(*inputs),)
        results.append((*outputs, *torch.autograd.grad(outputs, inputs, grad)))

    for actual, expected in zip(*results, strict=True):
        _assert_same_bits(actual, expected)
