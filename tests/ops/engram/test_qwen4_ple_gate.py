# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gate semantic tests on CPU and prepared CUDA forward/backward qualification."""

import pytest
import torch

from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_gate_cuda
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import ple_gate_reference
from tests.ops.engram.qwen4_ple_vjp_oracle import assert_same_bits, gate_oracle

GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA CUDA required"
)


def inputs(tokens=3, streams=4, width=7, dtype=torch.float64, device="cpu"):
    g = torch.Generator().manual_seed(92311)

    def rand(*shape):
        return (torch.randn(shape, generator=g) * 0.2).to(device=device, dtype=dtype)

    return (
        rand(tokens, streams, width),
        rand(tokens, width),
        rand(tokens, streams, width),
        rand(streams, width),
        rand(streams, width),
        rand(streams, width),
    )


def test_gate_gradcheck_all_six_inputs():
    args = tuple(t.requires_grad_() for t in inputs(tokens=2, streams=2, width=3))
    assert torch.autograd.gradcheck(ple_gate_reference, args, fast_mode=True)


def test_zero_dot_has_half_gate_and_zero_key_query_derivative():
    key, value, hidden, nk, nq, nc = inputs()
    key.zero_()
    args = tuple(t.requires_grad_() for t in (key, value, hidden, nk, nq, nc))
    gated, normed = ple_gate_reference(*args)
    assert torch.equal(gated, (value[:, None] * 0.5).expand_as(gated))
    grads = torch.autograd.grad(gated.sum() + normed.sum(), args)
    for i in (0, 2, 3, 4):
        assert torch.count_nonzero(grads[i]) == 0
    assert all(torch.isfinite(grad).all() for grad in grads)


def test_norm_weight_minus_one_zeroes_normalized_output_only():
    args = list(inputs())
    args[-1] = -torch.ones_like(args[-1])
    gated, normed = ple_gate_reference(*args)
    assert torch.count_nonzero(gated) > 0
    assert torch.count_nonzero(normed) == 0


@pytest.mark.parametrize("eps", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_norm_epsilon(eps):
    with pytest.raises(ValueError, match="positive and finite"):
        ple_gate_reference(*inputs(), eps=eps)


def test_mismatched_value_shape_rejected():
    args = list(inputs())
    args[1] = args[1][:, :1]
    with pytest.raises(ValueError, match="mismatch"):
        ple_gate_reference(*args)


@GPU
@pytest.mark.cuda_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens,width", [(0, 13), (1, 2048), (7, 13), (17, 2048)])
def test_cuda_gate_outputs_and_saved_intermediate_backward(dtype, tokens, width):
    args = tuple(
        t.requires_grad_() for t in inputs(tokens=tokens, width=width, dtype=dtype, device="cuda")
    )
    actual = ple_gate_cuda(*args)
    expected = ple_gate_reference(*args)
    # Provisional comparison tolerances, not the project's final strict gate.
    tol = 0.03 if dtype == torch.bfloat16 else 2e-5
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)
    # Hold upstream gradients fixed: a nonlinear loss would compare different
    # gradients if the two forward implementations round differently.
    dys = tuple(torch.randn_like(out) for out in actual)
    da = torch.autograd.grad(actual, args, dys)
    de = torch.autograd.grad(gate_oracle(*args), args, dys)
    for got, want in zip(da, de, strict=True):
        torch.testing.assert_close(
            got,
            want,
            rtol=0.03 if dtype == torch.bfloat16 else 3e-4,
            atol=0.04 if dtype == torch.bfloat16 else 3e-4,
        )


@GPU
@pytest.mark.cuda_only
def test_cuda_forward_batch_invariance_and_strided_inputs():
    args = inputs(tokens=7, width=2048, dtype=torch.bfloat16, device="cuda")
    whole = ple_gate_cuda(*args)
    for positions in (slice(2, 3), slice(None, None, 2)):
        part = ple_gate_cuda(*(t[positions] for t in args[:3]), *args[3:])
        for got, all_rows in zip(part, whole, strict=True):
            assert torch.equal(got.view(torch.int16), all_rows[positions].view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_vjp_oracle_preserves_semantic_forward(dtype):
    args = inputs(dtype=dtype)
    for got, want in zip(gate_oracle(*args), ple_gate_reference(*args), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_vjp_oracle_fp64_gradcheck():
    args = tuple(t.requires_grad_() for t in inputs(tokens=2, streams=2, width=3))
    assert torch.autograd.gradcheck(gate_oracle, args, fast_mode=True)


@GPU
@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("use", ["gated", "normalized", "both"])
def test_cuda_gate_unused_outputs_and_repeatability(tokens, use):
    args = tuple(
        t.requires_grad_() for t in inputs(tokens=tokens, dtype=torch.float32, device="cuda")
    )
    gradients = []
    for _ in range(2):
        outputs = ple_gate_cuda(*args)
        chosen = outputs if use == "both" else (outputs[0 if use == "gated" else 1],)
        gradients.append(
            torch.autograd.grad(
                chosen, args, tuple(torch.ones_like(t) for t in chosen), allow_unused=True
            )
        )
    for a, b in zip(*gradients, strict=True):
        if a is None:
            assert b is None
        else:
            assert_same_bits(a, b)
    assert (gradients[0][-1] is None) == (use == "gated")


@GPU
def test_cuda_gate_zero_dot_and_activation_gradient_batch_invariance():
    args = tuple(
        t.requires_grad_() for t in inputs(tokens=7, width=13, dtype=torch.float32, device="cuda")
    )
    with torch.no_grad():
        args[0].zero_()
    outputs = ple_gate_cuda(*args)
    grads = torch.autograd.grad(outputs, args, tuple(torch.ones_like(t) for t in outputs))
    for i in (0, 2, 3, 4):
        assert torch.count_nonzero(grads[i]) == 0
    subset = tuple(t[2:3].detach().requires_grad_() for t in args[:3]) + args[3:]
    part = ple_gate_cuda(*subset)
    dp = torch.autograd.grad(part, subset, tuple(torch.ones_like(t) for t in part))
    for a, b in zip(dp[:3], grads[:3], strict=True):
        assert_same_bits(a, b[2:3])


@GPU
def test_cuda_gate_nonzero_gradient_batch_invariance():
    args = tuple(
        t.requires_grad_()
        for t in inputs(tokens=7, width=2048, dtype=torch.bfloat16, device="cuda")
    )
    outputs = ple_gate_cuda(*args)
    upstream = tuple(torch.randn_like(t) for t in outputs)
    gradients = torch.autograd.grad(outputs, args, upstream)
    subset = tuple(t[::2].detach().requires_grad_() for t in args[:3]) + args[3:]
    part = ple_gate_cuda(*subset)
    partial = torch.autograd.grad(part, subset, tuple(t[::2] for t in upstream))
    for a, b in zip(partial[:3], gradients[:3], strict=True):
        assert_same_bits(a, b[::2])


@GPU
def test_cuda_gate_fp32_directional_derivative_all_inputs():
    args = tuple(
        t.requires_grad_()
        for t in inputs(tokens=2, streams=2, width=7, dtype=torch.float32, device="cuda")
    )
    # Keep this finite-difference stencil away from the signed-sqrt cusp. The
    # original random fixture has |dot| ~= 0.000635; a 0.001 step can cross it.
    # Both signs are covered, with a reproducible direction for each input.
    with torch.no_grad():
        args[0].copy_(args[2] * 0.8 + args[0] * 0.1)
        args[0][:, 0].neg_()
    generator = torch.Generator().manual_seed(92314)
    output = ple_gate_cuda(*args)
    upstream = tuple(torch.full_like(t, 0.125) for t in output)
    grads = torch.autograd.grad(output, args, upstream)
    step = 0.001
    for i, grad in enumerate(grads):
        direction = torch.randn(args[i].shape, generator=generator).to(args[i].device) * 0.1
        plus, minus = list(args), list(args)
        plus[i], minus[i] = args[i] + step * direction, args[i] - step * direction
        yp, ym = ple_gate_cuda(*plus), ple_gate_cuda(*minus)
        finite = sum(((a - b) * u).sum() for a, b, u in zip(yp, ym, upstream, strict=True)) / (
            2 * step
        )
        analytic = (grad * direction).sum()
        torch.testing.assert_close(analytic, finite, rtol=0.003, atol=0.0003)


@GPU
def test_cuda_gate_near_zero_dot_matches_independent_vjp():
    args = tuple(
        t.requires_grad_()
        for t in inputs(tokens=2, streams=2, width=7, dtype=torch.float32, device="cuda")
    )
    actual = ple_gate_cuda(*args)
    oracle = gate_oracle(*args)
    upstream = tuple(torch.full_like(t, 0.125) for t in actual)
    got = torch.autograd.grad(actual, args, upstream)
    expected = torch.autograd.grad(oracle, args, upstream)
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=3e-4, atol=1e-4)
