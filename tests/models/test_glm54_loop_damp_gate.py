# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for GLM-5.4 LoopLM damp gate (RFC #1388 row 22)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.glm_loop.damp_gate import (
    GLM54_HIDDEN_SIZE,
    GlmLoopDampGates,
    damp_gate_module_name,
    default_damp_gate_eps,
    glm_loop_damp_gate,
    glm_loop_damp_gate_reference_fp64,
    miles_damp_gate_reference,
)

_REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _assert_bytes(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _limit(op_class: str, dtype: torch.dtype, *, gradient: bool = False):
    return resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class=op_class,
        dtype=dtype,
    )


def test_damp_gate_naming_eps_and_miles_init_cpu():
    """CPU-runnable metadata, Miles init (beta = 1/cycles), and eps checks."""
    assert damp_gate_module_name(0) == "loop_region_gate_1_0"
    assert damp_gate_module_name(1) == "loop_region_gate_1_1"
    with pytest.raises(ValueError):
        damp_gate_module_name(-1)

    assert default_damp_gate_eps(torch.bfloat16) == float(torch.finfo(torch.bfloat16).eps)
    assert default_damp_gate_eps(torch.float32) == float(torch.finfo(torch.float32).eps)

    for cycles in (1, 2, 3):
        gates = GlmLoopDampGates(hidden_size=64, cycles=cycles, sequence_parallel=True)
        assert len(gates) == cycles
        for g in gates:
            assert torch.equal(g.linear.weight, torch.zeros_like(g.linear.weight))
            expected_beta = 1.0 / cycles if cycles > 1 else 0.5
            actual_beta = float(torch.sigmoid(g.linear.bias).item())
            assert math.isclose(actual_beta, expected_beta, rel_tol=1e-6, abs_tol=1e-6)
            assert g.linear.weight.sequence_parallel is True
            assert g.linear.bias.sequence_parallel is True


@_REQUIRES_CUDA
@pytest.mark.parametrize("tokens,hidden", [(1, 6144), (7, 6144), (64, 6144), (129, 256)])
def test_damp_gate_accuracy_prerounding_and_backward(tokens, hidden):
    """Verify BF16 & FP32 pre-rounding forward and all 4 gradients against FP64."""
    g = torch.Generator(device="cuda").manual_seed(1000 + tokens + hidden)
    x = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()
    y = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()
    w = (torch.randn((1, hidden), device="cuda", generator=g) / math.sqrt(hidden)).bfloat16()
    b = torch.tensor([0.25], device="cuda", dtype=torch.bfloat16)

    # Scale dout so RMS(dW) ~ O(1) across token counts and zero/-dW negative controls fail.
    dout_scale = 1.0 / math.sqrt(max(tokens * hidden, 1)) * 4.0
    dout = (torch.randn((tokens, hidden), device="cuda", generator=g) * dout_scale).bfloat16()

    # Strict BF16 path (pinned gate_dtype=bf16, cast_gate_input=True, out_dtype=bf16).
    x_bf = x.clone().requires_grad_(True)
    y_bf = y.clone().requires_grad_(True)
    w_bf = w.clone().requires_grad_(True)
    b_bf = b.clone().requires_grad_(True)
    out_bf, beta_bf = glm_loop_damp_gate(x_bf, y_bf, w_bf, b_bf, return_beta=True)
    dx_bf, dy_bf, dw_bf, db_bf = torch.autograd.grad(out_bf, (x_bf, y_bf, w_bf, b_bf), dout)

    # Pre-rounding FP32 path on the same BF16 inputs.
    x_f32 = x.float().requires_grad_(True)
    y_f32 = y.float().requires_grad_(True)
    w_f32 = w.float().requires_grad_(True)
    b_f32 = b.float().requires_grad_(True)
    eps_bf16 = default_damp_gate_eps(torch.bfloat16)
    out_f32, beta_f32 = glm_loop_damp_gate(
        x_f32,
        y_f32,
        w_f32,
        b_f32,
        eps=eps_bf16,
        gate_dtype=torch.float32,
        out_dtype=torch.float32,
        cast_gate_input=False,
        return_beta=True,
    )
    dx_f32, dy_f32, dw_f32, db_f32 = torch.autograd.grad(
        out_f32, (x_f32, y_f32, w_f32, b_f32), dout.float()
    )

    # Independent FP64 golden with the exact same eps.
    x_d = x.double().requires_grad_(True)
    y_d = y.double().requires_grad_(True)
    w_d = w.double().requires_grad_(True)
    b_d = b.double().requires_grad_(True)
    out_ref, beta_ref = glm_loop_damp_gate_reference_fp64(x_d, y_d, w_d, b_d, eps=eps_bf16)
    dx_ref, dy_ref, dw_ref, db_ref = torch.autograd.grad(
        out_ref, (x_d, y_d, w_d, b_d), dout.double()
    )

    lim_bf = _limit("reduction", torch.bfloat16)
    lim_f32 = _limit("reduction", torch.float32)
    lim_bf_g = _limit("reduction", torch.bfloat16, gradient=True)
    lim_f32_g = _limit("reduction", torch.float32, gradient=True)

    torch.testing.assert_close(out_bf.float(), out_ref.float(), atol=lim_bf.atol, rtol=lim_bf.rtol)
    torch.testing.assert_close(
        beta_bf.float(), beta_ref.float(), atol=lim_bf.atol, rtol=lim_bf.rtol
    )
    torch.testing.assert_close(out_f32, out_ref.float(), atol=lim_f32.atol, rtol=lim_f32.rtol)
    torch.testing.assert_close(beta_f32, beta_ref.float(), atol=lim_f32.atol, rtol=lim_f32.rtol)

    for actual, ref in (
        (dx_bf, dx_ref),
        (dy_bf, dy_ref),
        (dw_bf, dw_ref),
        (db_bf, db_ref),
    ):
        torch.testing.assert_close(
            actual.float(), ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
        )
    for actual, ref in (
        (dx_f32, dx_ref),
        (dy_f32, dy_ref),
        (dw_f32, dw_ref),
        (db_f32, db_ref),
    ):
        torch.testing.assert_close(actual, ref.float(), atol=lim_f32_g.atol, rtol=lim_f32_g.rtol)

    # Check Miles reference parity on BF16.
    linear_ref = nn.Linear(hidden, 1, bias=True, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        linear_ref.weight.copy_(w)
        linear_ref.bias.copy_(b)
    out_miles, beta_miles = miles_damp_gate_reference(x, y, linear_ref)
    torch.testing.assert_close(
        out_bf.float(), out_miles.float(), atol=lim_bf.atol, rtol=lim_bf.rtol
    )
    torch.testing.assert_close(
        beta_bf.float(), beta_miles.float(), atol=lim_bf.atol, rtol=lim_bf.rtol
    )


@_REQUIRES_CUDA
def test_damp_gate_dw_sensitivity_and_rmsnorm_branch_negative_controls():
    """Verify dW sensitivity (zeros/-dW fail) and that omitting RMSNorm dx branch fails."""
    tokens, hidden = 32, GLM54_HIDDEN_SIZE
    g = torch.Generator(device="cuda").manual_seed(2026)
    x = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()
    y = (x.float() + 1.5 * torch.randn((tokens, hidden), device="cuda", generator=g)).bfloat16()
    w = (torch.randn((1, hidden), device="cuda", generator=g) / math.sqrt(hidden)).bfloat16()
    b = torch.tensor([-0.3], device="cuda", dtype=torch.bfloat16)
    # Construct dout aligned with (y - x) and scaled so RMS(dw_ref) ~ 1 and RMSNorm dx is clear.
    dout = ((y.float() - x.float()) / (0.45 * hidden * math.sqrt(tokens))).bfloat16()

    x_bf = x.clone().requires_grad_(True)
    w_bf = w.clone().requires_grad_(True)
    out_bf, beta_bf = glm_loop_damp_gate(x_bf, y, w_bf, b, return_beta=True)
    dx_bf, dw_bf = torch.autograd.grad(out_bf, (x_bf, w_bf), dout)

    eps_bf16 = default_damp_gate_eps(torch.bfloat16)
    x_d = x.double().requires_grad_(True)
    w_d = w.double().requires_grad_(True)
    out_ref, _ = glm_loop_damp_gate_reference_fp64(x_d, y.double(), w_d, b.double(), eps=eps_bf16)
    dx_ref, dw_ref = torch.autograd.grad(out_ref, (x_d, w_d), dout.double())

    lim_bf_g = _limit("reduction", torch.bfloat16, gradient=True)
    dw_rms = float(dw_ref.pow(2).mean().sqrt().item())
    assert dw_rms >= 0.5, f"expected non-trivial RMS(dw_ref), got {dw_rms:.4f}"
    torch.testing.assert_close(
        dw_bf.float(), dw_ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
    )
    for bad_dw in (torch.zeros_like(dw_bf), -dw_bf):
        with pytest.raises(AssertionError):
            torch.testing.assert_close(
                bad_dw.float(), dw_ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
            )

    # Negative control: blend-only dx = (1 - beta) * dout (omitting gate/RMSNorm branch) must fail.
    dx_blend_only = (1.0 - beta_bf.float()) * dout.float()
    lim_f32_g = _limit("reduction", torch.float32, gradient=True)
    assert not torch.allclose(
        dx_blend_only, dx_ref.float(), atol=lim_f32_g.atol, rtol=lim_f32_g.rtol
    )

    # Negative control: wrong eps (1e-5 instead of finfo(bf16).eps = 0.0078125) on small-norm x.
    x_small = (x.float() * 0.05).bfloat16()
    out_right = glm_loop_damp_gate(
        x_small, y, w, b, gate_dtype=torch.float32, out_dtype=torch.float32
    )
    out_wrong_eps = glm_loop_damp_gate(
        x_small, y, w, b, eps=1e-5, gate_dtype=torch.float32, out_dtype=torch.float32
    )
    lim_f32 = _limit("reduction", torch.float32)
    assert not torch.allclose(out_right, out_wrong_eps, atol=lim_f32.atol, rtol=lim_f32.rtol)


@_REQUIRES_CUDA
def test_damp_gate_two_cycles_chain_and_distinct_gates():
    """Verify cycle 0 -> gate 0 -> cycle 1 -> gate 1 chaining and distinct gate gradients."""
    tokens, hidden = 16, GLM54_HIDDEN_SIZE
    g = torch.Generator(device="cuda").manual_seed(54)
    gates = GlmLoopDampGates(hidden_size=hidden, cycles=2, dtype=torch.bfloat16, device="cuda")
    # Give gate 0 and gate 1 distinct parameters so swapping them changes the output.
    with torch.no_grad():
        gates[0].linear.weight.copy_(
            (torch.randn((1, hidden), device="cuda", generator=g) / math.sqrt(hidden)).bfloat16()
        )
        gates[0].linear.bias.fill_(0.6)
        gates[1].linear.weight.copy_(
            (torch.randn((1, hidden), device="cuda", generator=g) / math.sqrt(hidden)).bfloat16()
        )
        gates[1].linear.bias.fill_(-0.8)

    x0 = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16().requires_grad_(True)
    # Synthetic deterministic transforms standing in for the 28 shared core layers.
    delta0 = (torch.randn((tokens, hidden), device="cuda", generator=g) * 0.5).bfloat16()
    delta1 = (torch.randn((tokens, hidden), device="cuda", generator=g) * 0.5).bfloat16()

    y0 = (x0 + delta0).bfloat16()
    x1, beta0 = gates.apply_cycle(0, x0, y0, return_beta=True)
    y1 = (x1 + delta1).bfloat16()
    x2, beta1 = gates.apply_cycle(1, x1, y1, return_beta=True)

    # Cycle 0 output is cycle 1's input; gate 0 and gate 1 produce distinct betas.
    assert not torch.equal(beta0.view(torch.int16), beta1.view(torch.int16))

    # Swapping gate 0 and gate 1 must change the coda input.
    with torch.no_grad():
        x1_swap = gates.apply_cycle(1, x0.detach(), y0.detach())
        x2_swap = gates.apply_cycle(0, x1_swap, (x1_swap + delta1).bfloat16())
        assert not torch.equal(x2.detach().view(torch.int16), x2_swap.view(torch.int16))

    # Gradients flow back through both gates and into the initial cycle input x0.
    loss = x2.float().pow(2).mean()
    grads = torch.autograd.grad(
        loss,
        (
            x0,
            gates[0].linear.weight,
            gates[0].linear.bias,
            gates[1].linear.weight,
            gates[1].linear.bias,
        ),
    )
    for grad in grads:
        assert torch.isfinite(grad).all() and float(grad.float().abs().max().item()) > 0.0


@_REQUIRES_CUDA
def test_damp_gate_batch_invariance_and_repeatability():
    """Each token row's out, beta, dx, and dy are bitwise invariant to batch size & order."""
    tokens, hidden = 64, GLM54_HIDDEN_SIZE
    g = torch.Generator(device="cuda").manual_seed(777)
    x = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()
    y = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()
    w = (torch.randn((1, hidden), device="cuda", generator=g) / math.sqrt(hidden)).bfloat16()
    b = torch.tensor([0.1], device="cuda", dtype=torch.bfloat16)
    dout = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()

    def _run(xi, yi, di):
        xr = xi.clone().requires_grad_(True)
        yr = yi.clone().requires_grad_(True)
        wr = w.clone().requires_grad_(True)
        br = b.clone().requires_grad_(True)
        out, beta = glm_loop_damp_gate(xr, yr, wr, br, return_beta=True)
        dx, dy, dw, db = torch.autograd.grad(out, (xr, yr, wr, br), di)
        return out.detach(), beta.detach(), dx, dy, dw, db

    r1 = _run(x, y, dout)
    r2 = _run(x, y, dout)
    for a, c in zip(r1, r2, strict=True):
        _assert_bytes(a, c)

    # Single-token calls match the batched output & input gradients bit-for-bit.
    for idx in (0, 13, 31, 63):
        o_s, b_s, dx_s, dy_s, _, _ = _run(x[idx : idx + 1], y[idx : idx + 1], dout[idx : idx + 1])
        _assert_bytes(o_s, r1[0][idx : idx + 1])
        _assert_bytes(b_s, r1[1][idx : idx + 1])
        _assert_bytes(dx_s, r1[2][idx : idx + 1])
        _assert_bytes(dy_s, r1[3][idx : idx + 1])

    # Permuted batch matches bit-for-bit after unshuffling.
    perm = torch.randperm(tokens, generator=g, device="cuda")
    inv = perm.argsort()
    o_p, b_p, dx_p, dy_p, _, _ = _run(x[perm], y[perm], dout[perm])
    _assert_bytes(o_p[inv], r1[0])
    _assert_bytes(b_p[inv], r1[1])
    _assert_bytes(dx_p[inv], r1[2])
    _assert_bytes(dy_p[inv], r1[3])
