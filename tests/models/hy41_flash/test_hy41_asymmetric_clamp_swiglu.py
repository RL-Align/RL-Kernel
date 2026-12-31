# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash asymmetric Clamp-SwiGLU (RFC #1408 row 15)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.kernels.ops.pytorch.activation.silu_and_mul_clamp import (
    silu_and_mul_clamp,
)
from rl_engine.models.hy41_flash.asymmetric_clamp_swiglu import (
    HY41_MOE_INTERMEDIATE_SIZE,
    HY41_SWIGLU_LIMIT,
    HYV4FlashAsymmetricClampSwiGLU,
    asymmetric_clamp_swiglu_bwd_reference,
    asymmetric_clamp_swiglu_reference,
    hy41_asymmetric_clamp_swiglu,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_boundary_values_and_derivatives(dtype: torch.dtype, packed: bool) -> None:
    vals = [-20.0, -15.0, -10.5, -10.0, -9.5, 0.0, 9.5, 10.0, 10.5, 20.0]
    g_grid, u_grid = torch.meshgrid(
        torch.tensor(vals, device="cuda", dtype=dtype),
        torch.tensor(vals, device="cuda", dtype=dtype),
        indexing="ij",
    )
    gate_vals = g_grid.reshape(-1)
    up_vals = u_grid.reshape(-1)
    dout = torch.linspace(-1.5, 2.0, gate_vals.numel(), device="cuda", dtype=dtype)

    if packed:
        packed_in = torch.stack([gate_vals, up_vals], dim=-1).contiguous().requires_grad_(True)
        out = hy41_asymmetric_clamp_swiglu(gate_up=packed_in, swiglu_limit=HY41_SWIGLU_LIMIT)
        out.backward(dout.unsqueeze(-1))
        out = out.squeeze(-1)
        dgate, dup = packed_in.grad.chunk(2, dim=-1)
        dgate = dgate.squeeze(-1)
        dup = dup.squeeze(-1)
    else:
        g_in = gate_vals.clone().requires_grad_(True)
        u_in = up_vals.clone().requires_grad_(True)
        out = hy41_asymmetric_clamp_swiglu(gate=g_in, up=u_in, swiglu_limit=HY41_SWIGLU_LIMIT)
        out.backward(dout)
        dgate, dup = g_in.grad, u_in.grad

    ref_out = asymmetric_clamp_swiglu_reference(gate_vals, up_vals, HY41_SWIGLU_LIMIT)
    ref_dgate, ref_dup = asymmetric_clamp_swiglu_bwd_reference(
        dout, gate_vals, up_vals, HY41_SWIGLU_LIMIT
    )

    atol = 1e-5 if dtype == torch.float32 else 0.0
    assert (out.float() - ref_out.float()).abs().max().item() <= atol
    assert (dgate.float() - ref_dgate.float()).abs().max().item() <= atol
    assert (dup.float() - ref_dup.float()).abs().max().item() <= atol

    # Exact zero gradients on clamped regions.
    clamped_gate = gate_vals.float() >= HY41_SWIGLU_LIMIT
    clamped_up = up_vals.float().abs() >= HY41_SWIGLU_LIMIT
    assert torch.all(dgate[clamped_gate] == 0)
    assert torch.all(dup[clamped_up] == 0)

    # gate < -limit must remain active (NOT clamped!).
    neg_tail = (gate_vals.float() == -15.0) & (up_vals.float() == 9.5) & (dout.float().abs() > 1e-3)
    assert neg_tail.any()
    assert torch.all(dgate[neg_tail] != 0)


def test_gradcheck_interior_fp32_reference() -> None:
    gate = torch.tensor([-12.3, -10.5, -3.2, 0.4, 5.7, 9.2], device="cuda", dtype=torch.float32)
    up = torch.tensor([-9.1, 2.3, -0.7, 4.1, -6.5, 8.8], device="cuda", dtype=torch.float32)
    gate.requires_grad_(True)
    up.requires_grad_(True)
    out = hy41_asymmetric_clamp_swiglu(gate=gate, up=up, swiglu_limit=HY41_SWIGLU_LIMIT)
    dout = torch.randn_like(out)
    out.backward(dout)

    # Verify against autograd of FP64 reference.
    g64 = gate.detach().double().requires_grad_(True)
    u64 = up.detach().double().requires_grad_(True)
    ref64 = F.silu(torch.clamp(g64, max=HY41_SWIGLU_LIMIT)) * torch.clamp(
        u64, min=-HY41_SWIGLU_LIMIT, max=HY41_SWIGLU_LIMIT
    )
    ref64.backward(dout.double())
    assert (gate.grad.double() - g64.grad).abs().max().item() < 1e-5
    assert (up.grad.double() - u64.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_row_permutation_and_batch_invariance_bitwise(dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cuda").manual_seed(20261228)
    tokens = 37
    width = HY41_MOE_INTERMEDIATE_SIZE
    gate = (torch.randn(tokens, width, generator=gen, device="cuda") * 8.0).to(dtype)
    up = (torch.randn(tokens, width, generator=gen, device="cuda") * 8.0).to(dtype)
    dout = (torch.randn(tokens, width, generator=gen, device="cuda")).to(dtype)

    perm = torch.randperm(tokens, generator=gen, device="cuda")
    inv_perm = torch.argsort(perm)

    mod = HYV4FlashAsymmetricClampSwiGLU(HY41_SWIGLU_LIMIT)

    g1 = gate.clone().requires_grad_(True)
    u1 = up.clone().requires_grad_(True)
    y1 = mod(gate=g1, up=u1)
    y1.backward(dout)

    g2 = gate[perm].clone().requires_grad_(True)
    u2 = up[perm].clone().requires_grad_(True)
    y2 = mod(gate=g2, up=u2)
    y2.backward(dout[perm])

    assert torch.equal(y1, y2[inv_perm])
    assert torch.equal(g1.grad, g2.grad[inv_perm])
    assert torch.equal(u1.grad, u2.grad[inv_perm])

    # Batch-size invariance: single row equals row inside full batch.
    row_idx = 11
    gs = gate[row_idx : row_idx + 1].clone().requires_grad_(True)
    us = up[row_idx : row_idx + 1].clone().requires_grad_(True)
    ys = mod(gate=gs, up=us)
    ys.backward(dout[row_idx : row_idx + 1])
    assert torch.equal(y1[row_idx : row_idx + 1], ys)
    assert torch.equal(g1.grad[row_idx : row_idx + 1], gs.grad)
    assert torch.equal(u1.grad[row_idx : row_idx + 1], us.grad)


def test_negative_controls_and_validation() -> None:
    # (a) Symmetric gate clamping diverges from asymmetric Hy4.1-flash on gate < -limit.
    gate = torch.tensor([-15.0, -12.0, -10.5, 5.0, 12.0], device="cuda", dtype=torch.float32)
    up = torch.tensor([2.0, -3.0, 4.0, 1.5, 2.0], device="cuda", dtype=torch.float32)
    dout = torch.ones_like(gate)

    g_asym = gate.clone().requires_grad_(True)
    u_asym = up.clone().requires_grad_(True)
    y_asym = hy41_asymmetric_clamp_swiglu(gate=g_asym, up=u_asym, swiglu_limit=HY41_SWIGLU_LIMIT)
    y_asym.backward(dout)

    g_sym = gate.clone().requires_grad_(True)
    u_sym = up.clone().requires_grad_(True)
    y_sym = F.silu(torch.clamp(g_sym, min=-HY41_SWIGLU_LIMIT, max=HY41_SWIGLU_LIMIT)) * torch.clamp(
        u_sym, min=-HY41_SWIGLU_LIMIT, max=HY41_SWIGLU_LIMIT
    )
    y_sym.backward(dout)

    assert (y_asym - y_sym).abs().max().item() > 1e-4
    assert (g_asym.grad[:3] - g_sym.grad[:3]).abs().max().item() > 1e-5
    assert torch.all(g_sym.grad[:3] == 0)
    assert torch.all(g_asym.grad[:3] != 0)

    # (b) Boundary straight-through derivative (wrongly non-zero at clamped region) fails.
    g_bound = torch.tensor([10.0, 12.0], device="cuda", dtype=torch.float32)
    u_bound = torch.tensor([10.0, -12.0], device="cuda", dtype=torch.float32)
    d_g, d_u = asymmetric_clamp_swiglu_bwd_reference(
        torch.ones_like(g_bound), g_bound, u_bound, HY41_SWIGLU_LIMIT
    )
    assert torch.all(d_g == 0)
    assert torch.all(d_u == 0)
    naive_dgate = torch.ones_like(g_bound) * u_bound.clamp(-10.0, 10.0) * 1.0
    assert not torch.equal(d_g, naive_dgate)

    # (c) Input validation.
    with pytest.raises(ValueError, match="finite and > 0"):
        hy41_asymmetric_clamp_swiglu(gate=gate, up=up, swiglu_limit=0.0)
    with pytest.raises(ValueError, match="finite and > 0"):
        hy41_asymmetric_clamp_swiglu(gate=gate, up=up, swiglu_limit=float("nan"))
    with pytest.raises(ValueError, match="even"):
        hy41_asymmetric_clamp_swiglu(gate_up=torch.zeros(4, 5, device="cuda", dtype=torch.float32))
    with pytest.raises(ValueError, match="share shape"):
        hy41_asymmetric_clamp_swiglu(gate=gate, up=up[:3])
    with pytest.raises(TypeError, match="share dtype"):
        hy41_asymmetric_clamp_swiglu(gate=gate, up=up.bfloat16())


def test_dsv4_default_clamp_swiglu_untouched() -> None:
    # Ensure DeepSeek-V4 shared-expert silu_and_mul_with_clamp stays intact.
    x = torch.randn(8, 2 * 64, device="cuda", dtype=torch.bfloat16)
    y = silu_and_mul_clamp(x, limit=10.0)
    assert y.shape == (8, 64)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
