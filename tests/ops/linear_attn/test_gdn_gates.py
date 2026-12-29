# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 22: GDN decay/beta gates and Q/K L2 norm on CUDA."""

import math

import pytest
import torch

from rl_engine.ops.linear_attn import gdn_gates, gdn_qk_l2norm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"


def _oracle(a, b, A_log, dt_bias):
    x = a.double() + dt_bias.double()
    softplus = torch.where(x <= 20, torch.log1p(torch.exp(torch.clamp(x, max=20))), x)
    return -torch.exp(A_log.double()) * softplus, torch.sigmoid(b.double())


def _ulps(got, want):
    spacing = torch.finfo(torch.float32).eps * want.abs().clamp_min(torch.finfo(torch.float32).tiny)
    return ((got.double() - want) / spacing).abs().max().item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gates_match_float64_oracle(dtype):
    g = torch.Generator().manual_seed(1)
    a = (torch.randn(257, 32, generator=g) * 6).to(dtype).to(DEV)
    b = (torch.randn(257, 32, generator=g) * 6).to(dtype).to(DEV)
    A_log = torch.empty(32).uniform_(0, math.log(16), generator=g).to(DEV)
    dt_bias = torch.randn(32, generator=g).to(DEV)
    gate, beta = gdn_gates(a, b, A_log, dt_bias)
    assert gate.dtype == beta.dtype == torch.float32
    want_g, want_beta = _oracle(a, b, A_log, dt_bias)
    # The decode-kernel softplus is log(1 + exp(x)): rounding 1 + exp(x) costs up
    # to one FP32 ULP of 1 in absolute terms, so for x << 0 the *relative* error
    # of g grows while its absolute error stays below exp(A_log) * 2**-23
    # (plus a few ULPs from tl.exp/tl.log). beta has a plain ULP budget.
    eps = torch.finfo(torch.float32).eps
    bound = 8 * eps * want_g.abs() + 2 * eps * torch.exp(A_log.double())
    assert bool(((gate.double() - want_g).abs() <= bound).all())
    # tl.sigmoid (1 / (1 + exp(-x)) with approximate exp) measured <= 11 ULPs on B200.
    assert _ulps(beta, want_beta) < 16


def test_softplus_threshold_branch_and_extremes_stay_finite():
    a = torch.tensor([[-1e4, -30.0, 19.99, 20.0, 20.01, 80.0, 1e4]], device=DEV)
    b = torch.tensor([[-1e4, -30.0, 0.0, 0.0, 0.0, 30.0, 1e4]], device=DEV)
    zeros = torch.zeros(7, device=DEV)
    gate, beta = gdn_gates(a, b, zeros, zeros)
    assert torch.isfinite(gate).all() and torch.isfinite(beta).all()
    # Above 20 the softplus is the identity, so g = -x exactly (exp(0) = 1).
    assert torch.equal(gate[0, 4:], -a[0, 4:])
    assert gate[0, 0].item() == 0.0 or gate[0, 0].item() > -1e-30
    assert beta[0, 0].item() == 0.0 and beta[0, -1].item() == 1.0


def test_bf16_parameters_equal_exactly_widened_fp32_parameters():
    """Qwen3.6 stores A_log/dt_bias in BF16; widening is exact, so gates agree bitwise."""
    g = torch.Generator().manual_seed(2)
    a = torch.randn(64, 32, generator=g).bfloat16().to(DEV)
    b = torch.randn(64, 32, generator=g).bfloat16().to(DEV)
    A_log = torch.randn(32, generator=g).bfloat16().to(DEV)
    dt_bias = torch.randn(32, generator=g).bfloat16().to(DEV)
    low = gdn_gates(a, b, A_log, dt_bias)
    wide = gdn_gates(a, b, A_log.float(), dt_bias.float())
    for x, y in zip(low, wide):
        assert torch.equal(x.view(torch.int32), y.view(torch.int32))


def test_gates_are_row_and_batch_invariant():
    g = torch.Generator().manual_seed(3)
    a = torch.randn(300, 32, generator=g).to(DEV)
    b = torch.randn(300, 32, generator=g).to(DEV)
    p = torch.randn(32, generator=g).to(DEV)
    full = gdn_gates(a, b, p, p)
    part = gdn_gates(a[123:124], b[123:124], p, p)
    strided = gdn_gates(a.T.contiguous().T, b, p, p)
    for x, y, z in zip(full, part, strided):
        assert torch.equal(x[123:124], y)
        assert torch.equal(x, z)


def test_l2norm_matches_float64_and_is_row_invariant():
    g = torch.Generator().manual_seed(4)
    x = (torch.randn(5, 16, 128, generator=g) * 3).bfloat16().to(DEV)
    y = gdn_qk_l2norm(x)
    want = x.double() / torch.sqrt((x.double() ** 2).sum(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(y.double(), want, rtol=1e-6, atol=1e-7)
    assert torch.equal(gdn_qk_l2norm(x[2:3, 7:8]), y[2:3, 7:8])
    zero = gdn_qk_l2norm(torch.zeros(1, 128, device=DEV))
    assert torch.equal(zero, torch.zeros(1, 128, device=DEV))


def test_gate_input_validation():
    a = torch.zeros(2, 4, device=DEV)
    p = torch.zeros(4, device=DEV)
    with pytest.raises(ValueError):
        gdn_gates(a, a.half(), p, p)
    with pytest.raises(ValueError):
        gdn_gates(a, a, p.half(), p)
    with pytest.raises(ValueError):
        gdn_gates(a, a, p[:3], p)
    with pytest.raises(ValueError):
        gdn_gates(a.cpu(), a.cpu(), p.cpu(), p.cpu())
