# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""REFERENCE Hy4.1-flash experts: math, gradients and row locality."""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.hy41_flash.reference_experts import (
    Hy41ExpertRows,
    Hy41ReferenceExperts,
    row_local_matmul,
)

pytestmark = pytest.mark.unit

LATENT, FFN = 96, 20  # FFN is not a vector-width multiple, so CPU sigmoid has a scalar tail


def _experts(ids=(3, 7, 8)):
    return Hy41ReferenceExperts.synthesize(ids, latent=LATENT, ffn=FFN, seed=1, device="cpu")


def _rows(counts, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = sum(counts)
    offsets = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)
    x = torch.randn(m, LATENT, generator=g).bfloat16()
    return Hy41ExpertRows(x, torch.rand(m, generator=g), offsets)


def _hf_expert(x, p_s, gate_up, down):
    """Transformers ``HYV4FlashExperts`` math for one expert, in FP32."""
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    h = F.silu(gate.clamp(max=10.0)) * up.clamp(min=-10.0, max=10.0)
    return F.linear(h, down) * p_s[:, None]


def test_forward_and_backward_match_the_transformers_math():
    experts, rows = _experts(), _rows([25, 0, 39])
    y, state = experts.forward(rows)
    assert (state.gate > 10).any() and (state.gate < -10).any()
    assert (state.up > 10).any() and (state.up < -10).any()

    dy = torch.randn(64, LATENT, generator=torch.Generator().manual_seed(4))
    dx, dp_s = experts.backward(state, dy)
    for e, (lo, hi) in enumerate([(0, 25), (25, 25), (25, 64)]):
        x = rows.x[lo:hi].float().requires_grad_(True)
        p = rows.p_s[lo:hi].clone().requires_grad_(True)
        want = _hf_expert(x, p, experts.gate_up[e].float(), experts.down[e].float())
        want.backward(dy[lo:hi])
        # A gate or up value that BF16 rounds onto the clamp bound changes single elements.
        for got, ref in ((y[lo:hi], want.detach()), (dx[lo:hi], x.grad), (dp_s[lo:hi], p.grad)):
            assert (got.float() - ref).norm() <= 0.01 * ref.norm()


def test_rows_do_not_depend_on_the_batch_they_are_in():
    experts, rows = _experts((5,)), _rows([33])
    y, state = experts.forward(rows)
    dy = torch.randn(33, LATENT, generator=torch.Generator().manual_seed(2))
    dx, dp_s = experts.backward(state, dy)
    for lo, hi in ((7, 20), *((m, m + 1) for m in range(33))):
        part = Hy41ExpertRows(rows.x[lo:hi], rows.p_s[lo:hi], torch.tensor([0, hi - lo]))
        y1, state1 = experts.forward(part)
        dx1, dp1 = experts.backward(state1, dy[lo:hi])
        # The BF16 output hides a last-bit change of the activation, so compare it in FP32.
        assert torch.equal(state1.activation.sigmoid, state.activation.sigmoid[lo:hi])
        assert torch.equal(y1, y[lo:hi])
        assert torch.equal(dx1, dx[lo:hi])
        assert torch.equal(dp1, dp_s[lo:hi])


def test_matmul_does_not_depend_on_its_chunking(monkeypatch):
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(9, 37, generator=g), torch.randn(5, 37, generator=g)
    want = row_local_matmul(x, w)
    torch.testing.assert_close(want, x @ w.T)
    monkeypatch.setattr("rl_engine.models.hy41_flash.reference_experts._MAX_PRODUCTS", 1)
    assert torch.equal(row_local_matmul(x, w), want)


def test_weights_follow_the_global_expert_id():
    full, part = _experts((3, 7, 8)), _experts((7, 8))
    assert torch.equal(part.gate_up, full.gate_up[1:])
    assert torch.equal(full.subset([7, 8]).down, part.down)
    assert torch.equal(full.subset([3, 8]).down, full.down[[0, 2]])
    assert not torch.equal(full.gate_up[0], full.gate_up[1])


def test_no_rows_and_bad_layouts():
    experts = _experts()
    y, state = experts.forward(_rows([0, 0, 0]))
    dx, dp_s = experts.backward(state, torch.empty(0, LATENT))
    assert y.shape == dx.shape == (0, LATENT) and dp_s.shape == (0,)
    with pytest.raises(ValueError, match="ascending"):
        Hy41ReferenceExperts((7, 3, 8), experts.gate_up, experts.down)
    with pytest.raises(TypeError, match="BF16"):
        Hy41ReferenceExperts((3, 7, 8), experts.gate_up.float(), experts.down)
