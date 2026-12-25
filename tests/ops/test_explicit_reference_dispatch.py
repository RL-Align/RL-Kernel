# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Explicit ``backend="reference"`` dispatch for the Muse strict operators (CPU): each entry
point reaches its PyTorch reference, rows are batch invariant, and unknown names raise."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.activation.swiglu import swiglu
from rl_engine.ops.gemm.det_gemm import fixed_leaf_linear
from rl_engine.ops.logprob.softcap_linear_logp import softcap_linear_logp, softcap_logits
from rl_engine.ops.norm.fused_add_norm import (
    centered_norm,
    final_norm,
    fused_add_norm,
    post_norm_residual,
    weightless_norm,
)
from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope
from rl_engine.ops.rope.rope_table import rope_table_for
from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp
from rl_engine.reference.logprob import softcap_linear_logp as ws1
from rl_engine.reference.norm.fused_add_norm import NativeFusedAddNormOp
from rl_engine.reference.rope.qknorm_scaled_rope import qknorm_scaled_rope_fixed_tree_reference

R = "reference"
CAP, MULT = 20.0, 0.19611613513818404


def _x(*shape, seed=0, scale=1.0):
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * scale).bfloat16()


def test_fixed_leaf_linear_reference_is_the_tree_gold_and_row_invariant():
    a, w = _x(9, 96), _x(40, 96, seed=1, scale=0.1)
    y = fixed_leaf_linear(a, w, backend=R)
    assert y.dtype == torch.bfloat16 and torch.equal(y, DetGemmTreeReferenceOp()(a, w.t()))
    assert torch.equal(fixed_leaf_linear(a[4:5], w, backend=R), y[4:5])
    with pytest.raises(ValueError, match="backend"):
        fixed_leaf_linear(a, w, backend="pytorch")  # type: ignore[arg-type]


def test_norms():
    h, r = _x(5, 64), _x(5, 64, seed=1)
    pw, qw = _x(64, seed=2, scale=0.1), _x(64, seed=3, scale=0.1)
    got = fused_add_norm(h, r, pw, qw, post_eps=1e-8, pre_eps=1e-5, backend=R)
    want = NativeFusedAddNormOp()(h, r, pw, qw, post_eps=1e-8, pre_eps=1e-5)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert torch.equal(post_norm_residual(h, r, pw, eps=1e-8), got[0])
    assert torch.equal(centered_norm(got[0], qw, eps=1e-5), got[1])
    assert torch.equal(final_norm(h[2:3], pw, eps=1e-5), final_norm(h, pw, eps=1e-5)[2:3])
    x = weightless_norm(h, eps=1e-5).float()
    assert torch.allclose(x.square().mean(-1), torch.ones(5), atol=2e-2)
    with pytest.raises(ValueError, match="backend"):
        fused_add_norm(h, r, pw, qw, post_eps=1e-8, pre_eps=1e-5, backend="cpu")  # type: ignore


def test_swiglu_reference():
    g, u = _x(3, 8), _x(3, 8, seed=1)
    want = (g.float() * torch.sigmoid(g.float()) * u.float()).bfloat16()
    assert torch.equal(swiglu(g, u, backend=R), want)
    with pytest.raises(ValueError, match="backend"):
        swiglu(g, u, backend="native")  # type: ignore[arg-type]


def test_softcap_reference_and_logits():
    h, w = _x(6, 64), _x(300, 64, seed=1, scale=0.5)
    t = torch.tensor([0, 5, 299, 7, 7, 1])
    lp = softcap_linear_logp(h, w, t, cap=CAP, multiplier=MULT, backend=R)
    assert torch.equal(lp, ws1.softcap_linear_logp(h, w, t, cap=CAP, multiplier=MULT))
    logits = softcap_logits(fixed_leaf_linear(h, w, backend=R), cap=CAP, multiplier=MULT)
    assert logits.dtype == torch.float32 and logits.abs().max() <= CAP
    assert torch.allclose(logits.log_softmax(-1).gather(1, t[:, None])[:, 0], lp, atol=5e-2)
    with pytest.raises(ValueError, match="backend"):
        softcap_linear_logp(h, w, t, cap=CAP, multiplier=MULT, backend="pt")  # type: ignore


def test_qknorm_rope_reference_accepts_reference_tables():
    q, k = _x(4, 3, 128), _x(4, 1, 128, seed=1)
    pos = torch.tensor([0, 1, 700, 3])
    cos, sin = rope_table_for(R, 1024, device="cpu")
    got = qknorm_scaled_rope(q, k, pos, cos, sin, is_local=True, backend=R)
    want = qknorm_scaled_rope_fixed_tree_reference(q, k, pos, cos, sin, is_local=True)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    glob = qknorm_scaled_rope(q, k, is_local=False, backend=R)
    assert torch.equal(
        glob[0][2:3], qknorm_scaled_rope(q[2:3], k[2:3], is_local=False, backend=R)[0]
    )
    with pytest.raises(ValueError, match="backend"):
        rope_table_for("cpu", 16, device="cpu")
