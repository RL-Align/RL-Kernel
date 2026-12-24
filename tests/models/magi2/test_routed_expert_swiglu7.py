# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 routed expert SwiGLU7 (RFC #1114 row 15)."""

from __future__ import annotations

import os

import pytest
import torch

from rl_engine.backends.cuda.model_specific.magi2 import routed_expert_swiglu7 as re_ops
from rl_engine.reference.model_specific.magi2.routed_expert_swiglu7 import (
    routed_expert_swiglu7_reference_fp32,
    validate_routed_expert_inputs,
)

WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item())


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _make_inputs(counts: list[int], hidden: int, inter: int, seed: int = 15):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    num_e = len(counts)
    total = sum(counts)
    offs = [0]
    for c in counts:
        offs.append(offs[-1] + c)
    offsets = torch.tensor(offs, device="cuda", dtype=torch.int64)
    x = torch.randn((total, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    up = (
        torch.randn((num_e, 2 * inter, hidden), generator=gen, device="cuda", dtype=torch.float32)
        * (hidden**-0.5)
    ).to(torch.bfloat16)
    dn = (
        torch.randn((num_e, hidden, inter), generator=gen, device="cuda", dtype=torch.float32)
        * (inter**-0.5)
    ).to(torch.bfloat16)
    dy = torch.randn((total, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    return x, offsets, up, dn, dy


def test_validation_rejects_bad_offsets_and_dtypes() -> None:
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    up = torch.zeros(2, 16, 16, dtype=torch.bfloat16)
    dn = torch.zeros(2, 16, 8, dtype=torch.bfloat16)
    offs = torch.tensor([0, 2, 4], dtype=torch.int64)
    assert validate_routed_expert_inputs(x, offs, up, dn) == (4, 2, 16, 8)
    with pytest.raises(ValueError, match="non-decreasing"):
        validate_routed_expert_inputs(x, torch.tensor([0, 5, 4], dtype=torch.int64), up, dn)
    with pytest.raises(ValueError, match="start at 0 and end at 4"):
        validate_routed_expert_inputs(x, torch.tensor([0, 2, 5], dtype=torch.int64), up, dn)
    with pytest.raises(TypeError, match="bfloat16"):
        validate_routed_expert_inputs(x, offs, up.float(), dn)


def test_routed_experts_accuracy_and_empty_experts() -> None:
    _require_cuda()
    counts = [32, 0, 17, 0, 48, 0]
    x0, offs, up0, dn0, dy = _make_inputs(counts, hidden=256, inter=128, seed=42)

    x_ref = x0.detach().clone().requires_grad_(True)
    up_ref = up0.detach().clone().requires_grad_(True)
    dn_ref = dn0.detach().clone().requires_grad_(True)
    y_ref = routed_expert_swiglu7_reference_fp32(x_ref, offs, up_ref, dn_ref)
    y_ref.backward(dy.float())

    x = x0.detach().clone().requires_grad_(True)
    up = up0.detach().clone().requires_grad_(True)
    dn = dn0.detach().clone().requires_grad_(True)
    y = re_ops.magi2_routed_expert_swiglu7(x, offs, up, dn, out_dtype=torch.bfloat16)
    y.backward(dy)

    torch.testing.assert_close(y.float(), y_ref.detach(), **WS1_RED_BF16)
    torch.testing.assert_close(x.grad.float(), x_ref.grad.float(), **WS1_RED_BF16)
    assert _rel_l2(up.grad, up_ref.grad) <= 1.5e-2
    assert _rel_l2(dn.grad, dn_ref.grad) <= 1.5e-2

    # Empty experts must have exactly zero gradients.
    for empty_e in (1, 3, 5):
        assert torch.count_nonzero(up.grad[empty_e]).item() == 0
        assert torch.count_nonzero(dn.grad[empty_e]).item() == 0

    # Zero-routed fast path returns empty output with zero parameter grads.
    x_e = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    up_e = up0.detach().clone().requires_grad_(True)
    dn_e = dn0.detach().clone().requires_grad_(True)
    offs_e = torch.zeros((len(counts) + 1,), device="cuda", dtype=torch.int64)
    y_e = re_ops.magi2_routed_expert_swiglu7(x_e, offs_e, up_e, dn_e)
    assert y_e.shape == (0, 256)
    y_e.sum().backward()
    assert torch.count_nonzero(up_e.grad).item() == 0
    assert torch.count_nonzero(dn_e.grad).item() == 0


def test_reordering_unrelated_experts_is_bitwise_invariant() -> None:
    _require_cuda()
    counts_a = [24, 0, 36, 12]
    x_a, offs_a, up0, dn0, dy_a = _make_inputs(counts_a, hidden=256, inter=128, seed=99)

    # Permute experts [2, 0, 3, 1] and reorder token slices and weights consistently.
    perm = [2, 0, 3, 1]
    offs_list = offs_a.tolist()
    x_chunks, dy_chunks, counts_b = [], [], []
    for e in perm:
        s, t = offs_list[e], offs_list[e + 1]
        x_chunks.append(x_a[s:t])
        dy_chunks.append(dy_a[s:t])
        counts_b.append(t - s)
    x_b = torch.cat(x_chunks, dim=0).detach().clone().requires_grad_(True)
    dy_b = torch.cat(dy_chunks, dim=0).detach().clone()
    offs_b_list = [0]
    for c in counts_b:
        offs_b_list.append(offs_b_list[-1] + c)
    offs_b = torch.tensor(offs_b_list, device="cuda", dtype=torch.int64)
    up_b = up0[perm].detach().clone().requires_grad_(True)
    dn_b = dn0[perm].detach().clone().requires_grad_(True)

    xa = x_a.detach().clone().requires_grad_(True)
    upa = up0.detach().clone().requires_grad_(True)
    dna = dn0.detach().clone().requires_grad_(True)
    ya = re_ops.magi2_routed_expert_swiglu7(xa, offs_a, upa, dna)
    ya.backward(dy_a)

    yb = re_ops.magi2_routed_expert_swiglu7(x_b, offs_b, up_b, dn_b)
    yb.backward(dy_b)

    for b_idx, orig_e in enumerate(perm):
        sa, ta = offs_list[orig_e], offs_list[orig_e + 1]
        sb, tb = offs_b_list[b_idx], offs_b_list[b_idx + 1]
        assert torch.equal(_bits(yb[sb:tb].detach()), _bits(ya[sa:ta].detach()))
        assert torch.equal(_bits(x_b.grad[sb:tb]), _bits(xa.grad[sa:ta]))
        assert torch.equal(_bits(up_b.grad[b_idx]), _bits(upa.grad[orig_e]))
        assert torch.equal(_bits(dn_b.grad[b_idx]), _bits(dna.grad[orig_e]))


def test_quack_vs_triton_bitwise_equality() -> None:
    _require_cuda()
    if re_ops.backend() != "quack":
        pytest.skip("quack backend not active on this GPU")
    counts = [64, 0, 128, 32]
    x0, offs, up0, dn0, dy = _make_inputs(counts, hidden=512, inter=256, seed=7)
    prev = os.environ.get(re_ops.ENV)
    try:
        os.environ[re_ops.ENV] = "quack"
        re_ops._resolve_backend.cache_clear()
        xq = x0.detach().clone().requires_grad_(True)
        upq = up0.detach().clone().requires_grad_(True)
        dnq = dn0.detach().clone().requires_grad_(True)
        yq = re_ops.magi2_routed_expert_swiglu7(xq, offs, upq, dnq)
        yq.backward(dy)

        os.environ[re_ops.ENV] = "triton"
        re_ops._resolve_backend.cache_clear()
        xt = x0.detach().clone().requires_grad_(True)
        upt = up0.detach().clone().requires_grad_(True)
        dnt = dn0.detach().clone().requires_grad_(True)
        yt = re_ops.magi2_routed_expert_swiglu7(xt, offs, upt, dnt)
        yt.backward(dy)
    finally:
        if prev is None:
            os.environ.pop(re_ops.ENV, None)
        else:
            os.environ[re_ops.ENV] = prev
        re_ops._resolve_backend.cache_clear()

    assert torch.equal(_bits(yq.detach()), _bits(yt.detach()))
    assert torch.equal(_bits(xq.grad), _bits(xt.grad))
    assert torch.equal(_bits(upq.grad), _bits(upt.grad))
    assert torch.equal(_bits(dnq.grad), _bits(dnt.grad))
