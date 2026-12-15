# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for zero-atomic deterministic Kimi-K3.1 DSA sparse backward (RFC #924 item 18)."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.ops.attention.k31_dsa_sparse_bwd import (
    FrozenIndexerPolicyError,
    golden_dsa_sparse_bwd,
    golden_dsa_sparse_fwd_recompute,
    k31_dsa_sparse_attention,
    k31_dsa_sparse_bwd,
    k31_dsa_sparse_fwd_recompute,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_sparse_indices(
    t_len: int, s_kv: int, k_sel: int, *, seed: int, mask_prob: float = 0.0
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.full((t_len, k_sel), -1, dtype=torch.int32)
    for t in range(t_len):
        valid_pool = min(s_kv, max(1, t + s_kv - t_len + 1))
        take = min(k_sel, valid_pool)
        perm = torch.randperm(valid_pool, generator=g)[:take].to(torch.int32)
        idx[t, :take] = perm
        if mask_prob > 0.0:
            drop = torch.rand(take, generator=g) < mask_prob
            idx[t, :take][drop] = -1
    return idx


def _explicit_masked_autograd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: torch.Tensor,
    dy: torch.Tensor,
    scale: float,
    gate: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Explicit PyTorch autograd reference over selected sparse keys in FP32."""
    qf = q.detach().to(torch.float32).requires_grad_(True)
    kf = k.detach().to(torch.float32).requires_grad_(True)
    vf = v.detach().to(torch.float32).requires_grad_(True)
    gf = gate.detach().to(torch.float32).requires_grad_(True) if gate is not None else None

    t_len, h_num, _ = qf.shape
    s_kv, h_kv, _ = kf.shape
    heads_per_kv = h_num // h_kv
    k_exp = kf.repeat_interleave(heads_per_kv, dim=1)  # [S_kv, H, D_qk]
    v_exp = vf.repeat_interleave(heads_per_kv, dim=1)  # [S_kv, H, D_v]

    safe_idx = topk_idx.clamp(min=0).long()
    valid = (topk_idx >= 0) & (topk_idx < s_kv)  # [T, K]
    k_sel = k_exp[safe_idx]  # [T, K, H, D_qk]
    v_sel = v_exp[safe_idx]  # [T, K, H, D_v]

    scores = torch.einsum("thd,tkhd->thk", qf, k_sel) * scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    all_masked = ~valid.any(dim=-1, keepdim=True)  # [T, 1]
    probs = torch.softmax(scores.masked_fill(all_masked[:, None, :], 0.0), dim=-1)
    probs = probs.masked_fill(~valid[:, None, :], 0.0)
    o = torch.einsum("thk,tkhd->thd", probs, v_sel)
    y = o * torch.sigmoid(gf) if gf is not None else o
    loss = (y * dy.to(torch.float32)).sum()
    loss.backward()
    assert qf.grad is not None and kf.grad is not None and vf.grad is not None
    assert gf is None or gf.grad is not None
    return (
        y.detach().to(torch.bfloat16),
        qf.grad.detach().to(torch.bfloat16),
        kf.grad.detach().to(torch.bfloat16),
        vf.grad.detach().to(torch.bfloat16),
        gf.grad.detach().to(torch.bfloat16) if gf is not None and gf.grad is not None else None,
    )


@requires_cuda
@pytest.mark.parametrize(
    "t_len,s_kv,h_num,h_kv,d_qk,d_v,k_sel,gated,mask_prob",
    [
        # K3.1 expanded MLA head dims (D_qk=192, D_v=128) gated MHA
        (8, 24, 4, 4, 192, 128, 12, True, 0.0),
        # K3.1 absorbed MLA MQA (H_kv=1, D_qk=576, D_v=512) gated
        (6, 16, 4, 1, 576, 512, 10, True, 0.1),
        # GQA ungated with masked/invalid -1 slots + all-masked row edge case
        (7, 20, 8, 2, 128, 128, 16, False, 0.25),
        # Unaligned head dims (D_qk=73, D_v=55)
        (5, 13, 4, 2, 73, 55, 8, True, 0.1),
    ],
)
def test_cuda_vs_golden_zero_bit_diff(
    t_len: int,
    s_kv: int,
    h_num: int,
    h_kv: int,
    d_qk: int,
    d_v: int,
    k_sel: int,
    gated: bool,
    mask_prob: float,
) -> None:
    g = torch.Generator(device="cuda").manual_seed(1000 + t_len * 31 + d_qk)
    q = torch.randn((t_len, h_num, d_qk), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn((s_kv, h_kv, d_qk), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn((s_kv, h_kv, d_v), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    dy = torch.randn((t_len, h_num, d_v), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    gate = (
        torch.randn((t_len, h_num, d_v), generator=g, device="cuda", dtype=torch.bfloat16)
        if gated
        else None
    )
    topk_idx = _make_sparse_indices(t_len, s_kv, k_sel, seed=42 + d_qk, mask_prob=mask_prob).cuda()
    if not gated:
        topk_idx[0, :] = -1  # Exercise all-masked row edge case

    scale = 1.0 / math.sqrt(d_qk)
    y_c, pre_c, lse_c = k31_dsa_sparse_fwd_recompute(q, k, v, topk_idx, scale=scale, gate=gate)
    y_g, pre_g, lse_g = golden_dsa_sparse_fwd_recompute(q, k, v, topk_idx, scale=scale, gate=gate)

    assert torch.equal(y_c.view(torch.int16), y_g.view(torch.int16))
    assert torch.equal(pre_c.view(torch.int32), pre_g.view(torch.int32))
    assert torch.equal(lse_c.view(torch.int32), lse_g.view(torch.int32))

    dq_c, dk_c, dv_c, dg_c = k31_dsa_sparse_bwd(
        q, k, v, topk_idx, pre_c, lse_c, dy, scale=scale, gate=gate
    )
    dq_g, dk_g, dv_g, dg_g = golden_dsa_sparse_bwd(
        q, k, v, topk_idx, pre_g, lse_g, dy, scale=scale, gate=gate
    )

    assert torch.equal(dq_c.view(torch.int16), dq_g.view(torch.int16))
    assert torch.equal(dk_c.view(torch.int16), dk_g.view(torch.int16))
    assert torch.equal(dv_c.view(torch.int16), dv_g.view(torch.int16))
    if gated:
        assert dg_c is not None and dg_g is not None
        assert torch.equal(dg_c.view(torch.int16), dg_g.view(torch.int16))
    else:
        assert dg_c is None and dg_g is None

    # Cross-check numerical correctness against PyTorch explicit masked autograd
    y_ref, dq_ref, dk_ref, dv_ref, dg_ref = _explicit_masked_autograd_ref(
        q, k, v, topk_idx, dy, scale, gate
    )
    assert (y_c.float() - y_ref.float()).abs().max().item() < 5e-3
    assert (dq_c.float() - dq_ref.float()).abs().max().item() < 5e-3
    assert (dk_c.float() - dk_ref.float()).abs().max().item() < 5e-3
    assert (dv_c.float() - dv_ref.float()).abs().max().item() < 5e-3
    if gated:
        assert dg_c is not None and dg_ref is not None
        assert (dg_c.float() - dg_ref.float()).abs().max().item() < 5e-3


@requires_cuda
@pytest.mark.parametrize("k_sel", [2048, 2049])
def test_over_2048_valid_history_and_run_to_run_determinism(k_sel) -> None:
    """K3.1 sparse regime: S_kv=2560 > 2048 valid keys, K=2048/2049, repeated runs 0-bit diff."""
    t_len, s_kv, h_num, h_kv, d_qk, d_v = 16, 2560, 8, 1, 192, 128
    g = torch.Generator(device="cuda").manual_seed(2048)
    q = torch.randn((t_len, h_num, d_qk), generator=g, device="cuda", dtype=torch.bfloat16) * 0.15
    k = torch.randn((s_kv, h_kv, d_qk), generator=g, device="cuda", dtype=torch.bfloat16) * 0.15
    v = torch.randn((s_kv, h_kv, d_v), generator=g, device="cuda", dtype=torch.bfloat16) * 0.15
    gate = torch.randn((t_len, h_num, d_v), generator=g, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((t_len, h_num, d_v), generator=g, device="cuda", dtype=torch.bfloat16) * 0.15
    topk_idx = _make_sparse_indices(t_len, s_kv, k_sel, seed=2048).cuda()

    scale = 1.0 / math.sqrt(d_qk)
    # Run 5 times back-to-back: zero-atomic backward must produce 0-bit diff across every run
    ref_out = None
    for _ in range(5):
        y, pre_o, lse = k31_dsa_sparse_fwd_recompute(q, k, v, topk_idx, scale=scale, gate=gate)
        grads = k31_dsa_sparse_bwd(q, k, v, topk_idx, pre_o, lse, dy, scale=scale, gate=gate)
        cur = (y, *grads)
        if ref_out is None:
            ref_out = cur
        else:
            for a, b in zip(ref_out, cur, strict=True):
                assert a is not None and b is not None
                assert torch.equal(a.view(torch.int16), b.view(torch.int16))

    # Recompute-in-backward vs saved-forward autograd must be 0-bit diff
    q1 = q.clone().requires_grad_(True)
    k1 = k.clone().requires_grad_(True)
    v1 = v.clone().requires_grad_(True)
    g1 = gate.clone().requires_grad_(True)
    y1 = k31_dsa_sparse_attention(q1, k1, v1, topk_idx, gate=g1, recompute_in_backward=True)
    y1.backward(dy)

    q2 = q.clone().requires_grad_(True)
    k2 = k.clone().requires_grad_(True)
    v2 = v.clone().requires_grad_(True)
    g2 = gate.clone().requires_grad_(True)
    y2 = k31_dsa_sparse_attention(q2, k2, v2, topk_idx, gate=g2, recompute_in_backward=False)
    y2.backward(dy)

    assert torch.equal(y1.view(torch.int16), y2.view(torch.int16))
    assert q1.grad is not None and q2.grad is not None
    assert torch.equal(q1.grad.view(torch.int16), q2.grad.view(torch.int16))
    assert k1.grad is not None and k2.grad is not None
    assert torch.equal(k1.grad.view(torch.int16), k2.grad.view(torch.int16))
    assert v1.grad is not None and v2.grad is not None
    assert torch.equal(v1.grad.view(torch.int16), v2.grad.view(torch.int16))
    assert g1.grad is not None and g2.grad is not None
    assert torch.equal(g1.grad.view(torch.int16), g2.grad.view(torch.int16))


@requires_cuda
def test_batch_row_invariance_dq_and_dgate() -> None:
    """Inserting/reordering query rows leaves each logical query's y, dQ, d_gate 0-bit identical."""
    t_len, s_kv, h_num, h_kv, d_qk, d_v, k_sel = 12, 64, 8, 2, 192, 128, 32
    g = torch.Generator(device="cuda").manual_seed(77)
    q = torch.randn((t_len, h_num, d_qk), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn((s_kv, h_kv, d_qk), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn((s_kv, h_kv, d_v), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    gate = torch.randn((t_len, h_num, d_v), generator=g, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((t_len, h_num, d_v), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    topk_idx = _make_sparse_indices(t_len, s_kv, k_sel, seed=77).cuda()

    y_a, pre_a, lse_a = k31_dsa_sparse_fwd_recompute(q, k, v, topk_idx, gate=gate)
    dq_a, _, _, dg_a = k31_dsa_sparse_bwd(q, k, v, topk_idx, pre_a, lse_a, dy, gate=gate)

    perm = torch.tensor([5, 0, 11, 2, 9, 3, 7, 1, 10, 4, 8, 6], device="cuda")
    y_p, pre_p, lse_p = k31_dsa_sparse_fwd_recompute(q[perm], k, v, topk_idx[perm], gate=gate[perm])
    dq_p, _, _, dg_p = k31_dsa_sparse_bwd(
        q[perm], k, v, topk_idx[perm], pre_p, lse_p, dy[perm], gate=gate[perm]
    )

    assert torch.equal(y_a[perm].view(torch.int16), y_p.view(torch.int16))
    assert torch.equal(dq_a[perm].view(torch.int16), dq_p.view(torch.int16))
    assert dg_a is not None and dg_p is not None
    assert torch.equal(dg_a[perm].view(torch.int16), dg_p.view(torch.int16))


@requires_cuda
def test_frozen_indexer_policy_fail_closed() -> None:
    """Explicit frozen-indexer contract rejects differentiable indexer scores & invalid policies."""
    q = torch.randn((4, 4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((16, 1, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((16, 1, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    topk_idx = _make_sparse_indices(4, 16, 8, seed=1).cuda()

    # Passing differentiable index_scores must fail closed
    diff_scores = torch.randn((4, 16), device="cuda", dtype=torch.float32, requires_grad=True)
    with pytest.raises(FrozenIndexerPolicyError, match="Differentiable index_scores"):
        k31_dsa_sparse_attention(q, k, v, topk_idx, index_scores=diff_scores)

    # Unsupported policy string must fail closed
    with pytest.raises(FrozenIndexerPolicyError, match="Unsupported indexer_grad_policy"):
        k31_dsa_sparse_attention(q, k, v, topk_idx, indexer_grad_policy="ste")

    # Detached index_scores passes cleanly and produces zero/None grad for indexer
    y = k31_dsa_sparse_attention(q, k, v, topk_idx, index_scores=diff_scores.detach())
    y.sum().backward()
    assert diff_scores.grad is None
    assert q.grad is not None and k.grad is not None and v.grad is not None
