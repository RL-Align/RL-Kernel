# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 refiner window planner and local-window attention (RFC #1114 row 43)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.magi2.refiner_local_window_attention import (
    build_block_order,
    build_refiner_window_plan,
    build_video_block_ranges,
    combine_multi_range_attention_lse,
    refiner_local_window_attention,
    refiner_local_window_attention_reference,
    split_q_ranges_non_overlapping,
)


def _range_mask(q_ranges: torch.Tensor, k_ranges: torch.Tensor, n_q: int, n_k: int) -> torch.Tensor:
    mask = torch.zeros((n_q, n_k), dtype=torch.bool)
    for (q0, q1), (k0, k1) in zip(q_ranges.tolist(), k_ranges.tolist(), strict=True):
        if q1 > q0 and k1 > k0:
            mask[q0:q1, k0:k1] = True
    return mask


def test_grid_planner_unequal_boundary_blocks_matches_brute_force() -> None:
    # Non-divisible patch grid produces unequal boundary block sizes.
    patch_nums = (5, 7, 9)
    block_sizes = (2, 3, 4)
    radius = (1, 1, 1)
    tail_tokens = 13
    plan = build_refiner_window_plan(
        patch_nums,
        tail_tokens=tail_tokens,
        level="block",
        block_mode="grid",
        block_sizes=block_sizes,
        radius=radius,
    )
    assert plan.block_grid_shape == (3, 3, 3)
    assert plan.total_tokens == 5 * 7 * 9 + tail_tokens
    assert plan.video_block_ranges[-1, 1].item() == 5 * 7 * 9
    # Round-trip permutation invariant.
    idx = torch.arange(plan.total_tokens, dtype=torch.int32)
    assert torch.equal(idx[plan.token_order][plan.token_restore_order], idx)
    # Boundary block sizes differ from interior block size 2*3*4=24.
    widths = (plan.video_block_ranges[:, 1] - plan.video_block_ranges[:, 0]).tolist()
    assert widths[0] == 24
    assert widths[-1] == 1 * 1 * 1

    # Compare full boolean mask vs independent brute-force 3D block coordinates.
    n = plan.total_tokens
    v_n = 5 * 7 * 9
    expected = torch.zeros((n, n), dtype=torch.bool)
    # Dense tail interactions.
    expected[:v_n, v_n:] = True
    expected[v_n:, :] = True
    br = plan.video_block_ranges.tolist()
    nt, nh, nw = plan.block_grid_shape
    for bq in range(nt * nh * nw):
        qt, qh, qw = bq // (nh * nw), (bq // nw) % nh, bq % nw
        q0, q1 = br[bq]
        for bk in range(nt * nh * nw):
            kt, kh, kw = bk // (nh * nw), (bk // nw) % nh, bk % nw
            if (
                abs(qt - kt) <= radius[0]
                and abs(qh - kh) <= radius[1]
                and abs(qw - kw) <= radius[2]
            ):
                k0, k1 = br[bk]
                expected[q0:q1, k0:k1] = True
    actual = _range_mask(plan.q_ranges, plan.k_ranges, n, n)
    assert torch.equal(actual, expected)


def test_scan_and_frame_planners_and_edge_cases() -> None:
    # 1D scan mode with win_size=3 and exact backward ranges.
    scan_plan = build_refiner_window_plan(
        (4, 2, 2),
        tail_tokens=0,
        level="block",
        block_mode="scan",
        block_sizes=(1, 2, 2),
        win_size=3,
    )
    assert scan_plan.q_ranges.shape == (4, 2)
    fwd_mask = _range_mask(scan_plan.q_ranges, scan_plan.k_ranges, 16, 16)
    bwd_mask = _range_mask(scan_plan.bwd_q_ranges, scan_plan.bwd_k_ranges, 16, 16)
    # Forward and backward cover identical attention pairs.
    assert torch.equal(fwd_mask, bwd_mask)

    # Frame mode with tail_tokens=5.
    frame_plan = build_refiner_window_plan(
        (4, 2, 2),
        tail_tokens=5,
        level="frame",
        frame_receptive_field=1,
    )
    assert frame_plan.total_tokens == 21
    fmask = _range_mask(frame_plan.q_ranges, frame_plan.k_ranges, 21, 21)
    assert fmask[0, 7].item() is True  # frame 0 sees frame 1
    assert fmask[0, 8].item() is False  # frame 0 cannot see frame 2
    assert fmask[0, 20].item() is True  # video sees tail

    # Empty video with non-empty tail and empty everything.
    empty_video_plan = build_refiner_window_plan((0, 2, 2), tail_tokens=4, level="block")
    assert empty_video_plan.total_tokens == 4
    empty_all = build_refiner_window_plan((0, 2, 2), tail_tokens=0, level="frame")
    assert empty_all.q_ranges.shape == (0, 2)

    # Invalid arguments fail closed.
    with pytest.raises(ValueError, match="level"):
        build_refiner_window_plan((2, 2, 2), level="invalid")
    with pytest.raises(ValueError, match="block window mode"):
        build_refiner_window_plan((2, 2, 2), level="block", block_mode="unknown")
    with pytest.raises(ValueError, match="positive"):
        build_video_block_ranges((2, 2, 2), (0, 1, 1))
    with pytest.raises(ValueError, match="valid_token_num"):
        build_block_order((2, 2, 2), (1, 1, 1), valid_token_num=4)


def test_split_q_ranges_drops_empty_and_resolves_overlaps() -> None:
    qr = torch.tensor([[0, 10], [4, 16], [10, 10], [20, 24]], dtype=torch.int32)
    kr = torch.tensor([[0, 8], [12, 16], [0, 4], [20, 20]], dtype=torch.int32)
    dq, gk = split_q_ranges_non_overlapping(qr, kr, total_q=30, total_k=30)
    assert dq == [(0, 4), (4, 10), (10, 16)]
    assert gk == [
        [(0, 8)],
        [(0, 8), (12, 16)],
        [(12, 16)],
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("h_q", "h_kv", "head_dim"), [(16, 4, 128), (32, 8, 128)])
def test_refiner_multi_range_fwd_bwd_matches_fp32_oracle(
    h_q: int, h_kv: int, head_dim: int
) -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(20261228 + h_q)
    plan = build_refiner_window_plan(
        (2, 3, 3),
        tail_tokens=7,
        level="block",
        block_mode="grid",
        block_sizes=(1, 2, 2),
        radius=(1, 0, 1),
        device=device,
    )
    n = plan.total_tokens
    q = (torch.randn((n, h_q, head_dim), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    k = (torch.randn((n, h_kv, head_dim), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    v = (torch.randn((n, h_kv, head_dim), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    grad_out = (torch.randn((n, h_q, head_dim), generator=gen, dtype=torch.bfloat16) * 0.5).to(
        device
    )

    q_run = q.clone().requires_grad_(True)
    k_run = k.clone().requires_grad_(True)
    v_run = v.clone().requires_grad_(True)
    res = refiner_local_window_attention(q_run, k_run, v_run, plan.q_ranges, plan.k_ranges)
    assert res.max_k_ranges_per_q > 1
    res.out.backward(grad_out)

    # Bitwise determinism across repeated runs.
    res2 = refiner_local_window_attention(q, k, v, plan.q_ranges, plan.k_ranges)
    assert torch.equal(res.out.detach(), res2.out.detach())
    assert torch.equal(res.lse.detach(), res2.lse.detach())

    # Independent FP32 masked-attention reference oracle.
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    ref_out, ref_lse = refiner_local_window_attention_reference(
        q_ref, k_ref, v_ref, plan.q_ranges, plan.k_ranges, out_dtype=torch.float32
    )
    ref_out.backward(grad_out.float())

    torch.testing.assert_close(res.out.float(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res.lse, ref_lse, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(q_run.grad.float(), q_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_run.grad.float(), k_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v_run.grad.float(), v_ref.grad, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_refiner_unequal_empty_windows_and_isolation() -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(42)
    n, h_q, h_kv, d = 64, 16, 4, 128
    q = (torch.randn((n, h_q, d), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    k = (torch.randn((n, h_kv, d), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    v = (torch.randn((n, h_kv, d), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    g = (torch.randn((n, h_q, d), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)

    # Window A: [0, 12) -> [0, 16); empty window: [12, 24) -> [12, 12);
    # gap: [24, 32) uncovered; Window B: [32, 64) -> [32, 56).
    q_ranges = torch.tensor([[0, 12], [12, 24], [32, 64]], device=device, dtype=torch.int32)
    k_ranges = torch.tensor([[0, 16], [12, 12], [32, 56]], device=device, dtype=torch.int32)

    q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q, k, v))
    res1 = refiner_local_window_attention(q1, k1, v1, q_ranges, k_ranges)
    res1.out.backward(g)

    # Uncovered and empty-key rows must be exact zeros / -inf LSE / zero grad.
    assert torch.all(res1.out[12:32] == 0)
    assert torch.all(torch.isneginf(res1.lse[:, 12:32]))
    assert torch.all(q1.grad[12:32] == 0)
    assert torch.all(k1.grad[16:32] == 0)
    assert torch.all(v1.grad[16:32] == 0)
    assert torch.all(k1.grad[56:] == 0)
    assert torch.all(v1.grad[56:] == 0)

    # Window isolation: perturb Window B K/V heavily; Window A outputs & grads stay bitwise equal.
    q2, k2, v2 = q.clone().requires_grad_(True), k.clone(), v.clone()
    k2[32:] = k2[32:] + 5.0
    v2[32:] = v2[32:] - 5.0
    k2.requires_grad_(True)
    v2.requires_grad_(True)
    res2 = refiner_local_window_attention(q2, k2, v2, q_ranges, k_ranges)
    res2.out.backward(g)

    assert torch.equal(res1.out[:12], res2.out[:12])
    assert torch.equal(res1.lse[:, :12], res2.lse[:, :12])
    assert torch.equal(q1.grad[:12], q2.grad[:12])
    assert torch.equal(k1.grad[:16], k2.grad[:16])
    assert torch.equal(v1.grad[:16], v2.grad[:16])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lse_combination_matches_single_range_and_handles_all_neginf() -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(99)
    n_q, n_k, h_q, h_kv, d = 16, 48, 16, 4, 128
    q = (torch.randn((n_q, h_q, d), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    k = (torch.randn((n_k, h_kv, d), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    v = (torch.randn((n_k, h_kv, d), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)

    full_q = torch.tensor([[0, n_q]], device=device, dtype=torch.int32)
    full_k = torch.tensor([[0, n_k]], device=device, dtype=torch.int32)
    split_q = torch.tensor([[0, n_q], [0, n_q], [0, n_q]], device=device, dtype=torch.int32)
    split_k = torch.tensor([[0, 17], [17, 31], [31, n_k]], device=device, dtype=torch.int32)

    res_full = refiner_local_window_attention(q, k, v, full_q, full_k, out_dtype=torch.float32)
    res_split = refiner_local_window_attention(q, k, v, split_q, split_k, out_dtype=torch.float32)
    assert res_split.max_k_ranges_per_q == 3
    torch.testing.assert_close(res_split.out, res_full.out, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(res_split.lse, res_full.lse, atol=1e-4, rtol=1e-4)

    # All -inf LSE safety (forward and backward produce finite zero grads, no NaN).
    o0 = torch.zeros((4, 2, 8), device=device, dtype=torch.float32, requires_grad=True)
    o1 = torch.zeros((4, 2, 8), device=device, dtype=torch.float32, requires_grad=True)
    l0 = torch.full((2, 4), -torch.inf, device=device, dtype=torch.float32)
    l1 = torch.full((2, 4), -torch.inf, device=device, dtype=torch.float32)
    comb_o, comb_l = combine_multi_range_attention_lse([o0, o1], [l0, l1])
    assert torch.all(comb_o == 0)
    assert torch.all(torch.isneginf(comb_l))
    comb_o.sum().backward()
    assert torch.isfinite(o0.grad).all() and torch.isfinite(o1.grad).all()
