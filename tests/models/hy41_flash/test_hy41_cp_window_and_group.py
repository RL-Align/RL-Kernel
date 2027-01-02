# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash CP2/CP4 SWA halo (31a) & cross-rank IndexPool (31b) (RFC #1408 #31)."""

from __future__ import annotations

import os
import socket
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.backends.shared.triton.hy41_flash.cp_attn import _TRITON_AVAILABLE, cp_swa_fwd_triton
from rl_engine.models.hy41_flash.cp_window_group import (
    HY41_INDEX_BUDGET,
    HY41_SWA_WINDOW,
    Hy41CPShardPlan,
    cp_indexpool_compress_fp32,
    cp_indexpool_select_global,
    hy41_cp_sparse_attention,
    hy41_cp_swa_attention,
)


def _requires_gpus(n: int):
    return pytest.mark.skipif(
        not (_TRITON_AVAILABLE and torch.cuda.is_available() and torch.cuda.device_count() >= n),
        reason=f"requires Triton and >= {n} CUDA GPUs",
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.uint16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    return t.contiguous()


def test_hy41_cp_shard_plan_and_validation_cpu():
    plan = Hy41CPShardPlan.even(2060, cp_rank=1, cp_world_size=4, cu_seqlens=[0, 1030, 2060])
    assert plan.rank_lengths == (515, 515, 515, 515)
    assert plan.local_start == 515 and plan.local_end == 1030
    with pytest.raises(ValueError, match="cp_rank"):
        Hy41CPShardPlan.even(1024, cp_rank=4, cp_world_size=4)
    with pytest.raises(ValueError, match="cu_seqlens"):
        Hy41CPShardPlan.even(1024, cp_rank=0, cp_world_size=2, cu_seqlens=[0, 500])
    with pytest.raises(ValueError, match="non-decreasing"):
        Hy41CPShardPlan.even(10, cp_rank=0, cp_world_size=1, cu_seqlens=[0, 6, 4, 10])

    # Fail-closed validation on sinks dtype/shape, v_local length, and window_size >= 1 (CPU).
    plan_small = Hy41CPShardPlan.even(4, cp_rank=0, cp_world_size=1)
    q = torch.randn(4, 4, 16, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    sinks = torch.zeros(4, dtype=torch.float32)
    idx = torch.full((4, 8), -1, dtype=torch.int32)

    with pytest.raises(TypeError, match="sinks must have dtype torch.float32"):
        hy41_cp_swa_attention(q, k, v, sinks.to(torch.bfloat16), plan=plan_small)
    with pytest.raises(TypeError, match="sinks must have dtype torch.float32"):
        hy41_cp_sparse_attention(q, k, v, sinks.to(torch.float64), idx, plan=plan_small)
    with pytest.raises(ValueError, match="sinks must have shape"):
        hy41_cp_swa_attention(q, k, v, torch.zeros(3, dtype=torch.float32), plan=plan_small)
    with pytest.raises(ValueError, match="sinks must have shape"):
        hy41_cp_sparse_attention(
            q, k, v, torch.zeros((4, 1), dtype=torch.float32), idx, plan=plan_small
        )
    with pytest.raises(ValueError, match="local shard length mismatch"):
        hy41_cp_swa_attention(q, k, v[:3], sinks, plan=plan_small)
    with pytest.raises(ValueError, match="local shard length mismatch"):
        hy41_cp_sparse_attention(q, k, v[:2], sinks, idx, plan=plan_small)
    with pytest.raises(ValueError, match="window_size must be >= 1"):
        hy41_cp_swa_attention(q, k, v, sinks, plan=plan_small, window_size=0)
    with pytest.raises(ValueError, match="window_size must be >= 1"):
        hy41_cp_swa_attention(q, k, v, sinks, plan=plan_small, window_size=-5)


def test_hy41_cp_indexpool_sample_relative_no_leak_cu_0_5_10_cpu():
    """Verify cu_seqlens=[0, 5, 10] never lets query 8 attend to token 4 of sample 0."""
    torch.manual_seed(3105)
    plan = Hy41CPShardPlan.even(10, cp_rank=0, cp_world_size=1, cu_seqlens=[0, 5, 10])
    h_idx, d_idx = 4, 16
    k_idx = torch.randn(10, d_idx, dtype=torch.bfloat16)
    q_idx = torch.randn(10, h_idx, d_idx, dtype=torch.bfloat16)
    qw = torch.ones(10, h_idx, dtype=torch.float32)
    vp_w = torch.randn(d_idx, d_idx, dtype=torch.float32) * 0.1
    gp_w = torch.randn(d_idx, d_idx, dtype=torch.float32) * 0.1
    pb = torch.randn(4, d_idx, dtype=torch.float32) * 0.1
    nw = torch.ones(d_idx, dtype=torch.float32)

    gk = cp_indexpool_compress_fp32(k_idx, vp_w, gp_w, pb, nw, plan=plan)
    # Two complete groups: [0,1,2,3] for sample 0 and [5,6,7,8] for sample 1.
    assert gk.shape == (2, d_idx)
    sel = cp_indexpool_select_global(q_idx, qw, gk, plan=plan, prior_group_budget=4)

    # Query 8 (local pos 3 in sample 1 [5, 10)): own group is [5, 6, 7, 8], NO prior groups!
    q8_valid = [int(v) for v in sel[8].tolist() if v >= 0]
    assert q8_valid == [5, 6, 7, 8], f"query 8 leaked outside sample 1: {q8_valid}"
    # Query 9 (local pos 4 in sample 1): prior group [5,6,7,8] + own [9].
    q9_valid = [int(v) for v in sel[9].tolist() if v >= 0]
    assert q9_valid == [5, 6, 7, 8, 9], f"query 9 leaked outside sample 1: {q9_valid}"
    # Every query in sample 1 only references tokens in [5, g_pos], and sample 0 in [0, g_pos].
    for qi in range(10):
        s_lo = 0 if qi < 5 else 5
        vals = [int(v) for v in sel[qi].tolist() if v >= 0]
        assert all(s_lo <= v <= qi for v in vals), f"query {qi} out of [{s_lo}, {qi}]: {vals}"

    # Mutating sample 0 keys must NOT affect sample 1's group key or selections!
    k_idx_mut = k_idx.clone()
    k_idx_mut[:5] = 99.0
    gk_mut = cp_indexpool_compress_fp32(k_idx_mut, vp_w, gp_w, pb, nw, plan=plan)
    assert torch.equal(gk[1], gk_mut[1])
    sel_mut = cp_indexpool_select_global(q_idx, qw, gk_mut, plan=plan, prior_group_budget=4)
    assert torch.equal(sel[5:], sel_mut[5:])


def test_hy41_cp_indexpool_validation_and_autocast_off_cpu():
    """Verify shape validation and BF16 autocast-off FP32 preservation on CPU fallback."""
    torch.manual_seed(3109)
    plan = Hy41CPShardPlan.even(8, cp_rank=0, cp_world_size=1)
    h_idx, d_idx = 4, 16
    k_idx = torch.randn(8, d_idx, dtype=torch.float32)
    q_idx = torch.randn(8, h_idx, d_idx, dtype=torch.float32)
    qw = torch.rand(8, h_idx, dtype=torch.float32) + 0.1
    vp_w = torch.randn(d_idx, d_idx, dtype=torch.float32) * 0.2
    gp_w = torch.randn(d_idx, d_idx, dtype=torch.float32) * 0.2
    pb = torch.randn(4, d_idx, dtype=torch.float32) * 0.1
    nw = torch.linspace(0.8, 1.2, d_idx, dtype=torch.float32)

    # Shape validation on compress weights (fails closed before launch).
    with pytest.raises(ValueError, match="value_proj_w"):
        cp_indexpool_compress_fp32(k_idx, vp_w[:-1], gp_w, pb, nw, plan=plan)
    with pytest.raises(ValueError, match="gate_proj_w"):
        cp_indexpool_compress_fp32(k_idx, vp_w, gp_w[:, :-1], pb, nw, plan=plan)
    with pytest.raises(ValueError, match="position_bias"):
        cp_indexpool_compress_fp32(k_idx, vp_w, gp_w, pb[:3], nw, plan=plan)
    with pytest.raises(ValueError, match="norm_weight"):
        cp_indexpool_compress_fp32(k_idx, vp_w, gp_w, pb, nw[:-1], plan=plan)

    gk_ref = cp_indexpool_compress_fp32(k_idx, vp_w, gp_w, pb, nw, plan=plan)
    # Mismatched group_keys_global feature dimension fails closed.
    with pytest.raises(ValueError, match="group_keys_global"):
        cp_indexpool_select_global(q_idx, qw, gk_ref[:, :-2], plan=plan, prior_group_budget=4)

    # CPU BF16 autocast must not downcast IndexPool compression or selection, and CPU
    # fallback must return requires_grad=False matching CUDA!
    vp_req = vp_w.clone().requires_grad_(True)
    gk_req = cp_indexpool_compress_fp32(k_idx, vp_req, gp_w, pb, nw, plan=plan)
    assert not gk_req.requires_grad

    # Direct Hy41CPShardPlan.__post_init__, eps <= 0, and prior_group_budget < 0 fail closed.
    with pytest.raises(ValueError, match="cu_seqlens"):
        Hy41CPShardPlan(
            cp_rank=0,
            cp_world_size=2,
            rank_lengths=(4, 6),
            rank_starts=(0, 4),
            total_len=10,
            cu_seqlens=(0, 8),
        )
    with pytest.raises(ValueError, match="eps"):
        cp_indexpool_compress_fp32(k_idx, vp_w, gp_w, pb, nw, plan=plan, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        cp_indexpool_compress_fp32(k_idx, vp_w, gp_w, pb, nw, plan=plan, eps=-1e-5)
    with pytest.raises(ValueError, match="prior_group_budget"):
        cp_indexpool_select_global(q_idx, qw, gk_ref, plan=plan, prior_group_budget=-1)

    sel_ref = cp_indexpool_select_global(q_idx, qw, gk_ref, plan=plan, prior_group_budget=4)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        gk_ac = cp_indexpool_compress_fp32(k_idx, vp_w, gp_w, pb, nw, plan=plan)
        sel_ac = cp_indexpool_select_global(q_idx, qw, gk_ac, plan=plan, prior_group_budget=4)
    assert gk_ac.dtype == torch.float32
    assert torch.equal(_bits(gk_ac), _bits(gk_ref))
    assert torch.equal(sel_ac, sel_ref)


def _cp_swa_worker(rank: int, world_size: int, init_method: str, total_len: int, cu_seqlens, q_out):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl", init_method=init_method, world_size=world_size, rank=rank
        )
        torch.manual_seed(3100 + total_len)
        num_heads, d_qk, d_v = 8, 256, 256
        q_full = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
        k_full = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
        v_full = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16)
        sinks = torch.linspace(0.4, 1.8, num_heads, device=dev, dtype=torch.float32)
        dy_full = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16) * 2.0

        plan_cp = Hy41CPShardPlan.even(total_len, rank, world_size, cu_seqlens=cu_seqlens)
        s0, s1 = plan_cp.local_start, plan_cp.local_end

        # CP > 1 forward + backward
        q_l = q_full[s0:s1].detach().clone().requires_grad_(True)
        k_l = k_full[s0:s1].detach().clone().requires_grad_(True)
        v_l = v_full[s0:s1].detach().clone().requires_grad_(True)
        s_l = sinks.detach().clone().requires_grad_(True)
        out_l, lse_l = hy41_cp_swa_attention(
            q_l, k_l, v_l, s_l, plan=plan_cp, cp_group=dist.group.WORLD, return_lse=True
        )
        (out_l * dy_full[s0:s1]).sum().backward()

        # Unsplit CP1 reference on same device
        plan_1 = Hy41CPShardPlan.even(total_len, 0, 1, cu_seqlens=cu_seqlens)
        q_1 = q_full.detach().clone().requires_grad_(True)
        k_1 = k_full.detach().clone().requires_grad_(True)
        v_1 = v_full.detach().clone().requires_grad_(True)
        s_1 = sinks.detach().clone().requires_grad_(True)
        out_1, lse_1 = hy41_cp_swa_attention(q_1, k_1, v_1, s_1, plan=plan_1, return_lse=True)
        (out_1 * dy_full).sum().backward()

        # Negative controls on rank 1: (1) local position reset; (2) stale/missing halo.
        neg_local_reset_diff: bool | None = None
        neg_stale_halo_diff: bool | None = None
        if rank == 1:
            local_pos_buggy = torch.arange(plan_cp.local_len, device=dev, dtype=torch.int32)
            zero_start = torch.zeros_like(local_pos_buggy)
            out_reset, _ = cp_swa_fwd_triton(
                q_l.detach(),
                k_l.detach(),
                v_l.detach(),
                sinks,
                q_global_pos=local_pos_buggy,
                q_sample_start=zero_start,
                ext_start=0,
                scale=d_qk ** (-0.5),
                window_size=HY41_SWA_WINDOW,
            )
            neg_local_reset_diff = not bool((_bits(out_reset) == _bits(out_1[s0:s1])).all())
            # Stale halo: pass zeroed halo prefix instead of rank 0's KV.
            halo_len = min(s0, HY41_SWA_WINDOW - 1)
            k_stale = torch.cat(
                [
                    torch.zeros(halo_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16),
                    k_l.detach(),
                ],
                dim=0,
            )
            v_stale = torch.cat(
                [
                    torch.zeros(halo_len, num_heads, d_v, device=dev, dtype=torch.bfloat16),
                    v_l.detach(),
                ],
                dim=0,
            )
            g_pos_all, s_start_all, _ = plan_cp.global_sample_bounds(dev)
            out_stale, _ = cp_swa_fwd_triton(
                q_l.detach(),
                k_stale,
                v_stale,
                sinks,
                q_global_pos=g_pos_all[s0:s1],
                q_sample_start=s_start_all[s0:s1],
                ext_start=s0 - halo_len,
                scale=d_qk ** (-0.5),
                window_size=HY41_SWA_WINDOW,
            )
            neg_stale_halo_diff = not bool((_bits(out_stale) == _bits(out_1[s0:s1])).all())

        q_out.put(
            {
                "ok": True,
                "rank": rank,
                "out_match": bool((_bits(out_l) == _bits(out_1[s0:s1])).all()),
                "lse_match": bool((_bits(lse_l) == _bits(lse_1[s0:s1])).all()),
                "dq_match": bool((_bits(q_l.grad) == _bits(q_1.grad[s0:s1])).all()),
                "dk_match": bool((_bits(k_l.grad) == _bits(k_1.grad[s0:s1])).all()),
                "dv_match": bool((_bits(v_l.grad) == _bits(v_1.grad[s0:s1])).all()),
                "dsink_match": bool((_bits(s_l.grad) == _bits(s_1.grad)).all()),
                "neg_local_reset_diff": neg_local_reset_diff,
                "neg_stale_halo_diff": neg_stale_halo_diff,
            }
        )
    except Exception:  # pragma: no cover
        q_out.put({"ok": False, "rank": rank, "traceback": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _cp_indexpool_worker(
    rank: int,
    world_size: int,
    init_method: str,
    total_len: int,
    cu_seqlens,
    h_idx: int,
    d_idx: int,
    near_ties: bool,
    q_out,
):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl", init_method=init_method, world_size=world_size, rank=rank
        )
        torch.manual_seed(3150 + total_len + h_idx * 17 + (1 if near_ties else 0))
        num_heads, d_qk, d_v = 4, 128, 128

        if near_ties:
            # Construct near-tie keys where 1-ULP SGEMM drift would flip Top-511 choices!
            base_k = torch.randn(1, d_idx, device=dev, dtype=torch.float32) * 0.5
            k_idx_full = (
                base_k + torch.randn(total_len, d_idx, device=dev, dtype=torch.float32) * 1e-4
            ).contiguous()
            base_q = torch.randn(1, h_idx, d_idx, device=dev, dtype=torch.float32) * 0.5
            q_idx_full = (
                base_q
                + torch.randn(total_len, h_idx, d_idx, device=dev, dtype=torch.float32) * 1e-4
            ).contiguous()
        else:
            k_idx_full = torch.randn(total_len, d_idx, device=dev, dtype=torch.bfloat16)
            q_idx_full = torch.randn(total_len, h_idx, d_idx, device=dev, dtype=torch.bfloat16)
        qw_full = torch.rand(total_len, h_idx, device=dev, dtype=torch.float32) + 0.1
        vp_w = torch.randn(d_idx, d_idx, device=dev, dtype=torch.float32) * 0.1
        gp_w = torch.randn(d_idx, d_idx, device=dev, dtype=torch.float32) * 0.1
        pos_bias = torch.randn(4, d_idx, device=dev, dtype=torch.float32) * 0.1
        norm_w = torch.ones(d_idx, device=dev, dtype=torch.float32)

        q_full = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
        k_full = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
        v_full = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16)
        sinks = torch.linspace(0.3, 1.5, num_heads, device=dev, dtype=torch.float32)
        dy_full = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16) * 2.0

        plan_cp = Hy41CPShardPlan.even(total_len, rank, world_size, cu_seqlens=cu_seqlens)
        plan_1 = Hy41CPShardPlan.even(total_len, 0, 1, cu_seqlens=cu_seqlens)
        s0, s1 = plan_cp.local_start, plan_cp.local_end

        # 1. Cross-rank 4-token FP32 IndexPool compression: CP vs CP1 bitwise equality!
        gk_cp = cp_indexpool_compress_fp32(
            k_idx_full[s0:s1],
            vp_w,
            gp_w,
            pos_bias,
            norm_w,
            plan=plan_cp,
            cp_group=dist.group.WORLD,
        )
        gk_1 = cp_indexpool_compress_fp32(k_idx_full, vp_w, gp_w, pos_bias, norm_w, plan=plan_1)
        gk_match = bool((_bits(gk_cp) == _bits(gk_1)).all())

        # 2. Global deterministic Top-511+own selection (2,048 slots) vs CP1!
        idx_cp = cp_indexpool_select_global(q_idx_full[s0:s1], qw_full[s0:s1], gk_cp, plan=plan_cp)
        idx_1 = cp_indexpool_select_global(q_idx_full, qw_full, gk_1, plan=plan_1)
        assert idx_cp.shape == (plan_cp.local_len, HY41_INDEX_BUDGET)
        idx_match = bool(torch.equal(idx_cp, idx_1[s0:s1]))

        # Verify strict sample-boundary confinement for every local query!
        g_pos_all, s_start_all, _ = plan_cp.global_sample_bounds(dev)
        g_pos_l = g_pos_all[s0:s1].unsqueeze(1)
        s_start_l = s_start_all[s0:s1].unsqueeze(1)
        valid_mask = idx_cp >= 0
        no_cross_sample_leak = bool(
            (~valid_mask | ((idx_cp >= s_start_l) & (idx_cp <= g_pos_l))).all()
        )

        # Negative control on rank >= 1 (when at least one local query has a cross-rank candidate).
        neg_rank_local_diff: bool | None = None
        if rank >= 1:
            has_cross_rank_cand = bool((s_start_all[s0:s1] < s0).any())
            if has_cross_rank_cand:
                idx_local_only = cp_indexpool_select_global(
                    q_idx_full[s0:s1],
                    qw_full[s0:s1],
                    gk_cp,
                    plan=plan_cp,
                    buggy_rank_local_only=True,
                )
                neg_rank_local_diff = not bool(torch.equal(idx_local_only, idx_1[s0:s1]))

        # 3. Cross-rank sparse KV gather + canonical atomic-free backward: CP vs CP1 bitwise!
        q_l = q_full[s0:s1].detach().clone().requires_grad_(True)
        k_l = k_full[s0:s1].detach().clone().requires_grad_(True)
        v_l = v_full[s0:s1].detach().clone().requires_grad_(True)
        s_l = sinks.detach().clone().requires_grad_(True)
        out_l, lse_l = hy41_cp_sparse_attention(
            q_l, k_l, v_l, s_l, idx_cp, plan=plan_cp, cp_group=dist.group.WORLD, return_lse=True
        )
        (out_l * dy_full[s0:s1]).sum().backward()

        q_1 = q_full.detach().clone().requires_grad_(True)
        k_1 = k_full.detach().clone().requires_grad_(True)
        v_1 = v_full.detach().clone().requires_grad_(True)
        s_1 = sinks.detach().clone().requires_grad_(True)
        out_1, lse_1 = hy41_cp_sparse_attention(
            q_1, k_1, v_1, s_1, idx_1, plan=plan_1, return_lse=True
        )
        (out_1 * dy_full).sum().backward()

        # Packed isolation check on rank 0: sample 1 inside packed run must match standalone!
        packed_iso_match: bool | None = None
        if rank == 0 and cu_seqlens is not None and len(cu_seqlens) >= 3:
            a1, b1 = cu_seqlens[1], cu_seqlens[2]
            plan_s1 = Hy41CPShardPlan.even(b1 - a1, 0, 1)
            gk_s1 = cp_indexpool_compress_fp32(
                k_idx_full[a1:b1], vp_w, gp_w, pos_bias, norm_w, plan=plan_s1
            )
            idx_s1 = cp_indexpool_select_global(
                q_idx_full[a1:b1], qw_full[a1:b1], gk_s1, plan=plan_s1
            )
            q_s1 = q_full[a1:b1].detach().clone().requires_grad_(True)
            k_s1 = k_full[a1:b1].detach().clone().requires_grad_(True)
            v_s1 = v_full[a1:b1].detach().clone().requires_grad_(True)
            s_s1 = sinks.detach().clone().requires_grad_(True)
            out_s1, lse_s1 = hy41_cp_sparse_attention(
                q_s1, k_s1, v_s1, s_s1, idx_s1, plan=plan_s1, return_lse=True
            )
            (out_s1 * dy_full[a1:b1]).sum().backward()
            shifted_idx = torch.where(idx_s1 >= 0, idx_s1 + a1, idx_s1)
            packed_iso_match = bool(
                torch.equal(idx_1[a1:b1], shifted_idx)
                and (_bits(out_1[a1:b1]) == _bits(out_s1)).all()
                and (_bits(lse_1[a1:b1]) == _bits(lse_s1)).all()
                and (_bits(q_1.grad[a1:b1]) == _bits(q_s1.grad)).all()
                and (_bits(k_1.grad[a1:b1]) == _bits(k_s1.grad)).all()
                and (_bits(v_1.grad[a1:b1]) == _bits(v_s1.grad)).all()
            )

        q_out.put(
            {
                "ok": True,
                "rank": rank,
                "gk_match": gk_match,
                "idx_match": idx_match,
                "no_cross_sample_leak": no_cross_sample_leak,
                "packed_iso_match": packed_iso_match,
                "neg_rank_local_diff": neg_rank_local_diff,
                "out_match": bool((_bits(out_l) == _bits(out_1[s0:s1])).all()),
                "lse_match": bool((_bits(lse_l) == _bits(lse_1[s0:s1])).all()),
                "dq_match": bool((_bits(q_l.grad) == _bits(q_1.grad[s0:s1])).all()),
                "dk_match": bool((_bits(k_l.grad) == _bits(k_1.grad[s0:s1])).all()),
                "dv_match": bool((_bits(v_l.grad) == _bits(v_1.grad[s0:s1])).all()),
                "dsink_match": bool((_bits(s_l.grad) == _bits(s_1.grad)).all()),
            }
        )
    except Exception:  # pragma: no cover
        q_out.put({"ok": False, "rank": rank, "traceback": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_mp(target, world_size: int, extra_args: tuple):
    ctx = mp.get_context("spawn")
    q_out = ctx.Queue()
    init_method = f"tcp://127.0.0.1:{_free_port()}"
    procs = [
        ctx.Process(target=target, args=(r, world_size, init_method, *extra_args, q_out))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = [q_out.get(timeout=180) for _ in range(world_size)]
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"
    return results


@_requires_gpus(1)
def test_hy41_cp_swa_and_sparse_reference_accuracy_fp64():
    """Verify CP1 SWA-512 and Sparse-MLA kernels against exact FP64 autograd ground truth."""
    dev = torch.device("cuda:0")
    torch.manual_seed(3199)
    # 1. Packed SWA-512 forward + backward vs FP64 reference (boundary across window=512).
    total_len, num_heads, d_qk, d_v = 600, 4, 128, 128
    cu = [0, 520, 600]
    scale = d_qk ** (-0.5)
    q = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
    k = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
    v = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16)
    sinks = torch.linspace(0.3, 1.5, num_heads, device=dev, dtype=torch.float32)
    dy = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16) * 2.0

    plan = Hy41CPShardPlan.even(total_len, 0, 1, cu_seqlens=cu)
    q_t = q.clone().requires_grad_(True)
    k_t = k.clone().requires_grad_(True)
    v_t = v.clone().requires_grad_(True)
    s_t = sinks.clone().requires_grad_(True)
    out_t, lse_t = hy41_cp_swa_attention(q_t, k_t, v_t, s_t, plan=plan, return_lse=True)
    assert not lse_t.requires_grad
    (out_t * dy).sum().backward()

    q_r = q.double().requires_grad_(True)
    k_r = k.double().requires_grad_(True)
    v_r = v.double().requires_grad_(True)
    s_r = sinks.double().requires_grad_(True)
    g_pos, s_start, _ = plan.global_sample_bounds(dev)
    q_idx = g_pos.to(torch.int64).unsqueeze(1)
    k_idx = g_pos.to(torch.int64).unsqueeze(0)
    mask = (k_idx <= q_idx) & (k_idx >= torch.clamp(q_idx - (HY41_SWA_WINDOW - 1), min=0))
    mask = mask & (k_idx >= s_start.to(torch.int64).unsqueeze(1))
    scores = torch.einsum("qhd,khd->hqk", q_r, k_r) * scale
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    sink_col = s_r.view(num_heads, 1, 1).expand(num_heads, total_len, 1)
    aug = torch.cat([scores, sink_col], dim=-1)
    lse_r = torch.logsumexp(aug, dim=-1).transpose(0, 1)
    probs = torch.softmax(aug, dim=-1)[..., :-1]
    out_r = torch.einsum("hqk,khd->qhd", probs, v_r)
    (out_r * dy.double()).sum().backward()

    assert torch.allclose(out_t.float(), out_r.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(lse_t.float(), lse_r.float(), atol=2e-2, rtol=2e-2)
    for g_t, g_r, atol in [
        (q_t.grad, q_r.grad, 5e-2),
        (k_t.grad, k_r.grad, 5e-2),
        (v_t.grad, v_r.grad, 5e-2),
        (s_t.grad, s_r.grad, 1e-1),
    ]:
        assert g_r.float().pow(2).mean().sqrt().item() > 0.25
        assert torch.allclose(g_t.float(), g_r.float(), atol=atol, rtol=3e-2)

    # 2. Sparse-MLA forward + backward vs FP64 reference on explicit non-contiguous indices.
    s_sp, budget = 96, 32
    q2 = torch.randn(s_sp, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
    k2 = torch.randn(s_sp, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
    v2 = torch.randn(s_sp, num_heads, d_v, device=dev, dtype=torch.bfloat16)
    dy2 = torch.randn(s_sp, num_heads, d_v, device=dev, dtype=torch.bfloat16) * 4.0
    sel = torch.full((s_sp, budget), -1, device=dev, dtype=torch.int32)
    for qi in range(s_sp):
        valid = torch.arange(0, qi + 1, device=dev, dtype=torch.int32)
        if valid.numel() > budget:
            pick = torch.linspace(0, qi, budget, device=dev).round().to(torch.int32)
            valid = torch.unique(pick, sorted=True)
        sel[qi, : valid.numel()] = valid

    plan2 = Hy41CPShardPlan.even(s_sp, 0, 1)
    q2_t = q2.clone().requires_grad_(True)
    k2_t = k2.clone().requires_grad_(True)
    v2_t = v2.clone().requires_grad_(True)
    s2_t = sinks.clone().requires_grad_(True)
    out2_t, lse2_t = hy41_cp_sparse_attention(
        q2_t, k2_t, v2_t, s2_t, sel, plan=plan2, return_lse=True
    )
    assert not lse2_t.requires_grad
    (out2_t * dy2).sum().backward()

    q2_r = q2.double().requires_grad_(True)
    k2_r = k2.double().requires_grad_(True)
    v2_r = v2.double().requires_grad_(True)
    s2_r = sinks.double().requires_grad_(True)
    sp_mask = torch.zeros((s_sp, s_sp), device=dev, dtype=torch.bool)
    for qi in range(s_sp):
        row = sel[qi]
        row = row[row >= 0].to(torch.int64)
        sp_mask[qi, row] = True
    sc2 = torch.einsum("qhd,khd->hqk", q2_r, k2_r) * scale
    sc2 = sc2.masked_fill(~sp_mask.unsqueeze(0), float("-inf"))
    sink2 = s2_r.view(num_heads, 1, 1).expand(num_heads, s_sp, 1)
    aug2 = torch.cat([sc2, sink2], dim=-1)
    lse2_r = torch.logsumexp(aug2, dim=-1).transpose(0, 1)
    p2 = torch.softmax(aug2, dim=-1)[..., :-1]
    out2_r = torch.einsum("hqk,khd->qhd", p2, v2_r)
    (out2_r * dy2.double()).sum().backward()

    assert torch.allclose(out2_t.float(), out2_r.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(lse2_t.float(), lse2_r.float(), atol=2e-2, rtol=2e-2)
    for g_t, g_r, atol in [
        (q2_t.grad, q2_r.grad, 5e-2),
        (k2_t.grad, k2_r.grad, 5e-2),
        (v2_t.grad, v2_r.grad, 5e-2),
        (s2_t.grad, s2_r.grad, 1e-1),
    ]:
        assert g_r.float().pow(2).mean().sqrt().item() > 0.25
        assert torch.allclose(g_t.float(), g_r.float(), atol=atol, rtol=3e-2)


@_requires_gpus(2)
def test_hy41_cp2_swa_512_halo_fwd_bwd_bitwise_equal_to_cp1():
    # Single continuous 1,030-token sequence -> rank 1 needs 511-token halo from rank 0!
    results = _run_mp(_cp_swa_worker, 2, (1030, None))
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["out_match"] and r["lse_match"]
        assert r["dq_match"] and r["dk_match"] and r["dv_match"] and r["dsink_match"]
        if r["rank"] == 1:
            assert r["neg_local_reset_diff"] is True and r["neg_stale_halo_diff"] is True
        else:
            assert r["neg_local_reset_diff"] is None and r["neg_stale_halo_diff"] is None
    assert any(r["neg_local_reset_diff"] is True for r in results)
    assert any(r["neg_stale_halo_diff"] is True for r in results)


@_requires_gpus(4)
def test_hy41_cp4_swa_512_multi_hop_halo_and_packed_samples_bitwise_equal_to_cp1():
    # 1,024 tokens across CP4 -> S_local=256 < 511 (multi-hop halo across 2 prior ranks!)
    # Packed as [700, 324] so sample 0 spans ranks 0,1,2 and sample 1 spans ranks 2,3!
    results = _run_mp(_cp_swa_worker, 4, (1024, [0, 700, 1024]))
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["out_match"] and r["lse_match"]
        assert r["dq_match"] and r["dk_match"] and r["dv_match"] and r["dsink_match"]
        if r["rank"] == 1:
            assert r["neg_local_reset_diff"] is True and r["neg_stale_halo_diff"] is True
        else:
            assert r["neg_local_reset_diff"] is None and r["neg_stale_halo_diff"] is None
    assert any(r["neg_local_reset_diff"] is True for r in results)
    assert any(r["neg_stale_halo_diff"] is True for r in results)


@_requires_gpus(2)
def test_hy41_cp2_indexpool_4tok_and_global_top511_sparse_mla_bitwise_equal_to_cp1():
    # 2,060 tokens (> 2,048!) split across CP2 = [1030, 1030] -> boundary splits a 4-tok group!
    results = _run_mp(_cp_indexpool_worker, 2, (2060, None, 4, 64, False))
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["gk_match"] and r["idx_match"] and r["no_cross_sample_leak"]
        if r["neg_rank_local_diff"] is not None:
            assert r["neg_rank_local_diff"] is True
        assert r["out_match"] and r["lse_match"]
        assert r["dq_match"] and r["dk_match"] and r["dv_match"] and r["dsink_match"]
    assert any(r["neg_rank_local_diff"] is True for r in results)


@_requires_gpus(4)
def test_hy41_cp4_indexpool_4tok_and_global_top511_sparse_mla_bitwise_equal_to_cp1():
    # 2,060 tokens (> 2,048) across CP4 = [515]*4 -> EVERY boundary splits a 4-tok group!
    results = _run_mp(_cp_indexpool_worker, 4, (2060, None, 4, 64, False))
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["gk_match"] and r["idx_match"] and r["no_cross_sample_leak"]
        if r["neg_rank_local_diff"] is not None:
            assert r["neg_rank_local_diff"] is True
        assert r["out_match"] and r["lse_match"]
        assert r["dq_match"] and r["dk_match"] and r["dv_match"] and r["dsink_match"]
    assert any(r["neg_rank_local_diff"] is True for r in results)


@_requires_gpus(4)
def test_hy41_cp4_indexpool_packed_non_mult4_zero_leak_and_bitwise_cp1():
    # Packed non-multiple-of-4 samples: [0, 1030, 2060] across CP4 (515/rank).
    # Sample 0 has 1030 tokens (1030 % 4 = 2) and spans ranks 0..1; sample 1 starts at 1030
    # and spans ranks 2..3. Must have 0 cross-sample leakage and bitwise match standalone sample 1!
    results = _run_mp(_cp_indexpool_worker, 4, (2060, [0, 1030, 2060], 4, 64, False))
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["gk_match"] and r["idx_match"] and r["no_cross_sample_leak"]
        if r["rank"] == 0:
            assert r["packed_iso_match"] is True
        else:
            assert r["packed_iso_match"] is None
        if r["neg_rank_local_diff"] is not None:
            assert r["neg_rank_local_diff"] is True
        assert r["out_match"] and r["lse_match"]
        assert r["dq_match"] and r["dk_match"] and r["dv_match"] and r["dsink_match"]
    assert any(r["packed_iso_match"] is True for r in results)
    assert any(r["neg_rank_local_diff"] is True for r in results)


@_requires_gpus(4)
def test_hy41_cp4_indexpool_16h_128d_near_ties_bitwise_equal_to_cp1():
    # Real Hy4.1-flash IndexPool (16H x 128D) with near-tie group keys and >2048 tokens.
    # Pinned-tile FP32 Triton compress + score must match CP1 bitwise on every rank.
    results = _run_mp(_cp_indexpool_worker, 4, (2060, None, 16, 128, True))
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["gk_match"] and r["idx_match"] and r["no_cross_sample_leak"]
        if r["neg_rank_local_diff"] is not None:
            assert r["neg_rank_local_diff"] is True
        assert r["out_match"] and r["lse_match"]
        assert r["dq_match"] and r["dk_match"] and r["dv_match"] and r["dsink_match"]
    assert any(r["neg_rank_local_diff"] is True for r in results)


@_requires_gpus(1)
def test_hy41_cp_indexpool_triton_compress_score_fp64_accuracy_and_cu_0_5_10():
    """Verify Triton compress/score vs FP64 reference and cu_seqlens=[0,5,10] on GPU."""
    from rl_engine.backends.shared.triton.hy41_flash.cp_attn import cp_indexpool_score_triton

    dev = torch.device("cuda:0")
    torch.manual_seed(3188)
    plan = Hy41CPShardPlan.even(10, 0, 1, cu_seqlens=[0, 5, 10])
    h_idx, d_idx = 16, 128
    k_idx = torch.randn(10, d_idx, device=dev, dtype=torch.bfloat16)
    q_idx = torch.randn(10, h_idx, d_idx, device=dev, dtype=torch.bfloat16)
    qw = torch.rand(10, h_idx, device=dev, dtype=torch.float32) + 0.1
    vp_w = torch.randn(d_idx, d_idx, device=dev, dtype=torch.float32) * 0.1
    gp_w = torch.randn(d_idx, d_idx, device=dev, dtype=torch.float32) * 0.1
    pb = torch.randn(4, d_idx, device=dev, dtype=torch.float32) * 0.1
    nw = torch.linspace(0.8, 1.2, d_idx, device=dev, dtype=torch.float32)

    gk = cp_indexpool_compress_fp32(k_idx, vp_w, gp_w, pb, nw, plan=plan)
    assert gk.shape == (2, d_idx)
    # Exact FP64 reference for the two within-sample 4-token groups [0..3] and [5..8].
    grouped = torch.stack([k_idx[0:4], k_idx[5:9]], dim=0).double()
    vals = torch.nn.functional.linear(grouped, vp_w.double())
    gates = torch.nn.functional.linear(grouped, gp_w.double()) + pb.double()[None, :, :]
    pooled = (vals * torch.softmax(gates, dim=1)).sum(dim=1)
    gk_ref = pooled * torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw.double()
    assert torch.allclose(gk, gk_ref.float(), atol=1e-5, rtol=1e-5)

    scores = cp_indexpool_score_triton(q_idx, qw, gk)
    head_ref = torch.einsum("qhd,gd->qhg", q_idx.double(), gk.double())
    scores_ref = (torch.relu(head_ref) * qw.double().unsqueeze(-1)).sum(dim=1)
    assert torch.allclose(scores, scores_ref.float(), atol=1e-4, rtol=1e-5)

    sel = cp_indexpool_select_global(q_idx, qw, gk, plan=plan, prior_group_budget=4)
    assert [int(v) for v in sel[8].tolist() if v >= 0] == [5, 6, 7, 8]
    assert [int(v) for v in sel[9].tolist() if v >= 0] == [5, 6, 7, 8, 9]


@_requires_gpus(1)
def test_hy41_cp_validation_empty_telemetry_and_grid_y_guard():
    """Verify non-integer indices_local rejection, empty-batch telemetry, and h_size guard."""
    from rl_engine.backends.shared.triton.hy41_flash.cp_attn import (
        cp_bwd_prep_triton,
        cp_sparse_fwd_triton,
    )
    from rl_engine.ops.autograd.backward_runtime import (
        reset_backward_runtime,
        snapshot_backward_runtime,
    )

    dev = torch.device("cuda:0")
    plan_small = Hy41CPShardPlan.even(4, 0, 1)
    q = torch.randn(4, 4, 64, device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    sinks = torch.zeros(4, device=dev, dtype=torch.float32)

    # Non-integer indices_local must fail closed with TypeError.
    with pytest.raises(TypeError, match="int32 or int64"):
        hy41_cp_sparse_attention(
            q, k, v, sinks, torch.zeros((4, 8), device=dev, dtype=torch.float32), plan=plan_small
        )
    with pytest.raises(TypeError, match="int32 or int64"):
        hy41_cp_sparse_attention(
            q, k, v, sinks, torch.zeros((4, 8), device=dev, dtype=torch.bool), plan=plan_small
        )

    # Empty-batch backward records zero telemetry for both CP SWA and CP Sparse.
    plan_empty = Hy41CPShardPlan.even(0, 0, 1)
    q_e = torch.empty((0, 4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_e = torch.empty((0, 4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v_e = torch.empty((0, 4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    s_e = torch.zeros((4,), device=dev, dtype=torch.float32, requires_grad=True)
    reset_backward_runtime()
    o_swa, lse_swa = hy41_cp_swa_attention(q_e, k_e, v_e, s_e, plan=plan_empty, return_lse=True)
    assert not lse_swa.requires_grad
    o_swa.sum().backward()
    assert snapshot_backward_runtime() == {}

    idx_e = torch.empty((0, 8), device=dev, dtype=torch.int32)
    reset_backward_runtime()
    o_sp, lse_sp = hy41_cp_sparse_attention(
        q_e, k_e, v_e, s_e, idx_e, plan=plan_empty, return_lse=True
    )
    assert not lse_sp.requires_grad
    o_sp.sum().backward()
    assert snapshot_backward_runtime() == {}

    # Host gridDim.y guard (h_size > 65535) fails closed before launch.
    h_ov = 65536
    q_ov = torch.empty((0, h_ov, 64), device=dev, dtype=torch.bfloat16)
    s_ov = torch.zeros((h_ov,), device=dev, dtype=torch.float32)
    lse_ov = torch.empty((0, h_ov), device=dev, dtype=torch.float32)
    i32_e = torch.empty((0,), device=dev, dtype=torch.int32)
    with pytest.raises(ValueError, match="gridDim.y"):
        cp_swa_fwd_triton(
            q_ov, q_ov, q_ov, s_ov, q_global_pos=i32_e, q_sample_start=i32_e, ext_start=0, scale=0.1
        )
    with pytest.raises(ValueError, match="gridDim.y"):
        cp_sparse_fwd_triton(q_ov, q_ov, q_ov, s_ov, idx_e, scale=0.1)
    with pytest.raises(ValueError, match="gridDim.y"):
        cp_bwd_prep_triton(q_ov, q_ov, lse_ov, s_ov)

    # IndexPool Triton compress & score shape/device guards fail closed before kernel launch.
    from rl_engine.backends.shared.triton.hy41_flash.cp_attn import (
        cp_indexpool_compress_triton,
        cp_indexpool_score_triton,
    )

    plan_ip = Hy41CPShardPlan.even(8, 0, 1)
    k_ip = torch.randn(8, 32, device=dev, dtype=torch.bfloat16)
    q_ip = torch.randn(8, 4, 32, device=dev, dtype=torch.bfloat16)
    qw_ip = torch.ones(8, 4, device=dev, dtype=torch.float32)
    vp_ip = torch.randn(32, 32, device=dev, dtype=torch.float32)
    gp_ip = torch.randn(32, 32, device=dev, dtype=torch.float32)
    pb_ip = torch.randn(4, 32, device=dev, dtype=torch.float32)
    nw_ip = torch.ones(32, device=dev, dtype=torch.float32)
    gs_ip = torch.tensor([0, 4], device=dev, dtype=torch.int64)
    gk_ip = cp_indexpool_compress_triton(k_ip, gs_ip, vp_ip, gp_ip, pb_ip, nw_ip)

    with pytest.raises(ValueError, match="group_keys_global"):
        cp_indexpool_score_triton(q_ip, qw_ip, gk_ip[:, :-4])
    with pytest.raises(ValueError, match="group_keys_global"):
        cp_indexpool_select_global(q_ip, qw_ip, gk_ip[:, :-4], plan=plan_ip)
    with pytest.raises(ValueError, match="device"):
        cp_indexpool_score_triton(q_ip, qw_ip.cpu(), gk_ip)
    with pytest.raises(ValueError, match="device"):
        cp_indexpool_score_triton(q_ip, qw_ip, gk_ip.cpu())
    with pytest.raises(ValueError, match="device"):
        cp_indexpool_select_global(q_ip, qw_ip, gk_ip.cpu(), plan=plan_ip)
    with pytest.raises(ValueError, match="value_proj_w"):
        cp_indexpool_compress_triton(k_ip, gs_ip, vp_ip[:-1], gp_ip, pb_ip, nw_ip)
    with pytest.raises(ValueError, match="position_bias"):
        cp_indexpool_compress_triton(k_ip, gs_ip, vp_ip, gp_ip, pb_ip[:3], nw_ip)
    with pytest.raises(ValueError, match="device"):
        cp_indexpool_compress_triton(k_ip, gs_ip, vp_ip.cpu(), gp_ip, pb_ip, nw_ip)
    with pytest.raises(ValueError, match="device"):
        cp_indexpool_compress_fp32(k_ip, vp_ip, gp_ip, pb_ip, nw_ip.cpu(), plan=plan_ip)

    # Proactive hardening regressions: non-power-of-2 MLA D_QK=192/D_V=96, group_token_starts
    # bounds, int64->int32 index wraparound, k_rank_start<0, sinks=-inf no NaN, empty local_k!
    from rl_engine.backends.shared.triton.hy41_flash.cp_attn import (
        cp_sparse_bwd_dkv_canonical_triton,
    )

    with pytest.raises(ValueError, match="group_token_starts"):
        cp_indexpool_compress_triton(
            k_ip, torch.tensor([6], device=dev, dtype=torch.int64), vp_ip, gp_ip, pb_ip, nw_ip
        )
    with pytest.raises(ValueError, match="eps"):
        cp_indexpool_compress_triton(k_ip, gs_ip, vp_ip, gp_ip, pb_ip, nw_ip, eps=0.0)

    # Non-power-of-2 MLA head dims (D_QK=192, D_V=96) work cleanly on both SWA and Sparse!
    plan_np2 = Hy41CPShardPlan.even(16, 0, 1)
    q_np2 = torch.randn(16, 4, 192, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_np2 = torch.randn(16, 4, 192, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v_np2 = torch.randn(16, 4, 96, device=dev, dtype=torch.bfloat16, requires_grad=True)
    s_np2 = torch.zeros(4, device=dev, dtype=torch.float32, requires_grad=True)
    out_np2, lse_np2 = hy41_cp_swa_attention(
        q_np2, k_np2, v_np2, s_np2, plan=plan_np2, return_lse=True
    )
    assert out_np2.shape == (16, 4, 96) and torch.isfinite(out_np2).all()
    out_np2.sum().backward()
    assert torch.isfinite(q_np2.grad).all() and torch.isfinite(v_np2.grad).all()

    # Out-of-range / int64-wraparound, future-key, and cross-sample indices fail closed!
    with pytest.raises(ValueError, match="indices_local"):
        hy41_cp_sparse_attention(
            q,
            k,
            v,
            sinks,
            torch.tensor([[2**32], [0], [0], [0]], device=dev, dtype=torch.int64),
            plan=plan_small,
        )
    # Future key within same sample (query 0 attending to key 2 > 0) rejected!
    with pytest.raises(ValueError, match="future key"):
        hy41_cp_sparse_attention(
            q,
            k,
            v,
            sinks,
            torch.tensor([[2, -1], [0, -1], [0, -1], [0, -1]], device=dev, dtype=torch.int32),
            plan=plan_small,
        )
    # Cross-sample key in packed sequence [0, 4, 8] (both earlier-sample & later-sample) rejected!
    plan_packed_8 = Hy41CPShardPlan.even(8, 0, 1, cu_seqlens=[0, 4, 8])
    q8 = torch.randn(8, 4, 64, device=dev, dtype=torch.bfloat16)
    k8 = torch.randn_like(q8)
    v8 = torch.randn_like(q8)
    idx_cross_prev = torch.full((8, 2), -1, device=dev, dtype=torch.int32)
    idx_cross_prev[5, 0] = 2  # sample 1 query (pos 5 in [4, 8)) referencing sample 0 key 2!
    with pytest.raises(ValueError, match="another packed sample"):
        hy41_cp_sparse_attention(q8, k8, v8, sinks, idx_cross_prev, plan=plan_packed_8)
    idx_cross_next = torch.full((8, 2), -1, device=dev, dtype=torch.int32)
    idx_cross_next[2, 0] = 5  # sample 0 query (pos 2 in [0, 4)) referencing sample 1 key 5!
    with pytest.raises(ValueError, match="another packed sample"):
        hy41_cp_sparse_attention(q8, k8, v8, sinks, idx_cross_next, plan=plan_packed_8)
    # Also verify multi-rank CP shard (rank 1 owns [4, 8)): future key & cross-sample key rejected!
    plan_cp2_r1 = Hy41CPShardPlan.even(8, 1, 2, cu_seqlens=[0, 4, 8])
    idx_r1_cross = torch.tensor([[3], [4], [5], [6]], device=dev, dtype=torch.int32)
    with pytest.raises(ValueError, match="another packed sample"):
        hy41_cp_sparse_attention(q, k, v, sinks, idx_r1_cross, plan=plan_cp2_r1)
    idx_r1_future = torch.tensor([[4], [6], [5], [6]], device=dev, dtype=torch.int32)
    with pytest.raises(ValueError, match="future key"):
        hy41_cp_sparse_attention(q, k, v, sinks, idx_r1_future, plan=plan_cp2_r1)
    with pytest.raises(ValueError, match="k_rank_start"):
        cp_sparse_bwd_dkv_canonical_triton(
            q,
            k,
            v,
            v,
            torch.zeros((4, 4), device=dev),
            torch.zeros((4, 4), device=dev),
            torch.full((4, 4), -1, device=dev, dtype=torch.int32),
            k_rank_start=-1,
            scale=0.1,
        )

    # sinks=-inf with all -1 sparse indices returns finite 0 (no NaN) & omits dkv telemetry!
    q_s = torch.randn(4, 4, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_s = torch.randn_like(q_s, requires_grad=True)
    v_s = torch.randn_like(q_s, requires_grad=True)
    s_ninf = torch.full((4,), float("-inf"), device=dev, dtype=torch.float32, requires_grad=True)
    all_neg1 = torch.full((4, 8), -1, device=dev, dtype=torch.int32)
    reset_backward_runtime()
    o_s = hy41_cp_sparse_attention(q_s, k_s, v_s, s_ninf, all_neg1, plan=plan_small)
    assert torch.isfinite(o_s).all() and float(o_s.abs().max().item()) == 0.0
    o_s.sum().backward()
    snap = snapshot_backward_runtime()
    assert "_hy41_cp_sparse_bwd_dkv_canonical_kernel" not in str(snap)

    # Chunked cp_indexpool_select_global must be 0-bit identical across chunk sizes and guard < 1.
    plan_ch = Hy41CPShardPlan.even(64, 0, 1, cu_seqlens=[0, 29, 64])
    k_ch = torch.randn(64, 32, device=dev, dtype=torch.bfloat16)
    q_ch = torch.randn(64, 4, 32, device=dev, dtype=torch.bfloat16)
    qw_ch = torch.rand(64, 4, device=dev, dtype=torch.float32) + 0.1
    gk_ch = cp_indexpool_compress_fp32(k_ch, vp_ip, gp_ip, pb_ip, nw_ip, plan=plan_ch)
    sel_full = cp_indexpool_select_global(
        q_ch, qw_ch, gk_ch, plan=plan_ch, prior_group_budget=6, q_chunk_size=64
    )
    sel_chunked = cp_indexpool_select_global(
        q_ch, qw_ch, gk_ch, plan=plan_ch, prior_group_budget=6, q_chunk_size=13
    )
    assert torch.equal(sel_full, sel_chunked)
    with pytest.raises(ValueError, match="q_chunk_size"):
        cp_indexpool_select_global(q_ch, qw_ch, gk_ch, plan=plan_ch, q_chunk_size=0)


class _DropGradOnFlagFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, drop_grad: bool) -> torch.Tensor:
        ctx.drop_grad = bool(drop_grad)
        ctx.set_materialize_grads(False)
        return x.clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if ctx.drop_grad:
            return None, None
        return grad_out, None


def _cp2_none_grad_worker(rank: int, world_size: int, init_method: str, q_out):
    """Verify CP=2 backward does not deadlock & preserves cross-rank dK/dV/dsink when
    rank 0 receives grad_out_local=None (set_materialize_grads(False)) while rank 1 backprops."""
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl", init_method=init_method, world_size=world_size, rank=rank
        )
        torch.manual_seed(3199)
        total_len, num_heads, d_qk, d_v = 640, 4, 64, 64
        q_full = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
        k_full = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
        v_full = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16)
        sinks = torch.linspace(0.3, 1.2, num_heads, device=dev, dtype=torch.float32)
        dy_r1 = torch.randn(total_len // 2, num_heads, d_v, device=dev, dtype=torch.bfloat16)
        dy_full = torch.cat([torch.zeros_like(dy_r1), dy_r1], dim=0)

        plan_cp = Hy41CPShardPlan.even(total_len, rank, world_size)
        plan_1 = Hy41CPShardPlan.even(total_len, 0, 1)
        s0, s1 = plan_cp.local_start, plan_cp.local_end

        # 1) SWA Halo CP=2 with rank 0 passing grad_out_local=None into _Hy41CPSwaHaloFn.backward
        q_l = q_full[s0:s1].detach().clone().requires_grad_(True)
        k_l = k_full[s0:s1].detach().clone().requires_grad_(True)
        v_l = v_full[s0:s1].detach().clone().requires_grad_(True)
        s_l = sinks.detach().clone().requires_grad_(True)
        out_l = hy41_cp_swa_attention(q_l, k_l, v_l, s_l, plan=plan_cp, cp_group=dist.group.WORLD)
        gated_l = _DropGradOnFlagFn.apply(out_l, rank == 0)
        (gated_l * dy_full[s0:s1]).sum().backward()

        q_1 = q_full.detach().clone().requires_grad_(True)
        k_1 = k_full.detach().clone().requires_grad_(True)
        v_1 = v_full.detach().clone().requires_grad_(True)
        s_1 = sinks.detach().clone().requires_grad_(True)
        out_1 = hy41_cp_swa_attention(q_1, k_1, v_1, s_1, plan=plan_1)
        (out_1 * dy_full).sum().backward()

        swa_ok = (
            (
                q_l.grad is None
                if rank == 0
                else torch.equal(_bits(q_l.grad), _bits(q_1.grad[s0:s1]))
            )
            and torch.equal(_bits(k_l.grad), _bits(k_1.grad[s0:s1]))
            and torch.equal(_bits(v_l.grad), _bits(v_1.grad[s0:s1]))
            and torch.equal(_bits(s_l.grad), _bits(s_1.grad))
            and float(k_l.grad.float().abs().max().item()) > 0.0
        )

        # 2) Sparse MLA CP=2 with rank 0 passing grad_out_local=None into backward
        # Rank 1 queries attend to BOTH rank-0 keys (0..7) and their own local key (qi),
        # so both ranks receive non-zero dK/dV matching CP=1 bitwise with zero deadlock!
        idx_full = torch.full((total_len, 16), -1, device=dev, dtype=torch.int32)
        for qi in range(total_len):
            n_att = min(8, qi + 1)
            idx_full[qi, :n_att] = torch.arange(n_att, device=dev, dtype=torch.int32)
            if qi >= 8:
                idx_full[qi, 8] = qi

        q_ls = q_full[s0:s1].detach().clone().requires_grad_(True)
        k_ls = k_full[s0:s1].detach().clone().requires_grad_(True)
        v_ls = v_full[s0:s1].detach().clone().requires_grad_(True)
        s_ls = sinks.detach().clone().requires_grad_(True)
        out_ls = hy41_cp_sparse_attention(
            q_ls, k_ls, v_ls, s_ls, idx_full[s0:s1], plan=plan_cp, cp_group=dist.group.WORLD
        )
        gated_ls = _DropGradOnFlagFn.apply(out_ls, rank == 0)
        (gated_ls * dy_full[s0:s1]).sum().backward()

        q_1s = q_full.detach().clone().requires_grad_(True)
        k_1s = k_full.detach().clone().requires_grad_(True)
        v_1s = v_full.detach().clone().requires_grad_(True)
        s_1s = sinks.detach().clone().requires_grad_(True)
        out_1s = hy41_cp_sparse_attention(q_1s, k_1s, v_1s, s_1s, idx_full, plan=plan_1)
        (out_1s * dy_full).sum().backward()

        sparse_ok = (
            (
                q_ls.grad is None
                if rank == 0
                else torch.equal(_bits(q_ls.grad), _bits(q_1s.grad[s0:s1]))
            )
            and torch.equal(_bits(k_ls.grad), _bits(k_1s.grad[s0:s1]))
            and torch.equal(_bits(v_ls.grad), _bits(v_1s.grad[s0:s1]))
            and torch.equal(_bits(s_ls.grad), _bits(s_1s.grad))
            and float(k_ls.grad.float().abs().max().item()) > 0.0
        )

        dist.destroy_process_group()
        q_out.put({"rank": rank, "ok": True, "swa_ok": swa_ok, "sparse_ok": sparse_ok})
    except Exception:
        if dist.is_initialized():
            dist.destroy_process_group()
        q_out.put({"rank": rank, "ok": False, "traceback": traceback.format_exc()})


@_requires_gpus(2)
def test_hy41_cp2_backward_none_grad_rank_no_deadlock_and_exact_cross_rank_dkv():
    """CP=2 backward must not deadlock and must match CP=1 bitwise when rank 0 has grad_out=None."""
    results = _run_mp(_cp2_none_grad_worker, 2, ())
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["swa_ok"] and r["sparse_ok"]


def _cp2_asymmetric_requires_grad_worker(rank: int, world_size: int, init_method: str, q_out):
    """Verify CP=2 backward does not deadlock when rank 0 needs dK/dV/dsink and rank 1 only dQ."""
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl", init_method=init_method, world_size=world_size, rank=rank
        )
        torch.manual_seed(3201)
        total_len, num_heads, d_qk, d_v = 640, 4, 64, 64
        q_full = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
        k_full = torch.randn(total_len, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
        v_full = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16)
        sinks = torch.linspace(0.3, 1.2, num_heads, device=dev, dtype=torch.float32)
        dy_full = torch.randn(total_len, num_heads, d_v, device=dev, dtype=torch.bfloat16)

        plan_cp = Hy41CPShardPlan.even(total_len, rank, world_size)
        plan_1 = Hy41CPShardPlan.even(total_len, 0, 1)
        s0, s1 = plan_cp.local_start, plan_cp.local_end

        # 1) SWA Halo: rank 0 needs q/k/v/sinks grads; rank 1 only needs q grad (k/v/sinks frozen).
        q_l = q_full[s0:s1].detach().clone().requires_grad_(True)
        k_l = k_full[s0:s1].detach().clone().requires_grad_(rank == 0)
        v_l = v_full[s0:s1].detach().clone().requires_grad_(rank == 0)
        s_l = sinks.detach().clone().requires_grad_(rank == 0)
        out_l = hy41_cp_swa_attention(q_l, k_l, v_l, s_l, plan=plan_cp, cp_group=dist.group.WORLD)
        (out_l * dy_full[s0:s1]).sum().backward()

        q_1 = q_full.detach().clone().requires_grad_(True)
        k_1 = k_full.detach().clone().requires_grad_(True)
        v_1 = v_full.detach().clone().requires_grad_(True)
        s_1 = sinks.detach().clone().requires_grad_(True)
        out_1 = hy41_cp_swa_attention(q_1, k_1, v_1, s_1, plan=plan_1)
        (out_1 * dy_full).sum().backward()

        swa_ok = torch.equal(_bits(q_l.grad), _bits(q_1.grad[s0:s1])) and (
            (
                torch.equal(_bits(k_l.grad), _bits(k_1.grad[s0:s1]))
                and torch.equal(_bits(v_l.grad), _bits(v_1.grad[s0:s1]))
                and torch.equal(_bits(s_l.grad), _bits(s_1.grad))
            )
            if rank == 0
            else (k_l.grad is None and v_l.grad is None and s_l.grad is None)
        )

        # 2) Sparse MLA: same asymmetric requires_grad across CP ranks.
        idx_full = torch.full((total_len, 16), -1, device=dev, dtype=torch.int32)
        for qi in range(total_len):
            n_att = min(8, qi + 1)
            idx_full[qi, :n_att] = torch.arange(n_att, device=dev, dtype=torch.int32)
            if qi >= 8:
                idx_full[qi, 8] = qi

        q_ls = q_full[s0:s1].detach().clone().requires_grad_(True)
        k_ls = k_full[s0:s1].detach().clone().requires_grad_(rank == 0)
        v_ls = v_full[s0:s1].detach().clone().requires_grad_(rank == 0)
        s_ls = sinks.detach().clone().requires_grad_(rank == 0)
        out_ls = hy41_cp_sparse_attention(
            q_ls, k_ls, v_ls, s_ls, idx_full[s0:s1], plan=plan_cp, cp_group=dist.group.WORLD
        )
        (out_ls * dy_full[s0:s1]).sum().backward()

        q_1s = q_full.detach().clone().requires_grad_(True)
        k_1s = k_full.detach().clone().requires_grad_(True)
        v_1s = v_full.detach().clone().requires_grad_(True)
        s_1s = sinks.detach().clone().requires_grad_(True)
        out_1s = hy41_cp_sparse_attention(q_1s, k_1s, v_1s, s_1s, idx_full, plan=plan_1)
        (out_1s * dy_full).sum().backward()

        sparse_ok = torch.equal(_bits(q_ls.grad), _bits(q_1s.grad[s0:s1])) and (
            (
                torch.equal(_bits(k_ls.grad), _bits(k_1s.grad[s0:s1]))
                and torch.equal(_bits(v_ls.grad), _bits(v_1s.grad[s0:s1]))
                and torch.equal(_bits(s_ls.grad), _bits(s_1s.grad))
            )
            if rank == 0
            else (k_ls.grad is None and v_ls.grad is None and s_ls.grad is None)
        )

        dist.destroy_process_group()
        q_out.put({"rank": rank, "ok": True, "swa_ok": swa_ok, "sparse_ok": sparse_ok})
    except Exception:
        if dist.is_initialized():
            dist.destroy_process_group()
        q_out.put({"rank": rank, "ok": False, "traceback": traceback.format_exc()})


@_requires_gpus(2)
def test_hy41_cp2_backward_asymmetric_requires_grad_no_deadlock():
    """CP=2 backward must not deadlock when only one rank requires dK/dV/dsink."""
    results = _run_mp(_cp2_asymmetric_requires_grad_worker, 2, ())
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["swa_ok"] and r["sparse_ok"]
