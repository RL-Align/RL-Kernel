# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hy4.1-flash Context Parallel SWA halo (31a) & cross-rank IndexPool (31b) (RFC #1408 item 31).

Qualifies CP2 and CP4 bitwise equality against unsplit CP1 on both forward and
backward (``out``, ``lse``, ``dQ``, ``dK``, ``dV``, ``d_sink``):

- **31a (512-token SWA Halo)**:
  - Exchanges the exact multi-rank preceding KV halo ``[max(0, start - 511), start)``
    in forward (supporting both ``S_local >= 511`` and ``S_local < 511``!) and the
    trailing query/grad halo ``[end, min(S_total, end + 511))`` in backward so
    every query and key executes in exact sample-local canonical global order.
- **31b (Cross-Rank 4-token FP32 IndexPool & Global Top-511+Own Sparse MLA)**:
  - Stitches 0–3 cross-rank boundary tokens when shard lengths are not multiples
    of 4, runs strict autocast-off FP32 gated 4-token pooling (``HYV4FlashKeyCompressor``
    contract), merges global complete groups across CP ranks, performs global
    deterministic Top-511+own selection (descending score, ascending global group
    ID; expanding to 2,048 logical KV slots with ``-1`` sentinels), and runs
    deterministic sparse KV gather + atomic-free canonical backward.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.cp_attn import (
    CP_DSINK_KERNEL_ID,
    CP_SPARSE_BWD_DQ_KERNEL_ID,
    CP_SWA_BWD_DKV_KERNEL_ID,
    CP_SWA_BWD_DQ_KERNEL_ID,
    cp_bwd_prep_triton,
    cp_dsink_reduce_triton,
    cp_sparse_bwd_dkv_canonical_triton,
    cp_sparse_bwd_dq_triton,
    cp_sparse_fwd_triton,
    cp_swa_bwd_dkv_triton,
    cp_swa_bwd_dq_triton,
    cp_swa_fwd_triton,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-cp-window-and-group-v1"
HY41_SWA_WINDOW = 512
HY41_INDEX_KPOOL = 4
HY41_INDEX_PRIOR_GROUPS = 511
HY41_INDEX_BUDGET = 2048  # 511 prior complete groups * 4 + 4 own-group slots


@dataclass(frozen=True)
class Hy41CPShardPlan:
    """Global-position partition metadata for one CP rank."""

    cp_rank: int
    cp_world_size: int
    rank_lengths: tuple[int, ...]
    rank_starts: tuple[int, ...]
    total_len: int
    cu_seqlens: tuple[int, ...]

    @classmethod
    def even(
        cls,
        total_len: int,
        cp_rank: int,
        cp_world_size: int,
        *,
        cu_seqlens: Sequence[int] | None = None,
    ) -> Hy41CPShardPlan:
        if cp_world_size < 1 or not (0 <= cp_rank < cp_world_size):
            raise ValueError(f"invalid cp_rank={cp_rank}, cp_world_size={cp_world_size}")
        if total_len < 0:
            raise ValueError(f"total_len must be >= 0, got {total_len}")
        base, rem = divmod(total_len, cp_world_size)
        lens = tuple(base + (1 if r < rem else 0) for r in range(cp_world_size))
        starts_list = [0]
        for ln in lens[:-1]:
            starts_list.append(starts_list[-1] + ln)
        cu = (0, total_len) if cu_seqlens is None else tuple(int(v) for v in cu_seqlens)
        if len(cu) < 2 or cu[0] != 0 or cu[-1] != total_len:
            raise ValueError(f"cu_seqlens must start at 0 and end at {total_len}, got {cu}")
        return cls(
            cp_rank=int(cp_rank),
            cp_world_size=int(cp_world_size),
            rank_lengths=lens,
            rank_starts=tuple(starts_list),
            total_len=int(total_len),
            cu_seqlens=cu,
        )

    @property
    def local_start(self) -> int:
        return self.rank_starts[self.cp_rank]

    @property
    def local_len(self) -> int:
        return self.rank_lengths[self.cp_rank]

    @property
    def local_end(self) -> int:
        return self.local_start + self.local_len

    def global_sample_bounds(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(global_pos, sample_start, sample_end)`` int32 ``[total_len]``."""
        g_pos = torch.arange(self.total_len, device=device, dtype=torch.int32)
        s_start = torch.empty(self.total_len, device=device, dtype=torch.int32)
        s_end = torch.empty(self.total_len, device=device, dtype=torch.int32)
        for i in range(len(self.cu_seqlens) - 1):
            a, b = self.cu_seqlens[i], self.cu_seqlens[i + 1]
            s_start[a:b] = a
            s_end[a:b] = b
        return g_pos, s_start, s_end


def _all_gather_varlen_dim0(
    local_tensor: Tensor,
    rank_lengths: Sequence[int],
    cp_group: Any,
) -> Tensor:
    """Gather dim-0 sharded tensors across CP ranks in canonical rank order ``0..CP-1``."""
    world = len(rank_lengths)
    if world == 1:
        return local_tensor.contiguous()
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("CP > 1 requires an initialized torch.distributed process group")
    max_len = max(rank_lengths)
    cur_len = int(local_tensor.shape[0])
    tail_shape = local_tensor.shape[1:]
    if cur_len < max_len:
        pad = torch.zeros(
            (max_len - cur_len, *tail_shape),
            dtype=local_tensor.dtype,
            device=local_tensor.device,
        )
        send_buf = torch.cat([local_tensor.contiguous(), pad], dim=0)
    else:
        send_buf = local_tensor.contiguous()
    gathered = [torch.empty_like(send_buf) for _ in range(world)]
    dist.all_gather(gathered, send_buf, group=cp_group)
    return torch.cat([gathered[r][: rank_lengths[r]] for r in range(world)], dim=0)


def exchange_swa_kv_halo(
    k_local: Tensor,
    v_local: Tensor,
    plan: Hy41CPShardPlan,
    *,
    window_size: int = HY41_SWA_WINDOW,
    cp_group: Any = None,
) -> tuple[Tensor, Tensor, int]:
    """Gather preceding KV halo ``[max(0, start - (W - 1)), end)`` cleanly across CP ranks."""
    ext_start = max(0, plan.local_start - (int(window_size) - 1))
    if plan.cp_world_size == 1:
        return k_local.contiguous(), v_local.contiguous(), 0
    k_all = _all_gather_varlen_dim0(k_local, plan.rank_lengths, cp_group)
    v_all = _all_gather_varlen_dim0(v_local, plan.rank_lengths, cp_group)
    return (
        k_all[ext_start : plan.local_end].contiguous(),
        v_all[ext_start : plan.local_end].contiguous(),
        ext_start,
    )


class _Hy41CPSwaHaloFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_local: Tensor,
        k_local: Tensor,
        v_local: Tensor,
        sinks: Tensor,
        plan: Hy41CPShardPlan,
        cp_group: Any,
        scale: float,
        window_size: int,
    ) -> tuple[Tensor, Tensor]:
        k_ext, v_ext, ext_start = exchange_swa_kv_halo(
            k_local.detach(), v_local.detach(), plan, window_size=window_size, cp_group=cp_group
        )
        g_pos_all, s_start_all, s_end_all = plan.global_sample_bounds(q_local.device)
        q_g_pos = g_pos_all[plan.local_start : plan.local_end]
        q_s_start = s_start_all[plan.local_start : plan.local_end]
        out_local, lse_local = cp_swa_fwd_triton(
            q_local.detach(),
            k_ext,
            v_ext,
            sinks.detach(),
            q_global_pos=q_g_pos,
            q_sample_start=q_s_start,
            ext_start=ext_start,
            scale=scale,
            window_size=window_size,
        )
        ctx.save_for_backward(
            q_local.detach(),
            k_local.detach(),
            v_local.detach(),
            k_ext,
            v_ext,
            sinks.detach(),
            out_local,
            lse_local,
            g_pos_all,
            s_start_all,
            s_end_all,
        )
        ctx.plan = plan
        ctx.cp_group = cp_group
        ctx.ext_start = int(ext_start)
        ctx.scale = float(scale)
        ctx.window_size = int(window_size)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(lse_local)
        return out_local, lse_local

    @staticmethod
    def backward(ctx, grad_out_local: Tensor | None, _grad_lse):
        (
            q_local,
            k_local,
            v_local,
            k_ext,
            v_ext,
            sinks,
            out_local,
            lse_local,
            g_pos_all,
            s_start_all,
            s_end_all,
        ) = ctx.saved_tensors
        plan: Hy41CPShardPlan = ctx.plan
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dv = ctx.needs_input_grad[2]
        need_dsink = ctx.needs_input_grad[3]
        if grad_out_local is None or not (need_dq or need_dk or need_dv or need_dsink):
            return None, None, None, None, None, None, None, None

        delta_local, dsink_tok_local = cp_bwd_prep_triton(
            out_local, grad_out_local, lse_local, sinks
        )
        s_q_local, h_size = q_local.shape[:2]
        s_k_local = k_local.shape[0]
        dq = dk = dv = dsink = None
        launched = []

        if need_dq:
            dq = cp_swa_bwd_dq_triton(
                q_local,
                k_ext,
                v_ext,
                grad_out_local,
                lse_local,
                delta_local,
                q_global_pos=g_pos_all[plan.local_start : plan.local_end],
                q_sample_start=s_start_all[plan.local_start : plan.local_end],
                ext_start=ctx.ext_start,
                scale=ctx.scale,
                window_size=ctx.window_size,
            )
            if s_q_local > 0 and h_size > 0:
                launched.append(CP_SWA_BWD_DQ_KERNEL_ID)

        if need_dk or need_dv:
            q_ext_end = min(plan.total_len, plan.local_end + (ctx.window_size - 1))
            if plan.cp_world_size == 1:
                q_ext = q_local
                do_ext = grad_out_local
                lse_ext = lse_local
                delta_ext = delta_local
            else:
                q_ext = _all_gather_varlen_dim0(q_local, plan.rank_lengths, ctx.cp_group)[
                    plan.local_start : q_ext_end
                ].contiguous()
                do_ext = _all_gather_varlen_dim0(grad_out_local, plan.rank_lengths, ctx.cp_group)[
                    plan.local_start : q_ext_end
                ].contiguous()
                lse_ext = _all_gather_varlen_dim0(lse_local, plan.rank_lengths, ctx.cp_group)[
                    plan.local_start : q_ext_end
                ].contiguous()
                delta_ext = _all_gather_varlen_dim0(delta_local, plan.rank_lengths, ctx.cp_group)[
                    plan.local_start : q_ext_end
                ].contiguous()
            dk, dv = cp_swa_bwd_dkv_triton(
                q_ext,
                k_local,
                v_local,
                do_ext,
                lse_ext,
                delta_ext,
                k_global_pos=g_pos_all[plan.local_start : plan.local_end],
                k_sample_end=s_end_all[plan.local_start : plan.local_end],
                q_ext_start=plan.local_start,
                scale=ctx.scale,
                window_size=ctx.window_size,
            )
            if s_k_local > 0 and h_size > 0:
                launched.append(CP_SWA_BWD_DKV_KERNEL_ID)

        if need_dsink:
            dsink_tok_all = _all_gather_varlen_dim0(
                dsink_tok_local, plan.rank_lengths, ctx.cp_group
            )
            dsink = cp_dsink_reduce_triton(dsink_tok_all)
            if dsink_tok_all.shape[0] > 0 and h_size > 0:
                launched.append(CP_DSINK_KERNEL_ID)

        if launched:
            record_backward(
                "hy41_cp_swa_halo",
                kernel_id="+".join(launched),
                impl="exact_hy41_cp_swa_halo_bwd",
                family="triton",
            )
        return (
            dq,
            (dk if need_dk else None),
            (dv if need_dv else None),
            dsink,
            None,
            None,
            None,
            None,
        )


def hy41_cp_swa_attention(
    q_local: Tensor,
    k_local: Tensor,
    v_local: Tensor,
    sinks: Tensor,
    *,
    plan: Hy41CPShardPlan,
    cp_group: Any = None,
    scale: float | None = None,
    window_size: int = HY41_SWA_WINDOW,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run deterministic CP SWA-512 attention with multi-rank halo exchange (31a)."""
    if q_local.shape[0] != plan.local_len or k_local.shape[0] != plan.local_len:
        raise ValueError(
            f"local shard length mismatch: q={q_local.shape[0]}, k={k_local.shape[0]}, "
            f"plan.local_len={plan.local_len}"
        )
    resolved_scale = q_local.shape[-1] ** (-0.5) if scale is None else float(scale)
    out, lse = _Hy41CPSwaHaloFn.apply(
        q_local, k_local, v_local, sinks, plan, cp_group, resolved_scale, int(window_size)
    )
    return (out, lse) if return_lse else out


def cp_indexpool_compress_fp32(
    k_idx_local: Tensor,
    value_proj_w: Tensor,
    gate_proj_w: Tensor,
    position_bias: Tensor,
    norm_weight: Tensor,
    *,
    plan: Hy41CPShardPlan,
    cp_group: Any = None,
    group_size: int = HY41_INDEX_KPOOL,
    eps: float = 1e-5,
) -> Tensor:
    """Cross-rank 4-token FP32 IndexPool gated key compression (31b).

    Handles arbitrary shard boundaries (including non-multiple-of-4 splits where a
    4-token group straddles two CP ranks) by stitching cross-rank boundary tails
    before running strict autocast-off FP32 gated pooling, returning the canonical
    global complete-group key tensor ``[num_groups, D_idx]`` on every rank.
    """
    if group_size != HY41_INDEX_KPOOL:
        raise ValueError(f"Hy4.1-flash IndexPool uses group_size=4, got {group_size}")
    if k_idx_local.shape[0] != plan.local_len:
        raise ValueError(f"k_idx_local length {k_idx_local.shape[0]} != {plan.local_len}")

    # Gather global sequence keys in canonical rank order so cross-rank 0-3 tail
    # tokens form exact 4-token groups identical to CP1.
    k_all = _all_gather_varlen_dim0(k_idx_local.detach(), plan.rank_lengths, cp_group)
    num_groups = plan.total_len // group_size
    d_idx = k_idx_local.shape[-1]
    if num_groups == 0:
        return torch.empty((0, d_idx), device=k_idx_local.device, dtype=torch.float32)

    # Partition complete groups cleanly across CP ranks so each rank pools its own groups
    # in identical FP32 arithmetic, then all_gather in global group order.
    g_base, g_rem = divmod(num_groups, plan.cp_world_size)
    g_lens = [g_base + (1 if r < g_rem else 0) for r in range(plan.cp_world_size)]
    g_start = sum(g_lens[: plan.cp_rank])
    g_end = g_start + g_lens[plan.cp_rank]

    with torch.amp.autocast(device_type=k_idx_local.device.type, enabled=False):
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            if g_end > g_start:
                tok_slice = k_all[g_start * group_size : g_end * group_size].float()
                grouped = tok_slice.view(g_end - g_start, group_size, d_idx)
                values = F.linear(grouped, value_proj_w.float())
                gates = F.linear(grouped, gate_proj_w.float()) + position_bias.float()[None, :, :]
                weights = torch.softmax(gates, dim=1)
                pooled = (values * weights).sum(dim=1)
                rstd = torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + float(eps))
                local_groups = pooled * rstd * norm_weight.float()
            else:
                local_groups = torch.empty(
                    (0, d_idx), device=k_idx_local.device, dtype=torch.float32
                )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return _all_gather_varlen_dim0(local_groups, g_lens, cp_group)


def cp_indexpool_select_global(
    q_idx_local: Tensor,
    q_weights_local: Tensor,
    group_keys_global: Tensor,
    *,
    plan: Hy41CPShardPlan,
    group_size: int = HY41_INDEX_KPOOL,
    prior_group_budget: int = HY41_INDEX_PRIOR_GROUPS,
    buggy_rank_local_only: bool = False,
) -> Tensor:
    """Select global Top-511 strictly earlier complete groups + causal own group (2,048 slots).

    Tie-breaking rule (strict): descending FP32 score, ascending global logical
    group ID, canonical expansion ``[4g, 4g+1, 4g+2, 4g+3]``, followed by own-group
    causal tokens ``[4*own .. q_pos]`` padded to 4 with ``-1`` sentinels.

    ``buggy_rank_local_only=True`` is ONLY for negative-control testing.
    """
    dev = q_idx_local.device
    s_q = q_idx_local.shape[0]
    total_budget = (prior_group_budget + 1) * group_size
    num_groups = group_keys_global.shape[0]
    g_pos_all, s_start_all, _ = plan.global_sample_bounds(dev)
    g_pos = g_pos_all[plan.local_start : plan.local_end].to(torch.int64)
    s_start = s_start_all[plan.local_start : plan.local_end].to(torch.int64)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            # Multi-head indexer scores: [S_q, H_idx, D_idx] @ [G, D_idx]^T -> ReLU -> weighted sum
            q_f = q_idx_local.float()
            gk_f = group_keys_global.float()
            if num_groups > 0:
                head_scores = torch.einsum("qhd,gd->qhg", q_f, gk_f)
                scores = (torch.relu(head_scores) * q_weights_local.float().unsqueeze(-1)).sum(
                    dim=1
                )
            else:
                scores = torch.empty((s_q, 0), device=dev, dtype=torch.float32)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    own_group = g_pos // group_size
    first_group = s_start // group_size
    if buggy_rank_local_only:
        first_group = torch.maximum(
            first_group, torch.full_like(first_group, plan.local_start // group_size)
        )

    prior_slots = prior_group_budget * group_size
    if num_groups > 0:
        cand = torch.arange(num_groups, device=dev, dtype=torch.int64)[None, :]
        valid_g = (cand >= first_group[:, None]) & (cand < own_group[:, None])
        masked_scores = scores.masked_fill(~valid_g, float("-inf"))
        k_sel = min(prior_group_budget, num_groups)
        top_vals, top_g = torch.sort(masked_scores, dim=-1, descending=True, stable=True)
        top_vals = top_vals[:, :k_sel]
        top_g = top_g[:, :k_sel].masked_fill(top_vals == float("-inf"), -1)
        offs = torch.arange(group_size, device=dev, dtype=torch.int64)[None, None, :]
        expanded = torch.where(
            top_g[:, :, None] >= 0,
            top_g[:, :, None] * group_size + offs,
            torch.full((s_q, k_sel, group_size), -1, device=dev, dtype=torch.int64),
        ).reshape(s_q, k_sel * group_size)
        if expanded.shape[1] < prior_slots:
            expanded = F.pad(expanded, (0, prior_slots - expanded.shape[1]), value=-1)
    else:
        expanded = torch.full((s_q, prior_slots), -1, device=dev, dtype=torch.int64)

    offs_own = torch.arange(group_size, device=dev, dtype=torch.int64)[None, :]
    own_toks = own_group[:, None] * group_size + offs_own
    own_valid = (own_toks >= s_start[:, None]) & (own_toks <= g_pos[:, None])
    own_toks = torch.where(own_valid, own_toks, torch.full_like(own_toks, -1))
    out = torch.cat([expanded, own_toks], dim=-1)
    assert out.shape == (s_q, total_budget)
    return out.to(torch.int32)


class _Hy41CPSparseMlaFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_local: Tensor,
        k_local: Tensor,
        v_local: Tensor,
        sinks: Tensor,
        indices_local: Tensor,
        plan: Hy41CPShardPlan,
        cp_group: Any,
        scale: float,
    ) -> tuple[Tensor, Tensor]:
        k_global = _all_gather_varlen_dim0(k_local.detach(), plan.rank_lengths, cp_group)
        v_global = _all_gather_varlen_dim0(v_local.detach(), plan.rank_lengths, cp_group)
        out_local, lse_local = cp_sparse_fwd_triton(
            q_local.detach(), k_global, v_global, sinks.detach(), indices_local, scale=scale
        )
        ctx.save_for_backward(
            q_local.detach(),
            k_local.detach(),
            v_local.detach(),
            k_global,
            v_global,
            sinks.detach(),
            indices_local.detach(),
            out_local,
            lse_local,
        )
        ctx.plan = plan
        ctx.cp_group = cp_group
        ctx.scale = float(scale)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(lse_local)
        return out_local, lse_local

    @staticmethod
    def backward(ctx, grad_out_local: Tensor | None, _grad_lse):
        (
            q_local,
            k_local,
            v_local,
            k_global,
            v_global,
            sinks,
            indices_local,
            out_local,
            lse_local,
        ) = ctx.saved_tensors
        plan: Hy41CPShardPlan = ctx.plan
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dv = ctx.needs_input_grad[2]
        need_dsink = ctx.needs_input_grad[3]
        if grad_out_local is None or not (need_dq or need_dk or need_dv or need_dsink):
            return None, None, None, None, None, None, None, None

        delta_local, dsink_tok_local = cp_bwd_prep_triton(
            out_local, grad_out_local, lse_local, sinks
        )
        s_q_local, h_size = q_local.shape[:2]
        s_k_local = k_local.shape[0]
        dq = dk = dv = dsink = None
        launched = []

        if need_dq:
            dq = cp_sparse_bwd_dq_triton(
                q_local,
                k_global,
                v_global,
                grad_out_local,
                lse_local,
                delta_local,
                indices_local,
                scale=ctx.scale,
            )
            if s_q_local > 0 and h_size > 0:
                launched.append(CP_SPARSE_BWD_DQ_KERNEL_ID)

        if need_dk or need_dv:
            q_global = _all_gather_varlen_dim0(q_local, plan.rank_lengths, ctx.cp_group)
            do_global = _all_gather_varlen_dim0(grad_out_local, plan.rank_lengths, ctx.cp_group)
            lse_global = _all_gather_varlen_dim0(lse_local, plan.rank_lengths, ctx.cp_group)
            delta_global = _all_gather_varlen_dim0(delta_local, plan.rank_lengths, ctx.cp_group)
            idx_global = _all_gather_varlen_dim0(indices_local, plan.rank_lengths, ctx.cp_group)
            dk, dv = cp_sparse_bwd_dkv_canonical_triton(
                q_global,
                k_local,
                v_local,
                do_global,
                lse_global,
                delta_global,
                idx_global,
                k_rank_start=plan.local_start,
                scale=ctx.scale,
            )
            if s_k_local > 0 and h_size > 0 and q_global.shape[0] > 0:
                launched.append(
                    "rl_engine.backends.shared.triton.hy41_flash.cp_attn."
                    "_hy41_cp_sparse_bwd_dkv_canonical_kernel"
                )

        if need_dsink:
            dsink_tok_all = _all_gather_varlen_dim0(
                dsink_tok_local, plan.rank_lengths, ctx.cp_group
            )
            dsink = cp_dsink_reduce_triton(dsink_tok_all)
            if dsink_tok_all.shape[0] > 0 and h_size > 0:
                launched.append(CP_DSINK_KERNEL_ID)

        if launched:
            record_backward(
                "hy41_cp_sparse_mla",
                kernel_id="+".join(launched),
                impl="exact_hy41_cp_sparse_canonical_bwd",
                family="triton",
            )
        return (
            dq,
            (dk if need_dk else None),
            (dv if need_dv else None),
            dsink,
            None,
            None,
            None,
            None,
        )


def hy41_cp_sparse_attention(
    q_local: Tensor,
    k_local: Tensor,
    v_local: Tensor,
    sinks: Tensor,
    indices_local: Tensor,
    *,
    plan: Hy41CPShardPlan,
    cp_group: Any = None,
    scale: float | None = None,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run deterministic CP sparse KV gather attention & canonical backward (31b)."""
    if indices_local.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices_local must have dtype int32 or int64, got {indices_local.dtype}")
    if indices_local.ndim != 2 or indices_local.shape[0] != plan.local_len:
        raise ValueError(
            f"indices_local must be 2-D [{plan.local_len}, budget], "
            f"got {tuple(indices_local.shape)}"
        )
    if q_local.shape[0] != plan.local_len or k_local.shape[0] != plan.local_len:
        raise ValueError(
            f"local shard length mismatch: q={q_local.shape[0]}, k={k_local.shape[0]}, "
            f"plan.local_len={plan.local_len}"
        )
    resolved_scale = q_local.shape[-1] ** (-0.5) if scale is None else float(scale)
    out, lse = _Hy41CPSparseMlaFn.apply(
        q_local, k_local, v_local, sinks, indices_local, plan, cp_group, resolved_scale
    )
    return (out, lse) if return_lse else out


__all__ = [
    "CONTRACT",
    "HY41_INDEX_BUDGET",
    "HY41_INDEX_KPOOL",
    "HY41_INDEX_PRIOR_GROUPS",
    "HY41_SWA_WINDOW",
    "Hy41CPShardPlan",
    "cp_indexpool_compress_fp32",
    "cp_indexpool_select_global",
    "exchange_swa_kv_halo",
    "hy41_cp_sparse_attention",
    "hy41_cp_swa_attention",
]
