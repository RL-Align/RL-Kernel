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

import math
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
    cp_indexpool_compress_triton,
    cp_indexpool_score_triton,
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

    def __post_init__(self) -> None:
        if self.cp_world_size < 1 or not (0 <= self.cp_rank < self.cp_world_size):
            raise ValueError(f"invalid cp_rank={self.cp_rank}, cp_world_size={self.cp_world_size}")
        if self.total_len < 0:
            raise ValueError(f"total_len must be >= 0, got {self.total_len}")
        if (
            len(self.rank_lengths) != self.cp_world_size
            or len(self.rank_starts) != self.cp_world_size
        ):
            raise ValueError(
                f"rank_lengths/rank_starts length must equal cp_world_size={self.cp_world_size}"
            )
        if any(ln < 0 for ln in self.rank_lengths):
            raise ValueError(f"rank_lengths must be non-negative, got {self.rank_lengths}")
        if sum(self.rank_lengths) != self.total_len:
            raise ValueError(
                f"sum(rank_lengths)={sum(self.rank_lengths)} != total_len={self.total_len}"
            )
        expected_starts = [0]
        for ln in self.rank_lengths[:-1]:
            expected_starts.append(expected_starts[-1] + ln)
        if tuple(expected_starts) != tuple(self.rank_starts):
            raise ValueError(
                f"rank_starts {self.rank_starts} != prefix sums {tuple(expected_starts)}"
            )
        if (
            len(self.cu_seqlens) < 2
            or self.cu_seqlens[0] != 0
            or self.cu_seqlens[-1] != self.total_len
        ):
            raise ValueError(
                f"cu_seqlens must start at 0 and end at {self.total_len}, got {self.cu_seqlens}"
            )
        if any(
            self.cu_seqlens[i] > self.cu_seqlens[i + 1] for i in range(len(self.cu_seqlens) - 1)
        ):
            raise ValueError(f"cu_seqlens must be non-decreasing, got {self.cu_seqlens}")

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
        if any(cu[i] > cu[i + 1] for i in range(len(cu) - 1)):
            raise ValueError(f"cu_seqlens must be non-decreasing, got {cu}")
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

    def sample_indexpool_groups(
        self, device: torch.device, *, group_size: int = HY41_INDEX_KPOOL
    ) -> tuple[Tensor, Tensor]:
        """Return sample-relative complete-group metadata.

        Returns:
            - ``group_token_starts``: int64 ``[num_groups]`` giving the global
              starting token position ``c_b + g_local * group_size`` of each
              complete within-sample group (trailing ``< group_size`` tokens of
              each sample are excluded so adjacent samples are never mixed).
            - ``token_sample_group_offset``: int64 ``[total_len]`` giving the
              starting global group ID of each token's sample.
        """
        if int(group_size) < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        starts: list[int] = []
        tok_g_offset = torch.empty(self.total_len, device=device, dtype=torch.int64)
        cur_gid = 0
        for i in range(len(self.cu_seqlens) - 1):
            a, b = self.cu_seqlens[i], self.cu_seqlens[i + 1]
            tok_g_offset[a:b] = cur_gid
            n_g = (b - a) // group_size
            for lg in range(n_g):
                starts.append(a + lg * group_size)
            cur_gid += n_g
        group_starts = torch.tensor(starts, device=device, dtype=torch.int64)
        return group_starts, tok_g_offset


def _all_gather_varlen_dim0(
    local_tensor: Tensor,
    rank_lengths: Sequence[int],
    cp_group: Any,
    *,
    cp_rank: int | None = None,
) -> Tensor:
    """Gather dim-0 sharded tensors across CP ranks in canonical rank order ``0..CP-1``."""
    world = len(rank_lengths)
    if world == 1:
        if int(local_tensor.shape[0]) != int(rank_lengths[0]):
            raise ValueError(
                f"local_tensor dim 0 ({local_tensor.shape[0]}) != "
                f"rank_lengths[0] ({rank_lengths[0]})"
            )
        return local_tensor.contiguous()
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("CP > 1 requires an initialized torch.distributed process group")
    actual_world = dist.get_world_size(cp_group)
    if actual_world != world:
        raise ValueError(f"cp_group world_size={actual_world} != len(rank_lengths)={world}")
    actual_rank = dist.get_rank(cp_group)
    if cp_rank is not None and actual_rank != int(cp_rank):
        raise ValueError(f"cp_group rank={actual_rank} != plan.cp_rank={cp_rank}")
    expected_len = int(rank_lengths[actual_rank])
    cur_len = int(local_tensor.shape[0])
    if cur_len != expected_len:
        raise ValueError(
            f"local_tensor dim 0 ({cur_len}) != rank_lengths[{actual_rank}] ({expected_len})"
        )
    max_len = max(rank_lengths)
    tail_shape = local_tensor.shape[1:]
    total_len = sum(int(r) for r in rank_lengths)
    if max_len == 0 or (local_tensor.numel() == 0 and any(d == 0 for d in tail_shape)):
        return local_tensor.new_empty((total_len, *tail_shape))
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
    if int(window_size) < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if k_local.ndim != 3 or v_local.ndim != 3:
        raise ValueError(
            f"k_local and v_local must be 3D, got {tuple(k_local.shape)} and {tuple(v_local.shape)}"
        )
    if k_local.shape[0] != plan.local_len or v_local.shape[0] != plan.local_len:
        raise ValueError(
            f"k_local/v_local length mismatch: k={k_local.shape[0]}, v={v_local.shape[0]}, "
            f"plan.local_len={plan.local_len}"
        )
    if k_local.shape[1] != v_local.shape[1]:
        raise ValueError(
            f"k_local/v_local head count mismatch: {k_local.shape[1]} != {v_local.shape[1]}"
        )
    if k_local.device != v_local.device:
        raise ValueError(f"k_local device {k_local.device} != v_local device {v_local.device}")
    if k_local.dtype != v_local.dtype:
        raise TypeError(f"k_local dtype {k_local.dtype} != v_local dtype {v_local.dtype}")
    ext_start = max(0, plan.local_start - (int(window_size) - 1))
    if plan.cp_world_size == 1:
        return k_local.contiguous(), v_local.contiguous(), 0
    k_all = _all_gather_varlen_dim0(k_local, plan.rank_lengths, cp_group, cp_rank=plan.cp_rank)
    v_all = _all_gather_varlen_dim0(v_local, plan.rank_lengths, cp_group, cp_rank=plan.cp_rank)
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
        any_need_dkv = need_dk or need_dv
        any_need_dsink = need_dsink
        if plan.cp_world_size > 1 and ctx.cp_group is not None and dist.is_initialized():
            flags = torch.tensor(
                [int(any_need_dkv), int(any_need_dsink)],
                device=out_local.device,
                dtype=torch.int32,
            )
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=ctx.cp_group)
            any_need_dkv = bool(flags[0].item())
            any_need_dsink = bool(flags[1].item())
        if not (need_dq or any_need_dkv or any_need_dsink):
            return None, None, None, None, None, None, None, None
        local_has_grad = grad_out_local is not None
        if not local_has_grad:
            if plan.cp_world_size == 1 or not (any_need_dkv or any_need_dsink):
                return None, None, None, None, None, None, None, None
            grad_out_local = torch.zeros_like(out_local)

        s_q_local, h_size = q_local.shape[:2]
        s_k_local = k_local.shape[0]
        if local_has_grad:
            delta_local, dsink_tok_local = cp_bwd_prep_triton(
                out_local, grad_out_local, lse_local, sinks
            )
        else:
            delta_local = torch.zeros(
                (s_q_local, h_size), device=out_local.device, dtype=torch.float32
            )
            dsink_tok_local = torch.zeros(
                (s_q_local, h_size), device=out_local.device, dtype=torch.float32
            )
        dq = dk = dv = dsink = None
        launched = []

        if need_dq and local_has_grad:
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

        if any_need_dkv:
            q_ext_end = min(plan.total_len, plan.local_end + (ctx.window_size - 1))
            if plan.cp_world_size == 1:
                q_ext = q_local
                do_ext = grad_out_local
                lse_ext = lse_local
                delta_ext = delta_local
            else:
                q_ext = _all_gather_varlen_dim0(
                    q_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
                )[plan.local_start : q_ext_end].contiguous()
                do_ext = _all_gather_varlen_dim0(
                    grad_out_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
                )[plan.local_start : q_ext_end].contiguous()
                lse_ext = _all_gather_varlen_dim0(
                    lse_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
                )[plan.local_start : q_ext_end].contiguous()
                delta_ext = _all_gather_varlen_dim0(
                    delta_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
                )[plan.local_start : q_ext_end].contiguous()
            if need_dk or need_dv:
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

        if any_need_dsink:
            dsink_tok_all = _all_gather_varlen_dim0(
                dsink_tok_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
            )
            if need_dsink:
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


def _validate_cp_attention_inputs(
    q_local: Tensor,
    k_local: Tensor,
    v_local: Tensor,
    sinks: Tensor,
    plan: Hy41CPShardPlan,
    *,
    window_size: int | None = None,
) -> None:
    if window_size is not None and int(window_size) < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if q_local.ndim != 3 or k_local.ndim != 3 or v_local.ndim != 3:
        raise ValueError(
            f"q_local, k_local, v_local must be 3-D [S_local, H, D], got "
            f"q={tuple(q_local.shape)}, k={tuple(k_local.shape)}, v={tuple(v_local.shape)}"
        )
    if (
        q_local.shape[0] != plan.local_len
        or k_local.shape[0] != plan.local_len
        or v_local.shape[0] != plan.local_len
    ):
        raise ValueError(
            f"local shard length mismatch: q={q_local.shape[0]}, k={k_local.shape[0]}, "
            f"v={v_local.shape[0]}, plan.local_len={plan.local_len}"
        )
    if k_local.shape[1] != q_local.shape[1] or v_local.shape[1] != q_local.shape[1]:
        raise ValueError(
            f"head count mismatch: q={q_local.shape[1]}, k={k_local.shape[1]}, v={v_local.shape[1]}"
        )
    if k_local.shape[2] != q_local.shape[2]:
        raise ValueError(f"q/k head_dim mismatch: q={q_local.shape[2]}, k={k_local.shape[2]}")
    if q_local.shape[2] < 1 or q_local.shape[2] > 256:
        raise ValueError(f"d_qk must be in [1, 256], got {q_local.shape[2]}")
    if v_local.shape[2] < 1 or v_local.shape[2] > 256:
        raise ValueError(f"d_v must be in [1, 256], got {v_local.shape[2]}")
    if q_local.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"q_local must have dtype bfloat16 or float32, got {q_local.dtype}")
    if k_local.dtype != q_local.dtype or v_local.dtype != q_local.dtype:
        raise TypeError(
            f"q/k/v dtypes must match, got q={q_local.dtype}, k={k_local.dtype}, v={v_local.dtype}"
        )
    if (
        k_local.device != q_local.device
        or v_local.device != q_local.device
        or sinks.device != q_local.device
    ):
        raise ValueError(
            f"device mismatch: q={q_local.device}, k={k_local.device}, "
            f"v={v_local.device}, sinks={sinks.device}"
        )
    if sinks.dtype != torch.float32:
        raise TypeError(f"sinks must have dtype torch.float32, got {sinks.dtype}")
    if sinks.ndim != 1 or sinks.shape[0] != q_local.shape[1]:
        raise ValueError(f"sinks must have shape ({q_local.shape[1]},), got {tuple(sinks.shape)}")
    if not q_local.is_cuda:
        raise ValueError(f"q_local must be a CUDA tensor, got device {q_local.device}")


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
    """Run deterministic CP SWA-512 attention with multi-rank halo exchange (31a).

    Contract for replicated ``sinks`` gradient: backward all-gathers per-token
    ``dsink`` contributions and reduces them in canonical global-token order
    (``cp_dsink_reduce_triton``) so every CP rank receives the exact global
    ``dL/dsinks`` bit-for-bit identical to ``CP=1`` (avoiding non-associative
    NCCL ``SUM`` across per-rank partials). Frameworks using ``ReduceOp.AVG``
    over the CP group preserve this value unchanged; frameworks using
    ``ReduceOp.SUM`` over the CP group must skip CP re-reduction on ``sinks``.
    """
    _validate_cp_attention_inputs(q_local, k_local, v_local, sinks, plan, window_size=window_size)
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
    """Cross-rank sample-relative 4-token FP32 IndexPool gated key compression (31b).

    Pools complete 4-token groups strictly within each packed sample defined by
    ``plan.cu_seqlens`` (never mixing tokens across sample boundaries), handles
    arbitrary CP shard splits via canonical global gather, and executes a
    pinned-tile deterministic FP32 Triton kernel (``enable_fp_fusion=False``)
    on CUDA so compression is 0-bit identical across CP1/CP2/CP4.
    """
    if group_size != HY41_INDEX_KPOOL:
        raise ValueError(f"Hy4.1-flash IndexPool uses group_size=4, got {group_size}")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    if k_idx_local.ndim != 2 or k_idx_local.shape[0] != plan.local_len:
        raise ValueError(
            f"k_idx_local must have shape ({plan.local_len}, D_idx), got {tuple(k_idx_local.shape)}"
        )
    d_idx = int(k_idx_local.shape[-1])
    dev = k_idx_local.device
    if value_proj_w.shape != (d_idx, d_idx):
        raise ValueError(
            f"value_proj_w must have shape ({d_idx}, {d_idx}), got {tuple(value_proj_w.shape)}"
        )
    if gate_proj_w.shape != (d_idx, d_idx):
        raise ValueError(
            f"gate_proj_w must have shape ({d_idx}, {d_idx}), got {tuple(gate_proj_w.shape)}"
        )
    if position_bias.shape != (group_size, d_idx):
        raise ValueError(
            f"position_bias must have shape ({group_size}, {d_idx}), "
            f"got {tuple(position_bias.shape)}"
        )
    if norm_weight.shape != (d_idx,):
        raise ValueError(f"norm_weight must have shape ({d_idx},), got {tuple(norm_weight.shape)}")
    for name, tensor in (
        ("value_proj_w", value_proj_w),
        ("gate_proj_w", gate_proj_w),
        ("position_bias", position_bias),
        ("norm_weight", norm_weight),
    ):
        if tensor.device != dev:
            raise ValueError(f"{name} must be on device {dev}, got {tensor.device}")

    # Gather global sequence keys in canonical rank order so cross-rank 0-3 tail
    # tokens within a sample form exact 4-token groups identical to CP1.
    k_all = _all_gather_varlen_dim0(
        k_idx_local.detach(), plan.rank_lengths, cp_group, cp_rank=plan.cp_rank
    )
    group_starts, _ = plan.sample_indexpool_groups(dev, group_size=group_size)
    num_groups = int(group_starts.shape[0])
    if num_groups == 0:
        return torch.empty((0, d_idx), device=dev, dtype=torch.float32)

    # Partition complete within-sample groups cleanly across CP ranks so each rank
    # pools its own groups in identical per-group FP32 arithmetic, then all_gather
    # in canonical global group order.
    g_base, g_rem = divmod(num_groups, plan.cp_world_size)
    g_lens = [g_base + (1 if r < g_rem else 0) for r in range(plan.cp_world_size)]
    g_start = sum(g_lens[: plan.cp_rank])
    g_end = g_start + g_lens[plan.cp_rank]

    if g_end > g_start:
        local_starts = group_starts[g_start:g_end]
        if k_idx_local.is_cuda:
            local_groups = cp_indexpool_compress_triton(
                k_all,
                local_starts,
                value_proj_w.detach(),
                gate_proj_w.detach(),
                position_bias.detach(),
                norm_weight.detach(),
                eps=eps,
                validate_starts=False,
            )
        else:
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
                offs = torch.arange(group_size, device=dev, dtype=torch.int64)[None, :]
                tok_idx = local_starts[:, None] + offs
                grouped = k_all[tok_idx].float()
                values = F.linear(grouped, value_proj_w.float())
                gates = F.linear(grouped, gate_proj_w.float()) + position_bias.float()[None, :, :]
                weights = torch.softmax(gates, dim=1)
                pooled = (values * weights).sum(dim=1)
                rstd = torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + float(eps))
                local_groups = pooled * rstd * norm_weight.float()
    else:
        local_groups = torch.empty((0, d_idx), device=dev, dtype=torch.float32)

    return _all_gather_varlen_dim0(local_groups, g_lens, cp_group, cp_rank=plan.cp_rank)


def cp_indexpool_select_global(
    q_idx_local: Tensor,
    q_weights_local: Tensor,
    group_keys_global: Tensor,
    *,
    plan: Hy41CPShardPlan,
    group_size: int = HY41_INDEX_KPOOL,
    prior_group_budget: int = HY41_INDEX_PRIOR_GROUPS,
    q_chunk_size: int = 1024,
    buggy_rank_local_only: bool = False,
) -> Tensor:
    """Select global Top-511 strictly earlier within-sample groups + causal own group (2,048 slots).

    All group coordinates, candidates, and token expansions are strictly
    sample-relative under ``plan.cu_seqlens``: a query can only score/select
    earlier complete 4-token groups from its own sample and expand its own
    sample-relative group ``[s_start + 4*own_local .. g_pos]``.

    Tie-breaking rule (strict): descending FP32 score (computed via pinned-tile
    deterministic Triton kernel on CUDA), ascending global logical group ID,
    canonical expansion ``[t0, t0+1, t0+2, t0+3]``, followed by own-group causal
    tokens padded to 4 with ``-1`` sentinels.

    Queries are scored and selected in chunks of ``q_chunk_size`` with in-place
    masking to bound peak memory to ``O(q_chunk_size * num_groups)`` on long
    sequences while remaining 0-bit identical to unchunked selection.

    ``buggy_rank_local_only=True`` is ONLY for negative-control testing.
    """
    if group_size != HY41_INDEX_KPOOL:
        raise ValueError(f"Hy4.1-flash IndexPool uses group_size=4, got {group_size}")
    if int(prior_group_budget) < 0:
        raise ValueError(f"prior_group_budget must be >= 0, got {prior_group_budget}")
    if isinstance(q_chunk_size, bool) or int(q_chunk_size) < 1:
        raise ValueError(f"q_chunk_size must be a positive int, got {q_chunk_size}")
    q_chunk = int(q_chunk_size)
    if q_idx_local.ndim != 3 or q_idx_local.shape[0] != plan.local_len:
        raise ValueError(
            f"q_idx_local must have shape ({plan.local_len}, H_idx, D_idx), "
            f"got {tuple(q_idx_local.shape)}"
        )
    if q_weights_local.shape != q_idx_local.shape[:2]:
        raise ValueError(
            f"q_weights_local must have shape {tuple(q_idx_local.shape[:2])}, "
            f"got {tuple(q_weights_local.shape)}"
        )

    dev = q_idx_local.device
    s_q = int(q_idx_local.shape[0])
    d_idx = int(q_idx_local.shape[-1])
    total_budget = (prior_group_budget + 1) * group_size
    g_pos_all, s_start_all, _ = plan.global_sample_bounds(dev)
    group_starts, tok_g_offset_all = plan.sample_indexpool_groups(dev, group_size=group_size)
    num_groups = int(group_starts.shape[0])
    if group_keys_global.ndim != 2 or group_keys_global.shape != (num_groups, d_idx):
        raise ValueError(
            f"group_keys_global must have shape ({num_groups}, {d_idx}), "
            f"got {tuple(group_keys_global.shape)}"
        )
    for name, tensor in (
        ("q_weights_local", q_weights_local),
        ("group_keys_global", group_keys_global),
    ):
        if tensor.device != dev:
            raise ValueError(f"{name} must be on device {dev}, got {tensor.device}")

    g_pos = g_pos_all[plan.local_start : plan.local_end].to(torch.int64)
    s_start = s_start_all[plan.local_start : plan.local_end].to(torch.int64)
    q_sample_g0 = tok_g_offset_all[plan.local_start : plan.local_end]
    local_pos = g_pos - s_start
    own_local_group = local_pos // group_size
    own_gid = q_sample_g0 + own_local_group

    prior_slots = prior_group_budget * group_size
    if num_groups > 0 and s_q > 0 and prior_group_budget > 0:
        cand = torch.arange(num_groups, device=dev, dtype=torch.int64)[None, :]
        k_sel = min(prior_group_budget, num_groups)
        offs = torch.arange(group_size, device=dev, dtype=torch.int64)[None, None, :]
        expanded = torch.full((s_q, prior_slots), -1, device=dev, dtype=torch.int64)
        for q0 in range(0, s_q, q_chunk):
            q1 = min(q0 + q_chunk, s_q)
            q_sl = slice(q0, q1)
            q_cnt = q1 - q0
            if q_idx_local.is_cuda:
                scores = cp_indexpool_score_triton(
                    q_idx_local[q_sl].detach().contiguous(),
                    q_weights_local[q_sl].detach().contiguous(),
                    group_keys_global.detach(),
                )
            else:
                with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
                    q_f = q_idx_local[q_sl].float()
                    gk_f = group_keys_global.float()
                    head_scores = torch.einsum("qhd,gd->qhg", q_f, gk_f)
                    scores = (
                        torch.relu(head_scores) * q_weights_local[q_sl].float().unsqueeze(-1)
                    ).sum(dim=1)
            valid_g = (cand >= q_sample_g0[q_sl, None]) & (cand < own_gid[q_sl, None])
            if buggy_rank_local_only:
                valid_g = valid_g & (group_starts[None, :] >= int(plan.local_start))
            scores.masked_fill_(~valid_g, float("-inf"))
            _, top_g = torch.sort(scores, dim=-1, descending=True, stable=True)
            top_g = top_g[:, :k_sel]
            sel_valid = valid_g.gather(1, top_g)
            top_g = top_g.masked_fill(~sel_valid, -1)
            safe_top_g = top_g.clamp(min=0)
            base_tok = group_starts[safe_top_g]
            cand_toks = base_tok[:, :, None] + offs
            tok_valid = (
                (top_g[:, :, None] >= 0)
                & (cand_toks >= s_start[q_sl, None, None])
                & (cand_toks <= g_pos[q_sl, None, None])
            )
            chunk_exp = torch.where(
                tok_valid,
                cand_toks,
                torch.full((q_cnt, k_sel, group_size), -1, device=dev, dtype=torch.int64),
            ).reshape(q_cnt, k_sel * group_size)
            expanded[q_sl, : k_sel * group_size] = chunk_exp
            del scores, valid_g, top_g
    else:
        expanded = torch.full((s_q, prior_slots), -1, device=dev, dtype=torch.int64)

    offs_own = torch.arange(group_size, device=dev, dtype=torch.int64)[None, :]
    own_toks = s_start[:, None] + own_local_group[:, None] * group_size + offs_own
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
        k_global = _all_gather_varlen_dim0(
            k_local.detach(), plan.rank_lengths, cp_group, cp_rank=plan.cp_rank
        )
        v_global = _all_gather_varlen_dim0(
            v_local.detach(), plan.rank_lengths, cp_group, cp_rank=plan.cp_rank
        )
        out_local, lse_local = cp_sparse_fwd_triton(
            q_local.detach(),
            k_global,
            v_global,
            sinks.detach(),
            indices_local,
            scale=scale,
            validate_indices=False,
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
        any_need_dkv = need_dk or need_dv
        any_need_dsink = need_dsink
        if plan.cp_world_size > 1 and ctx.cp_group is not None and dist.is_initialized():
            flags = torch.tensor(
                [int(any_need_dkv), int(any_need_dsink)],
                device=out_local.device,
                dtype=torch.int32,
            )
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=ctx.cp_group)
            any_need_dkv = bool(flags[0].item())
            any_need_dsink = bool(flags[1].item())
        if not (need_dq or any_need_dkv or any_need_dsink):
            return None, None, None, None, None, None, None, None
        local_has_grad = grad_out_local is not None
        if not local_has_grad:
            if plan.cp_world_size == 1 or not (any_need_dkv or any_need_dsink):
                return None, None, None, None, None, None, None, None
            grad_out_local = torch.zeros_like(out_local)

        s_q_local, h_size = q_local.shape[:2]
        s_k_local = k_local.shape[0]
        if local_has_grad:
            delta_local, dsink_tok_local = cp_bwd_prep_triton(
                out_local, grad_out_local, lse_local, sinks
            )
        else:
            delta_local = torch.zeros(
                (s_q_local, h_size), device=out_local.device, dtype=torch.float32
            )
            dsink_tok_local = torch.zeros(
                (s_q_local, h_size), device=out_local.device, dtype=torch.float32
            )
        dq = dk = dv = dsink = None
        launched = []

        if need_dq and local_has_grad:
            dq = cp_sparse_bwd_dq_triton(
                q_local,
                k_global,
                v_global,
                grad_out_local,
                lse_local,
                delta_local,
                indices_local,
                scale=ctx.scale,
                validate_indices=False,
            )
            if s_q_local > 0 and h_size > 0:
                launched.append(CP_SPARSE_BWD_DQ_KERNEL_ID)

        if any_need_dkv:
            q_global = _all_gather_varlen_dim0(
                q_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
            )
            do_global = _all_gather_varlen_dim0(
                grad_out_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
            )
            lse_global = _all_gather_varlen_dim0(
                lse_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
            )
            delta_global = _all_gather_varlen_dim0(
                delta_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
            )
            idx_global = _all_gather_varlen_dim0(
                indices_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
            )
            if need_dk or need_dv:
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
                has_local_hits = (
                    s_k_local > 0
                    and h_size > 0
                    and q_global.shape[0] > 0
                    and bool(
                        ((idx_global >= plan.local_start) & (idx_global < plan.local_end))
                        .any()
                        .item()
                    )
                )
                if has_local_hits:
                    launched.append(
                        "rl_engine.backends.shared.triton.hy41_flash.cp_attn."
                        "_hy41_cp_sparse_bwd_dkv_canonical_kernel"
                    )

        if any_need_dsink:
            dsink_tok_all = _all_gather_varlen_dim0(
                dsink_tok_local, plan.rank_lengths, ctx.cp_group, cp_rank=plan.cp_rank
            )
            if need_dsink:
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
    """Run deterministic CP sparse KV gather attention & canonical backward (31b).

    Contract for replicated ``sinks`` gradient: identical to
    :func:`hy41_cp_swa_attention`, every CP rank receives the canonical global
    ``dL/dsinks`` matching ``CP=1`` bit-for-bit (preserving ``ReduceOp.AVG``
    semantics; frameworks performing ``ReduceOp.SUM`` across CP must not
    re-reduce ``sinks``).
    """
    _validate_cp_attention_inputs(q_local, k_local, v_local, sinks, plan)
    if indices_local.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices_local must have dtype int32 or int64, got {indices_local.dtype}")
    if indices_local.ndim != 2 or indices_local.shape[0] != plan.local_len:
        raise ValueError(
            f"indices_local must be 2-D [{plan.local_len}, budget], "
            f"got {tuple(indices_local.shape)}"
        )
    if indices_local.device != q_local.device:
        raise ValueError(
            f"indices_local device {indices_local.device} != q_local device {q_local.device}"
        )
    if indices_local.numel() > 0:
        idx_i64 = indices_local.to(torch.int64)
        lo = int(idx_i64.min().item())
        hi = int(idx_i64.max().item())
        if lo < -1 or hi >= plan.total_len:
            raise ValueError(
                f"indices_local entries must be in [-1, {plan.total_len - 1}], "
                f"got min={lo}, max={hi}"
            )
        valid = idx_i64 >= 0
        if bool(valid.any().item()):
            g_pos_all, s_start_all, s_end_all = plan.global_sample_bounds(q_local.device)
            q_g_pos = g_pos_all[plan.local_start : plan.local_end].to(torch.int64)[:, None]
            q_s_start = s_start_all[plan.local_start : plan.local_end].to(torch.int64)[:, None]
            q_s_end = s_end_all[plan.local_start : plan.local_end].to(torch.int64)[:, None]
            cross_sample = valid & ((idx_i64 < q_s_start) | (idx_i64 >= q_s_end))
            if bool(cross_sample.any().item()):
                bad_pos = cross_sample.nonzero(as_tuple=False)[0]
                qi, bi = int(bad_pos[0].item()), int(bad_pos[1].item())
                raise ValueError(
                    f"indices_local[{qi}, {bi}]={int(idx_i64[qi, bi].item())} references a key "
                    f"from another packed sample outside "
                    f"[{int(q_s_start[qi, 0].item())}, {int(q_s_end[qi, 0].item())})"
                )
            future_keys = valid & (idx_i64 > q_g_pos)
            if bool(future_keys.any().item()):
                bad_pos = future_keys.nonzero(as_tuple=False)[0]
                qi, bi = int(bad_pos[0].item()), int(bad_pos[1].item())
                raise ValueError(
                    f"indices_local[{qi}, {bi}]={int(idx_i64[qi, bi].item())} references a "
                    f"future key beyond query position {int(q_g_pos[qi, 0].item())}"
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
