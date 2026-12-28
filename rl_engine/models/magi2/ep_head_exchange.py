# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Expert-head all-to-all exchange bound to MAGI-2 MoE (RFC #1114 row 22).

Contract ``magi2-ep-head-exchange-v1`` matches pinned SandAI ``MAGI-2-preview``
commit ``073c84f2102ec3c9287623113a103c14402770ad`` (``CoreMultiHeadMoE``
``ep_dispatch`` / ``ep_undispatch``) and composes Row 21 (``EPHeadPlan``) with
Row 16 (``magi2_core_mh_moe``):

- Uses ``dist.all_to_all_single`` over the EP process group to transpose
  ``(S_local, padded_num_heads, D) <-> (ep_size * S_local, local_num_heads, D)``.
- Explicitly zeroes padded head slots before undispatch in forward and discards
  padded head slots in backward so dummy slots never contribute to outputs or
  gradients — verified on reduced-head fixtures with both partially-dummy ranks
  (``3 heads @ EP2``) and fully-dummy ranks (``6 heads @ EP4``).
- Pure dummy ranks (``has_real_moe_heads=False``) accept ``None`` weights and
  skip all MoE computation completely.
- When ``valid_tokens_per_rank`` is provided, compacts only valid tokens into
  ``magi2_core_mh_moe`` and scatters back via out-of-place ``index_add``, so
  padded token rows stay strictly zero and produce **bitwise-identical**
  (``torch.equal``) outputs and parameter gradients vs the unpadded 1-device
  strict reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.distributed as dist

from rl_engine.models.magi2.ep_head_plan import EPHeadPlan, validate_ep_head_plan
from rl_engine.models.magi2.slot_accumulation_moe_layer import magi2_core_mh_moe

CONTRACT = "magi2-ep-head-exchange-v1"
BACKEND_ID = "cuda.magi2.ep_head_exchange"


def _pad_heads(tensor: torch.Tensor, pad_heads: int) -> torch.Tensor:
    if pad_heads <= 0:
        return tensor.contiguous()
    zeros = torch.zeros(
        (tensor.shape[0], pad_heads, tensor.shape[2]),
        device=tensor.device,
        dtype=tensor.dtype,
    )
    return torch.cat([tensor.contiguous(), zeros], dim=1)


def _all_to_all_3d(send_buf: torch.Tensor, group: Any | None, ep_size: int) -> torch.Tensor:
    if ep_size == 1 or not dist.is_initialized():
        return send_buf.contiguous()
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf.contiguous(), group=group)
    return recv_buf


class _EPDispatchFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_local, ep_size, local_num_heads, num_heads, ep_group):
        seq_len, _, d_head = x_local.shape
        pad_heads = ep_size * local_num_heads - num_heads
        x_padded = _pad_heads(x_local, pad_heads)
        send_buf = (
            x_padded.view(seq_len, ep_size, local_num_heads, d_head)
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        recv_buf = _all_to_all_3d(send_buf, ep_group, ep_size)
        out = recv_buf.view(ep_size * seq_len, local_num_heads, d_head)
        ctx.ep_size = ep_size
        ctx.local_num_heads = local_num_heads
        ctx.num_heads = num_heads
        ctx.seq_len = seq_len
        ctx.ep_group = ep_group
        return out

    @staticmethod
    def backward(ctx, grad_out):
        ep_size = ctx.ep_size
        local_heads = ctx.local_num_heads
        seq_len = ctx.seq_len
        d_head = grad_out.shape[2]
        send_grad = grad_out.contiguous().view(ep_size, seq_len, local_heads, d_head)
        recv_grad = _all_to_all_3d(send_grad, ctx.ep_group, ep_size)
        restored = (
            recv_grad.permute(1, 0, 2, 3).contiguous().view(seq_len, ep_size * local_heads, d_head)
        )
        # Discard dummy head slot gradients on restore.
        return restored[:, : ctx.num_heads, :].contiguous(), None, None, None, None


class _EPUndispatchFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_dispatched, ep_size, local_num_heads, num_heads, n_real_local, ep_group):
        total_s, _, d_head = y_dispatched.shape
        seq_len = total_s // ep_size
        y_clean = y_dispatched.contiguous().clone()
        if n_real_local < local_num_heads:
            y_clean[:, n_real_local:, :] = 0
        send_buf = y_clean.view(ep_size, seq_len, local_num_heads, d_head)
        recv_buf = _all_to_all_3d(send_buf, ep_group, ep_size)
        restored = (
            recv_buf.permute(1, 0, 2, 3)
            .contiguous()
            .view(seq_len, ep_size * local_num_heads, d_head)
        )
        ctx.ep_size = ep_size
        ctx.local_num_heads = local_num_heads
        ctx.num_heads = num_heads
        ctx.n_real_local = n_real_local
        ctx.seq_len = seq_len
        ctx.ep_group = ep_group
        return restored[:, :num_heads, :].contiguous()

    @staticmethod
    def backward(ctx, grad_out):
        ep_size = ctx.ep_size
        local_heads = ctx.local_num_heads
        seq_len = ctx.seq_len
        d_head = grad_out.shape[2]
        pad_heads = ep_size * local_heads - ctx.num_heads
        g_padded = _pad_heads(grad_out, pad_heads)
        send_grad = (
            g_padded.view(seq_len, ep_size, local_heads, d_head).permute(1, 0, 2, 3).contiguous()
        )
        recv_grad = _all_to_all_3d(send_grad, ctx.ep_group, ep_size)
        out = recv_grad.view(ep_size * seq_len, local_heads, d_head).clone()
        if ctx.n_real_local < local_heads:
            out[:, ctx.n_real_local :, :] = 0
        return out, None, None, None, None, None


class _DummyZeroFn(torch.autograd.Function):
    """Preserve autograd graph connectivity on pure-dummy EP ranks with exact zeros."""

    @staticmethod
    def forward(ctx, x_dispatched: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        ctx.in_shape = x_dispatched.shape
        ctx.in_dtype = x_dispatched.dtype
        return torch.zeros(x_dispatched.shape, device=x_dispatched.device, dtype=out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        return (
            torch.zeros(ctx.in_shape, device=grad_out.device, dtype=ctx.in_dtype),
            None,
        )


@dataclass(frozen=True)
class EPHeadExchangeRecord:
    """Audit record for one ``ep_head_moe_forward`` execution."""

    ep_size: int
    ep_rank: int
    rank_order: tuple[int, ...]
    num_heads: int
    padded_num_heads: int
    ep_pad_heads: int
    local_num_heads: int
    has_real_moe_heads: bool
    real_global_heads: tuple[int, ...]
    dummy_padded_slots: tuple[int, ...]
    seq_len_per_rank: int
    valid_tokens_per_rank: tuple[int, ...] | None
    collective_op: str = "all_to_all_single"
    contract: str = CONTRACT
    backend_id: str = BACKEND_ID


@dataclass(frozen=True)
class EPHeadExchangeResult:
    """Restored rank-local MoE output and exchange metadata."""

    out: torch.Tensor
    record: EPHeadExchangeRecord


def _build_valid_indices(
    seq_len_per_rank: int,
    valid_tokens_per_rank: Sequence[int],
    ep_size: int,
    device: torch.device,
) -> torch.Tensor:
    if len(valid_tokens_per_rank) != ep_size:
        raise ValueError(
            f"valid_tokens_per_rank length ({len(valid_tokens_per_rank)}) != ep_size ({ep_size})"
        )
    parts: list[torch.Tensor] = []
    for r, vt in enumerate(valid_tokens_per_rank):
        vt_i = int(vt)
        if vt_i < 0 or vt_i > seq_len_per_rank:
            raise ValueError(
                f"valid_tokens_per_rank[{r}]={vt_i} out of range [0, {seq_len_per_rank}]"
            )
        if vt_i > 0:
            base = r * seq_len_per_rank
            parts.append(torch.arange(base, base + vt_i, device=device, dtype=torch.int64))
    return torch.cat(parts, dim=0) if parts else torch.empty(0, device=device, dtype=torch.int64)


def ep_head_moe_forward(
    x_local: torch.Tensor,
    plan: EPHeadPlan,
    *,
    ep_rank: int,
    ep_group: Any | None = None,
    gate_local: torch.Tensor | None = None,
    expert_bias_local: torch.Tensor | None = None,
    w_gate_local: torch.Tensor | None = None,
    w_up_local: torch.Tensor | None = None,
    w_down_local: torch.Tensor | None = None,
    valid_tokens_per_rank: Sequence[int] | None = None,
    top_k: int = 6,
    route_scale: float = 4.9,
    route_norm: bool = True,
    router_use_triton: bool = True,
    out_dtype: torch.dtype | None = None,
) -> EPHeadExchangeResult:
    """Run EP forward/reverse expert-head exchange bound to Row 16 ``magi2_core_mh_moe``."""
    validate_ep_head_plan(plan)
    if x_local.ndim != 3 or x_local.shape[1] != plan.num_heads:
        raise ValueError(
            f"x_local must have shape (S_local, {plan.num_heads}, D), got {tuple(x_local.shape)}"
        )
    if dist.is_initialized() and (plan.ep_size > 1 or ep_group is not None):
        world_size = int(dist.get_world_size(group=ep_group))
        if world_size != plan.ep_size:
            raise ValueError(f"process group world_size ({world_size}) != ep_size ({plan.ep_size})")

    rank_info = plan.rank_ownership(ep_rank)
    n_real = len(rank_info.real_global_heads)
    seq_len_local = int(x_local.shape[0])
    d_head = int(x_local.shape[2])
    resolved_out = x_local.dtype if out_dtype is None else out_dtype

    x_dispatched = _EPDispatchFn.apply(
        x_local,
        plan.ep_size,
        plan.local_num_heads,
        plan.num_heads,
        ep_group,
    )

    if not rank_info.has_real_moe_heads:
        # Pure dummy rank: skip all MoE computation and never touch checkpoint weights,
        # while keeping the autograd graph connected so backward collectives stay aligned.
        y_dispatched = _DummyZeroFn.apply(x_dispatched, resolved_out)
    else:
        if any(
            w is None
            for w in (gate_local, expert_bias_local, w_gate_local, w_up_local, w_down_local)
        ):
            raise ValueError(
                f"rank {ep_rank} owns real heads {rank_info.real_global_heads} "
                "and requires all local MoE weights"
            )
        if valid_tokens_per_rank is not None:
            valid_idx = _build_valid_indices(
                seq_len_local, valid_tokens_per_rank, plan.ep_size, x_local.device
            )
            x_real = x_dispatched.index_select(0, valid_idx)[:, :n_real, :].contiguous()
        else:
            valid_idx = None
            x_real = x_dispatched[:, :n_real, :].contiguous()

        moe_res = magi2_core_mh_moe(
            x_real,
            gate_local,
            expert_bias_local,
            w_gate_local,
            w_up_local,
            w_down_local,
            num_heads=n_real,
            num_experts=plan.num_experts,
            top_k=top_k,
            route_scale=route_scale,
            route_norm=route_norm,
            router_use_triton=router_use_triton,
            out_dtype=resolved_out,
        )
        y_real = moe_res.out
        n_dummy = plan.local_num_heads - n_real
        y_padded_rows = _pad_heads(y_real, n_dummy)
        if valid_idx is not None:
            base = torch.zeros(
                (plan.ep_size * seq_len_local, plan.local_num_heads, d_head),
                device=x_local.device,
                dtype=resolved_out,
            )
            y_dispatched = base.index_add(0, valid_idx, y_padded_rows)
        else:
            y_dispatched = y_padded_rows

    out = _EPUndispatchFn.apply(
        y_dispatched,
        plan.ep_size,
        plan.local_num_heads,
        plan.num_heads,
        n_real,
        ep_group,
    )
    record = EPHeadExchangeRecord(
        ep_size=plan.ep_size,
        ep_rank=ep_rank,
        rank_order=tuple(range(plan.ep_size)),
        num_heads=plan.num_heads,
        padded_num_heads=plan.padded_num_heads,
        ep_pad_heads=plan.ep_pad_heads,
        local_num_heads=plan.local_num_heads,
        has_real_moe_heads=rank_info.has_real_moe_heads,
        real_global_heads=rank_info.real_global_heads,
        dummy_padded_slots=rank_info.dummy_padded_slots,
        seq_len_per_rank=seq_len_local,
        valid_tokens_per_rank=(
            tuple(int(v) for v in valid_tokens_per_rank)
            if valid_tokens_per_rank is not None
            else None
        ),
    )
    return EPHeadExchangeResult(out=out, record=record)


__all__ = [
    "BACKEND_ID",
    "CONTRACT",
    "EPHeadExchangeRecord",
    "EPHeadExchangeResult",
    "_EPDispatchFn",
    "_EPUndispatchFn",
    "ep_head_moe_forward",
]
