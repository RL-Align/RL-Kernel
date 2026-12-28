# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ulysses context-parallel exchanges bound to MAGI-2 varlen sink attention (RFC #1114 row 20).

Contract ``magi2-ulysses-cp-exchange-v1``:
- Consumes a validated Row 19 ``UlyssesPlan`` (strict ``int32`` Row 06 offsets/tags,
  explicit ``rank_order``, and separate ``TokenKind.{VALID,LAYOUT_PAD,CP_PAD}`` accounting).
- Performs real differentiable ``torch.distributed.all_to_all_single`` exchanges in both
  forward and inverse directions:
  1. Forward exchange maps token-sharded ``(tokens_per_rank, num_heads, D)`` ->
     head-sharded ``(cp_padded_tokens, local_num_heads, D)`` with chunks laid out in
     exact ``plan.rank_order``.
  2. Strict Row 13 ``varlen_sink_attention`` runs **only** on valid rows
     ``[:plan.total_valid_tokens]`` with ``plan.attention_cu_seqlens`` so neither
     ``LAYOUT_PAD`` nor ``CP_PAD`` can affect attention outputs, LSE, or gradients.
  3. Attention output is explicitly zero-padded back to ``plan.cp_padded_tokens``
     and exchanged back via inverse ``all_to_all_single`` to ``(tokens_per_rank, num_heads, D)``
     with strict zero values on all ``LAYOUT_PAD`` and ``CP_PAD`` rows.
- Backward uses the exact adjoint ``all_to_all_single`` exchanges and zeroes all
  pad rows so zero pad gradient leaks into valid rows or across ranks.
- Records actual exchange primitive, actual rank order, plan rank order, pad counts,
  and Row 13 attention backend/kernel identifiers in ``UlyssesExchangeProvenance``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.model_specific.magi2.varlen_sink_attention import (
    BACKEND_ID as ATTN_BACKEND_ID,
)
from rl_engine.backends.cuda.model_specific.magi2.varlen_sink_attention import (
    VarlenSinkAttentionResult,
    varlen_sink_attention_with_metadata,
)
from rl_engine.models.magi2.ulysses_plan import (
    TokenKind,
    UlyssesPlan,
    UlyssesPlanError,
    validate_ulysses_plan,
)

CONTRACT = "magi2-ulysses-cp-exchange-v1"
ROW_NUMBER = "20"
ROW_NAME = "ulysses_cp_exchange"
BACKEND_ID = "cuda.magi2.ulysses_cp_exchange"
EXCHANGE_KIND = "all_to_all_single"


@dataclass(frozen=True)
class UlyssesExchangeProvenance:
    """Recorded execution provenance for one Ulysses CP attention exchange."""

    contract: str
    backend_id: str
    actual_exchange_kind: str
    actual_rank_order: tuple[int, ...]
    plan_rank_order: tuple[int, ...]
    cp_size: int
    cp_rank: int
    num_valid_tokens: int
    num_layout_pad_tokens: int
    num_cp_pad_tokens: int
    attention_backend_id: str
    attention_kernel_id: str


@dataclass(frozen=True)
class UlyssesCPAttentionResult:
    """Local output, head-sharded FP32 LSE, and provenance for Ulysses CP attention."""

    out_local: torch.Tensor
    lse_head_local: torch.Tensor
    provenance: UlyssesExchangeProvenance


def _require_dist_group(plan: UlyssesPlan, group: Any | None) -> tuple[int, int]:
    if not dist.is_initialized():
        raise UlyssesPlanError("torch.distributed must be initialized for Ulysses CP exchange")
    world_size = int(dist.get_world_size(group=group))
    cp_rank = int(dist.get_rank(group=group))
    if world_size != plan.cp_size:
        raise UlyssesPlanError(
            f"process group world_size ({world_size}) != plan.cp_size ({plan.cp_size})"
        )
    if not (0 <= cp_rank < plan.cp_size):
        raise UlyssesPlanError(f"cp_rank {cp_rank} out of range for cp_size={plan.cp_size}")
    return world_size, cp_rank


def _verify_rank_order(
    plan: UlyssesPlan, actual_rank_order: Sequence[int] | None
) -> tuple[int, ...]:
    if actual_rank_order is None:
        return plan.rank_order
    actual = tuple(int(r) for r in actual_rank_order)
    if actual != plan.rank_order:
        raise UlyssesPlanError(
            f"actual rank_order {actual} does not match plan.rank_order {plan.rank_order}"
        )
    return actual


def _zero_local_pad_rows(x_local: torch.Tensor, plan: UlyssesPlan, cp_rank: int) -> torch.Tensor:
    info = plan.rank_assignment(cp_rank)
    if info.layout_pad_tokens == 0 and info.cp_pad_tokens == 0:
        return x_local
    mask = (info.local_token_kinds != int(TokenKind.VALID)).to(device=x_local.device)
    if not bool(mask.any().item()):
        return x_local
    out = x_local.clone()
    out[mask] = 0
    return out


def _zero_global_pad_rows(x_full: torch.Tensor, plan: UlyssesPlan) -> torch.Tensor:
    if x_full.shape[0] <= plan.total_valid_tokens:
        return x_full
    out = x_full.clone()
    out[plan.total_valid_tokens :] = 0
    return out


def _pad_valid_to_cp(x_valid: torch.Tensor, plan: UlyssesPlan) -> torch.Tensor:
    pad_len = plan.cp_padded_tokens - plan.total_valid_tokens
    if pad_len == 0:
        return x_valid
    pad = torch.zeros(
        (pad_len, *x_valid.shape[1:]),
        dtype=x_valid.dtype,
        device=x_valid.device,
    )
    return torch.cat([x_valid, pad], dim=0)


def _forward_all_to_all_impl(
    x_local: torch.Tensor,
    plan: UlyssesPlan,
    group: Any | None,
    cp_rank: int,
    *,
    num_heads: int,
    local_num_heads: int,
    rank_order: tuple[int, ...],
) -> torch.Tensor:
    """``(T_rank, H, D)`` -> ``(T_padded, H_local, D)`` in ``rank_order`` via all_to_all_single."""
    t_rank, heads, head_dim = x_local.shape
    cp_size = plan.cp_size
    if heads != num_heads:
        raise UlyssesPlanError(f"expected {num_heads} heads, got {heads}")
    if t_rank != plan.tokens_per_rank:
        raise UlyssesPlanError(f"expected tokens_per_rank={plan.tokens_per_rank}, got {t_rank}")

    if cp_size == 1:
        return x_local.contiguous()

    # Pack send buffer so send_slot[dst_rank] holds the head slice owned by dst_rank.
    send_chunks = [
        x_local[
            :,
            plan.rank_position[dst]
            * local_num_heads : (plan.rank_position[dst] + 1)
            * local_num_heads,
            :,
        ]
        for dst in range(cp_size)
    ]
    send_buf = torch.stack(send_chunks, dim=0).contiguous()  # (cp_size, t_rank, local_num_heads, D)
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=group)

    # Reorder received token chunks from rank ID order into plan.rank_order canonical positions.
    ordered = [recv_buf[src] for src in rank_order]
    return torch.cat(ordered, dim=0).contiguous()


def _inverse_all_to_all_impl(
    x_head_local: torch.Tensor,
    plan: UlyssesPlan,
    group: Any | None,
    cp_rank: int,
    *,
    num_heads: int,
    local_num_heads: int,
    rank_order: tuple[int, ...],
) -> torch.Tensor:
    """``(T_padded, H_local, D)`` -> ``(T_rank, H, D)`` in canonical head order."""
    t_padded, h_local, head_dim = x_head_local.shape
    cp_size = plan.cp_size
    if h_local != local_num_heads:
        raise UlyssesPlanError(f"expected local_num_heads={local_num_heads}, got {h_local}")
    if t_padded != plan.cp_padded_tokens:
        raise UlyssesPlanError(f"expected cp_padded_tokens={plan.cp_padded_tokens}, got {t_padded}")

    if cp_size == 1:
        return x_head_local.contiguous()

    # Pack send buffer so send_buf[dst_rank] holds the token chunk owned by dst_rank.
    send_chunks = [
        x_head_local[
            plan.rank_position[dst]
            * plan.tokens_per_rank : (plan.rank_position[dst] + 1)
            * plan.tokens_per_rank,
            :,
            :,
        ]
        for dst in range(cp_size)
    ]
    send_buf = torch.stack(send_chunks, dim=0).contiguous()  # (cp_size, t_rank, H_local, D)
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=group)

    # Reorder received head chunks from rank ID order into canonical head order (plan.rank_order).
    ordered = [recv_buf[src] for src in rank_order]
    return torch.cat(ordered, dim=1).contiguous()


class _UlyssesForwardAllToAllFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_local: torch.Tensor,
        plan: UlyssesPlan,
        group: Any | None,
        cp_rank: int,
        is_kv: bool,
        rank_order: tuple[int, ...],
    ) -> torch.Tensor:
        ctx.plan = plan
        ctx.group = group
        ctx.cp_rank = cp_rank
        ctx.is_kv = is_kv
        ctx.rank_order = rank_order
        num_heads = plan.num_kv_heads if is_kv else plan.num_heads
        local_heads = plan.local_num_kv_heads if is_kv else plan.local_num_heads
        cleaned = _zero_local_pad_rows(x_local, plan, cp_rank)
        return _forward_all_to_all_impl(
            cleaned,
            plan,
            group,
            cp_rank,
            num_heads=num_heads,
            local_num_heads=local_heads,
            rank_order=rank_order,
        )

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        plan: UlyssesPlan = ctx.plan
        num_heads = plan.num_kv_heads if ctx.is_kv else plan.num_heads
        local_heads = plan.local_num_kv_heads if ctx.is_kv else plan.local_num_heads
        cleaned_grad = _zero_global_pad_rows(grad_out, plan)
        grad_in = _inverse_all_to_all_impl(
            cleaned_grad,
            plan,
            ctx.group,
            ctx.cp_rank,
            num_heads=num_heads,
            local_num_heads=local_heads,
            rank_order=ctx.rank_order,
        )
        grad_in = _zero_local_pad_rows(grad_in, plan, ctx.cp_rank)
        return grad_in, None, None, None, None, None


class _UlyssesInverseAllToAllFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_head_local: torch.Tensor,
        plan: UlyssesPlan,
        group: Any | None,
        cp_rank: int,
        is_kv: bool,
        rank_order: tuple[int, ...],
    ) -> torch.Tensor:
        ctx.plan = plan
        ctx.group = group
        ctx.cp_rank = cp_rank
        ctx.is_kv = is_kv
        ctx.rank_order = rank_order
        num_heads = plan.num_kv_heads if is_kv else plan.num_heads
        local_heads = plan.local_num_kv_heads if is_kv else plan.local_num_heads
        cleaned = _zero_global_pad_rows(x_head_local, plan)
        out = _inverse_all_to_all_impl(
            cleaned,
            plan,
            group,
            cp_rank,
            num_heads=num_heads,
            local_num_heads=local_heads,
            rank_order=rank_order,
        )
        return _zero_local_pad_rows(out, plan, cp_rank)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        plan: UlyssesPlan = ctx.plan
        num_heads = plan.num_kv_heads if ctx.is_kv else plan.num_heads
        local_heads = plan.local_num_kv_heads if ctx.is_kv else plan.local_num_heads
        cleaned_grad = _zero_local_pad_rows(grad_out, plan, ctx.cp_rank)
        grad_in = _forward_all_to_all_impl(
            cleaned_grad,
            plan,
            ctx.group,
            ctx.cp_rank,
            num_heads=num_heads,
            local_num_heads=local_heads,
            rank_order=ctx.rank_order,
        )
        grad_in = _zero_global_pad_rows(grad_in, plan)
        return grad_in, None, None, None, None, None


def ulysses_forward_all_to_all(
    x_local: torch.Tensor,
    plan: UlyssesPlan,
    group: Any | None = None,
    *,
    is_kv: bool = False,
    rank_order: Sequence[int] | None = None,
) -> torch.Tensor:
    """Exchange token-sharded ``x_local`` to head-sharded layout in ``plan.rank_order``."""
    validate_ulysses_plan(plan)
    _, cp_rank = _require_dist_group(plan, group)
    verified_order = _verify_rank_order(plan, rank_order)
    if x_local.ndim != 3:
        raise UlyssesPlanError(
            f"expected 3-D tensor (tokens_per_rank, num_heads, D), got {tuple(x_local.shape)}"
        )
    expected_heads = plan.num_kv_heads if is_kv else plan.num_heads
    if x_local.shape[0] != plan.tokens_per_rank or x_local.shape[1] != expected_heads:
        raise UlyssesPlanError(
            f"expected shape ({plan.tokens_per_rank}, {expected_heads}, D), "
            f"got {tuple(x_local.shape)}"
        )
    return _UlyssesForwardAllToAllFn.apply(
        x_local, plan, group, cp_rank, bool(is_kv), verified_order
    )


def ulysses_inverse_all_to_all(
    x_head_local: torch.Tensor,
    plan: UlyssesPlan,
    group: Any | None = None,
    *,
    is_kv: bool = False,
    rank_order: Sequence[int] | None = None,
) -> torch.Tensor:
    """Exchange head-sharded ``x_head_local`` back to token-sharded ``plan.rank_order`` layout."""
    validate_ulysses_plan(plan)
    _, cp_rank = _require_dist_group(plan, group)
    verified_order = _verify_rank_order(plan, rank_order)
    if x_head_local.ndim != 3:
        raise UlyssesPlanError(
            f"expected 3-D tensor (cp_padded_tokens, local_num_heads, D), "
            f"got {tuple(x_head_local.shape)}"
        )
    expected_heads = plan.local_num_kv_heads if is_kv else plan.local_num_heads
    if x_head_local.shape[0] != plan.cp_padded_tokens or x_head_local.shape[1] != expected_heads:
        raise UlyssesPlanError(
            f"expected shape ({plan.cp_padded_tokens}, {expected_heads}, D), "
            f"got {tuple(x_head_local.shape)}"
        )
    return _UlyssesInverseAllToAllFn.apply(
        x_head_local, plan, group, cp_rank, bool(is_kv), verified_order
    )


def shard_tensor_for_cp_rank(
    x_valid: torch.Tensor,
    plan: UlyssesPlan,
    cp_rank: int,
    *,
    pad_fill_value: float = 0.0,
) -> torch.Tensor:
    """Pad valid ``(total_valid_tokens, H, D)`` to ``cp_padded_tokens`` and slice ``cp_rank``."""
    validate_ulysses_plan(plan)
    info = plan.rank_assignment(cp_rank)
    if x_valid.ndim != 3:
        raise UlyssesPlanError(
            f"expected 3-D global tensor (total_valid_tokens, H, D), got {tuple(x_valid.shape)}"
        )
    if x_valid.shape[0] != plan.total_valid_tokens:
        raise UlyssesPlanError(
            f"expected total_valid_tokens={plan.total_valid_tokens}, got {x_valid.shape[0]}"
        )
    total_pad = plan.cp_padded_tokens - plan.total_valid_tokens
    if total_pad > 0:
        pad = torch.full(
            (total_pad, *x_valid.shape[1:]),
            pad_fill_value,
            dtype=x_valid.dtype,
            device=x_valid.device,
        )
        padded = torch.cat([x_valid, pad], dim=0)
    else:
        padded = x_valid
    return padded[info.token_start : info.token_end].contiguous()


def gather_valid_from_cp_ranks(
    x_local: torch.Tensor,
    plan: UlyssesPlan,
    group: Any | None = None,
) -> torch.Tensor:
    """Gather token shards in ``plan.rank_order`` and return only ``[:total_valid_tokens]``."""
    validate_ulysses_plan(plan)
    _, _ = _require_dist_group(plan, group)
    if x_local.shape[0] != plan.tokens_per_rank:
        raise UlyssesPlanError(
            f"expected tokens_per_rank={plan.tokens_per_rank}, got {x_local.shape[0]}"
        )
    if plan.cp_size == 1:
        return x_local[: plan.total_valid_tokens].contiguous()
    gathered = [torch.empty_like(x_local) for _ in range(plan.cp_size)]
    dist.all_gather(gathered, x_local.contiguous(), group=group)
    ordered = [gathered[r] for r in plan.rank_order]
    return torch.cat(ordered, dim=0)[: plan.total_valid_tokens].contiguous()


def _slice_sink_for_rank(
    sink: torch.Tensor | None,
    plan: UlyssesPlan,
    cp_rank: int,
    sink_layout: str,
) -> torch.Tensor | None:
    if sink is None:
        return None
    if sink_layout != "sh":
        raise UlyssesPlanError(f"unsupported sink_layout {sink_layout!r}; expected 'sh'")
    info = plan.rank_assignment(cp_rank)
    if sink.ndim == 1:
        if sink.shape[0] != plan.num_heads:
            raise UlyssesPlanError(
                f"1-D sink length ({sink.shape[0]}) != plan.num_heads ({plan.num_heads})"
            )
        return sink[info.head_start : info.head_end]
    if sink.ndim == 2:
        if sink.shape[1] != plan.num_heads:
            raise UlyssesPlanError(
                f"2-D sink dim 1 ({sink.shape[1]}) != plan.num_heads ({plan.num_heads})"
            )
        return sink[:, info.head_start : info.head_end]
    raise UlyssesPlanError(f"sink must be 1-D or 2-D, got shape {tuple(sink.shape)}")


def magi2_ulysses_cp_attention(
    q_local: torch.Tensor,
    k_local: torch.Tensor,
    v_local: torch.Tensor,
    plan: UlyssesPlan,
    *,
    group: Any | None = None,
    sink: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = False,
    sink_layout: str = "sh",
    out_dtype: torch.dtype | None = None,
    rank_order: Sequence[int] | None = None,
) -> UlyssesCPAttentionResult:
    """Run MAGI-2 Ulysses CP varlen sink attention using Row 19 plan and Row 13 kernel."""
    validate_ulysses_plan(plan)
    _, cp_rank = _require_dist_group(plan, group)
    verified_order = _verify_rank_order(plan, rank_order)

    if q_local.ndim != 3 or k_local.ndim != 3 or v_local.ndim != 3:
        raise UlyssesPlanError("q_local, k_local, v_local must all be 3-D tensors")
    if q_local.shape[0] != plan.tokens_per_rank or q_local.shape[1] != plan.num_heads:
        raise UlyssesPlanError(
            f"q_local shape {tuple(q_local.shape)} != ({plan.tokens_per_rank}, {plan.num_heads}, D)"
        )
    if k_local.shape[0] != plan.tokens_per_rank or k_local.shape[1] != plan.num_kv_heads:
        raise UlyssesPlanError(
            f"k_local shape {tuple(k_local.shape)} != "
            f"({plan.tokens_per_rank}, {plan.num_kv_heads}, D)"
        )
    if v_local.shape != k_local.shape:
        raise UlyssesPlanError(
            f"v_local shape {tuple(v_local.shape)} != k_local shape {tuple(k_local.shape)}"
        )
    if q_local.shape[2] != k_local.shape[2]:
        raise UlyssesPlanError(f"head_dim mismatch: q={q_local.shape[2]}, k={k_local.shape[2]}")
    sink_local = _slice_sink_for_rank(sink, plan, cp_rank, sink_layout)

    # Forward Ulysses all-to-all #1: token-sharded -> head-sharded.
    q_full = ulysses_forward_all_to_all(
        q_local, plan, group, is_kv=False, rank_order=verified_order
    )
    k_full = ulysses_forward_all_to_all(k_local, plan, group, is_kv=True, rank_order=verified_order)
    v_full = ulysses_forward_all_to_all(v_local, plan, group, is_kv=True, rank_order=verified_order)

    # Strictly exclude LAYOUT_PAD and CP_PAD rows before calling Row 13 attention.
    q_valid = q_full[: plan.total_valid_tokens]
    k_valid = k_full[: plan.total_valid_tokens]
    v_valid = v_full[: plan.total_valid_tokens]
    cu = plan.attention_cu_seqlens.to(device=q_local.device, dtype=torch.int32)

    attn_res: VarlenSinkAttentionResult = varlen_sink_attention_with_metadata(
        q_valid,
        k_valid,
        v_valid,
        cu,
        cu,
        sink=sink_local,
        sink_layout=sink_layout,
        softmax_scale=softmax_scale,
        softcap=softcap,
        causal=causal,
        out_dtype=out_dtype,
    )

    # Explicitly zero-pad back to cp_padded_tokens and run inverse all-to-all #2.
    out_padded = _pad_valid_to_cp(attn_res.out, plan)
    out_local = ulysses_inverse_all_to_all(
        out_padded, plan, group, is_kv=False, rank_order=verified_order
    )

    provenance = UlyssesExchangeProvenance(
        contract=CONTRACT,
        backend_id=BACKEND_ID,
        actual_exchange_kind=EXCHANGE_KIND,
        actual_rank_order=verified_order,
        plan_rank_order=plan.rank_order,
        cp_size=plan.cp_size,
        cp_rank=cp_rank,
        num_valid_tokens=plan.total_valid_tokens,
        num_layout_pad_tokens=plan.layout_pad_tokens,
        num_cp_pad_tokens=plan.cp_pad_tokens,
        attention_backend_id=ATTN_BACKEND_ID,
        attention_kernel_id=attn_res.kernel_id,
    )
    return UlyssesCPAttentionResult(
        out_local=out_local,
        lse_head_local=attn_res.lse,
        provenance=provenance,
    )


__all__ = [
    "BACKEND_ID",
    "CONTRACT",
    "EXCHANGE_KIND",
    "ROW_NAME",
    "ROW_NUMBER",
    "UlyssesCPAttentionResult",
    "UlyssesExchangeProvenance",
    "gather_valid_from_cp_ranks",
    "magi2_ulysses_cp_attention",
    "shard_tensor_for_cp_rank",
    "ulysses_forward_all_to_all",
    "ulysses_inverse_all_to_all",
]
