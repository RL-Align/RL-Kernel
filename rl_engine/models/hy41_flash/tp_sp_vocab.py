# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict TP/SP/vocab-parallel invariance for Hy4.1-flash WS2 (RFC #1408 row 29).

Delivers:
- ``29a`` TP=1/2/4/8 column-parallel and row-parallel projections plus
  32-head (Sparse) and 64-head (SWA) output projections with strict bitwise
  ``torch.equal`` forward & backward invariance against ``TP=1``.
- ``29b`` Sequence-parallel (SP) scatter/gather/restore (including ragged,
  non-divisible sequence lengths) over RMSNorm (``eps=1e-5``) and autocast-off
  FP32 4-stream iHC collapse with strict bitwise ``torch.equal`` vs ``SP=off``.
- ``29c`` End-to-end vocab-parallel FP32 selected logprob including 4-stream
  FP32 iHC collapse, TP-sharded latent projection (``3072 -> 1536 -> 3072``),
  final RMSNorm (``eps=1e-5``), strict FP32 ``lm_head`` (``120,832`` real vocab
  and padded shards), and canonical ascending global tile-order LSE and
  ``d_hidden`` reductions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.tp_sp_vocab import (
    KERNEL_WS2_BF16_GEMM_ID,
    KERNEL_WS2_FP32_GEMM_ID,
    KERNEL_WS2_TILE_SUM_ID,
    KERNEL_WS2_TILED_K_ID,
    hy41_ws2_bf16_gemm_triton,
    hy41_ws2_canonical_tile_sum_triton,
    hy41_ws2_fp32_gemm_triton,
    hy41_ws2_ihc_collapse_fwd_triton,
    hy41_ws2_merge_tile_lse_triton,
    hy41_ws2_tiled_k_gemm_partials_triton,
)
from rl_engine.backends.shared.triton.logprob.vocab_parallel_logp import (
    triton_vocab_logp_backward,
    triton_vocab_tile_stats,
)
from rl_engine.backends.shared.triton.norm.rmsnorm import rmsnorm_triton
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-tp-sp-vocab-invariance-v1"
SUPPORTED_TP_SIZES: tuple[int, ...] = (1, 2, 4, 8)
HY41_HIDDEN_SIZE = 3072
HY41_LATENT_DIM = 1536
HY41_SPARSE_HEADS = 32
HY41_SWA_HEADS = 64
HY41_HEAD_DIM = 256
HY41_VOCAB_SIZE = 120_832
HY41_RMS_NORM_EPS = 1e-5
HY41_DEFAULT_VOCAB_TILES = 64
_CANONICAL_REDUCTION = "ascending_global_tile"
_MAX_PARTIAL_BYTES = 256 * 1024 * 1024  # 256 MiB workspace cap


@dataclass(frozen=True)
class TPShardPlan:
    """Validated TP ownership and canonical global-tile reduction plan."""

    tp_size: int
    dim: int
    num_global_tiles: int
    shard_owners: tuple[int, ...]
    reduction_order: str = _CANONICAL_REDUCTION

    @property
    def local_tiles(self) -> int:
        return self.num_global_tiles // self.tp_size


def validate_tp_shard_plan(plan: TPShardPlan) -> None:
    """Fail-closed validation of TP shard ownership and reduction tree."""
    if plan.tp_size not in SUPPORTED_TP_SIZES:
        raise ValueError(
            f"[invalid_tp_size] tp_size={plan.tp_size} must be in {SUPPORTED_TP_SIZES}."
        )
    if plan.reduction_order != _CANONICAL_REDUCTION:
        raise ValueError(
            f"[non_canonical_reduction] reduction_order={plan.reduction_order!r} rejected; "
            f"expected {_CANONICAL_REDUCTION!r}."
        )
    expected_owners = tuple(range(plan.tp_size))
    if plan.shard_owners != expected_owners:
        raise ValueError(
            f"[wrong_shard_owner] shard_owners={plan.shard_owners} != canonical {expected_owners}."
        )
    if plan.num_global_tiles <= 0 or plan.num_global_tiles % plan.tp_size != 0:
        raise ValueError(
            f"[invalid_tile_partition] num_global_tiles={plan.num_global_tiles} must be "
            f"positive and divisible by tp_size={plan.tp_size}."
        )
    if plan.dim <= 0 or plan.dim % plan.num_global_tiles != 0:
        raise ValueError(
            f"[invalid_dim_partition] dim={plan.dim} must be positive and divisible by "
            f"num_global_tiles={plan.num_global_tiles}."
        )


def _all_gather_ordered(local_tensor: Tensor, tp_group: dist.ProcessGroup | None) -> list[Tensor]:
    if tp_group is None:
        return [local_tensor]
    ws = dist.get_world_size(tp_group)
    gathered = [torch.empty_like(local_tensor) for _ in range(ws)]
    dist.all_gather(gathered, local_tensor.contiguous(), group=tp_group)
    return gathered


def _run_canonical_k_sum(
    a_shards: Sequence[Tensor],
    b_shards: Sequence[Tensor],
    *,
    local_k_tiles: int,
    is_bf16: bool,
    tp_group: dist.ProcessGroup | None = None,
) -> Tensor:
    partials_list = [
        hy41_ws2_tiled_k_gemm_partials_triton(a, b, local_k_tiles, is_bf16=is_bf16)
        for a, b in zip(a_shards, b_shards, strict=True)
    ]
    if tp_group is not None:
        assert len(partials_list) == 1
        partials_list = _all_gather_ordered(partials_list[0], tp_group)
    all_partials = partials_list[0] if len(partials_list) == 1 else torch.cat(partials_list, dim=0)
    return hy41_ws2_canonical_tile_sum_triton(all_partials)


class _Hy41TPColumnLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        num_global_n_tiles: int,
        tp_size: int,
        is_bf16: bool,
        tp_group: dist.ProcessGroup | None,
        *weight_shards: Tensor,
    ) -> tuple[Tensor, ...]:
        x_2d = x.reshape(-1, x.shape[-1])
        x_exec = x_2d.bfloat16().contiguous() if is_bf16 else x_2d.float().contiguous()
        outs: list[Tensor] = []
        w_saved: list[Tensor] = []
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            for w in weight_shards:
                w_exec = w.bfloat16().contiguous() if is_bf16 else w.float().contiguous()
                w_saved.append(w_exec)
                y = (
                    hy41_ws2_bf16_gemm_triton(x_exec, w_exec.t())
                    if is_bf16
                    else hy41_ws2_fp32_gemm_triton(x_exec, w_exec.t())
                )
                outs.append(y.to(x.dtype).reshape(*x.shape[:-1], w.shape[0]))
        ctx.save_for_backward(x_exec, *w_saved)
        ctx.orig_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtypes = tuple(w.dtype for w in weight_shards)
        ctx.local_n_tiles = num_global_n_tiles // tp_size
        ctx.is_bf16 = is_bf16
        ctx.tp_group = tp_group
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grad_outs: Tensor):
        saved = ctx.saved_tensors
        x_exec = saved[0]
        w_saved = saved[1:]
        g_list = [
            (
                g.reshape(-1, g.shape[-1]).bfloat16().contiguous()
                if ctx.is_bf16
                else g.reshape(-1, g.shape[-1]).float().contiguous()
            )
            for g in grad_outs
        ]
        with torch.amp.autocast(device_type=x_exec.device.type, enabled=False):
            dx = None
            if ctx.needs_input_grad[0]:
                dx_f = _run_canonical_k_sum(
                    g_list,
                    w_saved,
                    local_k_tiles=ctx.local_n_tiles,
                    is_bf16=ctx.is_bf16,
                    tp_group=ctx.tp_group,
                )
                dx = dx_f.to(ctx.x_dtype).reshape(ctx.orig_shape)
            dw_grads: list[Tensor | None] = []
            for idx, (g_2d, w_dt) in enumerate(zip(g_list, ctx.w_dtypes, strict=True)):
                if ctx.needs_input_grad[5 + idx]:
                    dw = (
                        hy41_ws2_bf16_gemm_triton(g_2d.t(), x_exec)
                        if ctx.is_bf16
                        else hy41_ws2_fp32_gemm_triton(g_2d.t(), x_exec)
                    )
                    dw_grads.append(dw.to(w_dt))
                else:
                    dw_grads.append(None)

        record_backward(
            "hy41_tp_column_linear",
            kernel_id=KERNEL_WS2_TILED_K_ID + "+" + KERNEL_WS2_TILE_SUM_ID,
            impl="triton_hy41_ws2_tp_col_linear",
            family="triton",
        )
        return (dx, None, None, None, None, *dw_grads)


def hy41_tp_column_linear(
    x: Tensor,
    weight_shards: Sequence[Tensor],
    *,
    num_global_tiles: int = 8,
    tp_size: int | None = None,
    shard_owners: Sequence[int] | None = None,
    reduction_order: str = _CANONICAL_REDUCTION,
    tp_group: dist.ProcessGroup | None = None,
) -> tuple[Tensor, ...]:
    """TP-invariant column-parallel linear projection."""
    if not weight_shards:
        raise ValueError("weight_shards must be non-empty.")
    inferred_tp = dist.get_world_size(tp_group) if tp_group is not None else len(weight_shards)
    eff_tp = inferred_tp if tp_size is None else int(tp_size)
    if tp_group is None and len(weight_shards) != eff_tp:
        raise ValueError(f"Expected {eff_tp} weight_shards, got {len(weight_shards)}.")
    owners = tuple(range(eff_tp)) if shard_owners is None else tuple(shard_owners)
    total_out = weight_shards[0].shape[0] * eff_tp
    validate_tp_shard_plan(
        TPShardPlan(
            tp_size=eff_tp,
            dim=total_out,
            num_global_tiles=num_global_tiles,
            shard_owners=owners,
            reduction_order=reduction_order,
        )
    )
    is_bf16 = x.dtype == torch.bfloat16
    return _Hy41TPColumnLinearFn.apply(
        x, int(num_global_tiles), eff_tp, is_bf16, tp_group, *weight_shards
    )


class _Hy41TPRowLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        num_global_k_tiles: int,
        tp_size: int,
        is_bf16: bool,
        tp_group: dist.ProcessGroup | None,
        x_dtype: torch.dtype,
        orig_prefix: tuple[int, ...],
        *packed_args: Tensor,
    ) -> Tensor:
        n_local = len(packed_args) // 2
        x_shards = packed_args[:n_local]
        w_shards = packed_args[n_local:]
        x_exec = [
            (
                x.reshape(-1, x.shape[-1]).bfloat16().contiguous()
                if is_bf16
                else x.reshape(-1, x.shape[-1]).float().contiguous()
            )
            for x in x_shards
        ]
        w_exec = [
            w.bfloat16().contiguous() if is_bf16 else w.float().contiguous() for w in w_shards
        ]
        w_t_exec = [w.t() for w in w_exec]
        local_k_tiles = num_global_k_tiles // tp_size
        with torch.amp.autocast(device_type=x_exec[0].device.type, enabled=False):
            y_f = _run_canonical_k_sum(
                x_exec,
                w_t_exec,
                local_k_tiles=local_k_tiles,
                is_bf16=is_bf16,
                tp_group=tp_group,
            )
        ctx.save_for_backward(*x_exec, *w_exec)
        ctx.n_local = n_local
        ctx.is_bf16 = is_bf16
        ctx.x_dtype = x_dtype
        ctx.x_shapes = tuple(x.shape for x in x_shards)
        ctx.w_dtypes = tuple(w.dtype for w in w_shards)
        ctx.orig_prefix = orig_prefix
        return y_f.to(x_dtype).reshape(*orig_prefix, w_exec[0].shape[0])

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        n_local = ctx.n_local
        x_exec = ctx.saved_tensors[:n_local]
        w_exec = ctx.saved_tensors[n_local:]
        g_2d = (
            grad_out.reshape(-1, grad_out.shape[-1]).bfloat16().contiguous()
            if ctx.is_bf16
            else grad_out.reshape(-1, grad_out.shape[-1]).float().contiguous()
        )
        dx_grads: list[Tensor | None] = []
        dw_grads: list[Tensor | None] = []
        with torch.amp.autocast(device_type=g_2d.device.type, enabled=False):
            for idx in range(n_local):
                if ctx.needs_input_grad[6 + idx]:
                    dx = (
                        hy41_ws2_bf16_gemm_triton(g_2d, w_exec[idx])
                        if ctx.is_bf16
                        else hy41_ws2_fp32_gemm_triton(g_2d, w_exec[idx])
                    )
                    dx_grads.append(dx.to(ctx.x_dtype).reshape(ctx.x_shapes[idx]))
                else:
                    dx_grads.append(None)
                if ctx.needs_input_grad[6 + n_local + idx]:
                    dw = (
                        hy41_ws2_bf16_gemm_triton(g_2d.t(), x_exec[idx])
                        if ctx.is_bf16
                        else hy41_ws2_fp32_gemm_triton(g_2d.t(), x_exec[idx])
                    )
                    dw_grads.append(dw.to(ctx.w_dtypes[idx]))
                else:
                    dw_grads.append(None)

        record_backward(
            "hy41_tp_row_linear",
            kernel_id=KERNEL_WS2_BF16_GEMM_ID if ctx.is_bf16 else KERNEL_WS2_FP32_GEMM_ID,
            impl="triton_hy41_ws2_tp_row_linear",
            family="triton",
        )
        return (None, None, None, None, None, None, *dx_grads, *dw_grads)


def hy41_tp_row_linear(
    x_shards: Sequence[Tensor],
    weight_shards: Sequence[Tensor],
    *,
    num_global_k_tiles: int = 8,
    tp_size: int | None = None,
    shard_owners: Sequence[int] | None = None,
    reduction_order: str = _CANONICAL_REDUCTION,
    tp_group: dist.ProcessGroup | None = None,
) -> Tensor:
    """TP-invariant row-parallel linear projection with canonical ascending K-tile reduction."""
    if not x_shards or len(x_shards) != len(weight_shards):
        raise ValueError("x_shards and weight_shards must be non-empty and same length.")
    inferred_tp = dist.get_world_size(tp_group) if tp_group is not None else len(x_shards)
    eff_tp = inferred_tp if tp_size is None else int(tp_size)
    if tp_group is None and len(x_shards) != eff_tp:
        raise ValueError(f"Expected {eff_tp} shards, got {len(x_shards)}.")
    owners = tuple(range(eff_tp)) if shard_owners is None else tuple(shard_owners)
    total_k = x_shards[0].shape[-1] * eff_tp
    validate_tp_shard_plan(
        TPShardPlan(
            tp_size=eff_tp,
            dim=total_k,
            num_global_tiles=num_global_k_tiles,
            shard_owners=owners,
            reduction_order=reduction_order,
        )
    )
    is_bf16 = x_shards[0].dtype == torch.bfloat16
    return _Hy41TPRowLinearFn.apply(
        int(num_global_k_tiles),
        eff_tp,
        is_bf16,
        tp_group,
        x_shards[0].dtype,
        tuple(x_shards[0].shape[:-1]),
        *x_shards,
        *weight_shards,
    )


def hy41_tp_multihead_out_proj(
    attn_out_shards: Sequence[Tensor],
    o_proj_shards: Sequence[Tensor],
    *,
    num_heads: int,
    head_dim: int = HY41_HEAD_DIM,
    num_global_k_tiles: int = 8,
    tp_size: int | None = None,
    shard_owners: Sequence[int] | None = None,
    reduction_order: str = _CANONICAL_REDUCTION,
    tp_group: dist.ProcessGroup | None = None,
) -> Tensor:
    """TP-invariant output projection for Hy4.1-flash 32H (Sparse) & 64H (SWA) heads."""
    inferred_tp = dist.get_world_size(tp_group) if tp_group is not None else len(attn_out_shards)
    eff_tp = inferred_tp if tp_size is None else int(tp_size)
    if num_heads not in (HY41_SPARSE_HEADS, HY41_SWA_HEADS):
        raise ValueError(
            f"[invalid_head_count] num_heads={num_heads} must be "
            f"{HY41_SPARSE_HEADS} (Sparse) or {HY41_SWA_HEADS} (SWA)."
        )
    if num_heads % eff_tp != 0:
        raise ValueError(
            f"[indivisible_heads] num_heads={num_heads} not divisible by tp_size={eff_tp}."
        )
    local_heads = num_heads // eff_tp
    flat_x = []
    for a in attn_out_shards:
        if a.shape[-2] != local_heads or a.shape[-1] != head_dim:
            raise ValueError(
                f"Expected attn shard ending in ({local_heads}, {head_dim}), got {tuple(a.shape)}."
            )
        flat_x.append(a.reshape(*a.shape[:-2], local_heads * head_dim))
    return hy41_tp_row_linear(
        flat_x,
        o_proj_shards,
        num_global_k_tiles=num_global_k_tiles,
        tp_size=eff_tp,
        shard_owners=shard_owners,
        reduction_order=reduction_order,
        tp_group=tp_group,
    )


@dataclass(frozen=True)
class SPSequenceMetadata:
    """Metadata required to scatter/gather sequences with exact ragged restoration."""

    logical_seq_len: int
    padded_seq_len: int
    shard_len: int
    sp_size: int
    shard_owners: tuple[int, ...]


def hy41_sp_scatter_sequence(
    x: Tensor,
    *,
    sp_size: int,
    pad_to_multiple: bool = True,
) -> tuple[list[Tensor], SPSequenceMetadata]:
    """Scatter ``[B, S, ...]`` along the sequence axis into ``sp_size`` equal shards."""
    if sp_size not in SUPPORTED_TP_SIZES:
        raise ValueError(f"[invalid_sp_size] sp_size={sp_size} must be in {SUPPORTED_TP_SIZES}.")
    if x.ndim < 2:
        raise ValueError(f"Expected x.ndim >= 2 [B, S, ...], got {tuple(x.shape)}.")
    seq_len = x.shape[1]
    if seq_len % sp_size != 0:
        if not pad_to_multiple:
            raise ValueError(
                f"[indivisible_seq_len] seq_len={seq_len} not divisible by sp_size={sp_size}."
            )
        padded_len = math.ceil(seq_len / sp_size) * sp_size
        pad_shape = (x.shape[0], padded_len - seq_len, *x.shape[2:])
        x_pad = torch.cat([x, torch.zeros(pad_shape, device=x.device, dtype=x.dtype)], dim=1)
    else:
        padded_len = seq_len
        x_pad = x
    shard_len = padded_len // sp_size
    shards = [x_pad[:, r * shard_len : (r + 1) * shard_len].contiguous() for r in range(sp_size)]
    meta = SPSequenceMetadata(
        logical_seq_len=seq_len,
        padded_seq_len=padded_len,
        shard_len=shard_len,
        sp_size=sp_size,
        shard_owners=tuple(range(sp_size)),
    )
    return shards, meta


def hy41_sp_gather_sequence(
    local_shard_or_shards: Tensor | Sequence[Tensor],
    meta: SPSequenceMetadata,
    *,
    sp_group: dist.ProcessGroup | None = None,
) -> Tensor:
    """Gather sequence shards in ascending rank order and trim padding exactly."""
    if meta.shard_owners != tuple(range(meta.sp_size)):
        raise ValueError(
            f"[wrong_shard_owner] SP shard_owners={meta.shard_owners} != "
            f"{tuple(range(meta.sp_size))}."
        )
    if isinstance(local_shard_or_shards, Tensor):
        parts = _all_gather_ordered(local_shard_or_shards, sp_group)
    else:
        parts = list(local_shard_or_shards)
    if len(parts) != meta.sp_size:
        raise ValueError(f"Expected {meta.sp_size} SP shards, got {len(parts)}.")
    joined = torch.cat(parts, dim=1)
    if joined.shape[1] != meta.padded_seq_len:
        raise ValueError(
            f"Joined seq_len {joined.shape[1]} != padded_seq_len {meta.padded_seq_len}."
        )
    return joined[:, : meta.logical_seq_len].contiguous()


def hy41_sp_block_forward(
    streams_4: Tensor,
    ihc_weights: Tensor,
    norm_weight: Tensor,
    proj_weight: Tensor,
    *,
    sp_size: int = 1,
    rank: int = 0,
    sp_group: dist.ProcessGroup | None = None,
    rms_norm_eps: float = HY41_RMS_NORM_EPS,
) -> Tensor:
    """Run SP-invariant 4-stream FP32 iHC collapse -> RMSNorm -> deterministic projection."""
    if streams_4.ndim != 4:
        raise ValueError(f"Expected streams_4 [B, S, 4, H], got {tuple(streams_4.shape)}.")
    shards, meta = hy41_sp_scatter_sequence(streams_4, sp_size=sp_size, pad_to_multiple=True)
    local_s = shards[rank] if sp_group is not None else None
    run_shards = [local_s] if local_s is not None else shards

    local_outs: list[Tensor] = []
    with torch.amp.autocast(device_type=streams_4.device.type, enabled=False):
        for sh in run_shards:
            bs, sl, hc, h_dim = sh.shape
            collapsed = hy41_ws2_ihc_collapse_fwd_triton(
                sh.reshape(bs * sl, hc, h_dim), ihc_weights
            )
            normed = rmsnorm_triton(collapsed, norm_weight.contiguous(), eps=float(rms_norm_eps))
            if proj_weight.dtype == torch.bfloat16:
                y = hy41_ws2_bf16_gemm_triton(normed.bfloat16(), proj_weight.t()).to(
                    streams_4.dtype
                )
            else:
                y = hy41_ws2_fp32_gemm_triton(normed.float(), proj_weight.float().t())
            local_outs.append(y.reshape(bs, sl, proj_weight.shape[0]))

    if sp_group is not None:
        return hy41_sp_gather_sequence(local_outs[0], meta, sp_group=sp_group)
    return hy41_sp_gather_sequence(local_outs, meta)


class _Hy41VocabLogpCanonicalFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        normed: Tensor,
        targets: Tensor,
        active_mask: Tensor,
        real_vocab_size: int,
        num_vocab_tiles: int,
        tp_size: int,
        tp_group: dist.ProcessGroup | None,
        *weight_shards: Tensor,
    ) -> tuple[Tensor, Tensor]:
        rows = normed.shape[0]
        device = normed.device
        local_tiles = num_vocab_tiles // tp_size
        rank = dist.get_rank(tp_group) if tp_group is not None else 0

        with torch.amp.autocast(device_type=device.type, enabled=False):
            normed_f = normed.float().contiguous()
            tile_max_parts: list[Tensor] = []
            tile_sum_parts: list[Tensor] = []
            vocab_starts: list[int] = []
            local_targets: list[Tensor] = []
            logit_shards: list[Tensor] = []
            selected_logit = torch.zeros((rows,), device=device, dtype=torch.float32)

            for idx, w_shard in enumerate(weight_shards):
                w_f = w_shard.float().contiguous()
                shard_idx = rank if tp_group is not None else idx
                local_v = w_f.shape[0]
                offset = shard_idx * local_v
                shard_logits = hy41_ws2_fp32_gemm_triton(normed_f, w_f.t())
                logit_shards.append(shard_logits)
                t_max, t_sum = triton_vocab_tile_stats(
                    shard_logits, offset, real_vocab_size, local_tiles
                )
                tile_max_parts.append(t_max)
                tile_sum_parts.append(t_sum)
                vocab_starts.append(offset)

                owned = active_mask & (targets >= offset) & (targets < offset + local_v)
                owned = owned & (targets < real_vocab_size)
                loc_t = torch.where(owned, targets - offset, torch.full_like(targets, -1))
                local_targets.append(loc_t.contiguous())
                if owned.any():
                    safe_col = loc_t.clamp(min=0).unsqueeze(1)
                    gathered = shard_logits.gather(1, safe_col).squeeze(1)
                    selected_logit = torch.where(owned, gathered, selected_logit)

            if tp_group is not None:
                all_max = torch.cat(_all_gather_ordered(tile_max_parts[0], tp_group), dim=1)
                all_sum = torch.cat(_all_gather_ordered(tile_sum_parts[0], tp_group), dim=1)
                sel_parts = _all_gather_ordered(selected_logit, tp_group)
                selected_logit = hy41_ws2_canonical_tile_sum_triton(torch.stack(sel_parts, dim=0))
            else:
                all_max = torch.cat(tile_max_parts, dim=1)
                all_sum = torch.cat(tile_sum_parts, dim=1)

            lse = hy41_ws2_merge_tile_lse_triton(all_max, all_sum)
            selected_logp = torch.where(active_mask, selected_logit - lse, torch.zeros_like(lse))

        ctx.save_for_backward(
            normed_f, lse, active_mask, *local_targets, *logit_shards, *weight_shards
        )
        ctx.n_local = len(weight_shards)
        ctx.local_tiles = local_tiles
        ctx.tp_size = tp_size
        ctx.tp_group = tp_group
        ctx.vocab_starts = tuple(vocab_starts)
        ctx.real_vocab_size = real_vocab_size
        ctx.normed_dtype = normed.dtype
        return selected_logp, lse

    @staticmethod
    def backward(ctx, grad_logp: Tensor, grad_lse: Tensor):
        saved = ctx.saved_tensors
        n_local = ctx.n_local
        local_tiles = ctx.local_tiles
        tp_size = ctx.tp_size
        tp_group = ctx.tp_group
        normed_f = saved[0]
        lse = saved[1]
        active_mask = saved[2]
        local_targets = saved[3 : 3 + n_local]
        logit_shards = saved[3 + n_local : 3 + 2 * n_local]
        weight_shards = saved[3 + 2 * n_local :]
        rows, hidden_dim = normed_f.shape
        device = normed_f.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            coef_logp = (
                torch.zeros((rows,), device=device, dtype=torch.float32)
                if grad_logp is None
                else torch.where(
                    active_mask, grad_logp.float(), torch.zeros((rows,), device=device)
                )
            )
            has_lse_grad = grad_lse is not None
            coef_lse = (
                grad_lse.float().contiguous()
                if has_lse_grad
                else torch.zeros((rows,), device=device, dtype=torch.float32)
            )
            g_logits_list: list[Tensor] = []
            dw_grads: list[Tensor | None] = []
            for idx in range(n_local):
                g_logits = triton_vocab_logp_backward(
                    logit_shards[idx],
                    lse,
                    coef_logp,
                    coef_lse,
                    local_targets[idx],
                    ctx.vocab_starts[idx],
                    ctx.real_vocab_size,
                    has_lse_grad,
                )
                g_logits_list.append(g_logits)
                if ctx.needs_input_grad[7 + idx]:
                    dw_grads.append(
                        hy41_ws2_fp32_gemm_triton(g_logits.t(), normed_f).to(
                            weight_shards[idx].dtype
                        )
                    )
                else:
                    dw_grads.append(None)

            dh_out = None
            if ctx.needs_input_grad[0]:
                total_tiles = tp_size * local_tiles
                bytes_per_row = total_tiles * hidden_dim * 4
                chunk_rows = (
                    rows
                    if rows * bytes_per_row <= _MAX_PARTIAL_BYTES
                    else max(1, _MAX_PARTIAL_BYTES // bytes_per_row)
                )
                dh_acc = torch.empty((rows, hidden_dim), device=device, dtype=torch.float32)
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(rows, r0 + chunk_rows)
                    dh_acc[r0:r1] = _run_canonical_k_sum(
                        [g[r0:r1] for g in g_logits_list],
                        [w.float() for w in weight_shards],
                        local_k_tiles=local_tiles,
                        is_bf16=False,
                        tp_group=tp_group,
                    )
                dh_out = dh_acc.to(ctx.normed_dtype)

        return (dh_out, None, None, None, None, None, None, *dw_grads)


def hy41_tp_ihc_latent_fp32_logp(
    streams_4: Tensor,
    ihc_weights: Tensor,
    latent_down_shards: Sequence[Tensor],
    latent_up_shards: Sequence[Tensor],
    final_norm_weight: Tensor,
    lm_head_shards: Sequence[Tensor],
    targets: Tensor,
    active_mask: Tensor,
    *,
    real_vocab_size: int = HY41_VOCAB_SIZE,
    num_vocab_tiles: int = HY41_DEFAULT_VOCAB_TILES,
    num_latent_tiles: int = 8,
    rms_norm_eps: float = HY41_RMS_NORM_EPS,
    enable_lm_head_fp32: bool = True,
    tp_size: int | None = None,
    shard_owners: Sequence[int] | None = None,
    reduction_order: str = _CANONICAL_REDUCTION,
    tp_group: dist.ProcessGroup | None = None,
) -> tuple[Tensor, Tensor]:
    """Slice ``29c``: 4-stream FP32 iHC -> TP latent proj -> RMSNorm -> FP32 vocab logprob."""
    if not enable_lm_head_fp32:
        raise ValueError("Hy4.1-flash requires enable_lm_head_fp32=True.")
    inferred_tp = dist.get_world_size(tp_group) if tp_group is not None else len(lm_head_shards)
    eff_tp = inferred_tp if tp_size is None else int(tp_size)
    owners = tuple(range(eff_tp)) if shard_owners is None else tuple(shard_owners)
    for w in lm_head_shards:
        if w.dtype != torch.float32:
            raise TypeError(f"lm_head weight shard must be float32, got {w.dtype}.")
    total_vocab = lm_head_shards[0].shape[0] * eff_tp
    validate_tp_shard_plan(
        TPShardPlan(
            tp_size=eff_tp,
            dim=total_vocab,
            num_global_tiles=num_vocab_tiles,
            shard_owners=owners,
            reduction_order=reduction_order,
        )
    )
    if total_vocab < real_vocab_size:
        raise ValueError(f"total_vocab={total_vocab} < real_vocab_size={real_vocab_size}.")

    with torch.amp.autocast(device_type=streams_4.device.type, enabled=False):
        collapsed = hy41_ws2_ihc_collapse_fwd_triton(
            streams_4.reshape(-1, streams_4.shape[-2], streams_4.shape[-1]),
            ihc_weights,
        )
        # TP column -> row latent projection (3072 -> 1536 -> 3072).
        lat_shards = hy41_tp_column_linear(
            collapsed,
            latent_down_shards,
            num_global_tiles=num_latent_tiles,
            tp_size=eff_tp,
            shard_owners=owners,
            reduction_order=reduction_order,
            tp_group=tp_group,
        )
        hidden = hy41_tp_row_linear(
            lat_shards,
            latent_up_shards,
            num_global_k_tiles=num_latent_tiles,
            tp_size=eff_tp,
            shard_owners=owners,
            reduction_order=reduction_order,
            tp_group=tp_group,
        )
        normed = rmsnorm_triton(hidden, final_norm_weight.contiguous(), eps=float(rms_norm_eps))

    mask_b = active_mask.bool().contiguous()
    tgt_l = targets.to(torch.long).contiguous()
    return _Hy41VocabLogpCanonicalFn.apply(
        normed,
        tgt_l,
        mask_b,
        int(real_vocab_size),
        int(num_vocab_tiles),
        eff_tp,
        tp_group,
        *lm_head_shards,
    )


__all__ = [
    "CONTRACT",
    "HY41_DEFAULT_VOCAB_TILES",
    "HY41_HEAD_DIM",
    "HY41_HIDDEN_SIZE",
    "HY41_LATENT_DIM",
    "HY41_RMS_NORM_EPS",
    "HY41_SPARSE_HEADS",
    "HY41_SWA_HEADS",
    "HY41_VOCAB_SIZE",
    "SUPPORTED_TP_SIZES",
    "SPSequenceMetadata",
    "TPShardPlan",
    "hy41_sp_block_forward",
    "hy41_sp_gather_sequence",
    "hy41_sp_scatter_sequence",
    "hy41_tp_column_linear",
    "hy41_tp_ihc_latent_fp32_logp",
    "hy41_tp_multihead_out_proj",
    "hy41_tp_row_linear",
    "validate_tp_shard_plan",
]
