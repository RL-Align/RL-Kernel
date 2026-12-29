# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview per-head sigmoid MoE router on Triton (RFC #1114 row 14).

This is the shared CUDA/ROCm Triton implementation of the router math:

* FP32 fixed sigmoid (libdevice ``expf`` and IEEE ``div_rn``), matching the
  golden bit-for-bit on CUDA;
* top-6 by ``sigmoid(logits) + correction_bias`` with the declared tie rule
  (higher key first, equal keys pick the smaller expert id);
* unbiased selected scores, L1-normalized over the six slots (``norm_eps``),
  then scaled by ``route_scale`` (4.9);
* selected-weight backward ``dL/dlogits``, zero everywhere except the six
  selected experts.

The stable integer route plan (row 14) is implemented as a stable Triton radix
sort (4-bit digits) into CSR form; it is designed to share one implementation
between CUDA and ROCm.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from rl_engine.kernels.ops.pytorch.router.magi2_moe_router import (
    DEFAULT_NORM_EPS,
    DEFAULT_ROUTE_SCALE,
    TOP_K,
    Magi2RoutePlan,
    route_ids_to_int32,
    validate_route_ids,
)

_MAX_BLOCK_E = 4096


@triton.jit
def _magi2_sigmoid_fixed(x):
    e = libdevice.exp(-x)
    return tl.div_rn(1.0, 1.0 + e)


@triton.jit
def _pick_max(keys, offs, neg_inf):
    # tie_break_left chooses the smallest expert id on equal keys.
    selected = tl.argmax(keys, axis=0, tie_break_left=True)
    keys = tl.where(offs == selected, neg_inf, keys)
    return keys, selected


@triton.jit
def _route_topk_kernel(
    logits_ptr,
    bias_ptr,
    weights_ptr,
    ids_ptr,
    seq_len,
    experts: tl.constexpr,
    top_k: tl.constexpr,
    route_scale: tl.constexpr,
    norm_eps: tl.constexpr,
    route_norm: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid
    head = row // seq_len
    offs = tl.arange(0, BLOCK_E)
    mask = offs < experts
    x = tl.load(logits_ptr + row * experts + offs, mask=mask, other=0.0)
    b = tl.load(bias_ptr + head * experts + offs, mask=mask, other=0.0)
    scores = _magi2_sigmoid_fixed(x)
    keys = tl.where(mask, scores + b, -float("inf"))
    neg_inf = tl.full([BLOCK_E], -float("inf"), tl.float32)

    keys, i0 = _pick_max(keys, offs, neg_inf)
    keys, i1 = _pick_max(keys, offs, neg_inf)
    keys, i2 = _pick_max(keys, offs, neg_inf)
    keys, i3 = _pick_max(keys, offs, neg_inf)
    keys, i4 = _pick_max(keys, offs, neg_inf)
    keys, i5 = _pick_max(keys, offs, neg_inf)

    k = tl.arange(0, 8)
    valid_k = k < top_k
    ids_vec = tl.where(
        k == 0,
        i0,
        tl.where(
            k == 1,
            i1,
            tl.where(k == 2, i2, tl.where(k == 3, i3, tl.where(k == 4, i4, i5))),
        ),
    )
    safe_ids = tl.where(valid_k, ids_vec, 0).to(tl.int32)
    selected_scores = tl.gather(scores, safe_ids, axis=0)

    s0 = tl.sum(tl.where(k == 0, selected_scores, 0.0), axis=0)
    s1 = tl.sum(tl.where(k == 1, selected_scores, 0.0), axis=0)
    s2 = tl.sum(tl.where(k == 2, selected_scores, 0.0), axis=0)
    s3 = tl.sum(tl.where(k == 3, selected_scores, 0.0), axis=0)
    s4 = tl.sum(tl.where(k == 4, selected_scores, 0.0), axis=0)
    s5 = tl.sum(tl.where(k == 5, selected_scores, 0.0), axis=0)
    total = ((s0 + s4) + s2) + ((s1 + s5) + s3)
    denom = tl.where(total >= norm_eps, total, norm_eps)
    if route_norm:
        probs = tl.div_rn(selected_scores, denom)
    else:
        probs = selected_scores
    weights = probs * route_scale

    out_base = row * top_k
    tl.store(weights_ptr + out_base + k, weights, mask=valid_k)
    tl.store(ids_ptr + out_base + k, ids_vec.to(tl.int32), mask=valid_k)


@triton.jit
def _route_backward_logits_kernel(
    logits_ptr,
    ids_ptr,
    d_weights_ptr,
    d_logits_ptr,
    seq_len,
    experts: tl.constexpr,
    top_k: tl.constexpr,
    route_scale: tl.constexpr,
    norm_eps: tl.constexpr,
    route_norm: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid
    offs = tl.arange(0, BLOCK_E)
    valid_e = offs < experts
    k = tl.arange(0, 8)
    valid_k = k < top_k
    ids6 = tl.load(ids_ptr + row * top_k + k, mask=valid_k, other=0)
    d_weights = tl.load(d_weights_ptr + row * top_k + k, mask=valid_k, other=0.0)
    safe_ids = tl.where(valid_k, ids6, 0).to(tl.int32)
    selected_logits = tl.load(logits_ptr + row * experts + safe_ids, mask=valid_k, other=0.0)
    scores = tl.where(valid_k, _magi2_sigmoid_fixed(selected_logits), 0.0)
    d_out = tl.mul(d_weights, route_scale)

    s0 = tl.sum(tl.where(k == 0, scores, 0.0), axis=0)
    s1 = tl.sum(tl.where(k == 1, scores, 0.0), axis=0)
    s2 = tl.sum(tl.where(k == 2, scores, 0.0), axis=0)
    s3 = tl.sum(tl.where(k == 3, scores, 0.0), axis=0)
    s4 = tl.sum(tl.where(k == 4, scores, 0.0), axis=0)
    s5 = tl.sum(tl.where(k == 5, scores, 0.0), axis=0)
    total = ((s0 + s4) + s2) + ((s1 + s5) + s3)
    denom = tl.where(total >= norm_eps, total, norm_eps)

    if route_norm:
        probs = tl.div_rn(scores, denom)
        prod = tl.mul(d_out, probs)
        p0 = tl.sum(tl.where(k == 0, prod, 0.0), axis=0)
        p1 = tl.sum(tl.where(k == 1, prod, 0.0), axis=0)
        p2 = tl.sum(tl.where(k == 2, prod, 0.0), axis=0)
        p3 = tl.sum(tl.where(k == 3, prod, 0.0), axis=0)
        p4 = tl.sum(tl.where(k == 4, prod, 0.0), axis=0)
        p5 = tl.sum(tl.where(k == 5, prod, 0.0), axis=0)
        dot = ((p0 + p4) + p2) + ((p1 + p5) + p3)
        dv = tl.where(
            total >= norm_eps,
            tl.div_rn(d_out - dot, denom),
            tl.div_rn(d_out, denom),
        )
    else:
        dv = d_out
    ds = tl.mul(scores, 1.0 - scores)
    dz = tl.mul(dv, ds)

    grad = tl.zeros([BLOCK_E], tl.float32)
    for r in tl.static_range(top_k):
        idr = tl.sum(tl.where(k == r, ids6, 0), axis=0)
        dzr = tl.sum(tl.where(k == r, dz, 0.0), axis=0)
        grad = tl.where(offs == idr, dzr, grad)
    tl.store(d_logits_ptr + row * experts + offs, grad, mask=valid_e)


def _validate_route_inputs(
    logits: Tensor,
    bias: Tensor,
    *,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float,
) -> tuple[int, int, int]:
    if not isinstance(logits, Tensor) or not isinstance(bias, Tensor):
        raise TypeError("logits and bias must be torch.Tensor")
    if logits.dtype != torch.float32:
        raise TypeError(f"logits must be float32, got {logits.dtype}")
    if logits.dim() != 3:
        raise TypeError(f"logits must be [H, S, E], got shape {tuple(logits.shape)}")
    heads, seq_len, experts = logits.shape
    if bias.dtype != torch.float32:
        raise TypeError(f"bias must be float32, got {bias.dtype}")
    if bias.shape != (heads, experts):
        raise ValueError(f"bias must have shape ({heads}, {experts}), got {tuple(bias.shape)}")
    if bias.device != logits.device:
        raise ValueError("bias and logits must be on the same device")
    if not logits.is_cuda:
        raise ValueError("Triton MAGI-2 router requires GPU tensors")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k != TOP_K:
        raise ValueError(f"top_k must be {TOP_K}, got {top_k!r}")
    if experts < TOP_K:
        raise ValueError(f"num_experts ({experts}) must be at least top_k ({TOP_K})")
    if experts > _MAX_BLOCK_E:
        raise ValueError(f"num_experts ({experts}) exceeds Triton block limit {_MAX_BLOCK_E}")
    if (
        isinstance(route_scale, bool)
        or not isinstance(route_scale, (int, float))
        or not math.isfinite(float(route_scale))
    ):
        raise ValueError(f"route_scale must be a finite number, got {route_scale!r}")
    if not isinstance(route_norm, bool):
        raise TypeError("route_norm must be a bool")
    if (
        isinstance(norm_eps, bool)
        or not isinstance(norm_eps, (int, float))
        or not math.isfinite(float(norm_eps))
        or float(norm_eps) <= 0.0
    ):
        raise ValueError(f"norm_eps must be finite and positive, got {norm_eps!r}")
    return heads, seq_len, experts


def _route_topk_triton_impl(
    logits: Tensor,
    bias: Tensor,
    *,
    top_k: int = TOP_K,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    route_norm: bool = True,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    heads, seq_len, experts = _validate_route_inputs(
        logits,
        bias,
        top_k=top_k,
        route_scale=route_scale,
        route_norm=route_norm,
        norm_eps=norm_eps,
    )
    logits_c = logits.contiguous()
    bias_c = bias.contiguous()
    weights = torch.empty((heads, seq_len, TOP_K), device=logits_c.device, dtype=torch.float32)
    ids = torch.empty((heads, seq_len, TOP_K), device=logits_c.device, dtype=torch.int32)
    rows = heads * seq_len
    if rows == 0:
        return weights, ids
    if rows * experts >= (1 << 31):
        raise ValueError("Triton MAGI-2 router element count exceeds int32 indexing")
    block_e = max(8, triton.next_power_of_2(experts))
    _route_topk_kernel[(rows,)](
        logits_c,
        bias_c,
        weights,
        ids,
        seq_len,
        experts=experts,
        top_k=TOP_K,
        route_scale=float(route_scale),
        norm_eps=float(norm_eps),
        route_norm=route_norm,
        BLOCK_E=block_e,
        num_warps=1,
    )
    return weights, ids


class _Magi2RouteTopkTritonFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, bias, top_k, route_scale, route_norm, norm_eps):
        weights, ids = _route_topk_triton_impl(
            logits,
            bias,
            top_k=top_k,
            route_scale=route_scale,
            route_norm=route_norm,
            norm_eps=norm_eps,
        )
        ctx.route_scale = route_scale
        ctx.route_norm = route_norm
        ctx.norm_eps = norm_eps
        ctx.save_for_backward(logits, ids)
        ctx.mark_non_differentiable(ids)
        return weights, ids

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weights, grad_ids):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return (None, None, None, None, None, None)
        logits, ids = ctx.saved_tensors
        d_logits = route_backward_logits_triton(
            logits,
            ids,
            grad_weights.contiguous(),
            route_scale=ctx.route_scale,
            route_norm=ctx.route_norm,
            norm_eps=ctx.norm_eps,
            validate_ids=False,
        )
        return (d_logits, None, None, None, None, None)


def route_topk_triton(
    logits: Tensor,
    bias: Tensor,
    *,
    top_k: int = TOP_K,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    route_norm: bool = True,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Return ``(weights FP32 [H, S, 6], ids int32 [H, S, 6])`` on Triton.

    Supports autograd through ``logits`` with the same fixed-selection backward
    as the golden router; ``ids`` are non-differentiable.
    """
    return _Magi2RouteTopkTritonFunction.apply(
        logits, bias, top_k, route_scale, route_norm, norm_eps
    )


def route_backward_logits_triton(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    *,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    route_norm: bool = True,
    norm_eps: float = DEFAULT_NORM_EPS,
    validate_ids: bool = True,
) -> Tensor:
    """Return selected-weight gradient ``dL/dlogits`` FP32 ``[H, S, E]`` on Triton.

    ``ids`` is an ``[H, S, 6]`` integer tensor produced by ``route_topk_triton``;
    each row's six values must be distinct and in ``[0, num_experts)``.
    ``validate_ids=True`` checks the ``ids`` value/uniqueness contract.
    ``validate_ids=False`` is a fast path only for ``ids`` produced by the same
    forward pass; non-int32 ids are still validated before narrowing.
    """
    if not isinstance(logits, Tensor) or logits.dtype != torch.float32 or logits.dim() != 3:
        raise TypeError("logits must be float32 [H, S, E]")
    heads, seq_len, experts = logits.shape
    if not logits.is_cuda:
        raise ValueError("Triton MAGI-2 router backward requires GPU tensors")
    if experts < TOP_K or experts > _MAX_BLOCK_E:
        raise ValueError(f"num_experts ({experts}) must be in [{TOP_K}, {_MAX_BLOCK_E}]")
    if not isinstance(ids, Tensor) or ids.dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError("ids must be an integer tensor")
    if ids.shape != (heads, seq_len, TOP_K):
        raise ValueError(f"ids must have shape ({heads}, {seq_len}, {TOP_K})")
    if ids.device != logits.device:
        raise ValueError("ids and logits must be on the same device")
    if not isinstance(d_weights, Tensor) or d_weights.dtype != torch.float32:
        raise TypeError("d_weights must be float32 [H, S, 6]")
    if d_weights.shape != (heads, seq_len, TOP_K):
        raise ValueError(f"d_weights must have shape ({heads}, {seq_len}, {TOP_K})")
    if d_weights.device != logits.device:
        raise ValueError("d_weights and logits must be on the same device")
    if not isinstance(route_norm, bool):
        raise TypeError("route_norm must be a bool")
    if (
        isinstance(route_scale, bool)
        or not isinstance(route_scale, (int, float))
        or not math.isfinite(float(route_scale))
    ):
        raise ValueError(f"route_scale must be a finite number, got {route_scale!r}")
    if (
        isinstance(norm_eps, bool)
        or not isinstance(norm_eps, (int, float))
        or not math.isfinite(float(norm_eps))
        or float(norm_eps) <= 0.0
    ):
        raise ValueError(f"norm_eps must be finite and positive, got {norm_eps!r}")
    if not isinstance(validate_ids, bool):
        raise TypeError("validate_ids must be a bool")
    if validate_ids or ids.dtype != torch.int32:
        validate_route_ids(ids, experts)

    logits_c = logits.contiguous()
    ids_c = ids.to(torch.int32).contiguous()
    d_weights_c = d_weights.contiguous()
    d_logits = torch.empty_like(logits_c)
    rows = heads * seq_len
    if rows == 0:
        return d_logits
    if rows * experts >= (1 << 31):
        raise ValueError("Triton MAGI-2 router element count exceeds int32 indexing")
    block_e = max(8, triton.next_power_of_2(experts))
    _route_backward_logits_kernel[(rows,)](
        logits_c,
        ids_c,
        d_weights_c,
        d_logits,
        seq_len,
        experts=experts,
        top_k=TOP_K,
        route_scale=float(route_scale),
        norm_eps=float(norm_eps),
        route_norm=route_norm,
        BLOCK_E=block_e,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return d_logits


@triton.jit
def _plan_build_keys_kernel(
    ids_ptr,
    keys_ptr,
    values_ptr,
    pairs,
    seq_len,
    experts: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < pairs
    local = tl.load(ids_ptr + idx, mask=mask, other=0)
    head = (idx // top_k) // seq_len
    tl.store(keys_ptr + idx, head * experts + local, mask=mask)
    tl.store(values_ptr + idx, idx, mask=mask)


@triton.jit
def _plan_rank_counts_kernel(
    keys_ptr,
    ranks_ptr,
    counts_ptr,
    pairs,
    shift,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * CHUNK
    bins = tl.arange(0, 16)
    counts = tl.zeros([16], tl.int32)
    for i in range(CHUNK):
        idx = base + i
        if idx < pairs:
            key = tl.load(keys_ptr + idx)
            digit = (key >> shift) & 15
            rank = tl.sum(tl.where(bins == digit, counts, 0), axis=0)
            tl.store(ranks_ptr + idx, rank)
            counts = tl.where(bins == digit, counts + 1, counts)
    tl.store(counts_ptr + pid * 16 + bins, counts)


@triton.jit
def _plan_prefix_counts_kernel(
    counts_ptr,
    totals_ptr,
    chunks,
    BLOCK_C: tl.constexpr,
):
    digit = tl.program_id(0)
    c = tl.arange(0, BLOCK_C)
    mask = c < chunks
    values = tl.load(counts_ptr + c * 16 + digit, mask=mask, other=0)
    inclusive = tl.cumsum(values, axis=0)
    tl.store(counts_ptr + c * 16 + digit, inclusive - values, mask=mask)
    tl.store(totals_ptr + digit, tl.sum(values, axis=0))


@triton.jit
def _plan_digit_offsets_kernel(totals_ptr, offsets_ptr):
    bins = tl.arange(0, 16)
    values = tl.load(totals_ptr + bins)
    tl.store(offsets_ptr + bins, tl.cumsum(values, axis=0) - values)


@triton.jit
def _plan_scatter_kernel(
    keys_in_ptr,
    values_in_ptr,
    ranks_ptr,
    counts_ptr,
    digit_offsets_ptr,
    keys_out_ptr,
    values_out_ptr,
    pairs,
    shift,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * CHUNK + tl.arange(0, CHUNK)
    mask = offs < pairs
    key = tl.load(keys_in_ptr + offs, mask=mask, other=0)
    value = tl.load(values_in_ptr + offs, mask=mask, other=0)
    rank = tl.load(ranks_ptr + offs, mask=mask, other=0)
    digit = (key >> shift) & 15
    local_base = tl.load(counts_ptr + pid * 16 + digit, mask=mask, other=0)
    digit_base = tl.load(digit_offsets_ptr + digit, mask=mask, other=0)
    pos = digit_base + local_base + rank
    tl.store(keys_out_ptr + pos, key, mask=mask)
    tl.store(values_out_ptr + pos, value, mask=mask)


@triton.jit
def _plan_offsets_kernel(keys_sorted_ptr, total_experts, pairs, offsets_ptr):
    expert = tl.program_id(0)
    lo = tl.zeros([], tl.int32)
    hi = tl.full([], pairs, tl.int32)
    expert_i32 = tl.full([], expert, tl.int32)
    for _ in range(32):
        active = lo < hi
        mid = lo + (hi - lo) // 2
        value = tl.load(keys_sorted_ptr + mid, mask=active, other=2147483647)
        go_right = active & (value < expert_i32)
        go_left = active & (value >= expert_i32)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_left, mid, hi)
    offset = tl.where(expert_i32 == total_experts, pairs, lo).to(tl.int64)
    tl.store(offsets_ptr + expert, offset)


@triton.jit
def _plan_finish_kernel(
    perm_ptr,
    weights_ptr,
    gather_ids_ptr,
    probs_ptr,
    perm64_ptr,
    inv_ptr,
    pairs,
    seq_len,
    top_k: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    mask = pos < pairs
    pair = tl.load(perm_ptr + pos, mask=mask, other=0)
    token = (pair // top_k) % seq_len
    tl.store(gather_ids_ptr + pos, token.to(tl.int32), mask=mask)
    weight = tl.load(weights_ptr + pair, mask=mask, other=0.0)
    tl.store(probs_ptr + pos, weight, mask=mask)
    tl.store(perm64_ptr + pos, pair.to(tl.int64), mask=mask)
    tl.store(inv_ptr + pair, pos.to(tl.int64), mask=mask)


def build_route_plan_triton(
    ids: Tensor,
    weights: Tensor,
    num_experts: int,
) -> Magi2RoutePlan:
    """Build the stable global route plan on Triton (cross-platform CUDA/ROCm).

    ``ids`` is an ``[H, S, 6]`` integer tensor produced by ``route_topk_triton``;
    each row's six values must be distinct and in ``[0, num_experts)``.
    Non-int32 ids are validated before narrowing; int32 ids stay host-sync-free.
    """
    if not isinstance(ids, Tensor) or ids.dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError("ids must be an integer tensor")
    if not isinstance(weights, Tensor) or weights.dtype != torch.float32:
        raise TypeError("weights must be float32")
    if ids.dim() != 3 or ids.shape[-1] != TOP_K:
        raise TypeError(f"ids must be [H, S, {TOP_K}]")
    heads, seq_len, _ = ids.shape
    if weights.shape != (heads, seq_len, TOP_K):
        raise ValueError(f"weights must have shape ({heads}, {seq_len}, {TOP_K})")
    if weights.device != ids.device:
        raise ValueError("weights and ids must be on the same device")
    if not ids.is_cuda:
        raise ValueError("Triton MAGI-2 route plan requires GPU tensors")
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < TOP_K:
        raise ValueError(f"num_experts must be an integer >= {TOP_K}, got {num_experts!r}")
    if heads * num_experts >= (1 << 31):
        raise ValueError("Triton MAGI-2 route plan expert table exceeds int32 indexing")
    pairs = heads * seq_len * TOP_K
    if pairs >= (1 << 31):
        raise ValueError("Triton MAGI-2 route plan pair count exceeds int32 indexing")
    if pairs > 8192 * 4096:
        raise ValueError(
            "Triton MAGI-2 route plan pair count exceeds the 8192-chunk radix limit "
            f"({8192 * 4096}); got {pairs}"
        )

    device = ids.device
    total_experts = heads * num_experts
    gather_ids = torch.empty(pairs, dtype=torch.int32, device=device)
    probs_sorted = torch.empty(pairs, dtype=torch.float32, device=device)
    offsets = torch.zeros(total_experts + 1, dtype=torch.int64, device=device)
    perm64 = torch.empty(pairs, dtype=torch.int64, device=device)
    inv = torch.empty(pairs, dtype=torch.int64, device=device)
    if pairs == 0:
        return Magi2RoutePlan(
            gather_ids=gather_ids,
            probs_sorted=probs_sorted,
            expert_offsets=offsets,
            perm=perm64,
            inv=inv,
            num_heads=heads,
            seq_len=seq_len,
            num_experts=num_experts,
        )

    ids_c = route_ids_to_int32(ids, num_experts)
    weights_c = weights.contiguous()
    keys = torch.empty(pairs, dtype=torch.int32, device=device)
    values = torch.empty(pairs, dtype=torch.int32, device=device)
    _plan_build_keys_kernel[(triton.cdiv(pairs, 1024),)](
        ids_c,
        keys,
        values,
        pairs,
        seq_len,
        experts=num_experts,
        top_k=TOP_K,
        BLOCK=1024,
    )

    nbits = max(1, (total_experts - 1).bit_length())
    chunk = max(128, min(4096, triton.next_power_of_2(triton.cdiv(pairs, 8192))))
    ranks = torch.empty(pairs, dtype=torch.int32, device=device)
    keys_b = torch.empty_like(keys)
    values_b = torch.empty_like(values)
    cur_keys, cur_values = keys, values
    nxt_keys, nxt_values = keys_b, values_b
    for shift in range(0, nbits, 4):
        chunks = triton.cdiv(pairs, chunk)
        counts = torch.empty((chunks, 16), dtype=torch.int32, device=device)
        totals = torch.empty(16, dtype=torch.int32, device=device)
        digit_offsets = torch.empty(16, dtype=torch.int32, device=device)
        _plan_rank_counts_kernel[(chunks,)](cur_keys, ranks, counts, pairs, shift, CHUNK=chunk)
        _plan_prefix_counts_kernel[(16,)](
            counts,
            totals,
            chunks,
            BLOCK_C=max(16, triton.next_power_of_2(chunks)),
        )
        _plan_digit_offsets_kernel[(1,)](totals, digit_offsets)
        _plan_scatter_kernel[(chunks,)](
            cur_keys,
            cur_values,
            ranks,
            counts,
            digit_offsets,
            nxt_keys,
            nxt_values,
            pairs,
            shift,
            CHUNK=chunk,
        )
        cur_keys, nxt_keys = nxt_keys, cur_keys
        cur_values, nxt_values = nxt_values, cur_values

    _plan_offsets_kernel[(total_experts + 1,)](cur_keys, total_experts, pairs, offsets)
    _plan_finish_kernel[(triton.cdiv(pairs, 1024),)](
        cur_values,
        weights_c,
        gather_ids,
        probs_sorted,
        perm64,
        inv,
        pairs,
        seq_len,
        top_k=TOP_K,
        BLOCK=1024,
    )
    return Magi2RoutePlan(
        gather_ids=gather_ids,
        probs_sorted=probs_sorted,
        expert_offsets=offsets,
        perm=perm64,
        inv=inv,
        num_heads=heads,
        seq_len=seq_len,
        num_experts=num_experts,
    )


__all__ = [
    "build_route_plan_triton",
    "route_backward_logits_triton",
    "route_topk_triton",
]
