# SPDX-License-Identifier: Apache-2.0
"""Stable descending top-k of the router's biased scores in one launch.

The strict router orders experts with ``torch.argsort(choice, descending=True, stable=True)``
and keeps the first ``top_k``: ties keep the lower expert id. For a decode batch that is a
full 128-way radix sort per row on a single block, plus a merge sort, about 25 microseconds
each and two launches per visit. The same ids come from ``top_k`` rounds of "largest
remaining value, lowest index among equals" over the row: one program per row, no
cross-row work, no reduction over rows, so the answer for a row never depends on the batch.

NaN scores: ``torch.sort`` ranks NaN above every number; here a NaN counts as ``+inf``
(they differ only when a row holds both a NaN and a ``+inf``, which the router cannot
produce: sigmoid plus a finite bias).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import ELEMENTWISE_OPTS


@triton.jit
def _topk_kernel(
    X,
    IDS,
    E: tl.constexpr,
    EP: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, EP)
    valid = e < E
    v = tl.load(X + row * E + e, mask=valid, other=float("-inf"))
    v = tl.where(v != v, float("inf"), v)
    taken = ~valid
    for r in tl.static_range(K):
        masked = tl.where(taken, float("-inf"), v)
        best = tl.max(masked, axis=0)
        cand = (~taken) & (masked == best)
        idx = tl.min(tl.where(cand, e, EP), axis=0)
        tl.store(IDS + row * K + r, idx.to(tl.int64))
        taken = taken | (e == idx)


def stable_topk_descending(choice: torch.Tensor, k: int) -> torch.Tensor:
    """Ids ``[N, k]`` (int64) of the ``k`` largest entries of each row of ``choice [N, E]``
    (FP32), equal values ordered by ascending index: the first ``k`` columns of
    ``torch.argsort(choice, dim=-1, descending=True, stable=True)``."""
    if choice.ndim != 2 or choice.dtype != torch.float32 or not choice.is_cuda:
        raise ValueError("choice must be a CUDA FP32 [N, E] tensor")
    n, experts = choice.shape
    if not 0 < k <= experts:
        raise ValueError("top_k must be in [1, E]")
    choice = choice.contiguous()
    ids = torch.empty((n, k), device=choice.device, dtype=torch.int64)
    if n:
        _topk_kernel[(n,)](
            choice, ids, E=experts, EP=triton.next_power_of_2(experts), K=k, num_warps=1
        )
    return ids


@triton.jit
def _route_kernel(
    SCORES,
    BIAS,
    IDS,
    WEIGHTS,
    route_scale,
    E: tl.constexpr,
    EP: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, EP)
    kk = tl.arange(0, KP)
    valid = e < E
    s = tl.load(SCORES + row * E + e, mask=valid, other=0.0)
    b = tl.load(BIAS + e, mask=valid, other=0.0)
    v = tl.where(valid, s + b, float("-inf"))
    v = tl.where(v != v, float("inf"), v)
    taken = ~valid
    sel = tl.zeros((KP,), dtype=tl.float32)
    for r in tl.static_range(K):
        masked = tl.where(taken, float("-inf"), v)
        best = tl.max(masked, axis=0)
        cand = (~taken) & (masked == best)
        idx = tl.min(tl.where(cand, e, EP), axis=0)
        tl.store(IDS + row * K + r, idx.to(tl.int64))
        sel = tl.where(kk == r, tl.load(SCORES + row * E + idx), sel)
        taken = taken | (e == idx)
    # ((s0 + s1) + s2) + ... in FP32, then + 1e-20, then s / denom * route_scale, as eager.
    acc = tl.sum(tl.where(kk == 0, sel, 0.0), axis=0)
    for r in tl.static_range(1, K):
        acc = acc + tl.sum(tl.where(kk == r, sel, 0.0), axis=0)
    denom = acc + 1e-20
    weights = tl.div_rn(sel, denom) * route_scale
    tl.store(WEIGHTS + row * K + kk, weights, mask=kk < K)


def route_topk_weights(
    scores: torch.Tensor, bias: torch.Tensor, k: int, route_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(ids [N, k] int64, weights [N, k] FP32)`` of the strict router from the sigmoid scores
    ``[N, E]``: stable descending top-k of ``scores + bias`` (ties to the lower expert id), then
    the selected unbiased scores normalised by their left-fold sum plus ``1e-20`` and scaled.
    Bit-identical to the eager gather / fold / divide / multiply sequence."""
    if scores.ndim != 2 or scores.dtype != torch.float32 or not scores.is_cuda:
        raise ValueError("scores must be a CUDA FP32 [N, E] tensor")
    n, experts = scores.shape
    if not 0 < k <= experts:
        raise ValueError("top_k must be in [1, E]")
    scores = scores.contiguous()
    bias = bias.to(torch.float32).contiguous()
    ids = torch.empty((n, k), device=scores.device, dtype=torch.int64)
    weights = torch.empty((n, k), device=scores.device, dtype=torch.float32)
    if n:
        _route_kernel[(n,)](
            scores,
            bias,
            ids,
            weights,
            route_scale,
            E=experts,
            EP=triton.next_power_of_2(experts),
            K=k,
            KP=triton.next_power_of_2(k),
            num_warps=1,
            **ELEMENTWISE_OPTS,
        )
    return ids, weights
