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
