# SPDX-License-Identifier: Apache-2.0
"""Expert-sorted route layout of a small batch in one launch.

``plan_routes`` builds the stable expert-sorted layout of ``[T, top_k]`` expert ids with a
stable sort, a scatter, a ``searchsorted`` and a few index ops: about eight launches per MoE
visit, one of them a 25-microsecond single-block radix sort. For a decode batch (a few hundred
routes) the layout has a closed form: the sorted row of route ``i`` is the number of routes with
a smaller expert id, plus the number of earlier routes with the same id; the offset of expert
``e`` is the number of routes with an id below ``e``. Both are exact integer counts, so the
result equals the sorted layout bit for bit. Quadratic in the number of routes, so only used
up to ``MAX_ROUTES``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_ROUTES = 4096
_BI = 8  # integer counts: the tiles only change speed (B200, 512 routes: 4.9 -> 1.9 us)
_BJ = 512
_BE = 8


@triton.jit
def _route_plan_kernel(
    FLAT,
    RANK,
    ROW_TOKEN,
    OFFSETS,
    R,
    E1,
    NBLK,
    TOP_K: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < NBLK:
        i = pid * BI + tl.arange(0, BI)
        imask = i < R
        fi = tl.load(FLAT + i, mask=imask, other=0)
        rank = tl.zeros((BI,), dtype=tl.int32)
        for j0 in range(0, R, BJ):
            j = j0 + tl.arange(0, BJ)
            jmask = j < R
            fj = tl.load(FLAT + j, mask=jmask, other=0)
            less = (fj[None, :] < fi[:, None]) | (
                (fj[None, :] == fi[:, None]) & (j[None, :] < i[:, None])
            )
            rank += tl.sum((less & jmask[None, :]).to(tl.int32), axis=1)
        tl.store(RANK + i, rank.to(tl.int64), mask=imask)
        tl.store(ROW_TOKEN + rank, (i // TOP_K).to(tl.int32), mask=imask)
    else:
        e = (pid - NBLK) * BE + tl.arange(0, BE)
        emask = e < E1
        count = tl.zeros((BE,), dtype=tl.int32)
        for j0 in range(0, R, BJ):
            j = j0 + tl.arange(0, BJ)
            jmask = j < R
            fj = tl.load(FLAT + j, mask=jmask, other=0)
            below = (fj[None, :] < e[:, None]) & jmask[None, :]
            count += tl.sum(below.to(tl.int32), axis=1)
        tl.store(OFFSETS + e, count, mask=emask)


def plan_routes_small(
    expert_indices: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(row_token int32 [R], source_to_routed int64 [T, top_k], expert_offsets int32 [E+1])``."""
    tokens, top_k = expert_indices.shape
    flat = expert_indices.reshape(-1).to(torch.int64).contiguous()
    rows = flat.numel()
    rank = torch.empty(rows, device=flat.device, dtype=torch.int64)
    row_token = torch.empty(rows, device=flat.device, dtype=torch.int32)
    offsets = torch.empty(num_experts + 1, device=flat.device, dtype=torch.int32)
    nblk = triton.cdiv(rows, _BI)
    grid = (nblk + triton.cdiv(num_experts + 1, _BE),)
    _route_plan_kernel[grid](
        flat, rank, row_token, offsets, rows, num_experts + 1, nblk,
        TOP_K=top_k, BI=_BI, BJ=_BJ, BE=_BE, num_warps=4,
    )  # fmt: skip
    return row_token, rank.view(tokens, top_k), offsets
