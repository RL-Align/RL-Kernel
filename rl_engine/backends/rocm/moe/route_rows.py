# SPDX-License-Identifier: Apache-2.0
"""Rows of a routed Top-6 batch in expert order, in one launch that a graph can replay."""

import torch
import triton
import triton.language as tl


@triton.jit
def _route_kernel(
    IDS,
    WEIGHTS,
    TOKENS,
    EXPERTS,
    GAMMAS,
    OFFSETS,
    ROWS,
    slots,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The rows of expert ``program_id(0)``: its slots in ascending order. The slots of padded
    tokens (id -1) count as expert 0 with weight zero."""
    expert = tl.program_id(0)
    row = 0
    for start in range(0, slots, BLOCK):
        at = start + tl.arange(0, BLOCK)
        ids = tl.load(IDS + at, mask=at < slots, other=E)
        ids = tl.where(ids < -1, E, tl.maximum(ids, 0))  # below -1: out of range, like E and above
        row += tl.sum((ids < expert).to(tl.int32), axis=0)
    tl.store(OFFSETS + expert, row)
    if expert == E:
        return
    for start in range(0, slots, BLOCK):
        at = start + tl.arange(0, BLOCK)
        ids = tl.load(IDS + at, mask=at < slots, other=E)
        mine = tl.maximum(ids, 0) == expert
        rows = row + tl.cumsum(mine.to(tl.int32), axis=0) - 1
        row += tl.sum(mine.to(tl.int32), axis=0)
        token = at // 6
        place = tl.zeros((BLOCK,), tl.int32)
        for slot in tl.static_range(6):
            other = tl.maximum(tl.load(IDS + token * 6 + slot, mask=mine, other=0), 0)
            before = (other < expert) | ((other == expert) & (token * 6 + slot < at))
            place += before.to(tl.int32)
        weight = tl.load(WEIGHTS + at, mask=mine & (ids >= 0), other=0.0)
        tl.store(TOKENS + rows, token.to(tl.int64), mask=mine)
        tl.store(EXPERTS + rows, expert.to(tl.int64), mask=mine)
        tl.store(GAMMAS + rows, weight, mask=mine)
        tl.store(ROWS + token * 6 + place, rows.to(tl.int64), mask=mine)


def route_rows(ids, weights, experts):
    """``(token, expert and gamma of each row, offsets [experts + 1], rows [T, 6])``.

    The rows are the slots of ``ids [T, 6]`` in a stable sort by expert, ``offsets`` the first
    row of each expert, and ``rows`` each token's rows with its experts ascending."""
    if ids.shape != weights.shape or ids.shape[1] != 6 or weights.dtype != torch.float32:
        raise ValueError("routing requires Top-6 ids and FP32 weights of the same shape")
    slots = ids.numel()
    tokens = ids.new_empty(slots, dtype=torch.int64)
    row_experts, rows = tokens.new_empty(slots), tokens.new_empty(ids.shape)
    offsets, gammas = tokens.new_empty(experts + 1), weights.new_empty(slots)
    _route_kernel[(experts + 1,)](
        ids.contiguous(), weights.contiguous(), tokens, row_experts, gammas, offsets, rows,
        slots, experts, BLOCK=1024, num_warps=2,
    )  # fmt: skip
    # On the GPU, so that replayed graphs check it too.
    torch._assert_async(offsets[-1] == slots, "an expert index is out of range")
    return tokens, row_experts, gammas, offsets, rows
