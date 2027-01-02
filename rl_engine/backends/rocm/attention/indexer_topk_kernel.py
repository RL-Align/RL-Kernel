# SPDX-License-Identifier: Apache-2.0
"""The rule of ``deterministic_indexer_topk`` in one launch, one program per row.

No two columns of a row have the same key, so exactly ``topk`` of them reach some threshold.
A binary search finds it, then the program writes these columns in ascending order.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _keys(SCORES, at, count, LOWEST: tl.constexpr):
    """An integer per column: larger for a larger score and, at equal scores, for a lower column.

    NaN and -inf count as the lowest finite score, inf as the highest and -0.0 as 0.0. Columns
    past ``count`` are below all others."""
    score = tl.load(SCORES + at, mask=at < count, other=0.0).to(tl.float32)
    score = tl.where(score > LOWEST, score, LOWEST)
    score = tl.where(score < -LOWEST, score, -LOWEST)
    bits = tl.where(score == 0, 0.0, score).to(tl.int32, bitcast=True)
    order = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
    return tl.where(at < count, order * count - at, -(1 << 62))


@triton.jit
def _topk_kernel(
    SCORES,
    STARTS,
    ENDS,
    OUT,
    stride,
    out_stride,
    cols,
    LOWEST: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.minimum(tl.maximum(tl.load(STARTS + row), 0), cols).to(tl.int32)
    end = tl.minimum(tl.maximum(tl.load(ENDS + row), 0), cols).to(tl.int32)
    count = tl.maximum(end - start, 0)
    SCORES += row * stride + start
    OUT += row * out_stride
    ids = tl.arange(0, BLOCK)
    # All keys are between -high and high.
    high = count.to(tl.int64) << 31
    low = -high
    reached = count
    while reached > TOPK:
        middle = low + (high - low) // 2
        above = 0
        for first in range(0, count, BLOCK):
            keys = _keys(SCORES, first + ids, count, LOWEST)
            above += tl.sum((keys >= middle).to(tl.int32), axis=0)
        if above >= TOPK:
            low = middle
            reached = above
        else:
            high = middle
    written = 0
    for first in range(0, count, BLOCK):
        at = first + ids
        chosen = _keys(SCORES, at, count, LOWEST) >= low
        place = written + tl.cumsum(chosen.to(tl.int32), axis=0) - 1
        tl.store(OUT + place, at.to(OUT.dtype.element_ty), mask=chosen)
        written += tl.sum(chosen.to(tl.int32), axis=0)
    for first in range(0, TOPK, BLOCK):
        at = first + ids
        tl.store(OUT + at, -1, mask=(at >= written) & (at < TOPK))


def topk_rows(logits, starts, ends, indices, topk):
    if logits.stride(1) != 1 or indices.stride(1) != 1:
        raise ValueError("indexer Top-K needs contiguous rows")
    rows, cols = logits.shape
    _topk_kernel[(rows,)](
        logits, starts.contiguous(), ends.contiguous(), indices, logits.stride(0),
        indices.stride(0), cols, LOWEST=torch.finfo(logits.dtype).min, TOPK=topk, BLOCK=1024,
        num_warps=4,
    )  # fmt: skip
