# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixed-order segment sums for the Vidu S3 strict backward passes (RFC #1015).

``segment_sum(src, index, rows)`` adds the ``[T, H]`` fp32 rows of ``src`` into
``rows`` output rows by ``index`` (one output row per AdaLN table row). Inside a
segment the rows are added as a left fold in ascending token order
(``((0 + s_0) + s_1) + ...``), with no atomics and no tree whose shape depends on
the token count, so

* the result is deterministic, and
* a segment's sum depends only on its own tokens in their own order: packing other
  segments into the same launch does not change it (packing invariance).

The fold is sequential in the token dimension and parallel over segments and
128-column blocks; it is a backward-only cost.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

KERNEL_ID = "rl_engine.backends.cuda.vidu_s3._segment_fold._segment_fold_kernel"
_BLOCK, _UNROLL = 128, 8


@triton.jit
def _segment_fold_kernel(
    SRC,
    ORDER_IDX,
    STARTS,
    COUNTS,
    DST,
    dst_row_stride,
    H,
    BLOCK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """``DST[seg] = (((0 + SRC[o0]) + SRC[o1]) + ...)`` over the segment's rows in order."""
    seg = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_row = cols < H
    start = tl.load(STARTS + seg)
    count = tl.load(COUNTS + seg)
    acc = tl.zeros((BLOCK,), tl.float32)
    for j0 in range(0, count, UNROLL):
        for u in tl.static_range(UNROLL):
            j = j0 + u
            live = j < count
            src_row = tl.load(ORDER_IDX + start + j, mask=live, other=0).to(tl.int64)
            v = tl.load(SRC + src_row * H + cols, mask=live & in_row, other=0.0)
            acc = tl.where(live, acc + v, acc)
    tl.store(DST + seg * dst_row_stride + cols, acc, mask=in_row)


def segment_sum(src: Tensor, index: Tensor | int, rows: int, out: Tensor | None = None) -> Tensor:
    """Sum the rows of ``src`` (``[T, H]`` fp32) into ``rows`` rows by ``index``.

    ``index`` is a ``[T]`` int tensor, or an int when every token belongs to one row.
    ``out`` (``[rows, H]`` fp32, unit column stride) receives the result; rows with no
    tokens are zero.
    """
    tokens, hidden = src.shape
    src = src.contiguous()
    device = src.device
    if out is None:
        out = torch.empty((rows, hidden), device=device, dtype=torch.float32)
    if out.shape != (rows, hidden) or out.dtype != torch.float32 or out.stride(1) != 1:
        raise ValueError("segment_sum: out must be [rows, H] fp32 with contiguous rows")
    if isinstance(index, int):
        order_idx = torch.arange(tokens, device=device, dtype=torch.int64)
        counts = torch.zeros(rows, device=device, dtype=torch.int64)
        counts[index] = tokens
    else:
        order_idx = torch.argsort(index, stable=True)
        counts = torch.bincount(index, minlength=rows)
    starts = torch.cumsum(counts, 0) - counts
    if rows and hidden:
        grid = (rows, triton.cdiv(hidden, _BLOCK))
        _segment_fold_kernel[grid](
            src, order_idx, starts, counts, out, out.stride(0), hidden, _BLOCK, _UNROLL
        )
    return out
