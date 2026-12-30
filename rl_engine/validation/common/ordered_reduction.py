# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row reductions shared by the GPU conformance tests and benchmarks."""

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ordered
from rl_engine.reference.reduction import ordered as torch_ordered


@triton.jit
def _subtract(left, right):
    """Exercise an order-sensitive custom combiner."""
    return left - right


@triton.jit
def _row_kernel(
    x,
    out,
    row_stride,
    col_stride,
    WIDTH: tl.constexpr,
    OP: tl.constexpr,
    ORDER: tl.constexpr,
    SPLIT_LOAD: tl.constexpr,
):
    """Reduce one row per program, preserving position order for both load patterns."""
    row = tl.program_id(0).to(tl.int64)
    start = x + row * row_stride
    if SPLIT_LOAD and WIDTH > 1:
        offsets = tl.arange(0, WIDTH // 2)
        first = tl.load(start + offsets * col_stride)
        second = tl.load(start + (offsets + WIDTH // 2) * col_stride)
        tile = tl.reshape(tl.trans(tl.join(first, second)), (WIDTH,))
    else:
        tile = tl.load(start + tl.arange(0, WIDTH) * col_stride)
    if OP == "native":
        result = tl.sum(tile, axis=0)
    elif OP == "sum":
        result = ordered.sum(tile, reduction_ordering=ORDER)
    elif OP == "add":
        result = ordered.reduce(tile, 0, ordered.add, ORDER)
    elif OP == "mul":
        result = ordered.reduce(tile, 0, ordered.mul, ORDER)
    else:
        tl.static_assert(OP == "sub", "unknown operation")
        result = ordered.reduce(tile, 0, _subtract, ORDER)
    tl.store(out + row, result)


def triton_rows(x, operation="sum", reduction_ordering=None, *, split_load=False, num_warps=4):
    """Reduce one prepared row per program with the requested load pattern and warp count."""
    rows, width = x.shape
    if rows == 0 and width > 0:
        return x.reshape(0)
    if width == 0 or width & (width - 1):
        raise ValueError("prepared rows require a positive power-of-two width")
    with torch.cuda.device_of(x):
        out = x.new_empty(rows)
        _row_kernel[(rows,)](
            x,
            out,
            *x.stride(),
            width,
            operation,
            reduction_ordering,
            split_load,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return out


def torch_rows(x, operation="sum", reduction_ordering=None):
    """Run the matching eager operation along the last axis of the same input."""
    if operation == "sum":
        return torch_ordered.sum(x, -1, reduction_ordering)
    combine = {"add": torch_ordered.add, "mul": torch_ordered.mul, "sub": torch.sub}[operation]
    return torch_ordered.reduce(x, -1, combine, reduction_ordering)
