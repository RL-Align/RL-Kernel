# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GPU benchmark callers for the prepared, power-of-two row workloads."""

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ordered
from rl_engine.reference.reduction import ordered as torch_ordered


@triton.jit
def _subtract(left, right):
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


def triton_rows(x, operation="sum", reduction_ordering=None, *, split_load=False, empty_value=None):
    rows, width = x.shape
    if width == 0:
        if empty_value is None:
            raise ValueError("empty_value is required when the reduction axis has length zero")
        return x.new_full((rows,), empty_value)
    if rows == 0:
        return x.new_empty((0,))
    if width & (width - 1):
        raise ValueError("prepare a power-of-two row before launching the benchmark kernel")
    with torch.cuda.device(x.device):
        out = x.new_empty(rows)
        _row_kernel[(rows,)](
            x,
            out,
            *x.stride(),
            width,
            operation,
            reduction_ordering,
            split_load,
            enable_fp_fusion=False,
        )
    return out


def torch_rows(x, operation="sum", reduction_ordering=None, *, empty_value=None):
    if operation == "sum":
        return torch_ordered.sum(x, -1, reduction_ordering, empty_value)
    combine = {"add": torch.add, "mul": torch.mul, "sub": torch.sub}[operation]
    return torch_ordered.reduce(x, -1, combine, reduction_ordering, empty_value)
