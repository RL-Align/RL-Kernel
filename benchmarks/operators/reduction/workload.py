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
    EMPTY_VALUE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = x + row * row_stride
    if WIDTH == 0:
        tile = tl.full((1,), 0, x.dtype.element_ty)
    elif SPLIT_LOAD and WIDTH > 1:
        offsets = tl.arange(0, WIDTH // 2)
        first = tl.load(start + offsets * col_stride)
        second = tl.load(start + (offsets + WIDTH // 2) * col_stride)
        tile = tl.reshape(tl.trans(tl.join(first, second)), (WIDTH,))
    else:
        tile = tl.load(start + tl.arange(0, WIDTH) * col_stride)
    if OP == "native" and WIDTH > 0:
        result = tl.sum(tile, axis=0)
    elif OP == "sum" or OP == "native":
        result = ordered.sum(
            tile, reduction_ordering=ORDER, empty_value=EMPTY_VALUE, axis_is_empty=WIDTH == 0
        )
    else:
        if OP == "add":
            combine: tl.constexpr = ordered.add
        elif OP == "mul":
            combine: tl.constexpr = ordered.mul
        else:
            tl.static_assert(OP == "sub", "unknown operation")
            combine: tl.constexpr = _subtract
        result = ordered.reduce(tile, 0, combine, ORDER, EMPTY_VALUE, axis_is_empty=WIDTH == 0)
    tl.store(out + row, result)


def triton_rows(x, operation="sum", reduction_ordering=None, *, split_load=False, empty_value=None):
    rows, width = x.shape
    if width == 0 and empty_value is None:
        raise ValueError("empty_value is required when the reduction axis has length zero")
    if rows == 0:
        return x.reshape(0)
    if width & (width - 1):
        raise ValueError("prepare a power-of-two row before launching the benchmark kernel")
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
            empty_value if width == 0 else None,
            enable_fp_fusion=False,
        )
    if width == 0 and x.requires_grad:
        # Keep the empty gradient edge while taking every output bit from the fused kernel.
        return torch.cat((x, out[:, None]), dim=1)[:, 0]
    return out


def torch_rows(x, operation="sum", reduction_ordering=None, *, empty_value=None):
    if operation == "sum":
        return torch_ordered.sum(x, -1, reduction_ordering, empty_value)
    combine = {"add": torch.add, "mul": torch.mul, "sub": torch.sub}[operation]
    return torch_ordered.reduce(x, -1, combine, reduction_ordering, empty_value)
