# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""One-program-per-row caller shared by the conformance suite and benchmarks."""

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ordered
from rl_engine.contracts.operators.ordered_reduction import empty_result
from rl_engine.reference.reduction import ordered as torch_ordered


@triton.jit
def _subtract(left, right):
    return left - right


@triton.jit
def _load_row(start, col_stride, WIDTH: tl.constexpr, SPLIT_LOAD: tl.constexpr):
    if SPLIT_LOAD and WIDTH > 1:
        offsets = tl.arange(0, WIDTH // 2)
        first = tl.load(start + offsets * col_stride)
        second = tl.load(start + (offsets + WIDTH // 2) * col_stride)
        # Stack the two halves in their original order before invoking the same reducer.
        return tl.reshape(tl.trans(tl.join(first, second)), (WIDTH,))
    else:
        return tl.load(start + tl.arange(0, WIDTH) * col_stride)


@triton.jit
def _row_kernel(
    x,
    y,
    row_stride,
    col_stride,
    WIDTH: tl.constexpr,
    OP: tl.constexpr,
    ORDER: tl.constexpr,
    SPLIT_LOAD: tl.constexpr,
    EMPTY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = _load_row(x + row * row_stride, col_stride, WIDTH, SPLIT_LOAD)
    if OP == "native":
        result = tl.sum(tile, axis=0)
    elif OP == "sum":
        result = ordered.sum(tile, axis=-1, reduction_ordering=ORDER, empty_value=EMPTY)
    elif OP == "add":
        result = ordered.reduce(tile, -1, ordered.add, ORDER, EMPTY)
    elif OP == "mul":
        result = ordered.reduce(tile, -1, ordered.mul, ORDER, EMPTY)
    else:
        tl.static_assert(OP == "sub", "unknown operation")
        result = ordered.reduce(tile, -1, _subtract, ORDER, EMPTY)
    tl.store(y + row, result)


def triton_rows(x, operation="sum", ordering=None, *, split_load=False, empty_value=None):
    """Run the in-kernel helper over an already padded two-dimensional tensor."""
    rows, width = x.shape
    if x.numel() == 0:
        return empty_result(x, 1, empty_value)
    if width & (width - 1):
        raise ValueError("prepare a power-of-two row with explicit padding before launch")
    with torch.cuda.device(x.device):
        out = x.new_empty((rows,))
        _row_kernel[(rows,)](
            x,
            out,
            *x.stride(),
            width,
            operation,
            ordering,
            split_load,
            empty_value,
            enable_fp_fusion=False,
        )
    return out


def torch_rows(x, operation="sum", ordering=None, *, empty_value=None):
    """Apply the same operation and axis as the Triton caller."""
    if operation == "native":
        return torch.sum(x, dim=-1)
    if operation == "sum":
        return torch_ordered.sum(x, axis=-1, reduction_ordering=ordering, empty_value=empty_value)
    combine = {"add": torch.add, "mul": torch.mul, "sub": torch.sub}[operation]
    return torch_ordered.reduce(x, -1, combine, ordering, empty_value)


def make_rows(rows, length, layout, operation, *, device, dtype=torch.float32):
    """Create identical logical values and padding for both backends before timing."""
    width = triton.next_power_of_2(length)
    step = {"contiguous": 1, "strided": 2}[layout]
    padding = 1 if operation == "mul" else 0
    storage = torch.full((rows, width * step), padding, dtype=dtype, device=device)
    values = storage[:, ::step]
    # Bounded products also keep the multiplication workload finite at long lengths.
    terms = torch.arange(rows * length, device=device).reshape(rows, length)
    if operation == "mul":
        values[:, :length] = 1 + ((terms % 3) - 1).float() / 256
    else:
        values[:, :length] = ((terms % 31) - 15).float() / 7
    return values
