# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions on a tile held by one Triton program."""

import triton
import triton.language as tl

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

_COLUMN_FOLD_256: tl.constexpr = tl.constexpr(ReductionOrdering.COLUMN_FOLD_256.value)


@triton.jit
def add(left, right):
    """Built-in addition, matching torch.add in the reference."""
    return (left + right).to(left.dtype)


@triton.jit
def mul(left, right):
    """Built-in multiplication, matching torch.mul in the reference."""
    return (left * right).to(left.dtype)


@triton.jit
def _seed_columns(values, combine_fn: tl.constexpr):
    if combine_fn == add:
        return add(tl.full(values.shape, 0, values.dtype), values)
    elif combine_fn == mul:
        return mul(tl.full(values.shape, 1, values.dtype), values)
    else:
        return values


@triton.jit
def _fold_columns(rows, combine_fn: tl.constexpr):
    ROWS: tl.constexpr = rows.shape[0]
    WIDTH: tl.constexpr = rows.shape[1]
    COLS: tl.constexpr = 256 if WIDTH > 256 else WIDTH
    if WIDTH > 256:
        offsets = tl.broadcast_to(tl.arange(0, COLS)[None, :], (ROWS, COLS))
        columns = tl.gather(rows, offsets, axis=1)
    else:
        columns = rows
    columns = _seed_columns(columns, combine_fn)
    if WIDTH > 256:
        for block in tl.static_range(1, WIDTH // 256):
            columns = combine_fn(columns, tl.gather(rows, offsets + block * 256, axis=1))

    # Split the first and second halves on every round: (0, 128), then (0, 64), ...
    for stage in tl.static_range(8):
        if COLS > (128 >> stage):
            halves = tl.reshape(columns, (ROWS, 2, columns.shape[1] // 2))
            left, right = tl.split(tl.permute(halves, (0, 2, 1)))
            columns = combine_fn(left, right)
    return tl.reshape(columns, (ROWS,))


@triton.jit
def _column_fold_256(input, axis: tl.constexpr, combine_fn: tl.constexpr):
    if len(input.shape) == 0:
        tl.static_assert(axis is None or axis == 0 or axis == -1, "axis out of range")
        return _seed_columns(input, combine_fn)
    elif axis is None:
        rows = tl.reshape(input, (1, input.numel))
        return tl.reshape(_fold_columns(rows, combine_fn), ())
    else:
        RANK: tl.constexpr = len(input.shape)
        tl.static_assert(-RANK <= axis and axis < RANK, "axis out of range")
        DIM: tl.constexpr = (axis + RANK) % RANK
        WIDTH: tl.constexpr = input.shape[DIM]
        ROWS: tl.constexpr = input.numel // WIDTH
        if DIM == RANK - 1:
            rows = tl.reshape(input, (ROWS, WIDTH))
        else:
            # Flatten the axes on either side of DIM. Row r selects one logical
            # (outer, inner) position; consecutive terms along DIM are 'stride' apart.
            stride = 1
            for dim in tl.static_range(DIM + 1, RANK):
                stride *= input.shape[dim]
            row = tl.arange(0, ROWS)
            start = (row // stride) * WIDTH * stride + row % stride
            offsets = start[:, None] + tl.arange(0, WIDTH)[None, :] * stride
            flat = tl.reshape(input, (input.numel,))
            rows = tl.reshape(
                tl.gather(flat, tl.reshape(offsets, (input.numel,)), 0), (ROWS, WIDTH)
            )
        return tl.reshape(
            _fold_columns(rows, combine_fn), input.shape[:DIM] + input.shape[DIM + 1 :]
        )


@triton.jit
def reduce(
    input,
    axis: tl.constexpr,
    combine_fn: tl.constexpr,
    reduction_ordering: tl.constexpr = None,
    empty_value: tl.constexpr = None,
):
    """Reduce a loaded tile. The calling operator handles empty inputs before kernel launch."""
    if reduction_ordering is None or reduction_ordering == _COLUMN_FOLD_256:
        return _column_fold_256(input, axis, combine_fn)
    else:
        tl.static_assert(False, "unknown reduction_ordering")


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = None,
    empty_value: tl.constexpr = None,
):
    """Sum in the prepared tile's dtype, with the same tree as reduce(input, axis, add)."""
    return reduce(input, axis, add, reduction_ordering, empty_value)
