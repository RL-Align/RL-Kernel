# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions on a tile held by one Triton program."""

import math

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
        BLOCKS: tl.constexpr = WIDTH // 256
        blocks = tl.reshape(rows, (ROWS, BLOCKS, COLS))
        block_indices = tl.full((ROWS, 1, COLS), 0, tl.int32)
        first = tl.reshape(tl.gather(blocks, block_indices, 1), (ROWS, COLS))
        columns = _seed_columns(first, combine_fn)
        # Index the block dimension, keeping each value in its own column.
        for block in range(1, BLOCKS):
            terms = tl.reshape(tl.gather(blocks, block_indices + block, 1), (ROWS, COLS))
            columns = combine_fn(columns, terms)
    else:
        columns = _seed_columns(rows, combine_fn)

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
            # Collapse dimensions on either side of the axis before moving it last.
            INNER: tl.constexpr = tl.block_type(input.dtype, input.shape[DIM + 1 :]).numel
            tile = tl.reshape(input, (ROWS // INNER, WIDTH, INNER))
            rows = tl.reshape(tl.permute(tile, (0, 2, 1)), (ROWS, WIDTH))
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
    axis_is_empty=False,
):
    """Reduce a tile, with an optional per-program predicate for a logically empty axis."""
    if axis_is_empty:
        tl.static_assert(empty_value is not None, "empty_value is required for an empty axis")
        if axis is None or len(input.shape) == 0:
            tl.static_assert(axis is None or axis == 0 or axis == -1, "axis out of range")
            SHAPE: tl.constexpr = ()
        else:
            RANK: tl.constexpr = len(input.shape)
            tl.static_assert(-RANK <= axis and axis < RANK, "axis out of range")
            DIM: tl.constexpr = (axis + RANK) % RANK
            SHAPE: tl.constexpr = input.shape[:DIM] + input.shape[DIM + 1 :]
        if isinstance(empty_value, float) and empty_value == 0:
            # Triton 3.4 materializes either zero literal as +0. Take its sign before lowering.
            sign: tl.constexpr = math.copysign(1, tl.constexpr(empty_value).value)
            fill = tl.full((), sign, tl.float64) * 0.0
        elif isinstance(empty_value, float):
            # Keep the literal's precision until the fill is cast to the input dtype.
            fill = tl.full((), empty_value, tl.float64)
        else:
            fill = empty_value
        return tl.full(SHAPE, fill, input.dtype)
    elif reduction_ordering is None or reduction_ordering == _COLUMN_FOLD_256:
        return _column_fold_256(input, axis, combine_fn)
    else:
        tl.static_assert(False, "unknown reduction_ordering")


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = None,
    empty_value: tl.constexpr = None,
    axis_is_empty=False,
):
    """Sum in the prepared tile's dtype, with the same tree as reduce(input, axis, add)."""
    return reduce(input, axis, add, reduction_ordering, empty_value, axis_is_empty=axis_is_empty)
