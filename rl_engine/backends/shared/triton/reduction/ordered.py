# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions on a tile held by one Triton program."""

import math

import triton
import triton.language as tl


@triton.jit
def add(left, right):
    """Built-in addition, matching torch.add in the reference."""
    return (left + right).to(left.dtype)


@triton.jit
def mul(left, right):
    """Built-in multiplication, matching torch.mul in the reference."""
    return (left * right).to(left.dtype)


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
    else:
        # TODO: Dispatch nonempty tiles when the first strategy lands.
        tl.static_assert(False, "No ordered reduction strategy is implemented yet")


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
