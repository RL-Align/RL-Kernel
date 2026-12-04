# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions on a tile held by one Triton program."""

import triton
import triton.language as tl

from rl_engine.contracts.operators.ordered_reduction import DEFAULT_ORDERING, ReductionOrdering

_DEFAULT: tl.constexpr = tl.constexpr(DEFAULT_ORDERING)
_LEFT: tl.constexpr = tl.constexpr(ReductionOrdering.LEFT_FOLD.value)
_INNER: tl.constexpr = tl.constexpr(ReductionOrdering.INNER_TREE.value)
_COLUMN: tl.constexpr = tl.constexpr(ReductionOrdering.COLUMN_FOLD_256.value)


@triton.jit
def add(left, right):
    """Built-in addition, matching torch.add in the reference."""
    return (left + right).to(left.dtype)


@triton.jit
def mul(left, right):
    """Built-in multiplication, matching torch.mul in the reference."""
    return (left * right).to(left.dtype)


@triton.jit
def _reduce_axis(values, dim: tl.constexpr, combine_fn: tl.constexpr, order: tl.constexpr):
    # Strategy PRs replace their branch with a call to an inlined @triton.jit helper.
    if order == _LEFT:
        tl.static_assert(False, "LEFT_FOLD Triton strategy is not implemented")
    elif order == _INNER:
        tl.static_assert(False, "INNER_TREE Triton strategy is not implemented")
    elif order == _COLUMN:
        tl.static_assert(False, "COLUMN_FOLD_256 Triton strategy is not implemented")
    else:
        tl.static_assert(False, "unknown reduction_ordering")


@triton.jit
def reduce(
    input,
    axis: tl.constexpr,
    combine_fn: tl.constexpr,
    reduction_ordering: tl.constexpr = None,
    empty_value: tl.constexpr = None,
):
    """Reduce a loaded tile. Call empty_result on the host if there are zero input elements."""
    order: tl.constexpr = _DEFAULT if reduction_ordering is None else reduction_ordering
    if axis is None:
        values = tl.reshape(input, (input.numel,))
        dim: tl.constexpr = 0
    elif len(input.shape) == 0:
        tl.static_assert(axis == 0 or axis == -1, "axis out of range for a scalar")
        values = tl.reshape(input, (1,))
        dim: tl.constexpr = 0
    else:
        tl.static_assert(-len(input.shape) <= axis and axis < len(input.shape), "axis out of range")
        values = input
        dim: tl.constexpr = axis + len(input.shape) if axis < 0 else axis

    return _reduce_axis(values, dim, combine_fn, order)


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = None,
    empty_value: tl.constexpr = None,
):
    """Sum in the prepared tile's dtype, with the same tree as reduce(input, axis, add)."""
    return reduce(input, axis, add, reduction_ordering, empty_value)
