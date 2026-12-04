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
def reduce(
    input,
    axis: tl.constexpr,
    combine_fn: tl.constexpr,
    reduction_ordering: tl.constexpr = None,
    empty_value: tl.constexpr = None,
):
    """Reduce a loaded tile. Call empty_result on the host if there are zero input elements."""
    order: tl.constexpr = _DEFAULT if reduction_ordering is None else reduction_ordering
    tl.static_assert(
        order == _LEFT or order == _INNER or order == _COLUMN, "unknown reduction_ordering"
    )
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

    if values.shape[dim] == 1:
        # A singleton has no pairs. Only the two seeded folds apply their built-in identity.
        leaf = tl.reshape(values, values.shape[:dim] + values.shape[dim + 1 :])
        if order != _INNER:
            if combine_fn == add:
                return add(tl.full(leaf.shape, 0, leaf.dtype), leaf)
            if combine_fn == mul:
                return mul(tl.full(leaf.shape, 1, leaf.dtype), leaf)
        return leaf
    # Tasks 2–4 replace their own branch with an inlined @triton.jit tree.
    # An unavailable tree must never silently run with tl.reduce's unspecified pairing.
    elif order == _LEFT:
        tl.static_assert(False, "LEFT_FOLD Triton strategy is not implemented")
    elif order == _INNER:
        tl.static_assert(False, "INNER_TREE Triton strategy is not implemented")
    else:
        tl.static_assert(False, "COLUMN_FOLD_256 Triton strategy is not implemented")


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = None,
    empty_value: tl.constexpr = None,
):
    """Sum in the prepared tile's dtype, with the same tree as reduce(input, axis, add)."""
    return reduce(input, axis, add, reduction_ordering, empty_value)
