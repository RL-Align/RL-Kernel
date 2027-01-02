# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions for tiles already loaded or computed in one Triton program.

Import ``ordered`` from ``rl_engine.backends.shared.triton.reduction`` at module
scope and call its helpers inside ``@triton.jit``. Each reduction must fit in
one tile in one program. Every lane participates. For a given logical row,
keep the tile width and padding fixed across batches and autotuning choices.

Launch the outer kernel with ``enable_fp_fusion=False`` to match a reference
that rounds multiplications and additions separately. The tree fixes operand
order but cannot undo a rounding difference in the values it receives.

Omitting the ordering selects ``INNER_TREE``.
"""

import builtins

import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ReductionOrdering
from rl_engine.backends.shared.triton.reduction.order.column_fold_256 import _column_fold_256
from rl_engine.backends.shared.triton.reduction.order.combiners import add, mul
from rl_engine.backends.shared.triton.reduction.order.inner_tree import _inner_tree
from rl_engine.backends.shared.triton.reduction.order.left_fold import _left_fold
from rl_engine.contracts.operators.ordered_reduction import DEFAULT_ORDERING

__all__ = ["ReductionOrdering", "add", "mul", "reduce", "sum"]

# Triton 3.4 needs a constexpr default for enum arguments in nested JIT calls.
_DEFAULT_ORDERING = tl.constexpr(DEFAULT_ORDERING)  # type: ignore[operator]


@triton.jit
def reduce(
    input,
    axis: tl.constexpr,
    combine_fn: tl.constexpr,
    reduction_ordering: tl.constexpr = _DEFAULT_ORDERING,
):
    """Reduce a prepared ``tl.tensor`` along one axis with a binary operation.

    ``axis`` selects the dimension to remove. Negative axes count from the end.
    Pass ``None`` explicitly to reduce all elements in logical row-major order.
    The reduction width must be a positive power of two. The caller pads the
    final terms after any elementwise computation and handles empty inputs.

    ``combine_fn(left, right)`` must be a pure, elementwise ``@triton.jit``
    function that preserves the input dtype. ``reduction_ordering`` selects which
    values it receives as left and right operands. Pass a ``ReductionOrdering``
    member as a compile-time constant, or ``None`` for the shared default.

    The result has the input dtype and the remaining dimensions. For example,
    ``ordered.reduce(tile, -1, ordered.mul, ORDER)`` gives one product per row
    of a two-dimensional tile. An unknown ordering triggers a static assertion.
    """
    # An explicit None bypasses the parameter default.
    order: tl.constexpr = _DEFAULT_ORDERING if reduction_ordering is None else reduction_ordering
    # Keep the JIT functions visible here so changes invalidate the caller's cache.
    implementation: tl.constexpr = builtins.dict(
        COLUMN_FOLD_256=_column_fold_256,
        LEFT_FOLD=_left_fold,
        INNER_TREE=_inner_tree,
    ).get(order.value)
    tl.static_assert(implementation is not None, "unknown reduction_ordering")

    rank: tl.constexpr = len(input.shape)
    if rank == 0:
        tl.static_assert(axis is None or axis == 0 or axis == -1, "axis out of range")
        return input
    else:
        if axis is not None:
            tl.static_assert(-rank <= axis and axis < rank, "axis out of range")
        width: tl.constexpr = input.numel if axis is None else input.shape[axis]
        tl.static_assert(width > 0, "ordered reductions require a nonempty reduction axis")
        tl.static_assert(
            width & (width - 1) == 0, "ordered reductions require a power-of-two tile width"
        )
        return implementation(input, axis, combine_fn)


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = _DEFAULT_ORDERING,
):
    """Sum a prepared tile using ``reduce(input, axis, add, reduction_ordering)``.

    Supply a tile with a positive power-of-two reduction width. With
    ``axis=None`` the result is a scalar. For one FP32 sum per row of a
    matrix, use ``ordered.sum(tile.to(tl.float32), axis=-1)``. Each addition
    uses the prepared dtype. Pass a ``ReductionOrdering`` member for
    ``reduction_ordering`` to select the same tree as the PyTorch reference.
    """
    return reduce(input, axis, add, reduction_ordering)
