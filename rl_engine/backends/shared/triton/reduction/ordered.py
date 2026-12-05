# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions for tiles already loaded or computed in one Triton program.

Import ``ordered`` from ``rl_engine.backends.shared.triton.reduction`` at module
scope and call its helpers inside ``@triton.jit``. The caller prepares the tile,
including its dtype and masked lanes. Every lane participates. A caller
splitting a row across programs also merges their partial results.

``LEFT_FOLD`` carries one accumulator per output through the input positions in order.
"""

import triton
import triton.language as tl

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

_LEFT_FOLD: tl.constexpr = tl.constexpr(ReductionOrdering.LEFT_FOLD.value)


@triton.jit
def add(left, right):
    """Add two operands elementwise and return the result in ``left.dtype``.

    Pass ``ordered.add`` as ``combine_fn`` to select built-in addition. Use
    ``torch.add`` for the corresponding PyTorch reference call.
    """
    return (left + right).to(left.dtype)


@triton.jit
def mul(left, right):
    """Multiply two operands elementwise and return the result in ``left.dtype``.

    Pass ``ordered.mul`` as ``combine_fn`` to select built-in multiplication.
    Use ``torch.mul`` for the corresponding PyTorch reference call.
    """
    return (left * right).to(left.dtype)


@triton.jit
def _left_fold(input, axis: tl.constexpr, combine_fn: tl.constexpr, initial=None):
    """Fold a tile in input order, optionally continuing a preceding tile's accumulator."""
    RANK: tl.constexpr = len(input.shape)
    if axis is None or RANK == 0:
        tl.static_assert(axis is None or axis == 0 or axis == -1, "axis out of range")
        INPUT_AXIS: tl.constexpr = 0
        WIDTH: tl.constexpr = input.numel
        OUTPUT_SHAPE: tl.constexpr = ()
    else:
        tl.static_assert(-RANK <= axis and axis < RANK, "axis out of range")
        INPUT_AXIS: tl.constexpr = (axis + RANK) % RANK
        WIDTH: tl.constexpr = input.shape[INPUT_AXIS]
        OUTPUT_SHAPE: tl.constexpr = input.shape[:INPUT_AXIS] + input.shape[INPUT_AXIS + 1 :]

    if RANK == 0:
        values = tl.expand_dims(input, 0)
        DIM: tl.constexpr = 0
    elif WIDTH == input.numel:
        # Gather on a 1-D row even when its enclosing tile has singleton batch dimensions.
        values = tl.reshape(input, (WIDTH,))
        DIM: tl.constexpr = 0
    else:
        values = input
        DIM: tl.constexpr = INPUT_AXIS

    SHAPE: tl.constexpr = values.shape[:DIM] + (1,) + values.shape[DIM + 1 :]
    indices = tl.full(SHAPE, 0, tl.int32)
    if initial is None:
        first = tl.gather(values, indices, DIM)
        if combine_fn == add:
            acc = add(tl.full(SHAPE, 0, values.dtype), first)
        elif combine_fn == mul:
            acc = mul(tl.full(SHAPE, 1, values.dtype), first)
        else:
            acc = first
        START: tl.constexpr = 1
    else:
        # Triton 3.4 can expand a scalar accumulator to a block before reshaping it.
        acc = tl.reshape(tl.expand_dims(initial, 0), SHAPE)
        START: tl.constexpr = 0
    # A loop-carried dependency preserves every rounding step without unrolling long rows.
    for index in range(START, WIDTH):
        acc = combine_fn(acc, tl.gather(values, indices + index, DIM))
    return tl.reshape(acc, OUTPUT_SHAPE)


@triton.jit
def reduce(
    input,
    axis: tl.constexpr,
    combine_fn: tl.constexpr,
    reduction_ordering: tl.constexpr = None,
):
    """Reduce a prepared ``tl.tensor`` along one axis with a binary operation.

    ``axis`` selects the dimension to remove. Negative axes count from the end.
    Pass ``None`` explicitly to reduce all elements in logical row-major order.
    The reduction axis must have positive length. For masked lanes, prepare the
    values that should enter the reduction after any elementwise computation.

    ``combine_fn(left, right)`` must be a pure, elementwise ``@triton.jit``
    function that preserves the input dtype. ``reduction_ordering`` selects which
    values it receives as left and right operands. Pass a registered member's
    string value as a compile-time constant, or ``None`` for the shared default.

    The result has the input dtype and the remaining dimensions. For example,
    ``ordered.reduce(tile, -1, ordered.mul, ORDER)`` gives one product per row
    of a two-dimensional tile. For ``LEFT_FOLD``, built-in addition starts at
    positive zero, multiplication at one, and a custom combiner at the first value.
    """
    if reduction_ordering is None or reduction_ordering == _LEFT_FOLD:
        return _left_fold(input, axis, combine_fn)
    else:
        tl.static_assert(False, "unknown reduction_ordering")


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = None,
):
    """Sum a prepared tile using ``reduce(input, axis, add, reduction_ordering)``.

    With ``axis=None`` the result is a scalar. For one FP32 sum per row of a
    matrix, use ``ordered.sum(tile.to(tl.float32), axis=-1)``. Each addition
    uses the prepared dtype. Pass a registered ordering's string value for
    ``reduction_ordering`` to select the same tree as the PyTorch reference.
    """
    return reduce(input, axis, add, reduction_ordering)
