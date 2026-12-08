# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions for tiles already loaded or computed in one Triton program.

Import ``ordered`` from ``rl_engine.backends.shared.triton.reduction`` at module
scope and call its helpers inside ``@triton.jit``. The caller prepares the tile,
including its dtype and masked lanes. Every lane participates. A caller
splitting a row across programs also merges their partial results.

A reduction needs an explicit registered strategy until the release default
is selected.
"""

import triton
import triton.language as tl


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
def _combine_adjacent(values, axis: tl.constexpr, combine_fn: tl.constexpr):
    half: tl.constexpr = values.shape[axis] // 2
    if axis == len(values.shape) - 1:
        pairs = tl.reshape(values, values.shape[:-1] + (half, 2))
        left, right = tl.split(pairs)
        return combine_fn(left, right)

    indices = tl.arange(0, half) * 2
    for dimension in tl.static_range(0, len(values.shape)):
        if dimension != axis:
            indices = tl.expand_dims(indices, dimension)
    pair_shape: tl.constexpr = (
        values.shape[:axis] + indices.shape[axis : axis + 1] + values.shape[axis + 1 :]
    )
    left = tl.gather(values, tl.broadcast_to(indices, pair_shape), axis)
    right = tl.gather(values, tl.broadcast_to(indices + 1, pair_shape), axis)
    return combine_fn(left, right)


@triton.jit
def _keep_left(left, right):
    return left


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
    of a two-dimensional tile. An unregistered strategy triggers a static
    assertion.
    """
    tl.static_assert(reduction_ordering == "inner_tree", "Unknown ordered reduction strategy")
    values = tl.ravel(input) if axis is None else input
    rank: tl.constexpr = len(values.shape)
    if axis is not None:
        tl.static_assert(-rank <= axis and axis < rank, "ordered reduction axis is out of bounds")
    reduce_axis: tl.constexpr = rank - 1 if axis is None else axis % rank
    tl.static_assert(values.shape[reduce_axis] > 0, "ordered reductions require a nonempty axis")

    # Prepared Triton tile dimensions are powers of two. Logical odd rows must
    # be padded by the caller, identically in the reference comparison.
    tl.static_assert(
        values.shape[reduce_axis] & (values.shape[reduce_axis] - 1) == 0,
        "Triton ordered reductions require a power-of-two tile width",
    )
    # Static unrolling lets every round change the tensor's axis length.
    for _ in tl.static_range(0, 32):
        if values.shape[reduce_axis] > 1:
            values = _combine_adjacent(values, reduce_axis, combine_fn)
    tl.static_assert(values.shape[reduce_axis] == 1, "ordered reduction tile is too large")
    # Remove the singleton axis without applying an identity value or casting.
    return tl.reduce(values, reduce_axis, _keep_left)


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
