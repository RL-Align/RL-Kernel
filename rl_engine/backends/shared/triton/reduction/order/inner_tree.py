# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton implementation of the INNER_TREE ordering."""

import triton
import triton.language as tl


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
def _inner_tree(input, axis: tl.constexpr, combine_fn: tl.constexpr):
    """Pair adjacent terms on each round, preserving left and right operands."""
    if len(input.shape) == 0:
        tl.static_assert(axis is None or axis == 0 or axis == -1, "axis out of range")
        return input
    else:
        values = tl.ravel(input) if axis is None else input
        rank: tl.constexpr = len(values.shape)
        if axis is not None:
            tl.static_assert(-rank <= axis and axis < rank, "axis out of range")
        reduce_axis: tl.constexpr = rank - 1 if axis is None else axis % rank
        tl.static_assert(
            values.shape[reduce_axis] > 0, "ordered reductions require a nonempty axis"
        )
        tl.static_assert(
            values.shape[reduce_axis] & (values.shape[reduce_axis] - 1) == 0,
            "Triton ordered reductions require a power-of-two tile width",
        )
        # Triton tile dimensions are powers of two; the caller supplies padded terms.
        for _ in tl.static_range(0, 32):
            if values.shape[reduce_axis] > 1:
                values = _combine_adjacent(values, reduce_axis, combine_fn)
        tl.static_assert(values.shape[reduce_axis] == 1, "ordered reduction tile is too large")
        return tl.reduce(values, reduce_axis, _keep_left)
