# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton helpers for combining explicit pairs and restoring output shapes."""

import triton
import triton.language as tl


@triton.jit
def _combine_pairs(pairs, axis: tl.constexpr, combine_fn: tl.constexpr):
    """Apply the combiner to the two positions of an explicit, length-two axis."""
    tl.static_assert(pairs.shape[axis] == 2, "expected two operands per pair")
    prefix: tl.constexpr = pairs.shape[:axis]
    suffix: tl.constexpr = pairs.shape[axis + 1 :]
    # Gather within each pair. A split on a strided tile can instead require
    # a layout conversion that places the entire row in each thread.
    first = tl.full(prefix + (1,) + suffix, 0, tl.int32)
    left = tl.reshape(tl.gather(pairs, first, axis), prefix + suffix)
    right = tl.reshape(tl.gather(pairs, first + 1, axis), prefix + suffix)
    return combine_fn(left, right)


@triton.jit
def _take_first(left, right):
    """Keep the sole element without arithmetic or dtype promotion."""
    return left


@triton.jit
def _reshape_result(values, shape: tl.constexpr):
    """Return a scalar for a fully reduced tile and preserve all other dimensions."""
    if len(shape) == 0:
        # Triton 3.3 rejects reshape(..., ()). Mirror 3.4's scalar extraction
        # on a single lane, after the strategy has finished every combine.
        return tl.reduce(tl.reshape(values, (1,)), 0, _take_first)
    else:
        return tl.reshape(values, shape)
