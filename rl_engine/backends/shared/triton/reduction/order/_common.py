# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pairwise combination shared by INNER_TREE and COLUMN_FOLD_256."""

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
