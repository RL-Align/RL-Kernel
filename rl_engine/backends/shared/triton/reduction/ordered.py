# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions on a tile held by one Triton program."""

import triton
import triton.language as tl

from rl_engine.reference.reduction.ordered import reduce_if_empty as reduce_if_empty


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
    """Reduce a loaded tile. Launchers call ordered.reduce_if_empty before building the tile."""
    # TODO: Dispatch on reduction_ordering when the first strategy lands.
    tl.static_assert(False, "No ordered reduction strategy is implemented yet")


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = None,
    empty_value: tl.constexpr = None,
):
    """Sum in the prepared tile's dtype, with the same tree as reduce(input, axis, add)."""
    return reduce(input, axis, add, reduction_ordering, empty_value)
