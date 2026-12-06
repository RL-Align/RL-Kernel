# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions on a tile held by one Triton program."""

import builtins

import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction.order.column_fold_256 import _column_fold_256
from rl_engine.backends.shared.triton.reduction.order.combiners import add, mul
from rl_engine.contracts.operators import ordered_reduction as contract

__all__ = ["add", "mul", "reduce", "sum"]


@triton.jit
def reduce(
    input,
    axis: tl.constexpr,
    combine_fn: tl.constexpr,
    reduction_ordering: tl.constexpr = None,
):
    """Reduce a prepared tile along the selected axis."""
    order: tl.constexpr = (
        contract.ReductionOrdering.COLUMN_FOLD_256.value
        if reduction_ordering is None
        else reduction_ordering
    )
    # Referencing each JIT function here lets Triton track changes to its implementation.
    implementations: tl.constexpr = builtins.dict(COLUMN_FOLD_256=_column_fold_256)
    implementation: tl.constexpr = implementations.get(tl.constexpr(order).value)
    tl.static_assert(implementation is not None, "unknown reduction_ordering")
    return implementation(input, axis, combine_fn)


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = None,
):
    """Sum in the prepared tile's dtype, with the same tree as reduce(input, axis, add)."""
    return reduce(input, axis, add, reduction_ordering)
