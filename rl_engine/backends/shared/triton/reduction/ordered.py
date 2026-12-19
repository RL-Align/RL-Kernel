# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions for tiles already loaded or computed in one Triton program.

Import ``ordered`` from ``rl_engine.backends.shared.triton.reduction`` at module
scope and call its helpers inside ``@triton.jit``. The caller prepares the tile,
including its dtype and masked lanes. Every lane participates. A caller
splitting a row across programs also merges their partial results.

Omitting the ordering selects ``COLUMN_FOLD_256``.
"""

import builtins

import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ReductionOrdering
from rl_engine.backends.shared.triton.reduction.order.column_fold_256 import _column_fold_256
from rl_engine.backends.shared.triton.reduction.order.combiners import add, mul
from rl_engine.backends.shared.triton.reduction.order.inner_tree import _inner_tree
from rl_engine.backends.shared.triton.reduction.order.left_fold import _left_fold
from rl_engine.contracts.operators import ordered_reduction as contract

__all__ = ["ReductionOrdering", "add", "mul", "reduce", "sum"]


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
    order: tl.constexpr = (
        contract.ReductionOrdering.COLUMN_FOLD_256
        if reduction_ordering is None
        else reduction_ordering
    )
    # Referencing each JIT function here lets Triton track changes to its implementation.
    implementations: tl.constexpr = builtins.dict()
    implementations.setdefault(contract.ReductionOrdering.COLUMN_FOLD_256, _column_fold_256)
    implementations.setdefault(contract.ReductionOrdering.LEFT_FOLD, _left_fold)
    implementations.setdefault(contract.ReductionOrdering.INNER_TREE, _inner_tree)
    # Look up the enum itself. Triton 3.4's constexpr wrapper is unhashable.
    implementation: tl.constexpr = implementations.get(tl.constexpr(order).value)
    tl.static_assert(implementation is not None, "unknown reduction_ordering")
    return implementation(input, axis, combine_fn)


@triton.jit
def sum(
    input,
    axis: tl.constexpr = None,
    reduction_ordering: tl.constexpr = None,
):
    """Sum a prepared tile using ``reduce(input, axis, add, reduction_ordering)``.

    Supply a tile with a positive power-of-two reduction width. With
    ``axis=None`` the result is a scalar. For one FP32 sum per row of a
    matrix, use ``ordered.sum(tile.to(tl.float32), axis=-1)``. Each addition
    uses the prepared dtype. Pass a ``ReductionOrdering`` member for
    ``reduction_ordering`` to select the same tree as the PyTorch reference.
    """
    return reduce(input, axis, add, reduction_ordering)
