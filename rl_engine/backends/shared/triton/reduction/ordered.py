# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered reductions for tiles already loaded or computed in one Triton program.

Import ``ordered`` from ``rl_engine.backends.shared.triton.reduction`` at module
scope and call its helpers inside ``@triton.jit``. The caller prepares the tile,
including its dtype and masked lanes. Every lane participates. A caller
splitting a row across programs also merges their partial results.

A reduction needs a registered strategy. While the registry is empty, compiling
a call to ``sum`` or ``reduce`` raises a Triton static assertion.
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
    of a two-dimensional tile. Compiling this call with an empty strategy
    registry triggers a static assertion.
    """
    # TODO: Dispatch on reduction_ordering when the first strategy lands.
    tl.static_assert(False, "No ordered reduction strategy is implemented yet")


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
