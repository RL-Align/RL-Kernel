# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Eager PyTorch references for the in-kernel Triton ordered reductions.

Import ``ordered`` from ``rl_engine.reference.reduction``. To compare the two
backends, prepare the same values, dtype and padding, then pass the same axis
and ordering. Omitting the ordering selects ``INNER_TREE``. A scalar or a
width-one reduction may share storage with the input. Clone the result before
modifying it in place if the input must stay unchanged.
"""

from collections.abc import Callable

from torch import Tensor

from rl_engine.contracts.operators.ordered_reduction import DEFAULT_ORDERING
from rl_engine.reference.reduction import ReductionOrdering
from rl_engine.reference.reduction.order.column_fold_256 import _column_fold_256
from rl_engine.reference.reduction.order.combiners import Combine, add, mul
from rl_engine.reference.reduction.order.inner_tree import _inner_tree
from rl_engine.reference.reduction.order.left_fold import _left_fold

__all__ = ["ReductionOrdering", "add", "mul", "reduce", "sum"]

_IMPLEMENTATIONS: dict[
    ReductionOrdering | None, Callable[[Tensor, int | None, Combine], Tensor]
] = {
    ReductionOrdering.COLUMN_FOLD_256: _column_fold_256,
    ReductionOrdering.LEFT_FOLD: _left_fold,
    ReductionOrdering.INNER_TREE: _inner_tree,
}
_IMPLEMENTATIONS[None] = _IMPLEMENTATIONS[DEFAULT_ORDERING]


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: ReductionOrdering | None = DEFAULT_ORDERING,
) -> Tensor:
    """Reduce a prepared tensor along one axis with a pure elementwise binary callable.

    ``axis`` selects the dimension to remove. Negative axes count from the end.
    Pass ``None`` explicitly to reduce every element in logical row-major order.
    Supply the same prepared tile as Triton, including values for masked lanes.
    A zero or non-power-of-two reduction width raises ``ValueError``. Other axes
    may be empty. The result retains the input device and dtype and has the
    remaining dimensions. Reducing all elements gives a scalar tensor.

    The caller chooses the input dtype and an elementwise ``combine_fn(left, right)``
    that preserves it. The strategy calls that function directly. To compare with
    Triton, supply equivalent arithmetic on the same prepared values and pass the
    same ``ReductionOrdering`` member, or ``None`` for the shared default.
    """
    implementation = _IMPLEMENTATIONS.get(reduction_ordering)
    if implementation is None:
        raise ValueError("unknown reduction_ordering")
    rank = input.ndim
    if rank == 0:
        if axis not in (None, 0, -1):
            raise IndexError("axis out of range")
        return input
    if axis is not None and not -rank <= axis < rank:
        raise IndexError("axis out of range")

    width = input.numel() if axis is None else input.shape[axis]
    if width == 0:
        raise ValueError("ordered reductions require a nonempty reduction axis")
    if width & (width - 1):
        raise ValueError("ordered reductions require a power-of-two tile width")
    return implementation(input, axis, combine_fn)


def sum(
    input: Tensor,
    axis: int | None = None,
    reduction_ordering: ReductionOrdering | None = DEFAULT_ORDERING,
) -> Tensor:
    """Sum a prepared tile using ``reduce(input, axis, add, reduction_ordering)``.

    Supply a tile with a positive power-of-two reduction width. Omitting
    ``axis`` sums the whole tensor to a scalar. For one FP32 sum per
    matrix row, use ``ordered.sum(x.to(torch.float32), axis=-1)``. To reproduce
    a particular Triton tree, pass its ``ReductionOrdering`` member as
    ``reduction_ordering``.
    """
    return reduce(input, axis, add, reduction_ordering)
