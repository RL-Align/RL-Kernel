# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Eager PyTorch references for the in-kernel Triton ordered reductions.

Import ``ordered`` from ``rl_engine.reference.reduction``. To compare the two
backends, prepare the same values, dtype and padding, then pass the same axis
and ordering. Omitting the ordering selects ``COLUMN_FOLD_256``.
"""

from torch import Tensor

from rl_engine.reference.reduction import ReductionOrdering
from rl_engine.reference.reduction.order.column_fold_256 import _column_fold_256
from rl_engine.reference.reduction.order.combiners import Combine, add, mul

__all__ = ["ReductionOrdering", "add", "mul", "reduce", "sum"]

_IMPLEMENTATIONS = {ReductionOrdering.COLUMN_FOLD_256: _column_fold_256}


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: ReductionOrdering | None = None,
) -> Tensor:
    """Reduce a tensor along one axis with a pure elementwise binary callable.

    ``axis`` selects the dimension to remove. Negative axes count from the end.
    Pass ``None`` explicitly to reduce every element in logical row-major order.
    The result retains the input device and dtype and has the remaining
    dimensions. Reducing all elements gives a scalar tensor.

    The caller chooses the input dtype and an elementwise ``combine_fn(left, right)``
    that preserves it. The strategy calls that function directly. To compare with
    Triton, supply equivalent arithmetic on the same prepared values and pass the
    same ``ReductionOrdering`` member, or ``None`` for the shared default.

    A non-callable combiner raises ``TypeError``. A zero-length reduction axis
    raises ``ValueError``. Along axis 1, shape ``(2, 0)`` has two empty rows
    and raises this error. Shape ``(0, 3)`` has no output rows and returns
    shape ``(0,)``.
    """
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    if reduction_ordering is None:
        reduction_ordering = ReductionOrdering.COLUMN_FOLD_256
    implementation = _IMPLEMENTATIONS.get(reduction_ordering)
    if implementation is None:
        if isinstance(reduction_ordering, ReductionOrdering):
            raise NotImplementedError(f"Missing PyTorch reduction for {reduction_ordering.value}")
        raise ValueError(f"Unknown reduction_ordering {reduction_ordering!r}")
    if input.numel() == 0:
        if axis is None or input.size(axis) == 0:
            raise ValueError("ordered reductions require a nonempty reduction axis")
        return input.select(axis, 0)  # No output rows need a combine.
    return implementation(input, axis, combine_fn)


def sum(
    input: Tensor,
    axis: int | None = None,
    reduction_ordering: ReductionOrdering | None = None,
) -> Tensor:
    """Sum in the input dtype using ``reduce(input, axis, torch.add, reduction_ordering)``.

    Omitting ``axis`` sums the whole tensor to a scalar. For one FP32 sum per
    matrix row, use ``ordered.sum(x.to(torch.float32), axis=-1)``. To reproduce
    a particular Triton tree, pass its ``ReductionOrdering`` member as
    ``reduction_ordering``. The empty-axis rules are the same as for ``reduce``.
    """
    return reduce(input, axis, add, reduction_ordering)
