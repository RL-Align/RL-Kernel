# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Eager PyTorch references for the in-kernel Triton ordered reductions.

Import ``ordered`` from ``rl_engine.reference.reduction``. To compare the two
backends, prepare the same values, dtype and padding, then pass the same axis
and ordering. Omitting the ordering selects ``COLUMN_FOLD_256``.
"""

from torch import Tensor

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering
from rl_engine.reference.reduction.order.column_fold_256 import _column_fold_256
from rl_engine.reference.reduction.order.combiners import Combine, _prepare_operands, add, mul

__all__ = ["add", "mul", "reduce", "sum"]

_IMPLEMENTATIONS = {ReductionOrdering.COLUMN_FOLD_256: _column_fold_256}


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: str | None = None,
) -> Tensor:
    """Reduce a tensor along one axis with a pure elementwise binary callable.

    ``axis`` selects the dimension to remove. Negative axes count from the end.
    Pass ``None`` explicitly to reduce every element in logical row-major order.
    The result retains the input device and dtype and has the remaining
    dimensions. Reducing all elements gives a scalar tensor.

    ``combine_fn(left, right)`` must return a tensor of the same dtype as its
    operands. Use ``torch.add`` or ``torch.mul`` for the built-ins. Pass the
    same enum member's ``.value`` as ``reduction_ordering`` on both backends to
    fix the operand order, or ``None`` for the shared default.

    A non-callable combiner raises ``TypeError``. A zero-length reduction axis
    raises ``ValueError``. Along axis 1, shape ``(2, 0)`` has two empty rows
    and raises this error. Shape ``(0, 3)`` has no output rows and returns
    shape ``(0,)``.
    """
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    order = (
        ReductionOrdering.COLUMN_FOLD_256
        if reduction_ordering is None
        else ReductionOrdering(reduction_ordering)
    )
    values = input.reshape(1) if input.ndim == 0 else input
    rows = values.reshape(-1) if axis is None else values.movedim(axis, -1)
    if rows.shape[-1] == 0:
        raise ValueError("ordered reductions require a nonempty reduction axis")
    implementation = _IMPLEMENTATIONS.get(order)
    if implementation is None:
        raise NotImplementedError(f"Missing PyTorch reduction for {order.value}")
    operands, combine_fn = _prepare_operands(rows, combine_fn)
    result = implementation(operands, combine_fn)
    if operands.dtype != rows.dtype:
        return result.view(rows.dtype)
    return result


def sum(
    input: Tensor,
    axis: int | None = None,
    reduction_ordering: str | None = None,
) -> Tensor:
    """Sum in the input dtype using ``reduce(input, axis, torch.add, reduction_ordering)``.

    Omitting ``axis`` sums the whole tensor to a scalar. For one FP32 sum per
    matrix row, use ``ordered.sum(x.to(torch.float32), axis=-1)``. To reproduce
    a particular Triton tree, pass its strategy's string value as
    ``reduction_ordering``. The empty-axis rules are the same as for ``reduce``.
    """
    return reduce(input, axis, add, reduction_ordering)
