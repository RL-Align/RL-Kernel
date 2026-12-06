# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch entry points for the ordered-reduction strategies in RFC #728."""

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
    """Reduce a nonempty axis with the supplied elementwise combiner."""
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
    """Sum using built-in addition. Cast the input before calling to change precision."""
    return reduce(input, axis, add, reduction_ordering)
