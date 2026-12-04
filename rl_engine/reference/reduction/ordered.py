# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch entry points for the ordered-reduction strategies in RFC #728."""

from collections.abc import Callable

import torch
from torch import Tensor

from rl_engine.contracts.operators.ordered_reduction import (
    DEFAULT_ORDERING,
    ReductionOrdering,
    empty_result,
)

Combine = Callable[[Tensor, Tensor], Tensor]
# Each strategy takes the rows with the reduction axis last and the original combiner.
_IMPLEMENTATIONS: dict[ReductionOrdering, Callable[[Tensor, Combine], Tensor]] = {}


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: str | None = None,
    empty_value=None,
) -> Tensor:
    """Reduce one axis in the input dtype. An explicit None axis flattens in logical order."""
    order = ReductionOrdering(
        DEFAULT_ORDERING if reduction_ordering is None else reduction_ordering
    )
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    if input.numel() == 0:
        return empty_result(input, axis, empty_value)
    if axis is None:
        rows = input.reshape(-1)
    else:
        values = input if input.ndim else input.reshape(1)
        rows = values.movedim(axis, -1)

    implementation = _IMPLEMENTATIONS.get(order)
    if implementation is None:
        raise NotImplementedError(f"Missing PyTorch reduction for {order.value}")
    return implementation(rows, combine_fn)


def sum(
    input: Tensor, axis: int | None = None, reduction_ordering: str | None = None, empty_value=None
) -> Tensor:
    """Sum using built-in addition. Cast the input before calling to change precision."""
    return reduce(input, axis, torch.add, reduction_ordering, empty_value)
