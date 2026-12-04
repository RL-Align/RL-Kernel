# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch entry points for the ordered-reduction strategies in RFC #728."""

from collections.abc import Callable

import torch
from torch import Tensor

from rl_engine.contracts.operators.ordered_reduction import empty_result

Combine = Callable[[Tensor, Tensor], Tensor]


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: str | None = None,
    empty_value=None,
) -> Tensor:
    """Reduce one axis with the supplied elementwise combiner."""
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    if input.numel() == 0:
        return empty_result(input, axis, empty_value)
    # TODO: Dispatch nonempty inputs when the first strategy lands.
    raise NotImplementedError("No ordered reduction strategy is implemented yet")


def sum(
    input: Tensor, axis: int | None = None, reduction_ordering: str | None = None, empty_value=None
) -> Tensor:
    """Sum using built-in addition. Cast the input before calling to change precision."""
    return reduce(input, axis, torch.add, reduction_ordering, empty_value)
