# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch entry points for the ordered-reduction strategies in RFC #728."""

from collections.abc import Callable

import torch
from torch import Tensor

Combine = Callable[[Tensor, Tensor], Tensor]


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: str | None = None,
    empty_value=None,
    axis_is_empty: bool = False,
) -> Tensor:
    """Reduce one axis with the supplied elementwise combiner."""
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    if axis_is_empty or input.numel() == 0:
        values = input.reshape(1) if input.ndim == 0 else input
        rows = values.reshape(-1) if axis is None else values.movedim(axis, -1)
        if not axis_is_empty and rows.shape[-1] > 0:
            return rows[..., 0]  # There are no output rows.
        if empty_value is None:
            raise ValueError("empty_value is required when the reduction axis has length zero")
        # The empty slice keeps the fill connected to the input for autograd.
        fill = input.new_full((*rows.shape[:-1], 1), empty_value)
        return torch.cat((rows[..., :0], fill), dim=-1)[..., 0]

    # TODO: Dispatch nonempty inputs when the first strategy lands.
    raise NotImplementedError("No ordered reduction strategy is implemented yet")


def sum(
    input: Tensor,
    axis: int | None = None,
    reduction_ordering: str | None = None,
    empty_value=None,
    axis_is_empty: bool = False,
) -> Tensor:
    """Sum using built-in addition. Cast the input before calling to change precision."""
    return reduce(
        input, axis, torch.add, reduction_ordering, empty_value, axis_is_empty=axis_is_empty
    )
