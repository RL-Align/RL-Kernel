# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Names and empty-axis semantics shared by the two ordered-reduction backends."""

from enum import Enum

import torch


class ReductionOrdering(str, Enum):
    """Pass a member's string value as a compile-time argument to a fused kernel."""

    LEFT_FOLD = "LEFT_FOLD"
    INNER_TREE = "INNER_TREE"
    COLUMN_FOLD_256 = "COLUMN_FOLD_256"


# The RFC reference uses this provisional default until task 5 compares all three trees.
DEFAULT_ORDERING = ReductionOrdering.COLUMN_FOLD_256.value


def empty_result(input: torch.Tensor, axis: int | None, empty_value=None) -> torch.Tensor:
    """Handle a zero-element input before launching a kernel that requires a real tile."""
    if input.numel() != 0:
        raise ValueError("empty_result requires a zero-element input")
    rows = input.reshape(-1) if axis is None else input.movedim(axis, -1)
    if rows.shape[-1]:
        # Shape (0, N) reduced over N has no output rows. No fill value is needed.
        return rows[..., 0]
    if empty_value is None:
        raise ValueError("empty_value is required when the reduction axis has length zero")
    # Concatenating one fill column keeps the empty input connected to eager autograd.
    fill = input.new_full((*rows.shape[:-1], 1), empty_value)
    return torch.cat((rows, fill), dim=-1)[..., 0]
