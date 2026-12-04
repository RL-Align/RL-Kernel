# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared ordering enum and empty-axis semantics for ordered reductions."""

from enum import Enum

import torch


class ReductionOrdering(str, Enum):
    """Each strategy PR adds its member alongside its PyTorch and Triton implementations."""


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
