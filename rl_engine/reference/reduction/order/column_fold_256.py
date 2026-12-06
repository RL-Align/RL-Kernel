# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch reference for the COLUMN_FOLD_256 ordering."""

import torch
from torch import Tensor

from rl_engine.reference.reduction.order.combiners import Combine


def _combine_prefix(left: Tensor, right: Tensor, combine_fn: Combine) -> Tensor:
    """Merge occupied pairs, carrying any unpaired left values into the next round."""
    count = right.shape[-1]
    if left.shape[-1] == count:
        return combine_fn(left, right)
    merged = combine_fn(left[..., :count], right)
    return torch.cat((merged, left[..., count:]), dim=-1)


def _fold_columns(rows: Tensor, combine_fn: Combine) -> Tensor:
    """Start each occupied column at its first input, then merge totals at halving distances."""
    columns = rows[..., :256]
    for offset in range(256, rows.shape[-1], 256):
        columns = _combine_prefix(columns, rows[..., offset : offset + 256], combine_fn)
    for distance in (128, 64, 32, 16, 8, 4, 2, 1):
        if columns.shape[-1] > distance:
            columns = _combine_prefix(columns[..., :distance], columns[..., distance:], combine_fn)
    return columns[..., 0]


def _column_fold_256(input: Tensor, axis: int | None, combine_fn: Combine) -> Tensor:
    """Apply the column fold along the selected axis of the prepared input."""
    rows = input if axis is None else input.movedim(axis, -1)
    if rows.ndim == 0:
        return rows
    if axis is None:
        rows = rows.reshape(-1)
    return _fold_columns(rows, combine_fn)
