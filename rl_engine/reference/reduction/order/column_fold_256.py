# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch reference for the COLUMN_FOLD_256 ordering."""

import torch
from torch import Tensor

from rl_engine.reference.reduction.order.combiners import Combine


def _combine_prefix(left: Tensor, right: Tensor, combine: Combine) -> Tensor:
    """Merge occupied pairs, carrying any unpaired left values into the next round."""
    count = right.shape[-1]
    if left.shape[-1] == count:
        return combine(left, right)
    merged = combine(left[..., :count], right)
    return torch.cat((merged, left[..., count:]), dim=-1)


def _column_fold_256(rows: Tensor, combine: Combine) -> Tensor:
    """Start each column at its first input, fold later blocks, then merge the columns."""
    columns = rows[..., :256]
    for offset in range(256, rows.shape[-1], 256):
        columns = _combine_prefix(columns, rows[..., offset : offset + 256], combine)
    for distance in (128, 64, 32, 16, 8, 4, 2, 1):
        if columns.shape[-1] > distance:
            columns = _combine_prefix(columns[..., :distance], columns[..., distance:], combine)
    return columns[..., 0]
