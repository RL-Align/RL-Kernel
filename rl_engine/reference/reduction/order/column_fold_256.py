# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch reference for the COLUMN_FOLD_256 ordering."""

from math import prod

from torch import Tensor

from rl_engine.reference.reduction.order.combiners import Combine


def _fold_columns(rows: Tensor, combine_fn: Combine) -> Tensor:
    """Start each column at its first input, fold later blocks, then merge the columns."""
    n_rows, width = rows.shape
    cols = 256 if width > 256 else width
    if width > 256:
        n_blocks = width // cols
        blocks = rows.reshape(n_rows, n_blocks, cols)
        # Triton's gather selects this same block for every row and column.
        columns = blocks[:, 0, :]
        for block in range(1, n_blocks):
            terms = blocks[:, block, :]
            columns = combine_fn(columns, terms)
    else:
        columns = rows

    # Split the first and second halves on every round: (0, 128), then (0, 64), ...
    for stage in range(8):
        if cols > (128 >> stage):
            halves = columns.reshape(n_rows, 2, columns.shape[1] // 2)
            left, right = halves.permute(0, 2, 1).unbind(dim=-1)
            columns = combine_fn(left, right)
    return columns.reshape(n_rows)


def _column_fold_256(input: Tensor, axis: int | None, combine_fn: Combine) -> Tensor:
    """Apply the column fold along the selected axis of a prepared tile."""
    if input.ndim == 0:
        if axis not in (None, 0, -1):
            raise IndexError("axis out of range")
        return input
    elif axis is None:
        rows = input.reshape(1, input.numel())
        return _fold_columns(rows, combine_fn).reshape(())
    else:
        rank = input.ndim
        if not -rank <= axis < rank:
            raise IndexError("axis out of range")
        dim = (axis + rank) % rank
        width = input.shape[dim]
        n_rows = input.numel() // width
        if dim == rank - 1:
            rows = input.reshape(n_rows, width)
        else:
            # Collapse dimensions on either side of the axis before moving it last.
            outer = prod(input.shape[:dim])
            inner = prod(input.shape[dim + 1 :])
            tile = input.reshape(outer, width, inner)
            rows = tile.permute(0, 2, 1).reshape(n_rows, width)
        return _fold_columns(rows, combine_fn).reshape(input.shape[:dim] + input.shape[dim + 1 :])
