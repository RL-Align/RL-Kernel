# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton implementation of the COLUMN_FOLD_256 ordering."""

import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction.order._common import _combine_pairs, _reshape_result


@triton.jit
def _fold_columns(rows, combine_fn: tl.constexpr):
    """Start each column at its first input, fold later blocks, then merge the columns."""
    ROWS: tl.constexpr = rows.shape[0]
    WIDTH: tl.constexpr = rows.shape[1]
    COLS: tl.constexpr = 256 if WIDTH > 256 else WIDTH
    if WIDTH > 256:
        BLOCKS: tl.constexpr = WIDTH // COLS
        blocks = tl.reshape(rows, (ROWS, BLOCKS, COLS))
        block_indices = tl.full((ROWS, 1, COLS), 0, tl.int32)
        columns = tl.reshape(tl.gather(blocks, block_indices, 1), (ROWS, COLS))
        for block in range(1, BLOCKS):
            terms = tl.reshape(tl.gather(blocks, block_indices + block, 1), (ROWS, COLS))
            columns = combine_fn(columns, terms)
    else:
        columns = rows

    # Split the first and second halves on every round: (0, 128), then (0, 64), ...
    for stage in tl.static_range(8):
        if COLS > (128 >> stage):
            halves = tl.reshape(columns, (ROWS, 2, columns.shape[1] // 2))
            columns = _combine_pairs(halves, 1, combine_fn)
    return tl.reshape(columns, (ROWS,))


@triton.jit
def _column_fold_256(input, axis: tl.constexpr, combine_fn: tl.constexpr):
    """Apply the column fold along the selected axis of a tile."""
    if len(input.shape) == 0:
        tl.static_assert(axis is None or (axis == 0 or axis == -1), "axis out of range")
        return input
    elif axis is None:
        rows = tl.reshape(input, (1, input.numel))
        return _reshape_result(_fold_columns(rows, combine_fn), ())
    else:
        RANK: tl.constexpr = len(input.shape)
        tl.static_assert(-RANK <= axis and axis < RANK, "axis out of range")
        DIM: tl.constexpr = (axis + RANK) % RANK
        WIDTH: tl.constexpr = input.shape[DIM]
        ROWS: tl.constexpr = input.numel // WIDTH
        if DIM == RANK - 1:
            rows = tl.reshape(input, (ROWS, WIDTH))
        else:
            # Collapse dimensions on either side of the axis before moving it last.
            INNER: tl.constexpr = tl.block_type(input.dtype, input.shape[DIM + 1 :]).numel
            tile = tl.reshape(input, (ROWS // INNER, WIDTH, INNER))
            rows = tl.reshape(tl.permute(tile, (0, 2, 1)), (ROWS, WIDTH))
        OUTPUT_SHAPE: tl.constexpr = input.shape[:DIM] + input.shape[DIM + 1 :]
        return _reshape_result(_fold_columns(rows, combine_fn), OUTPUT_SHAPE)
