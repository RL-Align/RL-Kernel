# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton implementation of the LEFT_FOLD ordering."""

import triton
import triton.language as tl


@triton.jit
def _left_fold(input, axis: tl.constexpr, combine_fn: tl.constexpr, initial=None):
    """Fold in input order. Supply the preceding tile's result to continue a row."""
    RANK: tl.constexpr = len(input.shape)
    if RANK == 0 or axis is None:
        tl.static_assert(axis is None or axis == 0 or axis == -1, "axis out of range")
        # Triton 3.4 needs a block before it can gather from a scalar.
        values = tl.expand_dims(input, 0) if RANK == 0 else tl.reshape(input, (input.numel,))
        DIM: tl.constexpr = 0
        OUTPUT_SHAPE: tl.constexpr = ()
    else:
        tl.static_assert(-RANK <= axis and axis < RANK, "axis out of range")
        AXIS: tl.constexpr = (axis + RANK) % RANK
        OUTPUT_SHAPE: tl.constexpr = input.shape[:AXIS] + input.shape[AXIS + 1 :]
        if input.shape[AXIS] == input.numel:
            # Gather on a single row when all other dimensions are singleton.
            values = tl.reshape(input, (input.numel,))
            DIM: tl.constexpr = 0
        else:
            values = input
            DIM: tl.constexpr = AXIS

    SHAPE: tl.constexpr = values.shape[:DIM] + (1,) + values.shape[DIM + 1 :]
    indices = tl.full(SHAPE, 0, tl.int32)
    if initial is None:
        acc = tl.gather(values, indices, DIM)
        START: tl.constexpr = 1
    else:
        acc = tl.reshape(tl.expand_dims(initial, 0), SHAPE)
        START: tl.constexpr = 0
    # Carry each rounded result to the next step without unrolling long rows.
    for index in range(START, values.shape[DIM]):
        acc = combine_fn(acc, tl.gather(values, indices + index, DIM))
    return tl.reshape(acc, OUTPUT_SHAPE)
