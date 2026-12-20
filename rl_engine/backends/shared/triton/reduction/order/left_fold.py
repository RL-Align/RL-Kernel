# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton implementation of the LEFT_FOLD ordering."""

import triton
import triton.language as tl


@triton.jit
def _fold_chunk(values, DIM: tl.constexpr, combine_fn: tl.constexpr, acc=None):
    """Continue one left fold, using the first value only when there is no carry."""
    SHAPE: tl.constexpr = values.shape[:DIM] + (1,) + values.shape[DIM + 1 :]
    indices = tl.full(SHAPE, 0, tl.int32)
    FIRST: tl.constexpr = acc is None
    if FIRST:
        acc = tl.gather(values, indices, DIM)
    WIDTH: tl.constexpr = values.shape[DIM]
    GROUP: tl.constexpr = 32 if WIDTH > 32 else WIDTH
    # Gather neighboring terms together and broadcast their offsets along the other axes.
    offsets = tl.arange(0, GROUP)
    for i in tl.static_range(len(values.shape) - 1):
        offsets = tl.expand_dims(offsets, 0 if i < DIM else -1)
    offsets = indices + offsets
    for start in range(0, WIDTH, GROUP):
        terms = tl.gather(values, offsets + start, DIM)
        if not FIRST or start != 0:
            acc = combine_fn(acc, tl.gather(terms, indices, DIM))
        for index in tl.static_range(1, GROUP):
            acc = combine_fn(acc, tl.gather(terms, indices + index, DIM))
    return acc


@triton.jit
def _left_fold(input, axis: tl.constexpr, combine_fn: tl.constexpr):
    """Start with the first element and fold the rest of the axis from left to right."""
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

    # Gathering from a full 32K FP32 row can require 128 KiB of shared memory.
    # Carry the running value into each chunk so no partial sums are regrouped.
    CHUNK: tl.constexpr = 16384
    if len(values.shape) == 1 and values.numel > CHUNK:
        blocks = tl.reshape(values, (values.numel // CHUNK, CHUNK))
        indices = tl.full((1, CHUNK), 0, tl.int32)
        first = tl.reshape(tl.gather(blocks, indices, 0), (CHUNK,))
        acc = _fold_chunk(first, 0, combine_fn)
        for block in range(1, values.numel // CHUNK):
            terms = tl.reshape(tl.gather(blocks, indices + block, 0), (CHUNK,))
            acc = _fold_chunk(terms, 0, combine_fn, acc)
    else:
        acc = _fold_chunk(values, DIM, combine_fn)
    return tl.reshape(acc, OUTPUT_SHAPE)
