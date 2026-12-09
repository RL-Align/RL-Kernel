# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch reference for the LEFT_FOLD ordering."""

from functools import reduce

from torch import Tensor

from rl_engine.reference.reduction.order.combiners import Combine


def _left_fold(input: Tensor, axis: int | None, combine_fn: Combine) -> Tensor:
    """Start with the first element and fold the rest of the axis from left to right."""
    rank = input.ndim
    if rank == 0 or axis is None:
        if axis not in (None, 0, -1):
            raise IndexError("axis out of range")
        values = input.reshape(-1)
        dim = 0
        output_shape = ()
    else:
        if not -rank <= axis < rank:
            raise IndexError("axis out of range")
        axis = (axis + rank) % rank
        output_shape = input.shape[:axis] + input.shape[axis + 1 :]
        if input.shape[axis] == input.numel():
            values = input.reshape(-1)
            dim = 0
        else:
            values = input
            dim = axis

    width = values.shape[dim]
    if width <= 1:
        return values.narrow(dim, 0, 1).reshape(output_shape)

    # Split into singleton views in batches, carrying the same accumulator across batches.
    batch_width = 256
    first = values if width <= batch_width else values.narrow(dim, 0, batch_width)
    acc = reduce(combine_fn, first.split(1, dim))
    for start in range(batch_width, width, batch_width):
        terms = values.narrow(dim, start, min(batch_width, width - start))
        acc = reduce(combine_fn, terms.split(1, dim), acc)
    return acc.reshape(output_shape)
