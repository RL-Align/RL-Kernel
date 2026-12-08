# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch reference for the LEFT_FOLD ordering."""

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

    acc = values.narrow(dim, 0, 1)
    for index in range(1, values.shape[dim]):
        acc = combine_fn(acc, values.narrow(dim, index, 1))
    return acc.reshape(output_shape)
