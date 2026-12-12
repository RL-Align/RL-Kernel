# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch reference for the INNER_TREE ordering."""

import torch
from torch import Tensor

from rl_engine.reference.reduction.order.combiners import Combine


def _inner_tree(input: Tensor, axis: int | None, combine_fn: Combine) -> Tensor:
    """Pair adjacent terms on each round and carry an unpaired tail unchanged."""
    if input.ndim == 0:
        if axis not in (None, 0, -1):
            raise IndexError("axis out of range")
        return input
    if axis is not None and not -input.ndim <= axis < input.ndim:
        raise IndexError("axis out of range")
    values = input.reshape(-1) if axis is None else input.movedim(axis, -1)
    if values.shape[-1] == 0:
        raise ValueError("ordered reductions require a nonempty reduction axis")
    if input.numel() == 0:
        return values[..., 0]
    while values.shape[-1] > 1:
        length = values.shape[-1]
        pairs = combine_fn(values[..., : length - 1 : 2], values[..., 1:length:2])
        # An unpaired value has not participated in an operation this round.
        values = torch.cat((pairs, values[..., -1:]), dim=-1) if length % 2 else pairs
    return values[..., 0]
