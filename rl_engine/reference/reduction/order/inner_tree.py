# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch reference for the INNER_TREE ordering."""

from torch import Tensor

from rl_engine.reference.reduction.order.combiners import Combine


def _inner_tree(input: Tensor, axis: int | None, combine_fn: Combine) -> Tensor:
    """Pair adjacent terms on each round of a caller-prepared tile."""
    values = input.reshape(-1) if axis is None else input.movedim(axis, -1)
    if input.numel() == 0:
        return values[..., 0]
    while values.shape[-1] > 1:
        values = combine_fn(values[..., ::2], values[..., 1::2])
    return values[..., 0]
