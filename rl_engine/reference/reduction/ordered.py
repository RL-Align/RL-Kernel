# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Eager PyTorch references for the in-kernel Triton ordered reductions.

Import ``ordered`` from ``rl_engine.reference.reduction``. To compare the two
backends, prepare the same values, dtype and padding, then pass the same axis
and ordering. A nonempty input needs an explicit registered strategy until the
release default is selected.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

# A combiner takes two partial results and returns one tensor of the same shape and dtype.
Combine = Callable[[Tensor, Tensor], Tensor]


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: str | None = None,
) -> Tensor:
    """Reduce a tensor along one axis with a pure elementwise binary callable.

    ``axis`` selects the dimension to remove. Negative axes count from the end.
    Pass ``None`` explicitly to reduce every element in logical row-major order.
    The result retains the input device and dtype and has the remaining
    dimensions. Reducing all elements gives a scalar tensor.

    ``combine_fn(left, right)`` must return a tensor of the same dtype as its
    operands. Use ``torch.add`` or ``torch.mul`` for the built-ins. Pass the
    same enum member's ``.value`` as ``reduction_ordering`` on both backends to
    fix the operand order, or ``None`` for the shared default.

    A non-callable combiner raises ``TypeError``. A zero-length reduction axis
    raises ``ValueError``. Along axis 1, shape ``(2, 0)`` has two empty rows
    and raises this error. Shape ``(0, 3)`` has no output rows and returns
    shape ``(0,)``. Nonempty inputs need an explicit registered strategy.
    """
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    if input.numel() == 0:
        rows = input.reshape(-1) if axis is None else input.movedim(axis, -1)
        if rows.shape[-1] == 0:
            raise ValueError("ordered reductions require a nonempty reduction axis")
        return rows[..., 0]  # The reduction axis has values, but there are no output rows.

    if reduction_ordering != ReductionOrdering.INNER_TREE.value:
        raise NotImplementedError(f"Unknown ordered reduction strategy: {reduction_ordering!r}")

    values = input.reshape(-1) if axis is None else input.movedim(axis, -1)
    while values.shape[-1] > 1:
        length = values.shape[-1]
        pairs = combine_fn(values[..., : length - 1 : 2], values[..., 1:length:2])
        # An unpaired value has not participated in an operation this round.
        values = torch.cat((pairs, values[..., -1:]), dim=-1) if length % 2 else pairs
    return values[..., 0]


def sum(
    input: Tensor,
    axis: int | None = None,
    reduction_ordering: str | None = None,
) -> Tensor:
    """Sum in the input dtype using ``reduce(input, axis, torch.add, reduction_ordering)``.

    Omitting ``axis`` sums the whole tensor to a scalar. For one FP32 sum per
    matrix row, use ``ordered.sum(x.to(torch.float32), axis=-1)``. To reproduce
    a particular Triton tree, pass its strategy's string value as
    ``reduction_ordering``. The empty-axis rules are the same as for ``reduce``.
    """
    return reduce(input, axis, torch.add, reduction_ordering)
