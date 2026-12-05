# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Eager PyTorch references for the in-kernel Triton ordered reductions.

Import ``ordered`` from ``rl_engine.reference.reduction``. To compare the two
backends, prepare the same values, dtype and padding, then pass the same axis
and ordering. ``LEFT_FOLD`` visits each element of the selected axis in order.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

# A combiner takes two partial results and returns one tensor of the same shape and dtype.
Combine = Callable[[Tensor, Tensor], Tensor]
_SIGNED_STORAGE = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}


def _left_fold(rows: Tensor, combine: Combine) -> Tensor:
    """Fold the last axis from left to right, rounding each step in the input dtype."""
    dtype = rows.dtype
    if dtype in _SIGNED_STORAGE and (combine is torch.add or combine is torch.mul):
        # Modular addition and multiplication have the same low bits in signed storage.
        # PyTorch has limited kernel coverage for these unsigned types.
        rows = rows.view(_SIGNED_STORAGE[dtype])

    first = rows[..., 0]
    if combine is torch.add:
        if dtype == torch.bool:
            combine = torch.logical_xor  # Addition at Triton's one-bit storage width.
        acc = combine(torch.zeros_like(first), first)
    elif combine is torch.mul:
        acc = combine(torch.ones_like(first), first)
    else:
        acc = first
    for index in range(1, rows.shape[-1]):
        acc = combine(acc, rows[..., index])
    return acc.view(dtype) if rows.dtype != dtype else acc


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
    shape ``(0,)``. For ``LEFT_FOLD``, built-in addition and multiplication start
    from positive zero and one, respectively. A custom callable starts from the
    first input value.
    """
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    values = input.reshape(1) if input.ndim == 0 else input
    rows = values.reshape(-1) if axis is None else values.movedim(axis, -1)
    if rows.shape[-1] == 0:
        raise ValueError("ordered reductions require a nonempty reduction axis")
    order = (
        ReductionOrdering.LEFT_FOLD
        if reduction_ordering is None
        else ReductionOrdering(reduction_ordering)
    )
    if rows.numel() == 0:
        return rows[..., 0]  # The reduction axis has values, but there are no output rows.
    if order is ReductionOrdering.LEFT_FOLD:
        return _left_fold(rows, combine_fn)
    raise NotImplementedError(f"Missing PyTorch reduction for {order.value}")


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
