# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Eager reference for RFC #728. Each eager combine is one step in the selected tree."""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn.functional import pad

from rl_engine.contracts.operators.ordered_reduction import (
    DEFAULT_ORDERING,
    ReductionOrdering,
    empty_result,
)

Combine = Callable[[Tensor, Tensor], Tensor]
_SIGNED_VIEW = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}


def _add(left: Tensor, right: Tensor) -> Tensor:
    if left.dtype == torch.bool:
        return left.logical_xor(right)  # int1 addition wraps modulo two.
    signed = _SIGNED_VIEW.get(left.dtype)
    if signed is not None:
        # Eager unsigned addition is unavailable on some devices; the low bits agree.
        return (left.view(signed) + right.view(signed)).view(left.dtype)
    return left + right


def _left_fold(rows: Tensor, combine: Combine, identity: int | None) -> Tensor:
    if identity is None:
        total, start = rows[..., 0], 1
    else:
        total, start = rows.new_full(rows.shape[:-1], identity), 0
    for i in range(start, rows.shape[-1]):
        total = combine(total, rows[..., i])
    return total


def _inner_tree(rows: Tensor, combine: Combine) -> Tensor:
    while rows.shape[-1] > 1:
        end = rows.shape[-1] - rows.shape[-1] % 2
        pairs = combine(rows[..., :end:2], rows[..., 1:end:2])
        # An unpaired last term advances one round without an extra operation.
        rows = torch.cat((pairs, rows[..., end:]), dim=-1)
    return rows[..., 0]


def _combine_prefix(left: Tensor, right: Tensor, combine: Combine) -> Tensor:
    """Combine occupied pairs and carry any unpaired suffix on the left."""
    n = right.shape[-1]
    paired = combine(left[..., :n], right)
    return paired if n == left.shape[-1] else torch.cat((paired, left[..., n:]), dim=-1)


def _column_fold_256(rows: Tensor, combine: Combine, identity: int | None) -> Tensor:
    width = 256
    if identity is None:
        # A custom combiner can only start from an occupied column.
        columns, start = rows[..., :width], width
    else:
        columns, start = rows.new_full((*rows.shape[:-1], width), identity), 0
    for offset in range(start, rows.shape[-1], width):
        block = rows[..., offset : offset + width]
        if identity is not None and block.shape[-1] < width:
            block = pad(block, (0, width - block.shape[-1]), value=identity)
        columns = _combine_prefix(columns, block, combine)

    for distance in (128, 64, 32, 16, 8, 4, 2, 1):
        if columns.shape[-1] > distance:
            columns = _combine_prefix(columns[..., :distance], columns[..., distance:], combine)
    return columns[..., 0]


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: str | None = None,
    empty_value=None,
) -> Tensor:
    """Reduce one axis in the input dtype. An explicit None axis flattens in logical order."""
    order = ReductionOrdering(
        DEFAULT_ORDERING if reduction_ordering is None else reduction_ordering
    )
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    if input.numel() == 0:
        return empty_result(input, axis, empty_value)
    if axis is None:
        rows = input.reshape(-1)
    else:
        values = input if input.ndim else input.reshape(1)
        rows = values.movedim(axis, -1)

    # Only the two named built-ins have known identities. A callable spelling
    # the same arithmetic still starts at its first value in the sequential folds.
    identity = None
    if combine_fn is torch.add:
        combine_fn, identity = _add, 0
    elif combine_fn is torch.mul:
        identity = 1

    if order is ReductionOrdering.LEFT_FOLD:
        return _left_fold(rows, combine_fn, identity)
    if order is ReductionOrdering.INNER_TREE:
        return _inner_tree(rows, combine_fn)
    if order is ReductionOrdering.COLUMN_FOLD_256:
        return _column_fold_256(rows, combine_fn, identity)
    raise NotImplementedError(f"Missing PyTorch reduction for {order.value}")


def sum(
    input: Tensor, axis: int | None = None, reduction_ordering: str | None = None, empty_value=None
) -> Tensor:
    """Sum using built-in addition. Cast the input before calling to change precision."""
    return reduce(input, axis, torch.add, reduction_ordering, empty_value)
