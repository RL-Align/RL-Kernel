# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch entry points for the ordered-reduction strategies in RFC #728."""

from collections.abc import Callable

import torch
from torch import Tensor

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

Combine = Callable[[Tensor, Tensor], Tensor]
_SIGNED_STORAGE = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}


def _combine_prefix(left: Tensor, right: Tensor, combine: Combine) -> Tensor:
    """Merge occupied pairs, carrying any unpaired left values into the next round."""
    count = right.shape[-1]
    merged = combine(left[..., :count], right)
    if left.shape[-1] == count:
        return merged
    return torch.cat((merged, left[..., count:]), dim=-1)


def _column_fold_256(rows: Tensor, combine: Combine) -> Tensor:
    dtype = rows.dtype
    # Same-width signed arithmetic preserves the low bits for unsigned add/mul,
    # for which PyTorch lacks some device kernels.
    if dtype in _SIGNED_STORAGE and (combine is torch.add or combine is torch.mul):
        rows = rows.view(_SIGNED_STORAGE[dtype])
    columns = rows[..., :256]
    # Built-in operations seed each column. A custom function starts at its first leaf.
    if combine is torch.add:
        if rows.dtype == torch.bool:
            combine = torch.logical_xor
        columns = combine(torch.zeros_like(columns), columns)
    elif combine is torch.mul:
        columns = combine(torch.ones_like(columns), columns)

    for offset in range(256, rows.shape[-1], 256):
        columns = _combine_prefix(columns, rows[..., offset : offset + 256], combine)
    for distance in (128, 64, 32, 16, 8, 4, 2, 1):
        if columns.shape[-1] > distance:
            columns = _combine_prefix(columns[..., :distance], columns[..., distance:], combine)
    result = columns[..., 0]
    return result.view(dtype) if rows.dtype != dtype else result


def reduce_if_empty(input: Tensor, axis: int | None = None, empty_value=None) -> Tensor | None:
    """Return the empty reduction on the input device, or None to run the chosen strategy."""
    if input.numel() != 0:
        return None
    rows = input.reshape(-1) if axis is None else input.movedim(axis, -1)
    if rows.shape[-1] > 0:
        return rows[..., 0]  # The axis has values, but there are no output rows.
    if empty_value is None:
        raise ValueError("empty_value is required when the reduction axis has length zero")
    # A fill column keeps the output connected to the empty input for autograd.
    fill = input.new_full((*rows.shape[:-1], 1), empty_value)
    return torch.cat((rows, fill), dim=-1)[..., 0]


def reduce(
    input: Tensor,
    axis: int | None,
    combine_fn: Combine,
    reduction_ordering: str | None = None,
    empty_value=None,
) -> Tensor:
    """Reduce one axis with the supplied elementwise combiner."""
    if not callable(combine_fn):
        raise TypeError("combine_fn must be an elementwise binary callable")
    order = (
        ReductionOrdering.COLUMN_FOLD_256
        if reduction_ordering is None
        else ReductionOrdering(reduction_ordering)
    )
    empty_output = reduce_if_empty(input, axis, empty_value)
    if empty_output is not None:
        return empty_output

    values = input.reshape(1) if input.ndim == 0 else input
    rows = values.reshape(-1) if axis is None else values.movedim(axis, -1)
    if order is ReductionOrdering.COLUMN_FOLD_256:
        return _column_fold_256(rows, combine_fn)
    raise NotImplementedError(f"Missing PyTorch reduction for {order.value}")


def sum(
    input: Tensor, axis: int | None = None, reduction_ordering: str | None = None, empty_value=None
) -> Tensor:
    """Sum using built-in addition. Cast the input before calling to change precision."""
    return reduce(input, axis, torch.add, reduction_ordering, empty_value)
