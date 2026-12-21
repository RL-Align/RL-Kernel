# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Portable deterministic embedding parameter-gradient reduction."""

from __future__ import annotations

import torch


def _deterministic_embedding_grad_weight(
    ids: torch.Tensor,
    grad_rows: torch.Tensor,
    *,
    weight_shape: tuple[int, ...],
    weight_dtype: torch.dtype,
) -> torch.Tensor:
    vocab_size = int(weight_shape[0])
    grad_weight = torch.zeros(
        weight_shape,
        device=grad_rows.device,
        dtype=grad_rows.dtype,
    )
    if ids.numel() == 0:
        return grad_weight.to(weight_dtype)

    valid = (ids >= 0) & (ids < vocab_size)
    ids = ids[valid]
    grad_rows = grad_rows[valid]
    if ids.numel() == 0:
        return grad_weight.to(weight_dtype)

    order = torch.argsort(ids, stable=True)
    sorted_ids = ids.index_select(0, order)
    sorted_rows = grad_rows.index_select(0, order)
    unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)

    max_count = int(counts.max().item())
    starts = torch.cumsum(counts, dim=0) - counts

    # Accumulate each unique id's rows in ascending occurrence order, but gather
    # only the rows that group actually owns for each slot instead of padding to
    # `max_count`. This keeps the same accumulation order/rounding as the old
    # (num_unique, max_count, hidden) padded tensor, while using O(vocab*hidden)
    # memory instead of O(num_unique*max_count*hidden) (#1085).
    acc = sorted_rows.index_select(0, starts).clone()  # slot 0 (every group has >=1)
    for slot_idx in range(1, max_count):
        active = slot_idx < counts
        rows = sorted_rows.index_select(0, starts[active] + slot_idx)
        acc[active] = acc[active] + rows

    # The old padded algorithm added a +0.0 padding slot to every group with
    # count < max_count. That leaves finite non-zero sums bitwise unchanged but
    # flips a -0.0 result to +0.0, so reproduce it (one +0.0 add per such group)
    # without materializing the (num_unique, max_count, hidden) tensor.
    padded = counts < max_count
    if bool(padded.any()):
        acc[padded] = acc[padded] + 0.0

    grad_weight[unique_ids] = acc
    return grad_weight.to(weight_dtype)


deterministic_embedding_grad_weight = _deterministic_embedding_grad_weight

__all__ = [
    "_deterministic_embedding_grad_weight",
    "deterministic_embedding_grad_weight",
]
