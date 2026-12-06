# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch reference of the top-k first-divergence locator (golden for the CUDA kernel).

Two int32 index tensors ``a``, ``b`` of shape ``[R, K]`` (``K <= 2048``; any negative value is
padding) are compared row by row. ``first_rank`` is the first rank at which the rows differ
(``-1`` when equal), ``a_only`` / ``b_only`` count the valid entries of one row that the other
row does not contain, and ``summary`` is ``[first row with any difference, first row whose set
differs, rows that differ, rows whose set differs]`` (``-1`` = none).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

MAX_K = 2048
_SENTINEL = 0x7FFFFFFF


class Divergence(NamedTuple):
    first_rank: Tensor  # int32 [R]
    a_only: Tensor  # int32 [R]
    b_only: Tensor  # int32 [R]
    summary: Tensor  # int32 [4]


def check_index_pair(a: Tensor, b: Tensor) -> None:
    for name, t in (("a", a), ("b", b)):
        if t.dtype != torch.int32 or t.ndim != 2:
            raise ValueError(f"{name} must be an int32 [R, K] tensor")
    if a.shape != b.shape or a.device != b.device:
        raise ValueError("a and b must have the same shape and device")
    if not 1 <= a.shape[1] <= MAX_K:
        raise ValueError(f"K must be in [1, {MAX_K}], got {a.shape[1]}")


def _missing(mine: Tensor, other: Tensor) -> Tensor:
    """Per row: valid entries of ``mine`` absent from ``other`` (padding sorted last)."""
    ref = torch.where(other >= 0, other, _SENTINEL).sort(dim=1).values
    pos = torch.searchsorted(ref, mine.clamp(min=0).contiguous()).clamp(max=ref.shape[1] - 1)
    found = ref.gather(1, pos) == mine
    return ((mine >= 0) & ~found).sum(dim=1, dtype=torch.int32)


def topk_divergence(a: Tensor, b: Tensor) -> Divergence:
    check_index_pair(a, b)
    an, bn = a.clamp(min=-1), b.clamp(min=-1)
    diff = an != bn
    any_diff = diff.any(dim=1)
    first = torch.where(any_diff, diff.to(torch.int8).argmax(dim=1).to(torch.int32), -1)
    a_only = torch.where(any_diff, _missing(an, bn), 0).to(torch.int32)
    b_only = torch.where(any_diff, _missing(bn, an), 0).to(torch.int32)
    rows = torch.arange(a.shape[0], device=a.device, dtype=torch.int32)
    set_diff = (a_only + b_only) > 0
    big = torch.iinfo(torch.int32).max
    first_any = torch.where(any_diff, rows, big).min() if a.shape[0] else rows.new_tensor(big)
    first_set = torch.where(set_diff, rows, big).min() if a.shape[0] else rows.new_tensor(big)
    summary = torch.stack(
        [
            torch.where(first_any == big, -1, first_any),
            torch.where(first_set == big, -1, first_set),
            any_diff.sum(dtype=torch.int32),
            set_diff.sum(dtype=torch.int32),
        ]
    ).to(torch.int32)
    return Divergence(first, a_only, b_only, summary)
