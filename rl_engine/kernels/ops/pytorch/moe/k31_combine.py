# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 MoE combine (golden): fixed-order FP32 sum of the dispatched rows of a token.

``out[t] = cast(((rows[inv[t, 0]] + rows[inv[t, 1]]) + ...) + rows[inv[t, S - 1]])``

FP32, ascending slot, the first row copied, every add one round-to-nearest, one final
round to the output dtype. ``S`` is 16 routed + the shared slots. The rows are reached
through ``inv`` (the row of each ``(token, slot)``), so the bytes of a token do not depend on
the dispatch order, the batch or an expert-parallel partition.

``ep_rank_combine`` is the *non-strict* comparison arithmetic of expert parallelism: every EP
rank sums its own experts' rows (ascending expert id) into a partial, then the partials are
summed in rank order. It exists only for the ablation row that measures that order.
"""

from __future__ import annotations

import torch
from torch import Tensor


def k31_moe_combine(rows: Tensor, inv: Tensor, out_dtype: torch.dtype = torch.float32) -> Tensor:
    """Slot-ordered FP32 sum of ``rows[inv[:, s]]``: ``rows`` ``[N, H]``, ``inv`` ``[T, S]``."""
    acc = rows.index_select(0, inv[:, 0]).float()
    for s in range(1, inv.shape[1]):
        acc = acc + rows.index_select(0, inv[:, s]).float()
    return acc.to(out_dtype)


def ep_rank_combine(
    rows: Tensor,
    inv: Tensor,
    expert_ids: Tensor,
    experts_per_rank: int,
    out_dtype: torch.dtype = torch.float32,
    partial_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Two-level sum: per EP rank (ascending expert id inside the rank), then ranks ascending.

    ``expert_ids`` int ``[T, S]`` is the expert of each slot (shared experts carry their own
    ids). ``partial_dtype=torch.bfloat16`` rounds every rank's partial before the cross-rank sum,
    like a BF16 all-to-all / reduce-scatter does.
    """
    if experts_per_rank <= 0:
        raise ValueError("experts_per_rank must be positive")
    if inv.shape[0] == 0:
        return rows.new_empty((0, rows.shape[1]), dtype=out_dtype)
    ids = expert_ids.long()
    order = torch.argsort(ids, dim=1, stable=True)
    inv_sorted = inv.gather(1, order)
    rank_sorted = ids.gather(1, order) // experts_per_rank
    total = None
    for r in range(int(rank_sorted.max().item()) + 1):
        mask = rank_sorted == r
        partial = None
        for s in range(inv.shape[1]):
            row = rows.index_select(0, inv_sorted[:, s]).float()
            # 0 + x == x exactly: slots of other ranks do not perturb this rank's partial.
            row = torch.where(mask[:, s : s + 1], row, torch.zeros_like(row))
            partial = row if partial is None else partial + row
        if partial is None:
            raise ValueError("expected at least one expert slot")
        partial = partial.to(partial_dtype).float()
        present = mask.any(dim=1, keepdim=True)
        partial = torch.where(present, partial, torch.zeros_like(partial))
        total = partial if total is None else total + partial
    if total is None:
        raise ValueError("expected nonnegative expert ids")
    return total.to(out_dtype)
