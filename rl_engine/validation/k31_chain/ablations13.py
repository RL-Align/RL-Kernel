# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Item-28 additions to the K3.1 chain: 13-layer fixture, boundary / history ablations, DSA history.

* :data:`LENGTHS_13L` -- two requests longer than ``index_topk`` (so every DSA layer selects 2048
  of more than 2048 valid keys in both the train prefill and the rollout decode steps) plus one
  short control;
* ablation rows **A6** (block summary committed one layer late), **A6b** (one layer early),
  **A7** (rollout-side block-history order) and **A8** (rollout-side top-k over a history truncated
  to the last 2048 keys), each changing exactly one operator of the ROLLOUT side;
* :func:`dsa_history_report` -- the valid-history / selected-key statistics of every DSA layer
  measured from the recorded ``dsa_topk`` boundaries (asserted by the tests, never assumed).
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import Tensor

from rl_engine.contracts.diagnostics.k31_13layer import expected_first_drift_13l
from rl_engine.validation.k31_chain.boundaries import BoundaryStore
from rl_engine.validation.k31_chain.chain import ABLATIONS, StrictOps
from rl_engine.validation.k31_chain.config import DIMS

#: Request 0/1 exceed ``index_topk`` = 2048 (2176 / 2088 tokens); request 2 is a short control.
LENGTHS_13L = (2176, 2088, 96)
DECODE_TOKENS_13L = 16
SEED_13L = 20261207
CHAIN_KWARGS_13L = {"trace_history": True}


class A6LateCommit(StrictOps):
    """A6: the block summary is committed one layer late (at the START of layer 13 instead of 12).

    Layer 12 then mixes and accumulates on top of the uncommitted block prefix: the first layer
    that should read a completed block summary reads the previous history instead.
    """

    name = "A6_commit_late"

    def commit_layer(self, li: int) -> bool:
        return li == 0 or (li > 1 and li % DIMS.block == 1)


class A6bEarlyCommit(StrictOps):
    """A6b: the block summary is committed one layer early (at the start of layer 11)."""

    name = "A6b_commit_early"

    def commit_layer(self, li: int) -> bool:
        return li == 0 or li % DIMS.block == DIMS.block - 1


class A7HistoryOrder(StrictOps):
    """A7: the block history is gathered newest-first instead of in commit order."""

    name = "A7_history_order"

    def gather(self, hist: Tensor) -> Tensor:
        return hist.flip(1).contiguous()


class A8TruncatedTopk(StrictOps):
    """A8: top-k selects from a history truncated to the most recent 2048 keys (rollout side)."""

    name = "A8_topk_truncated_history"

    def dsa_topk(self, scores: Tensor, starts: Tensor, ends: Tensor) -> Tensor:
        window = (ends - DIMS.topk).clamp_min(0).to(starts.dtype)
        starts_w = torch.maximum(starts, window)
        idx = super().dsa_topk(scores, starts_w, ends)
        shift = (starts_w - starts).to(idx.dtype)[:, None]
        return torch.where(idx >= 0, idx + shift, idx)


ABLATIONS_13L = {
    **ABLATIONS,
    "A6": A6LateCommit,
    "A6b": A6bEarlyCommit,
    "A7": A7HistoryOrder,
    "A8": A8TruncatedTopk,
}
EXPECTED_13L = expected_first_drift_13l()


def dsa_history_report(
    store: BoundaryStore, cu: Sequence[int], schedule: Sequence[str]
) -> Dict[int, dict]:
    """Per DSA layer: valid history and kept keys per request, from the recorded ``dsa_topk``.

    For every row the number of kept keys is ``(idx >= 0).sum()``; the valid history of the token
    at position ``p`` of its request is ``p + 1`` (causal). ``dropped = valid - kept`` counts the
    keys the selector really discarded; ``rows_over_topk`` the tokens whose history exceeds 2048.
    """
    out: Dict[int, dict] = {}
    for li, kind in enumerate(schedule):
        key = (li, "indexer_topk", "dsa_topk")
        if kind != "dsa" or key not in store.buf:
            continue
        idx = store.buf[key]
        filled = store.filled[key].cpu()
        kept = (idx >= 0).sum(1).cpu()
        per_req = []
        for r in range(len(cu) - 1):
            lo, hi = cu[r], cu[r + 1]
            valid = torch.arange(1, hi - lo + 1)
            k = kept[lo:hi]
            over = valid > DIMS.topk
            ent = {
                "request": r,
                "length": hi - lo,
                "rows_filled": int(filled[lo:hi].sum()),
                "max_valid_history": int(valid.max()),
                "rows_over_topk": int(over.sum()),
                "kept_max": int(k.max()),
                "kept_equals_topk_on_all_over_rows": bool(
                    (k[over] == DIMS.topk).all() if over.any() else True
                ),
                "kept_equals_valid_on_short_rows": bool((k[~over] == valid[~over]).all()),
                "max_dropped_keys": int((valid - k).max()),
            }
            # selected indices are causal and unique per row (checked on the rows over top-k)
            if over.any():
                rows = idx[lo:hi][over.to(idx.device)][:64].to("cpu")
                ent["sampled_rows_unique_and_causal"] = bool(
                    all(
                        len(set(r_[r_ >= 0].tolist())) == int((r_ >= 0).sum())
                        and int(r_.max()) <= int(valid[over][i]) - 1
                        for i, r_ in enumerate(rows)
                    )
                )
            per_req.append(ent)
        out[li] = {"requests": per_req}
    return out
