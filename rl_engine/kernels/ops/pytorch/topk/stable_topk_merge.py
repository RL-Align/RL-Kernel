# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden merge of per-chunk strict top-k candidate lists (RFC #924 item 61).

``stable_topk_per_row`` over a very long row can be run chunk by chunk: the global top-k is a
subset of the union of the per-chunk top-k lists, and the ranking key
``(ordered_bits(score), index)`` is unique, so merging the candidate lists with the SAME key gives
the one-shot result byte for byte (NaN / -inf / tie semantics are inherited from ``ordered_bits``).
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.topk.stable_topk import MAX_TOP_K, ordered_bits

_LOW32 = 0xFFFFFFFF
_MIN = torch.iinfo(torch.int64).min


def check_candidates(cand_scores: Tensor, cand_idx: Tensor, top_k: int) -> None:
    """Shared fail-closed shape/dtype checks of the golden and the CUDA wrapper."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 0 < top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be in (0, {MAX_TOP_K}], got {top_k!r}")
    if cand_scores.ndim != 3 or cand_scores.dtype != torch.float32:
        raise TypeError(f"cand_scores must be 3-D FP32, got {tuple(cand_scores.shape)}")
    if cand_idx.shape != cand_scores.shape or cand_idx.dtype != torch.int32:
        raise TypeError("cand_idx must be int32 with cand_scores' shape [rows, lists, top_k]")
    if cand_idx.device != cand_scores.device:
        raise ValueError("cand_idx and cand_scores must be on the same device")
    if cand_scores.shape[2] != top_k or cand_scores.shape[1] < 1:
        raise ValueError("candidate lists must have length top_k and there must be at least one")


def stable_topk_merge(cand_scores: Tensor, cand_idx: Tensor, top_k: int) -> Tensor:
    """``cand_scores [R, N, top_k]`` FP32 + ``cand_idx`` int32 -> int32 ``[R, top_k]`` (``-1`` pad).

    Indices are in the row's own coordinates (>= 0); order within each list does not matter here
    (the golden sorts), the CUDA kernel requires the ``stable_topk`` order.
    """
    check_candidates(cand_scores, cand_idx, top_k)
    rows, lists, length = cand_scores.shape
    out = torch.full((rows, top_k), -1, dtype=torch.int32, device=cand_scores.device)
    if rows == 0:
        return out
    valid = (cand_idx >= 0).reshape(rows, lists * length)
    # (ordered_bits - 2**31) * 2**32 + (idx + 1) is the key minus 2**63 (signed order == unsigned).
    key = (ordered_bits(cand_scores.reshape(rows, -1)) - 0x80000000) * (1 << 32) + (
        cand_idx.reshape(rows, -1).long() + 1
    )
    key = torch.where(valid, key, _MIN)
    best = torch.sort(key, dim=1, descending=True).values[:, :top_k]
    count = valid.sum(dim=1, keepdim=True)
    slots = torch.arange(best.shape[1], device=cand_scores.device)
    out[:, : best.shape[1]] = torch.where(slots < count, (best & _LOW32) - 1, -1).to(torch.int32)
    return out
