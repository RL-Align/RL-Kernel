# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""FP32 softmax → deterministic top-k → expert-id-order renormalization."""

from __future__ import annotations

from dataclasses import dataclass

import torch

TIE_BREAK = "score-bits-desc-then-expert-id-asc"
RENORM_SUM_ORDER = "expert-id-asc"


@dataclass(frozen=True)
class MoERoutingContract:
    """Expert count and top-k of a softmax router; replay replaces selection only."""

    num_experts: int
    top_k: int

    def __post_init__(self) -> None:
        for name in ("num_experts", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.top_k > self.num_experts:
            raise ValueError("top_k must not exceed num_experts")
        if self.num_experts > 2**31 - 1:
            raise ValueError("expert ids must fit in int32")

    def validate_logits(self, logits: torch.Tensor) -> None:
        """Router logits are finite FP32 ``[T, num_experts]``."""
        if logits.ndim != 2 or logits.shape[1] != self.num_experts:
            raise ValueError(f"logits must have shape [T, {self.num_experts}]")
        if logits.dtype != torch.float32:
            raise ValueError("logits must be FP32")
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("logits must be finite")

    def validate_ids(self, ids: torch.Tensor, tokens: int | None = None) -> None:
        """IDs are int32 ``[T, top_k]``, in range and distinct within each token."""
        if ids.ndim != 2 or ids.shape[1] != self.top_k:
            raise ValueError(f"ids must have shape [T, {self.top_k}]")
        if tokens is not None and ids.shape[0] != tokens:
            raise ValueError(f"ids must have {tokens} rows, got {ids.shape[0]}")
        if ids.dtype != torch.int32:
            raise ValueError("ids must be int32")
        if bool(((ids < 0) | (ids >= self.num_experts)).any()):
            raise ValueError(f"ids must lie in [0, {self.num_experts})")
        ordered = torch.sort(ids, dim=1).values
        if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
            raise ValueError("ids must be distinct within each token")
