# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA top-k selection contract; see docs/contracts/dsa_topk.md."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

DSA_TOPK_PROFILE = "dsa-topk-stable-v1"
DSA_TOPK_MAX = 2048  # matches rl_engine.kernels.ops.pytorch.topk.stable_topk.MAX_TOP_K


@dataclass(frozen=True)
class DSATopKContract:
    """Exact top-k of FP32 indexer scores with a fixed, batch-invariant total order.

    Candidates are ranked by ``(ordered_bits(score), local_index)`` descending, so on equal
    score bits the LARGER request-local index wins (the vLLM ``ds4_bi`` rule). Outputs are
    ``int32`` local indices in rank order, padded with ``-1``.
    """

    top_k: int
    tie_rule: str = "larger_index"
    profile: str = DSA_TOPK_PROFILE

    def __post_init__(self) -> None:
        """Reject unsupported top_k, tie rule and profile."""
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise ValueError("top_k must be an integer")
        if not 0 < self.top_k <= DSA_TOPK_MAX:
            raise ValueError(f"top_k must be in (0, {DSA_TOPK_MAX}], got {self.top_k}")
        if self.tie_rule != "larger_index":
            raise ValueError("tie_rule must be 'larger_index'; other tie rules are unqualified")
        if self.profile != DSA_TOPK_PROFILE:
            raise ValueError(f"profile must be {DSA_TOPK_PROFILE!r}")

    def validate(
        self,
        scores: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        *,
        check_ranges: bool = True,
    ) -> None:
        """Check dtype, shape, device and (optionally, with a device sync) row ranges."""
        if scores.ndim != 2 or scores.dtype != torch.float32:
            raise ValueError(f"scores must be 2-D FP32, got {tuple(scores.shape)} {scores.dtype}")
        rows, width = scores.shape
        for name, t in (("row_starts", row_starts), ("row_ends", row_ends)):
            if t.dtype != torch.int32 or t.shape != (rows,):
                raise ValueError(f"{name} must be int32 [{rows}], got {tuple(t.shape)} {t.dtype}")
            if t.device != scores.device:
                raise ValueError(f"{name} must be on {scores.device}")
        if check_ranges and rows:
            starts, ends = row_starts.long(), row_ends.long()
            if bool((starts < 0).any() | (ends < starts).any() | (ends > width).any()):
                raise ValueError(f"row ranges must satisfy 0 <= start <= end <= {width}")


def validate_cu_seqlens(cu_seqlens: torch.Tensor) -> tuple[int, ...]:
    """Return host boundaries of a nonempty, nondecreasing int32/int64 CPU vector from 0."""
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 1
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
        or cu_seqlens.device.type != "cpu"
    ):
        raise ValueError("cu_seqlens must be a nonempty CPU int32/int64 vector")
    bounds = tuple(cu_seqlens.tolist())
    if bounds[0] != 0 or any(b < a for a, b in zip(bounds, bounds[1:], strict=False)):
        raise ValueError("cu_seqlens must start at 0 and be nondecreasing")
    return bounds


def kimi_k31_dsa_topk_contract(text_config: dict) -> DSATopKContract:
    """Build the contract from a Kimi-K3.1 ``text_config`` mapping (``dsa_config.index_topk``).

    ``index_topk_freq`` must be 1: index sharing across layers is not modelled.
    """
    if not isinstance(text_config, Mapping):
        raise ValueError("text_config must be a mapping")
    cfg = text_config.get("dsa_config")
    if not isinstance(cfg, Mapping) or "index_topk" not in cfg:
        raise ValueError("dsa_config must be a mapping containing index_topk")
    freq = cfg.get("index_topk_freq", 1)
    if isinstance(freq, bool) or not isinstance(freq, int) or freq != 1:
        raise ValueError("Kimi K3.1 DSA requires index_topk_freq == 1")
    return DSATopKContract(top_k=cfg["index_topk"])
