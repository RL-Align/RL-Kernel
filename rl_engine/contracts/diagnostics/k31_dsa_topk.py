# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA top-k ablation axes and replay matrix (RFC #924 item 47).

Follows the #230 taxonomy of ``modules.py`` / ``attention_matrix.py`` (one factor at a time,
fixed replay) but lives in its own module so it does not edit the shared manifest. The rows are
executed by ``rl_engine.ops.attention.dsa_topk_ablation``; see docs/contracts/dsa_topk_ablation.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis

K31_DSA_TOPK_MATRIX_SCHEMA_VERSION = "rlkernel.k31.dsa_topk.debug_matrix.v1"
MODULE = "dsa_topk"

_CATEGORIES = {"baseline", "root_cause", "invariant_control"}
_EXPECTED = {"baseline": "bitwise_zero", "invariant_control": "bitwise_zero"}


@dataclass(frozen=True)
class DSATopKAblationRow:
    """One independent case: one factor changed against the fixed replay."""

    row_id: str
    label: str
    category: str
    factor: str
    probe: str
    # "bitwise_zero": indices and downstream output equal bit for bit.
    # "drift": a documented drift signature; "report": bitwise or not is measured and reported.
    expected: str = "drift"

    def __post_init__(self) -> None:
        for name in ("row_id", "label", "factor", "probe"):
            if not getattr(self, name).strip():
                raise ValueError(f"DSA top-k ablation row {name} must be a non-empty string")
        if self.category not in _CATEGORIES:
            raise ValueError(f"unknown DSA top-k ablation category {self.category!r}")
        if self.expected not in {"bitwise_zero", "drift", "report"}:
            raise ValueError(f"unknown expectation {self.expected!r}")
        required = _EXPECTED.get(self.category)
        if required is not None and self.expected != required:
            raise ValueError(f"{self.category} rows must use expected={required!r}")
        if self.category == "root_cause" and self.expected == "bitwise_zero":
            raise ValueError("root-cause rows must not expect bitwise zero")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.row_id,
            "label": self.label,
            "category": self.category,
            "factor": self.factor,
            "probe": self.probe,
            "expected": self.expected,
        }


K31_DSA_TOPK_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(
        MODULE,
        "indexer_precision",
        "Indexer score precision (FP8 DeepGEMM vs BF16/FP32)",
        "dsa_topk_ablation:A1",
    ),
    ModuleDebugAxis(
        MODULE, "tie_order", "Top-k tie order (torch.topk vs stable_topk)", "dsa_topk_ablation:A2"
    ),
    ModuleDebugAxis(
        MODULE,
        "cache_hit_miss",
        "Paged-cache decode / prefix-cache hit vs contiguous prefill / recompute",
        "dsa_topk_ablation:A3",
    ),
    ModuleDebugAxis(
        MODULE,
        "sparse_gather_order",
        "Sparse KV gather order (rank order vs ascending position)",
        "dsa_topk_ablation:A4",
    ),
    ModuleDebugAxis(
        MODULE,
        "batch_row_position",
        "Batch / row-position invariance of indices",
        "dsa_topk_ablation:C0",
        "gate",
    ),
    ModuleDebugAxis(
        MODULE,
        "cp_query_shard",
        "Context-parallel query shard gives the same global indices",
        "dsa_topk_ablation:C1",
        "gate",
    ),
    ModuleDebugAxis(MODULE, "run_to_run", "Run-to-run determinism", "dsa_topk_ablation:C2", "gate"),
)

K31_DSA_TOPK_ROWS: tuple[DSATopKAblationRow, ...] = (
    DSATopKAblationRow(
        "A0",
        "Strict everywhere",
        "baseline",
        "none",
        "same-precision FP8 logits, stable_topk, same gather order; train vs rollout",
        "bitwise_zero",
    ),
    DSATopKAblationRow(
        "A1",
        "Indexer precision",
        "root_cause",
        "indexer_precision",
        "rollout FP8 DeepGEMM logits vs training BF16/FP32 reference scores",
    ),
    DSATopKAblationRow(
        "A2",
        "Tie order",
        "root_cause",
        "tie_order",
        "torch.topk vs stable_topk on identical FP32 scores",
    ),
    DSATopKAblationRow(
        "A3a",
        "Paged-cache decode vs contiguous prefill",
        "root_cause",
        "cache_hit_miss",
        "indexer_logits_decode on the paged cache vs indexer_logits_prefill on contiguous K",
        "report",
    ),
    DSATopKAblationRow(
        "A3b",
        "Prefix-cache hit vs recompute",
        "root_cause",
        "cache_hit_miss",
        "cached prefix K bytes (one-shot projection) vs recomputed in rollout chunks",
        "report",
    ),
    DSATopKAblationRow(
        "A4",
        "Sparse KV gather order",
        "root_cause",
        "sparse_gather_order",
        "rank order vs sort_indices_ascending into the fixed-order FP32 sparse attention",
    ),
    DSATopKAblationRow(
        "C0",
        "Batch / row-position invariance",
        "invariant_control",
        "batch_row_position",
        "permuted query batches of different sizes and standalone sequences vs packed",
        "bitwise_zero",
    ),
    DSATopKAblationRow(
        "C1",
        "Context-parallel query shard",
        "invariant_control",
        "cp_query_shard",
        "query_start/query_end shards vs unsharded global indices",
        "bitwise_zero",
    ),
    DSATopKAblationRow(
        "C2",
        "Run-to-run",
        "invariant_control",
        "run_to_run",
        "repeat the training and rollout pipelines; vary stable_topk launch shape",
        "bitwise_zero",
    ),
)

_ROW_IDS = {row.row_id for row in K31_DSA_TOPK_ROWS}
_AXIS_IDS = {axis.axis_id for axis in K31_DSA_TOPK_AXES}
assert len(_ROW_IDS) == len(K31_DSA_TOPK_ROWS)
assert all(row.factor in _AXIS_IDS or row.factor == "none" for row in K31_DSA_TOPK_ROWS)


def k31_dsa_topk_matrix() -> dict[str, Any]:
    """JSON-ready replay matrix: the axes and the rows."""
    return {
        "schema_version": K31_DSA_TOPK_MATRIX_SCHEMA_VERSION,
        "module": MODULE,
        "axes": [axis.to_dict(row_id=axis.axis_id) for axis in K31_DSA_TOPK_AXES],
        "rows": [row.to_dict() for row in K31_DSA_TOPK_ROWS],
    }
