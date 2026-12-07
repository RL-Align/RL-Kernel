# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 vision soft-token merge axes and replay matrix (RFC #924 item 59).

One factor changes per row against the fixed replay (same taxonomy as ``modules.py``), kept in
its own module so the shared manifest is untouched. Rows are executed by
``rl_engine.validation.k31_vision.merge_alignment``; see docs/contracts/vision_merge_mask.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis

K31_VISION_MERGE_MATRIX_SCHEMA_VERSION = "rlkernel.k31.vision_merge.debug_matrix.v1"
MODULE = "vision_merge"

_CATEGORIES = {"baseline", "root_cause", "invariant_control"}
_EXPECTED = {"baseline": "bitwise_zero", "invariant_control": "bitwise_zero"}


@dataclass(frozen=True)
class VisionMergeRow:
    """One independent case: one factor changed against the fixed replay."""

    row_id: str
    label: str
    category: str
    factor: str
    probe: str
    # "bitwise_zero": embeddings, positions and masks equal bit for bit.
    # "drift": the injected defect must be DETECTED (output differs or fail-closed error).
    expected: str = "drift"

    def __post_init__(self) -> None:
        for name in ("row_id", "label", "factor", "probe"):
            if not getattr(self, name).strip():
                raise ValueError(f"vision merge row {name} must be a non-empty string")
        if self.category not in _CATEGORIES:
            raise ValueError(f"unknown vision merge category {self.category!r}")
        if self.expected not in {"bitwise_zero", "drift"}:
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


K31_VISION_MERGE_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(
        MODULE,
        "feature_order",
        "Image-feature order (masked_scatter on a reordered feature tensor)",
        "vision_merge:A1",
    ),
    ModuleDebugAxis(
        MODULE,
        "soft_token_count",
        "Soft-token count rounding of the grid (off-by-one expansion)",
        "vision_merge:A2",
    ),
    ModuleDebugAxis(
        MODULE,
        "position_rule",
        "Position ids of soft tokens (restart per image vs sequential)",
        "vision_merge:A3",
    ),
    ModuleDebugAxis(
        MODULE,
        "feature_cast",
        "Feature dtype cast before injection (BF16 vs FP32)",
        "vision_merge:A4",
    ),
    ModuleDebugAxis(
        MODULE,
        "batch_composition",
        "Batch composition / request position invariance",
        "vision_merge:C0",
        "gate",
    ),
    ModuleDebugAxis(
        MODULE, "request_order", "Request reorder invariance", "vision_merge:C1", "gate"
    ),
    ModuleDebugAxis(MODULE, "run_to_run", "Run-to-run determinism", "vision_merge:C2", "gate"),
)

K31_VISION_MERGE_ROWS: tuple[VisionMergeRow, ...] = (
    VisionMergeRow(
        "A0",
        "Strict everywhere",
        "baseline",
        "none",
        "trainer packed batch vs rollout per-request prefill, chunked prefill across an image "
        "run and prefix-cache hit",
        "bitwise_zero",
    ),
    VisionMergeRow(
        "A1",
        "Feature order",
        "root_cause",
        "feature_order",
        "masked_scatter with the image feature groups concatenated in the wrong image order",
    ),
    VisionMergeRow(
        "A2",
        "Soft-token count rounding",
        "root_cause",
        "soft_token_count",
        "count from floor(size / 28) instead of the processor's pad-up grid",
    ),
    VisionMergeRow(
        "A3",
        "Position rule",
        "root_cause",
        "position_rule",
        "soft-token positions restart per image vs the contract's sequential rule",
    ),
    VisionMergeRow(
        "A4",
        "Feature cast",
        "root_cause",
        "feature_cast",
        "FP32 projector output injected into an FP32 stream vs the contract's single BF16 cast",
    ),
    VisionMergeRow(
        "C0",
        "Batch composition",
        "invariant_control",
        "batch_composition",
        "a request merged alone vs inside packed batches with other requests",
        "bitwise_zero",
    ),
    VisionMergeRow(
        "C1",
        "Request reorder",
        "invariant_control",
        "request_order",
        "permuted request order in the packed batch (features permuted with their requests)",
        "bitwise_zero",
    ),
    VisionMergeRow(
        "C2",
        "Run-to-run",
        "invariant_control",
        "run_to_run",
        "repeat the kernel merge and backward",
        "bitwise_zero",
    ),
)

_ROW_IDS = {row.row_id for row in K31_VISION_MERGE_ROWS}
_AXIS_IDS = {axis.axis_id for axis in K31_VISION_MERGE_AXES}
assert len(_ROW_IDS) == len(K31_VISION_MERGE_ROWS)
assert all(row.factor in _AXIS_IDS or row.factor == "none" for row in K31_VISION_MERGE_ROWS)


def k31_vision_merge_matrix() -> dict[str, Any]:
    """JSON-ready replay matrix: the axes and the rows."""
    return {
        "schema_version": K31_VISION_MERGE_MATRIX_SCHEMA_VERSION,
        "module": MODULE,
        "axes": [axis.to_dict(row_id=axis.axis_id) for axis in K31_VISION_MERGE_AXES],
        "rows": [row.to_dict() for row in K31_VISION_MERGE_ROWS],
    }
