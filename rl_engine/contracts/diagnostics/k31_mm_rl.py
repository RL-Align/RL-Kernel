# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Mismatch axes and matrix rows of the multimodal RL full chain (RFC #924 item 60).

Fixed replay, one factor at a time, no Cartesian product (#230 taxonomy, see
``rl_engine.contracts.diagnostics.modules``). Pure data, no torch import;
``rl_engine.validation.k31_mm_rl.matrix`` consumes it. Stages of a first-drift report:
``vision`` (per-image ViT stage), ``merge`` (merged embedding / position ids / labels),
``chain`` (op boundary of the 4-layer chain) and ``logp``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis

MODULE = "k31_mm_rl"
SCHEMA_VERSION = "rlkernel.k31_mm_rl.v1"
STAGES = ("vision", "merge", "chain", "logp")

K31_MM_RL_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(MODULE, "vit_gemm", "ViT GEMM on the trainer side", "vit_cublas_default"),
    ModuleDebugAxis(
        MODULE, "vit_attention_backend", "ViT attention backend pin", "vit_attention_unpinned"
    ),
    ModuleDebugAxis(
        MODULE, "vision_feature_source", "Trainer vision features: re-encode vs copy", "vit_copy"
    ),
    ModuleDebugAxis(
        MODULE, "merge_image_order", "Image order of the soft-token merge", "merge_order_swapped"
    ),
    ModuleDebugAxis(
        MODULE, "loss_mask_soft_tokens", "Loss mask over vision soft tokens", "mask_includes_soft"
    ),
    ModuleDebugAxis(MODULE, "policy_version", "Adapter policy version", "stale_policy_v0_vs_v1"),
)


@dataclass(frozen=True)
class MMRow:
    """One matrix row. ``expect``: bitwise (must be 0), drift (must be detected), report."""

    row_id: str
    axis_id: str | None
    label: str
    expect: str
    kind: str = "train_vs_rollout"
    #: for ``drift`` rows: the stage (and for chain rows the (layer, ops)) of the FIRST drift
    first_stage: str | None = None
    first_layer: int | str | None = None
    first_ops: tuple[str, ...] = ()
    scope: str = "ws1"  # ws1 | ws2 | text_only

    def __post_init__(self) -> None:
        if self.expect not in {"bitwise", "drift", "report"}:
            raise ValueError(f"unknown expectation {self.expect!r}")
        if self.kind not in {
            "train_vs_rollout", "batch", "packing", "rerun", "update", "dp", "reference",
        }:  # fmt: skip
            raise ValueError(f"unknown row kind {self.kind!r}")
        if self.scope not in {"ws1", "ws2", "text_only"}:
            raise ValueError(f"unknown scope {self.scope!r}")
        if self.expect == "drift" and self.first_stage not in STAGES:
            raise ValueError("a drift row must name the stage of its first drift")


MM_ROWS: tuple[MMRow, ...] = (
    MMRow("A0", None, "WS1 multimodal: trainer recompute vs rollout (pre-update, v0)", "bitwise"),
    MMRow("A0p", None, "WS1 multimodal after the update (v1): rollout vs trainer", "bitwise"),
    MMRow("T0", None, "text-only control (its own row, never used for the multimodal claim)",
          "bitwise", scope="text_only"),
    MMRow("C0", None, "batch composition (images packed with other requests, chunking)",
          "bitwise", kind="batch"),
    MMRow("C1", None, "request / image reorder", "bitwise", kind="packing"),
    MMRow("C2", None, "run-to-run", "bitwise", kind="rerun"),
    MMRow("U0", None, "update: gradients + updated weights vs a re-run", "bitwise", kind="update",
          scope="ws2"),
    MMRow("U1", None, "update: request reorder (C1)", "bitwise", kind="update", scope="ws2"),
    MMRow("U2", None, "update: micro-batch composition (C0)", "bitwise", kind="update",
          scope="ws2"),
    MMRow("W2", None, "emulated 2-rank DP, fixed-order gradient reduction", "bitwise", kind="dp",
          scope="ws2"),
    MMRow("W2g", None, "emulated 2-rank DP, interleaved ownership, canonical all-gather",
          "bitwise", kind="dp", scope="ws2"),
    MMRow("M1", "vit_gemm", "default cuBLAS in the trainer ViT", "drift", "train_vs_rollout",
          first_stage="vision"),
    MMRow("M2", "vit_attention_backend", "unpinned attention backend in the trainer ViT",
          "drift", "train_vs_rollout", first_stage="vision"),
    MMRow("M3", "vision_feature_source", "copied rollout features hide the ViT ablation",
          "report", "train_vs_rollout"),
    MMRow("M4", "merge_image_order", "image order swapped during the merge", "drift",
          "train_vs_rollout", first_stage="merge"),
    MMRow("M5", "loss_mask_soft_tokens", "loss mask includes the soft tokens", "drift",
          "train_vs_rollout", first_stage="merge"),
    MMRow("M6", "policy_version", "stale policy: rollout v0 adapters, trainer v1", "drift",
          "train_vs_rollout", first_stage="chain", first_layer=0,
          first_ops=("q_proj", "input_norm", "attn_out")),
    MMRow("HF", None, "strict vs HF-transcription reference (a different contract)", "report",
          "reference"),
)  # fmt: skip

_ROWS = MappingProxyType({r.row_id: r for r in MM_ROWS})


def mm_row(row_id: str) -> MMRow:
    try:
        return _ROWS[row_id]
    except KeyError as exc:
        raise ValueError(f"unknown multimodal RL row {row_id!r}") from exc


def expected_first_drift() -> dict[str, tuple]:
    return {
        r.row_id: (r.first_stage, r.first_layer, frozenset(r.first_ops))
        for r in MM_ROWS
        if r.expect == "drift"
    }


def k31_mm_rl_matrix() -> dict[str, Any]:
    """Portable manifest of axes, rows and stages."""
    return {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE,
        "method": "fixed_replay_one_at_a_time",
        "cartesian_product": False,
        "stages": list(STAGES),
        "axes": [a.to_dict(row_id=f"M{i}") for i, a in enumerate(K31_MM_RL_AXES, start=1)],
        "rows": [
            {
                "row": r.row_id,
                "axis": r.axis_id,
                "label": r.label,
                "expect": r.expect,
                "kind": r.kind,
                "scope": r.scope,
                "first_drift": (
                    None
                    if r.first_stage is None
                    else {"stage": r.first_stage, "layer": r.first_layer, "ops": list(r.first_ops)}
                ),
            }
            for r in MM_ROWS
        ],
    }


__all__ = [
    "K31_MM_RL_AXES",
    "MM_ROWS",
    "MODULE",
    "MMRow",
    "SCHEMA_VERSION",
    "STAGES",
    "expected_first_drift",
    "k31_mm_rl_matrix",
    "mm_row",
]
