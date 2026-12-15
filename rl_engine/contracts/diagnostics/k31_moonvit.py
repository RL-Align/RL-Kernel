# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Mismatch axes and ablation rows of the Kimi-K3.1 vision chain (RFC #924 item 58).

The chain ``processor -> patch embed + pos-emb -> 27 MoonViT layers -> 2x2/temporal merge ->
patch-merger projector`` follows the #230 taxonomy of ``rl_engine.contracts.diagnostics.modules``:
fixed replay, one factor at a time, no Cartesian product. Each row names a *train*
configuration (all images packed in one forward) and a *rollout* configuration (one forward per
image) as ``StrictConfig`` keyword arguments (``rl_engine.contracts.operators.k31_moonvit``).
Pure data; imports no torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis
from rl_engine.contracts.operators.k31_moonvit import STAGES

MODULE = "k31_moonvit"
SCHEMA_VERSION = "rlkernel.k31_moonvit.v1"

#: Boundaries recorded per image, in execution order; the first divergent one localises a drift.
BOUNDARIES = STAGES

K31_MOONVIT_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(
        MODULE, "gemm_impl", "Vision GEMMs (cuBLAS vs strict)", "vit_gemm_cublas_vs_det"
    ),
    ModuleDebugAxis(
        MODULE,
        "pos_interp_align",
        "Pos-emb bilinear align_corners",
        "pos_emb_align_corners_flip",
    ),
    ModuleDebugAxis(
        MODULE, "pos_add_precision", "Pos-emb add precision (BF16 vs FP32)", "pos_add_bf16_vs_fp32"
    ),
    ModuleDebugAxis(
        MODULE, "merge_order", "2x2 merge block order / temporal pool", "merge_pool_order_flip"
    ),
    ModuleDebugAxis(
        MODULE, "pack_composition", "Packed vs per-request batch composition", "vit_pack_vs_alone"
    ),
    ModuleDebugAxis(
        MODULE,
        "attention_backend",
        "Attention backend (pinned flash vs deterministic core)",
        "vit_attn_flash_vs_det_core",
    ),
)


@dataclass(frozen=True)
class AblationRow:
    """One row; ``train`` / ``rollout`` are ``StrictConfig`` kwargs.

    ``expect``: ``bitwise`` must be 0 differing bytes at every boundary; ``drift`` a non-zero
    signature is the expected (detected) outcome; ``report`` either outcome is reported and
    explained. ``kind``: ``train_vs_rollout`` (A rows: packed vs per request), ``batch`` (C0:
    image alone vs inside other compositions), ``packing`` (C1: reordered pack), ``rerun`` (C2).
    """

    row_id: str
    axis_id: str | None
    label: str
    train: tuple[tuple[str, Any], ...]
    rollout: tuple[tuple[str, Any], ...]
    expect: str
    kind: str = "train_vs_rollout"

    def __post_init__(self) -> None:
        if self.expect not in {"bitwise", "drift", "report"}:
            raise ValueError(f"unknown expectation {self.expect!r}")
        if self.kind not in {"train_vs_rollout", "batch", "packing", "rerun"}:
            raise ValueError(f"unknown row kind {self.kind!r}")

    def train_kwargs(self) -> dict[str, Any]:
        return dict(self.train)

    def rollout_kwargs(self) -> dict[str, Any]:
        return dict(self.rollout)


def _kw(**kw: Any) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(kw.items()))


_STRICT = _kw()

ABLATION_ROWS: tuple[AblationRow, ...] = (
    AblationRow("A0", None, "all strict, packed vs per-request", _STRICT, _STRICT, "bitwise"),
    AblationRow(
        "A1",
        "gemm_impl",
        "cuBLAS GEMMs on the train side, strict on rollout",
        _kw(gemm="cublas"),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "A1b",
        "gemm_impl",
        "cuBLAS GEMMs on both sides (strict env), packed vs per-request",
        _kw(gemm="cublas"),
        _kw(gemm="cublas"),
        "report",
    ),
    AblationRow(
        "A5",
        "attention_backend",
        "deterministic-core attention on the train side, flash on rollout",
        _kw(attention="deterministic"),
        _STRICT,
        "report",
    ),
    AblationRow(
        "A2",
        "pos_interp_align",
        "pos-emb bilinear with align_corners=True on the train side",
        _kw(align_corners=True),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "A3",
        "pos_add_precision",
        "FP32 pos-emb interpolation + single-rounding add on the train side",
        _kw(posadd="fp32"),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "A4",
        "merge_order",
        "2x2 merge in (kx, ky) block order on the train side",
        _kw(merge_order="transposed"),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "C0",
        "pack_composition",
        "image alone vs inside other packs",
        _STRICT,
        _STRICT,
        "bitwise",
        "batch",
    ),
    AblationRow(
        "C1", "pack_composition", "pack order reversed", _STRICT, _STRICT, "bitwise", "packing"
    ),
    AblationRow("C2", None, "run-to-run", _STRICT, _STRICT, "bitwise", "rerun"),
)

#: Controls that must be detected (non-zero signature) by the trace; the others must be zero.
DETECTED_CONTROLS = ("A1", "A2", "A3", "A4")
BITWISE_ROWS = ("A0", "C0", "C1", "C2")

AXES_BY_ID = MappingProxyType({a.axis_id: a for a in K31_MOONVIT_AXES})

__all__ = [
    "ABLATION_ROWS",
    "AXES_BY_ID",
    "AblationRow",
    "BITWISE_ROWS",
    "BOUNDARIES",
    "DETECTED_CONTROLS",
    "K31_MOONVIT_AXES",
    "MODULE",
    "SCHEMA_VERSION",
]
