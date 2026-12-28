# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 MXFP4 weight / MXFP8 activation ablation axes and replay matrix (RFC #924 item 49).

Follows the #230 taxonomy of ``modules.py`` / ``attention_matrix.py`` (one factor at a time against
a strict baseline, plus invariance controls) but lives in its own module so it does not edit the
shared manifest. The rows are executed by ``rl_engine.ops.quant.mx_ablation``; see
docs/contracts/mx_ablation.md. Rows that change the numeric contract are NOT expected to match the
baseline; they report their drift signature and no zero-mismatch claim is made across contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis

K31_MX_MATRIX_SCHEMA_VERSION = "rlkernel.k31.mx_ablation.debug_matrix.v1"
MODULE = "mx_quant"

_CATEGORIES = {"baseline", "root_cause", "invariant_control"}
_EXPECTED = {"baseline": "bitwise_zero", "invariant_control": "bitwise_zero"}


@dataclass(frozen=True)
class MXAblationRow:
    """One independent case: one factor changed against the strict contract."""

    row_id: str
    label: str
    category: str
    factor: str
    probe: str
    # "bitwise_zero": outputs (and gradients where defined) equal bit for bit under ONE contract.
    # "drift": a different contract with a documented drift signature (never claimed equal).
    # "report": drift is possible but not guaranteed on every target; measured and reported.
    expected: str = "drift"

    def __post_init__(self) -> None:
        for name in ("row_id", "label", "factor", "probe"):
            if not getattr(self, name).strip():
                raise ValueError(f"MX ablation row {name} must be a non-empty string")
        if self.category not in _CATEGORIES:
            raise ValueError(f"unknown MX ablation category {self.category!r}")
        if self.expected not in {"bitwise_zero", "drift", "report"}:
            raise ValueError(f"unknown expectation {self.expected!r}")
        required = _EXPECTED.get(self.category)
        if required is not None and self.expected != required:
            raise ValueError(f"{self.category} rows must use expected={required!r}")
        if self.category == "root_cause" and self.expected == "bitwise_zero":
            raise ValueError("root-cause rows must not expect bitwise zero across contracts")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.row_id,
            "label": self.label,
            "category": self.category,
            "factor": self.factor,
            "probe": self.probe,
            "expected": self.expected,
        }


K31_MX_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(
        MODULE,
        "weight_path",
        "Weight path (dequant to BF16 + tensor-core GEMM vs dequant to FP32 + strict FP32 GEMM)",
        "mx_ablation:A1",
    ),
    ModuleDebugAxis(
        MODULE,
        "activation_precision",
        "Activation precision (MXFP8 quantized vs BF16)",
        "mx_ablation:A2",
    ),
    ModuleDebugAxis(
        MODULE,
        "epilogue_precision",
        "Epilogue (FP32 accumulate + LoRA + scale, one rounding vs BF16 round-then-add)",
        "mx_ablation:A3",
    ),
    ModuleDebugAxis(
        MODULE,
        "e8m0_scale_rule",
        "E8M0 shared-exponent rule (OCP floor vs no-saturation ceil vs round-to-nearest)",
        "mx_ablation:A4a",
    ),
    ModuleDebugAxis(
        MODULE,
        "lora_placement",
        "LoRA delta placement (FP32 epilogue vs separate BF16-output GEMM)",
        "mx_ablation:A5",
    ),
    ModuleDebugAxis(
        MODULE,
        "act_quant_backward",
        "Activation-quant backward (STE through MXFP8 forward vs plain BF16 forward/backward)",
        "mx_ablation:A6",
    ),
    ModuleDebugAxis(
        MODULE,
        "batch_row_position",
        "Batch size and row-position invariance (alone vs batched; permuted rows)",
        "mx_ablation:C0",
        "gate",
    ),
    ModuleDebugAxis(MODULE, "run_to_run", "Run-to-run determinism", "mx_ablation:C2", "gate"),
)

K31_MX_ROWS: tuple[MXAblationRow, ...] = (
    MXAblationRow(
        "A0",
        "Strict contract on both sides",
        "baseline",
        "none",
        "train (batched, CUDA epilogue + quant) vs rollout (row-chunked, torch golden)",
        "bitwise_zero",
    ),
    MXAblationRow(
        "A1",
        "Weight path",
        "root_cause",
        "weight_path",
        "dequant-to-BF16 + BF16 tensor-core GEMM (FP32 out) vs dequant-to-FP32 + strict FP32 GEMM",
    ),
    MXAblationRow(
        "A2",
        "Activation precision",
        "root_cause",
        "activation_precision",
        "MXFP8 activation quant vs BF16 activations into the same FP32 GEMM",
    ),
    MXAblationRow(
        "A3",
        "Epilogue precision",
        "root_cause",
        "epilogue_precision",
        "FP32 epilogue (single rounding) vs round GEMM to BF16 then add LoRA",
    ),
    MXAblationRow(
        "A4a",
        "E8M0 rule: floor vs ceil",
        "root_cause",
        "e8m0_scale_rule",
        "OCP floor(log2 amax) - emax vs smallest non-saturating exponent (activations)",
    ),
    MXAblationRow(
        "A4b",
        "E8M0 rule: floor vs round-to-nearest",
        "root_cause",
        "e8m0_scale_rule",
        "OCP floor vs round-to-nearest log2 of the block amax (activations)",
    ),
    MXAblationRow(
        "A4c",
        "E8M0 rule on the MXFP4 weights",
        "root_cause",
        "e8m0_scale_rule",
        "weights quantized with the OCP floor rule vs the no-saturation ceil rule",
    ),
    MXAblationRow(
        "A5",
        "LoRA placement",
        "root_cause",
        "lora_placement",
        "FP32 LoRA delta in the FP32 epilogue vs delta from a separate BF16-output GEMM",
    ),
    MXAblationRow(
        "A6",
        "Activation-quant backward",
        "root_cause",
        "act_quant_backward",
        "dX of the MXFP8 forward with STE vs dX of the BF16 forward (FP32 gradients)",
        "report",
    ),
    MXAblationRow(
        "C0",
        "Batch / row-position invariance",
        "invariant_control",
        "batch_row_position",
        "rows alone (M=1), in a smaller batch and in the full batch; rows permuted",
        "bitwise_zero",
    ),
    MXAblationRow(
        "C1",
        "Row reorder",
        "invariant_control",
        "batch_row_position",
        "permuted row order gives the permuted outputs",
        "bitwise_zero",
    ),
    MXAblationRow(
        "C2",
        "Run-to-run",
        "invariant_control",
        "run_to_run",
        "repeat the strict forward and backward",
        "bitwise_zero",
    ),
)

_ROW_IDS = {row.row_id for row in K31_MX_ROWS}
_AXIS_IDS = {axis.axis_id for axis in K31_MX_AXES}
assert len(_ROW_IDS) == len(K31_MX_ROWS)
assert all(row.factor in _AXIS_IDS or row.factor == "none" for row in K31_MX_ROWS)


def k31_mx_matrix() -> dict[str, Any]:
    """JSON-ready replay matrix: the axes and the rows."""
    return {
        "schema_version": K31_MX_MATRIX_SCHEMA_VERSION,
        "module": MODULE,
        "axes": [axis.to_dict(row_id=axis.axis_id) for axis in K31_MX_AXES],
        "rows": [row.to_dict() for row in K31_MX_ROWS],
    }
