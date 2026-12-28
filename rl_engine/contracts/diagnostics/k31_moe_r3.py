# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Module axes of the Kimi-K3.1 router / R3 ablation (RFC #924 item 48).

Same taxonomy as ``modules.py`` (one factor at a time, fixed replay, invariant controls) for the
``moe_r3`` module. It is a separate file so the shared module manifest is not edited; the
rows are the ones ``rl_engine.ops.moe.k31_moe_ablation.ablation_rows`` runs. Every row reports
routing divergence and numeric drift as two separate groups.
"""

from __future__ import annotations

from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis

MODULE = "moe_r3"
BASELINE_ROW = "A0"
INVARIANT_CONTROLS = ("C0", "C1", "C2")

# Reported for every row, kept apart on purpose.
ROUTING_FIELDS = (
    "set_diff_frac",
    "order_diff_frac",
    "max_gate_weight_diff",
    "cutoff_gap_16_17",
)
DRIFT_FIELDS = (
    "out_max_abs",
    "out_mismatch_frac",
    "logp_max_abs",
    "logp_mismatch_frac",
    "dx_max_abs",
    "dx_mismatch_frac",
)

K31_MOE_R3_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(
        MODULE,
        "router_numerics",
        "Native router (cuBLAS gate GEMM, topk unsorted), R3 off",
        "native_router_train_vs_decode",
    ),
    ModuleDebugAxis(
        MODULE,
        "router_replay",
        "R3 replay of rollout expert ids, gate weights from train logits",
        "native_router_r3_replay",
    ),
    ModuleDebugAxis(
        MODULE,
        "strict_replay_control",
        "R3 on vs off with the strict router",
        "strict_router_r3_replay",
        "gate",
    ),
    ModuleDebugAxis(
        MODULE,
        "ep_combine_order",
        "Combine order: slot vs expert id vs EP-rank partial sums",
        "ep_combine_order",
    ),
    ModuleDebugAxis(
        MODULE,
        "moe_act_quant",
        "MXFP8 activation quantization on the rollout only",
        "mxfp8_act_quant_rollout_only",
    ),
    ModuleDebugAxis(
        MODULE,
        "topk_slot_order",
        "Slot order of the same top-16 set",
        "topk_slot_permutation",
    ),
)

# Axis -> matrix row (A0 is the strict baseline, A1..A6 are the axes in order).
K31_MOE_R3_ROWS: dict[str, str] = {
    "router_numerics": "A1",
    "router_replay": "A2",
    "strict_replay_control": "A3",
    "ep_combine_order": "A4",
    "moe_act_quant": "A5",
    "topk_slot_order": "A6",
}


def k31_moe_r3_matrix() -> dict:
    """Manifest in the shape of one ``module_debug_matrix()["modules"]`` entry."""
    return {
        "baseline_row": BASELINE_ROW,
        "rows": [BASELINE_ROW, *K31_MOE_R3_ROWS.values()],
        "invariant_controls": list(INVARIANT_CONTROLS),
        "axes": [a.to_dict(row_id=K31_MOE_R3_ROWS[a.axis_id]) for a in K31_MOE_R3_AXES],
        "report_groups": {
            "routing_divergence": list(ROUTING_FIELDS),
            "numeric_drift": list(DRIFT_FIELDS),
        },
    }
