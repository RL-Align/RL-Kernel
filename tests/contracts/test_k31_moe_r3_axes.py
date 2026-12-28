# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Axes manifest of the K3.1 router / R3 ablation (CPU)."""

from rl_engine.contracts.diagnostics.k31_moe_r3 import (
    DRIFT_FIELDS,
    K31_MOE_R3_AXES,
    K31_MOE_R3_ROWS,
    ROUTING_FIELDS,
    k31_moe_r3_matrix,
)


def test_matrix_rows_and_axes():
    m = k31_moe_r3_matrix()
    assert m["baseline_row"] == "A0" and m["invariant_controls"] == ["C0", "C1", "C2"]
    assert m["rows"] == ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
    assert [a["row"] for a in m["axes"]] == m["rows"][1:]
    assert {a.axis_id for a in K31_MOE_R3_AXES} == set(K31_MOE_R3_ROWS)
    assert m["axes"][2]["kind"] == "gate"  # strict R3 on/off is a control, not a drift probe


def test_routing_and_drift_are_reported_apart():
    m = k31_moe_r3_matrix()["report_groups"]
    assert not set(ROUTING_FIELDS) & set(DRIFT_FIELDS)
    assert m["routing_divergence"] == list(ROUTING_FIELDS)
    assert m["numeric_drift"] == list(DRIFT_FIELDS)
