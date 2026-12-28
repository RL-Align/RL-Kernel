# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 MXFP4/MXFP8 ablation axes / replay matrix (RFC #924 item 49). CPU only."""

from __future__ import annotations

import pytest

from rl_engine.contracts.diagnostics.k31_mx_ablation import (
    K31_MX_AXES,
    K31_MX_ROWS,
    MXAblationRow,
    k31_mx_matrix,
)
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES, ModuleDebugAxis


def test_rows_cover_the_rfc_matrix():
    ids = [r.row_id for r in K31_MX_ROWS]
    assert ids == ["A0", "A1", "A2", "A3", "A4a", "A4b", "A4c", "A5", "A6", "C0", "C1", "C2"]
    cats = {r.row_id: r.category for r in K31_MX_ROWS}
    assert cats["A0"] == "baseline" and cats["C2"] == "invariant_control"
    for r in K31_MX_ROWS:
        if r.category != "root_cause":
            assert r.expected == "bitwise_zero"
        else:
            assert r.expected in ("drift", "report")  # never a zero-mismatch claim across contracts
    assert {r.row_id for r in K31_MX_ROWS if r.expected == "report"} == {"A6"}


def test_axes_are_unique_module_axes_and_rows_reference_them():
    ids = [a.axis_id for a in K31_MX_AXES]
    assert len(ids) == len(set(ids)) == 8
    assert all(isinstance(a, ModuleDebugAxis) and a.module == "mx_quant" for a in K31_MX_AXES)
    assert {r.factor for r in K31_MX_ROWS} - {"none"} == set(ids)
    assert {a.kind for a in K31_MX_AXES if a.kind == "gate"} == {"gate"}
    assert "mx_quant" not in MODULE_DEBUG_AXES  # the shared manifest is deliberately untouched


def test_matrix_is_json_ready():
    m = k31_mx_matrix()
    assert m["module"] == "mx_quant" and len(m["rows"]) == 12 and len(m["axes"]) == 8
    assert m["axes"][0]["row"] == m["axes"][0]["id"]
    assert {r["id"] for r in m["rows"]} == {r.row_id for r in K31_MX_ROWS}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(row_id=" ", label="x", category="baseline", factor="none", probe="p"),
        dict(row_id="X", label="x", category="bogus", factor="f", probe="p"),
        dict(
            row_id="X", label="x", category="baseline", factor="none", probe="p", expected="drift"
        ),
        dict(
            row_id="X",
            label="x",
            category="root_cause",
            factor="f",
            probe="p",
            expected="bitwise_zero",
        ),
        dict(row_id="X", label="x", category="root_cause", factor="f", probe="p", expected="nope"),
        dict(row_id="X", label="x", category="invariant_control", factor="f", probe=" "),
    ],
)
def test_row_validation_fails_closed(kwargs):
    with pytest.raises(ValueError):
        MXAblationRow(**kwargs)
