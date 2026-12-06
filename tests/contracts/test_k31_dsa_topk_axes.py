# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA top-k ablation axes / replay matrix (RFC #924 item 47). CPU only."""

from __future__ import annotations

import pytest

from rl_engine.contracts.diagnostics.k31_dsa_topk import (
    K31_DSA_TOPK_AXES,
    K31_DSA_TOPK_ROWS,
    DSATopKAblationRow,
    k31_dsa_topk_matrix,
)
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES, ModuleDebugAxis


def test_rows_cover_the_rfc_matrix():
    ids = [r.row_id for r in K31_DSA_TOPK_ROWS]
    assert ids == ["A0", "A1", "A2", "A3a", "A3b", "A4", "C0", "C1", "C2"]
    cats = {r.row_id: r.category for r in K31_DSA_TOPK_ROWS}
    assert cats["A0"] == "baseline" and cats["C1"] == "invariant_control"
    for r in K31_DSA_TOPK_ROWS:
        if r.category != "root_cause":
            assert r.expected == "bitwise_zero"


def test_axes_are_unique_module_axes_and_rows_reference_them():
    ids = [a.axis_id for a in K31_DSA_TOPK_AXES]
    assert len(ids) == len(set(ids)) == 7
    assert all(isinstance(a, ModuleDebugAxis) and a.module == "dsa_topk" for a in K31_DSA_TOPK_AXES)
    assert {r.factor for r in K31_DSA_TOPK_ROWS} - {"none"} == set(ids)
    assert "dsa_topk" not in MODULE_DEBUG_AXES  # the shared manifest is deliberately untouched


def test_matrix_is_json_ready():
    m = k31_dsa_topk_matrix()
    assert m["module"] == "dsa_topk" and len(m["rows"]) == 9 and len(m["axes"]) == 7
    assert m["axes"][0]["row"] == m["axes"][0]["id"]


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
        DSATopKAblationRow(**kwargs)
