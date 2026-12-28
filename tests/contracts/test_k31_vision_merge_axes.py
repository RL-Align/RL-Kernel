# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 vision merge axes / replay matrix (RFC #924 item 59). CPU only."""

from __future__ import annotations

import pytest

from rl_engine.contracts.diagnostics.k31_vision_merge import (
    K31_VISION_MERGE_AXES,
    K31_VISION_MERGE_ROWS,
    VisionMergeRow,
    k31_vision_merge_matrix,
)
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES, ModuleDebugAxis


def test_rows_cover_the_matrix():
    ids = [r.row_id for r in K31_VISION_MERGE_ROWS]
    assert ids == ["A0", "A1", "A2", "A3", "A4", "C0", "C1", "C2"]
    cats = {r.row_id: r.category for r in K31_VISION_MERGE_ROWS}
    assert cats["A0"] == "baseline" and cats["C1"] == "invariant_control"
    for r in K31_VISION_MERGE_ROWS:
        assert (r.expected == "bitwise_zero") == (r.category != "root_cause")


def test_axes_are_unique_and_rows_reference_them():
    ids = [a.axis_id for a in K31_VISION_MERGE_AXES]
    assert len(ids) == len(set(ids)) == 7
    assert all(
        isinstance(a, ModuleDebugAxis) and a.module == "vision_merge" for a in K31_VISION_MERGE_AXES
    )
    assert {r.factor for r in K31_VISION_MERGE_ROWS} - {"none"} == set(ids)
    assert "vision_merge" not in MODULE_DEBUG_AXES  # the shared manifest is untouched


def test_matrix_is_json_ready():
    m = k31_vision_merge_matrix()
    assert m["module"] == "vision_merge" and len(m["rows"]) == 8 and len(m["axes"]) == 7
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
        VisionMergeRow(**kwargs)
