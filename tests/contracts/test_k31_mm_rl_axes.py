# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-only contract test of the multimodal RL chain rows and axes (item 60)."""

import json

import pytest

from rl_engine.contracts.diagnostics import k31_mm_rl as m
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES, module_debug_axis


def test_axes_unique_and_not_in_modules_py():
    ids = [a.axis_id for a in m.K31_MM_RL_AXES]
    assert len(ids) == len(set(ids)) == 6
    assert m.MODULE not in MODULE_DEBUG_AXES
    with pytest.raises(ValueError):
        module_debug_axis(m.MODULE, ids[0])


def test_rows_cover_the_rfc_table():
    ids = [r.row_id for r in m.MM_ROWS]
    assert len(ids) == len(set(ids))
    for needed in (
        "A0",
        "A0p",
        "T0",
        "C0",
        "C1",
        "C2",
        "U0",
        "W2",
        "M1",
        "M2",
        "M3",
        "M4",
        "M5",
        "M6",
        "HF",
    ):
        assert needed in ids
    axes = {a.axis_id for a in m.K31_MM_RL_AXES}
    assert {r.axis_id for r in m.MM_ROWS if r.axis_id} == axes


def test_expectations_and_stages():
    exp = {r.row_id: r.expect for r in m.MM_ROWS}
    assert {
        exp[i] for i in ("A0", "A0p", "T0", "C0", "C1", "C2", "U0", "U1", "U2", "W2", "W2g")
    } == {"bitwise"}
    assert {exp[i] for i in ("M1", "M2", "M4", "M5", "M6")} == {"drift"}
    assert exp["HF"] == "report" and exp["M3"] == "report"
    fd = m.expected_first_drift()
    assert fd["M1"][0] == "vision" and fd["M4"][0] == "merge" and fd["M6"][:2] == ("chain", 0)
    assert m.mm_row("T0").scope == "text_only" and m.mm_row("W2").scope == "ws2"
    with pytest.raises(ValueError):
        m.MMRow("X", None, "x", "drift")
    with pytest.raises(ValueError):
        m.mm_row("Z9")


def test_manifest_is_json():
    manifest = m.k31_mm_rl_matrix()
    json.dumps(manifest)
    assert manifest["cartesian_product"] is False and manifest["stages"][0] == "vision"
    assert len(manifest["rows"]) == len(m.MM_ROWS)
