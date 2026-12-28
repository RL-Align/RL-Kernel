# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-only contract test of the Kimi-K3.1 4-layer chain rows and axes (item 27)."""

import json

import pytest

from rl_engine.contracts.diagnostics import k31_chain as m
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES, module_debug_axis


def test_axes_unique_and_not_in_modules_py():
    ids = [a.axis_id for a in m.K31_CHAIN_AXES]
    assert len(ids) == len(set(ids)) == 5
    assert m.MODULE not in MODULE_DEBUG_AXES
    with pytest.raises(ValueError):
        module_debug_axis(m.MODULE, ids[0])


def test_rows_cover_the_rfc_table():
    ids = [r.row_id for r in m.CHAIN_ROWS]
    assert len(ids) == len(set(ids))
    for needed in ("A0", "A1", "A2", "A3", "A4", "A5", "C0", "C1", "C2", "HF"):
        assert needed in ids
    axes = {a.axis_id for a in m.K31_CHAIN_AXES}
    assert {r.axis_id for r in m.CHAIN_ROWS if r.row_id in {"A1", "A2", "A3", "A4", "A5"}} == axes


def test_expectations_and_first_drift_layers():
    exp = {r.row_id: r.expect for r in m.CHAIN_ROWS}
    assert {exp[i] for i in ("A0", "C0", "C1", "C2", "B0", "B1", "B2")} == {"bitwise"}
    assert {exp[i] for i in ("A1", "A2", "A3", "A4", "A5")} == {"drift"}
    assert exp["HF"] == "report"
    fd = m.expected_first_drift()
    assert fd["A1"][0] == 3 and fd["A4"][0] == 1 and fd["A2"][0] == 0 and fd["A5"][0] == 0
    with pytest.raises(ValueError):
        m.ChainRow("X", None, "x", "drift")  # drift rows must name a first-drift location
    with pytest.raises(ValueError):
        m.chain_row("A9")


def test_boundary_sequence_matches_layer_plan():
    seq = m.boundary_sequence()
    assert seq[0] == (-1, "embed") and seq[-1] == (-1, "logp")
    assert (0, "attn_mix") not in seq and (1, "attn_mix") in seq  # layer 0 has no blocks yet
    assert (3, "dsa_topk") in seq and (0, "dsa_topk") not in seq
    assert (0, "situ") in seq and (1, "moe_combine") in seq
    assert len(seq) == len(set(seq))


def test_manifest_is_json():
    manifest = m.k31_chain_matrix()
    json.dumps(manifest)
    assert manifest["cartesian_product"] is False
    assert len(manifest["rows"]) == len(m.CHAIN_ROWS)
