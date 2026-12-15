# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-only contract test of the Kimi-K3.1 AttnRes/logp ablation rows and axes (item 51)."""

import json

import pytest

from rl_engine.contracts.diagnostics import k31_attnres_logp as m
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES, module_debug_axis

CHAIN_FIELDS = {"attnres", "norm", "lm_head", "logp", "fuse_attn_norm", "fuse_linear_logp"}


def test_axes_are_unique_and_new():
    ids = [a.axis_id for a in m.K31_ATTNRES_LOGP_AXES]
    assert len(ids) == len(set(ids)) == 5
    assert all(a.module == m.MODULE for a in m.K31_ATTNRES_LOGP_AXES)
    # sibling PRs own modules.py: this module must not collide with its modules
    assert m.MODULE not in MODULE_DEBUG_AXES
    with pytest.raises(ValueError):
        module_debug_axis(m.MODULE, ids[0])


def test_rows_cover_the_rfc_table():
    ids = [r.row_id for r in m.ABLATION_ROWS]
    assert len(ids) == len(set(ids))
    for needed in ("A0", "A1", "A2", "A3", "A4", "A5a", "A5b", "A5c", "C0", "C1", "C2"):
        assert needed in ids
    axes = {a.axis_id for a in m.K31_ATTNRES_LOGP_AXES}
    for row in m.ABLATION_ROWS:
        assert row.axis_id is None or row.axis_id in axes
        assert set(row.train_kwargs()) <= CHAIN_FIELDS
        assert set(row.rollout_kwargs()) <= CHAIN_FIELDS


def test_one_factor_at_a_time():
    strict = {}
    for row in m.ABLATION_ROWS:
        if row.row_id in ("A0", "C0", "C1", "C2"):
            assert row.train_kwargs() == row.rollout_kwargs() == strict
        elif row.row_id.startswith(("A1", "A2", "A3", "A4")):
            assert len(row.train_kwargs()) == 1 and row.rollout_kwargs() == strict
        elif row.row_id.startswith("A5"):
            assert row.train_kwargs() == strict and 1 <= len(row.rollout_kwargs()) <= 2


def test_expectations():
    exp = {r.row_id: r.expect for r in m.ABLATION_ROWS}
    assert {exp[i] for i in ("A0", "C0", "C1", "C2", "A5a")} == {"bitwise"}
    assert {exp[i] for i in ("A1", "A1t", "A2", "A3", "A4")} == {"drift"}
    assert m.ablation_row("A5b").expect == "report"
    with pytest.raises(ValueError):
        m.ablation_row("A9")
    with pytest.raises(ValueError):
        m.AblationRow("X", None, "x", (), (), "maybe")


def test_manifest_is_json_and_shares_the_method():
    manifest = m.k31_attnres_logp_matrix()
    json.dumps(manifest)
    assert manifest["method"] == "fixed_replay_one_at_a_time"
    assert manifest["cartesian_product"] is False
    assert manifest["boundaries"] == ["out", "x", "logits", "logp"]
    assert manifest["rollout_chunks"] == [1, 7, 64]
    assert len(manifest["rows"]) == len(m.ABLATION_ROWS)
