# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Contract test of the Kimi-K3.1 13-layer chain rows, axes and boundary semantics (item 28)."""

import json

import pytest

from rl_engine.contracts.diagnostics import k31_13layer as m
from rl_engine.contracts.diagnostics import k31_chain as base
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES, module_debug_axis


def test_axes_unique_and_not_in_modules_py():
    ids = [a.axis_id for a in m.K31_13L_AXES]
    assert len(ids) == len(set(ids)) == 8
    assert m.MODULE not in MODULE_DEBUG_AXES
    with pytest.raises(ValueError):
        module_debug_axis(m.MODULE, ids[-1])
    assert ids[:5] == [a.axis_id for a in base.K31_CHAIN_AXES]  # item-27 axes are kept


def test_layout_is_3_kda_1_dsa_with_dense_first_layer():
    assert len(m.LAYER_PLAN_13L) == 13
    kinds = [a for a, _ in m.LAYER_PLAN_13L]
    assert kinds == ["kda", "kda", "kda", "dsa"] * 3 + ["kda"]
    assert m.DSA_LAYERS_0BASED == (3, 7, 11)
    assert [mlp for _, mlp in m.LAYER_PLAN_13L] == ["dense"] + ["moe"] * 12
    assert m.layer_plan(4) == tuple(
        zip(("kda", "kda", "kda", "dsa"), ("dense", "moe", "moe", "moe"))
    )


def test_boundary_semantics_commit_at_layer_idx_mod_12():
    # modeling_kimi_linear.py:995 ``layer_idx % attn_res_block_size == 0``, 0-based
    assert m.COMMIT_LAYERS == (0, 12)
    assert m.FIRST_COMPLETED_BLOCK_READER == 12
    seq = m.boundary_sequence_13l()
    assert (0, "block_commit") in seq and (12, "block_commit") in seq
    assert (6, "block_commit") not in seq and (11, "block_commit") not in seq
    assert all((i, "history") in seq for i in range(13))
    # the history is read before attention at every layer and after the commit at layer 12
    assert (
        seq.index((12, "attn_mix")) < seq.index((12, "block_commit")) < seq.index((12, "history"))
    )
    assert (0, "attn_mix") not in seq and (1, "attn_mix") in seq


def test_rows_cover_rfc_item_28():
    ids = [r.row_id for r in m.CHAIN_ROWS_13L]
    assert len(ids) == len(set(ids))
    for needed in ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A6b", "A7", "A8"):
        assert needed in ids
    for needed in ("C0", "C1", "C2", "B0", "B1", "B2", "HF"):
        assert needed in ids
    axes = {a.axis_id for a in m.K31_13L_AXES}
    assert {r.axis_id for r in m.CHAIN_ROWS_13L if r.axis_id} == axes


def test_expected_first_drift_locations():
    fd = m.expected_first_drift_13l()
    assert fd["A1"] == (3, frozenset({"dsa_topk"}))
    assert fd["A4"][0] == 1 and fd["A2"][0] == 0 and fd["A5"][0] == 0
    assert fd["A6"] == (12, frozenset({"history"}))  # late commit: first seen at layer 12
    assert fd["A6b"] == (11, frozenset({"history"}))  # early commit: one layer before
    assert fd["A7"] == (12, frozenset({"history"}))
    assert fd["A8"] == (3, frozenset({"dsa_topk"}))  # first DSA layer
    exp = {r.row_id: r.expect for r in m.CHAIN_ROWS_13L}
    assert {exp[i] for i in ("A0", "C0", "C1", "C2", "B0", "B1", "B2")} == {"bitwise"}
    assert {exp[i] for i in ("A6", "A6b", "A7", "A8")} == {"drift"} and exp["HF"] == "report"
    for r in m.CHAIN_ROWS_13L:
        if r.row_id in ("A6", "A6b", "A7", "A8"):
            assert r.injected_on == "rollout"
    with pytest.raises(ValueError):
        m.chain_row_13l("A9")


def test_boundary_sequence_extends_item_27():
    seq4 = base.boundary_sequence()
    seq13 = m.boundary_sequence_13l()
    for b in seq4:  # every item-27 boundary of layers 0..3 + globals is still there
        assert b in seq13
    assert len(seq13) == len(set(seq13))
    assert (11, "dsa_topk") in seq13 and (12, "dsa_topk") not in seq13
    assert (12, "q_conv") in seq13 and (7, "q_a_proj") in seq13
    assert seq13[0] == (-1, "embed") and seq13[-1] == (-1, "logp")
    new = set(seq13) - set(seq4)
    assert {b for b in new if b[1] in m.HISTORY_BOUNDARIES} == {
        (0, "block_commit"),
        (12, "block_commit"),
    } | {(i, "history") for i in range(13)}


def test_manifest_is_json():
    manifest = m.k31_13layer_matrix()
    json.dumps(manifest)
    assert manifest["cartesian_product"] is False
    assert manifest["dsa_layers_0based"] == [3, 7, 11] and manifest["commit_layers"] == [0, 12]
    assert len(manifest["rows"]) == len(m.CHAIN_ROWS_13L)
    assert manifest["index_topk"] == 2048 and manifest["attn_res_block_size"] == 12
