# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-only contract test of the Kimi-K3.1 MoonViT axes, rows and strict contract (item 58)."""

import dataclasses

import pytest

from rl_engine.contracts.diagnostics import k31_moonvit as m
from rl_engine.contracts.diagnostics.modules import MODULE_DEBUG_AXES, module_debug_axis
from rl_engine.contracts.operators import k31_moonvit as c

CONFIG_FIELDS = {f.name for f in dataclasses.fields(c.StrictConfig)}


def test_axes_are_unique_and_do_not_touch_modules_py():
    ids = [a.axis_id for a in m.K31_MOONVIT_AXES]
    assert len(ids) == len(set(ids)) == 6
    assert all(a.module == m.MODULE for a in m.K31_MOONVIT_AXES)
    assert m.MODULE not in MODULE_DEBUG_AXES
    with pytest.raises(ValueError):
        module_debug_axis(m.MODULE, ids[0])


def test_rows_cover_the_item_58_matrix():
    ids = [r.row_id for r in m.ABLATION_ROWS]
    assert len(ids) == len(set(ids))
    assert {"A0", "A1", "A1b", "A2", "A3", "A4", "A5", "C0", "C1", "C2"} == set(ids)
    axes = {a.axis_id for a in m.K31_MOONVIT_AXES}
    for row in m.ABLATION_ROWS:
        assert row.axis_id is None or row.axis_id in axes
        assert (
            set(row.train_kwargs()) <= CONFIG_FIELDS and set(row.rollout_kwargs()) <= CONFIG_FIELDS
        )
        c.StrictConfig(**row.train_kwargs())
        c.StrictConfig(**row.rollout_kwargs())


def test_one_factor_at_a_time_and_expectations():
    exp = {r.row_id: r.expect for r in m.ABLATION_ROWS}
    assert {exp[i] for i in m.BITWISE_ROWS} == {"bitwise"}
    assert {exp[i] for i in m.DETECTED_CONTROLS} == {"drift"}
    for row in m.ABLATION_ROWS:
        if row.row_id in m.BITWISE_ROWS:
            assert row.train_kwargs() == row.rollout_kwargs() == {}
        elif row.row_id in m.DETECTED_CONTROLS:
            knobs = {
                "gemm_impl": "gemm",
                "pos_interp_align": "align_corners",
                "pos_add_precision": "posadd",
                "merge_order": "merge_order",
            }
            assert row.axis_id and set(row.train_kwargs()) == {knobs[row.axis_id]}
            assert row.rollout_kwargs() == {}


def test_contract_constants():
    assert m.BOUNDARIES == c.STAGES
    assert c.VISION_RMS_EPS == 2.0**-23 and c.GEMM_K_ALIGN == 8 and c.META_FIELDS == 8
    assert c.STAGES[0] == "patch_embed" and c.STAGES[-1] == "projector" and len(c.STAGES) == 30
    assert c.GEMM_ENV == {"CUBLAS_WORKSPACE_CONFIG": ":16:8", "CUBLASLT_WORKSPACE_SIZE": "1"}
    assert c.StrictConfig().is_contract and not c.StrictConfig(posadd="fp32").is_contract


@pytest.mark.parametrize(
    "kw",
    [
        {"gemm": "x"},
        {"posadd": "fp16"},
        {"merge_order": "z"},
        {"align_corners": 1},
        {"attention": "x"},
    ],
)
def test_strict_config_fails_closed(kw):
    with pytest.raises(ValueError):
        c.StrictConfig(**kw)


def test_row_validation():
    with pytest.raises(ValueError):
        m.AblationRow("X", None, "x", (), (), "maybe")
    with pytest.raises(ValueError):
        m.AblationRow("X", None, "x", (), (), "bitwise", "other")
