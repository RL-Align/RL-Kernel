# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import itertools
import os
from unittest.mock import patch

import pytest

from rl_engine.runtime.groups import DENSE_GROUPS, validate_group_selection
from rl_engine.runtime.plan import (
    Implementation,
    IntegrationPlan,
    configure_integration_environment,
    integration_plan_from_environment,
)

DENSE_SUBSETS = [
    frozenset(groups)
    for size in range(6)
    for groups in itertools.combinations(sorted(DENSE_GROUPS), size)
]


@pytest.mark.parametrize(
    "groups", DENSE_SUBSETS, ids=lambda groups: ",".join(sorted(groups)) or "none"
)
def test_dense_subset_matrix(groups):
    invalid_dependency = "G5" in groups and "G2" not in groups
    modes = {
        "off": not groups,
        "observe": not groups,
        "strict": groups == DENSE_GROUPS,
        "relaxed": bool(groups) and groups < DENSE_GROUPS and not invalid_dependency,
    }
    for mode, valid in modes.items():
        if valid:
            assert validate_group_selection(groups, mode) == groups
            assert (
                IntegrationPlan.from_groups(groups, mode=mode).group_plan.enabled_groups == groups
            )
        else:
            with pytest.raises(ValueError, match="G5 requires G2" if invalid_dependency else None):
                validate_group_selection(groups, mode)


@pytest.mark.parametrize("groups", ["G9", "foo", "G6", "G7", "G1,,G2", "none,G1", "G1,g1"])
def test_invalid_groups(groups):
    with pytest.raises(ValueError):
        IntegrationPlan.from_groups(groups)


def test_mode_resolution():
    strict = IntegrationPlan.from_mode("strict").group_plan
    assert strict.enabled_groups == DENSE_GROUPS
    assert strict.validated and strict.fail_on_fallback and strict.bitwise_consistent_eligible
    for mode in ("off", "observe"):
        disabled = IntegrationPlan.from_mode(mode).group_plan
        assert not disabled.enabled_groups
        assert disabled.validated and not disabled.bitwise_consistent_eligible
    for mode, case in (("audit", "R/R"), ("auto", "P/P")):
        legacy = IntegrationPlan.from_mode(mode)
        assert legacy.group_plan is None
        assert {entry.case_id for entry in legacy.cases.values()} == {case}
    with pytest.raises(ValueError, match="groups_override"):
        IntegrationPlan.from_mode("strict", groups_override="G1")
    with pytest.raises(ValueError, match="use strict"):
        IntegrationPlan.from_groups(DENSE_GROUPS)
    with pytest.raises(ValueError, match="use off"):
        IntegrationPlan.from_groups("none")


@pytest.mark.parametrize(
    "plan",
    [
        IntegrationPlan.from_groups("g3,g1"),
        IntegrationPlan.from_mode("strict"),
        IntegrationPlan.from_mode("off"),
        IntegrationPlan.from_mode("relaxed", preset="dense-no-g5"),
    ],
)
@pytest.mark.parametrize("readback_dir", [None, ""], ids=["none", "empty"])
def test_environment_plan_transitions(monkeypatch, tmp_path, plan, readback_dir):
    group_env = (
        "RL_KERNEL_GROUPS",
        "RL_KERNEL_GROUP_MODE",
        "RL_KERNEL_MODEL_FAMILY",
        "RL_KERNEL_PRESET",
        "RL_KERNEL_GROUPS_VALIDATED",
    )
    for name in (
        *group_env,
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
        "RL_KERNEL_READBACK_DIR",
    ):
        monkeypatch.setenv(name, "stale")
    configure_integration_environment(plan, readback_dir=str(tmp_path))
    assert os.environ["RL_KERNEL_READBACK_DIR"] == str(tmp_path)
    assert integration_plan_from_environment() == plan
    assert os.environ.get("RL_KERNEL_PRESET") == plan.group_plan.preset
    assert plan.group_plan.validated == (plan.group_plan.mode != "relaxed")
    assert os.environ["RL_KERNEL_GROUPS_VALIDATED"] == str(plan.group_plan.validated).lower()
    assert plan.group_plan.bitwise_consistent_eligible == (plan.group_plan.mode == "strict")
    legacy = IntegrationPlan.from_case_ids(attention="P/R", ffn="R/P")
    configure_integration_environment(legacy, readback_dir=readback_dir)
    assert os.getenv("RL_KERNEL_READBACK_DIR") is None
    assert all(name not in os.environ for name in group_env)
    assert integration_plan_from_environment() == legacy
    assert legacy.implementation_for("attention", "rollout") is Implementation.RL_KERNEL
    assert legacy.implementation_for("ffn", "rollout") is Implementation.PRODUCTION
    configure_integration_environment(plan)
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "invalid summary")
    assert integration_plan_from_environment() == plan


@pytest.mark.parametrize(
    "mode,groups", [("bad", "G1"), ("", "G1"), ("relaxed", ""), ("relaxed", "G9")]
)
def test_malformed_environment(monkeypatch, mode, groups):
    monkeypatch.setenv("RL_KERNEL_GROUP_MODE", mode)
    monkeypatch.setenv("RL_KERNEL_GROUPS", groups)
    with pytest.raises(ValueError):
        integration_plan_from_environment()


@pytest.mark.parametrize(
    ("groups", "preset", "observe"),
    [
        ([], None, True),
        (["G1"], None, False),
        (["G2", "G5"], None, False),
        (["G1", "G2", "G3", "G4"], "dense-no-g5", False),
        (["G1", "G2", "G3", "G4", "G5"], None, False),
    ],
)
def test_ablation_selection_reaches_runtime(monkeypatch, groups, preset, observe):
    from rl_engine.validation.ablation.selection import GroupSelection, selection_runtime_env

    selection = GroupSelection.from_groups(groups, preset=preset)
    monkeypatch.setenv("RL_KERNEL_PRESET", "stale")
    for key, value in selection_runtime_env(selection, observe_when_native=observe).items():
        monkeypatch.setenv(key, value)

    plan = integration_plan_from_environment()
    assert plan.group_plan.mode.value == selection.mode_name(observe_when_native=observe)
    assert plan.group_plan.preset == preset
    assert plan.group_plan.validated == selection.validated
    assert {group.value for group in plan.group_plan.enabled_groups} == set(groups)


@pytest.mark.parametrize(
    "previous", [IntegrationPlan.from_groups("G1"), IntegrationPlan.from_case_ids()]
)
@patch.dict(os.environ)
def test_group_reconfiguration_clears_previous_readback_directory(tmp_path, previous):
    configure_integration_environment(previous, readback_dir=str(tmp_path))
    assert os.environ["RL_KERNEL_READBACK_DIR"] == str(tmp_path)

    next_plan = IntegrationPlan.from_groups("G2")
    configure_integration_environment(next_plan)
    assert "RL_KERNEL_READBACK_DIR" not in os.environ
    assert integration_plan_from_environment() == next_plan


@patch.dict(os.environ)
def test_named_relaxed_preset_rejects_unbounded_validation():
    plan = IntegrationPlan.from_mode("relaxed", preset="dense-no-g5")
    configure_integration_environment(plan)
    assert not plan.group_plan.to_dict()["validated"]
    assert os.environ["RL_KERNEL_GROUPS_VALIDATED"] == "false"
    os.environ["RL_KERNEL_GROUPS_VALIDATED"] = "true"
    with pytest.raises(ValueError, match="RL_KERNEL_GROUPS_VALIDATED"):
        integration_plan_from_environment()


@patch.dict(os.environ)
def test_legacy_refresh_preserves_caller_readback_directory(monkeypatch, tmp_path):
    for key in ("RL_KERNEL_GROUP_MODE", "RL_KERNEL_GROUPS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    configure_integration_environment(IntegrationPlan.from_case_ids())
    assert os.environ["RL_KERNEL_READBACK_DIR"] == str(tmp_path)
