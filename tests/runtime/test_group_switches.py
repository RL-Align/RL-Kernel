# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import itertools
import json
import os
from unittest.mock import patch

import pytest

from rl_engine.runtime.groups import (
    DENSE_GROUPS,
    GROUP_PRESETS,
    PROVISIONAL_GROUP_PRESETS,
    GroupSwitchPlan,
    ModelFamily,
    OperatorGroup,
    ProvisionalGroupPreset,
    validate_group_selection,
)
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
        IntegrationPlan.from_mode("relaxed", preset="relaxed-dense-v0"),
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
        (["G1", "G3", "G4"], "relaxed-dense-v0", False),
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


@patch.dict(os.environ)
def test_provisional_relaxed_dense_v0_preset_contract_and_execution():
    assert "relaxed-dense-v0" in GROUP_PRESETS
    assert GROUP_PRESETS["relaxed-dense-v0"] == (
        ModelFamily.DENSE,
        frozenset({OperatorGroup.G1, OperatorGroup.G3, OperatorGroup.G4}),
    )

    spec = PROVISIONAL_GROUP_PRESETS["relaxed-dense-v0"]
    assert spec.name == "relaxed-dense-v0"
    assert spec.version == "0.1.0-provisional"
    assert spec.model_family is ModelFamily.DENSE
    assert spec.rl_kernel_groups == frozenset(
        {OperatorGroup.G1, OperatorGroup.G3, OperatorGroup.G4}
    )
    assert spec.native_groups == frozenset({OperatorGroup.G2, OperatorGroup.G5})
    assert spec.group_states == {
        "G1": "rl_kernel",
        "G2": "native",
        "G3": "rl_kernel",
        "G4": "rl_kernel",
        "G5": "native",
    }
    assert spec.validated is False
    assert spec.provisional is True
    assert dict(spec.error_bounds) == {}
    assert spec.requires_bitwise_consistency is False
    assert spec.bitwise_claim is False
    assert spec.source_candidate == "no-G5-no-G2"
    assert "8070163297" in spec.source_reference
    assert not any("#909" in blocker for blocker in spec.blockers)
    assert not any("#1396" in blocker for blocker in spec.blockers)
    assert any("Task 19" in blocker for blocker in spec.blockers)
    assert "error_bounds" in spec.tbd_fields
    assert "validated" in spec.tbd_fields

    # Resolving via GroupSwitchPlan and IntegrationPlan routes G1/G3/G4 natively.
    plan = IntegrationPlan.from_mode("relaxed", preset="relaxed-dense-v0")
    assert plan.uses_group_routing is True
    assert plan.group_plan == spec.to_group_switch_plan()
    assert plan.group_plan == GroupSwitchPlan.resolve("relaxed", preset="relaxed-dense-v0")
    assert plan.group_plan.validated is False
    assert plan.group_plan.fail_on_fallback is False
    assert plan.group_plan.bitwise_consistent_eligible is False
    for group in (OperatorGroup.G1, OperatorGroup.G3, OperatorGroup.G4):
        assert plan.group_enabled(group) is True
    for group in (OperatorGroup.G2, OperatorGroup.G5):
        assert plan.group_enabled(group) is False

    configure_integration_environment(plan)
    assert os.environ["RL_KERNEL_GROUPS"] == "G1,G3,G4"
    assert os.environ["RL_KERNEL_GROUP_MODE"] == "relaxed"
    assert os.environ["RL_KERNEL_PRESET"] == "relaxed-dense-v0"
    assert os.environ["RL_KERNEL_GROUPS_VALIDATED"] == "false"
    assert integration_plan_from_environment() == plan

    os.environ["RL_KERNEL_GROUPS_VALIDATED"] = "true"
    with pytest.raises(ValueError, match="RL_KERNEL_GROUPS_VALIDATED"):
        integration_plan_from_environment()


def test_provisional_preset_serialization_and_fingerprint_sensitivity():
    spec = PROVISIONAL_GROUP_PRESETS["relaxed-dense-v0"]
    assert len(spec.sha256) == 64
    assert spec.sha256 == PROVISIONAL_GROUP_PRESETS["relaxed-dense-v0"].sha256

    different_version = ProvisionalGroupPreset(
        name="relaxed-dense-v0",
        version="0.2.0-provisional",
        model_family=ModelFamily.DENSE,
        rl_kernel_groups=frozenset({OperatorGroup.G1, OperatorGroup.G3, OperatorGroup.G4}),
    )
    different_groups = ProvisionalGroupPreset(
        name="relaxed-dense-v0",
        version=spec.version,
        model_family=ModelFamily.DENSE,
        rl_kernel_groups=frozenset(
            {OperatorGroup.G1, OperatorGroup.G2, OperatorGroup.G3, OperatorGroup.G4}
        ),
    )
    assert spec.sha256 != different_version.sha256
    assert spec.sha256 != different_groups.sha256

    payload = json.loads(json.dumps(spec.to_dict()))
    assert payload["name"] == "relaxed-dense-v0"
    assert payload["validated"] is False
    assert payload["provisional"] is True
    assert payload["error_bounds"] == {}
    assert payload["requires_bitwise_consistency"] is False
    assert payload["bitwise_claim"] is False
    assert payload["rl_kernel_groups"] == ["G1", "G3", "G4"]
    assert payload["native_groups"] == ["G2", "G5"]
    assert payload["sha256"] == spec.sha256

    record = json.loads(json.dumps(spec.to_preset_selection_record()))
    assert record == spec.to_group_switch_plan().to_preset_selection_record()
    assert record["mode"] == "relaxed"
    assert record["preset"] == {
        "name": "relaxed-dense-v0",
        "version": "0.1.0-provisional",
        "sha256": spec.sha256,
        "validated": False,
        "provisional": True,
        "error_bounds": {},
    }
    assert record["rl_kernel_groups"] == ["G1", "G3", "G4"]
    assert record["native_groups"] == ["G2", "G5"]
    assert record["groups"] == spec.group_states
    assert record["validated"] is False
    assert record["requires_bitwise_consistency"] is False
    assert record["bitwise_claim"] is False

    # Plans without a registered preset metadata entry fail closed on to_preset_selection_record.
    with pytest.raises(ValueError, match="registered presets"):
        GroupSwitchPlan.resolve("relaxed", groups_override="G1").to_preset_selection_record()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "name": "",
                "version": "0.1.0-provisional",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset({OperatorGroup.G1}),
            },
            "name must be non-empty",
        ),
        (
            {
                "name": "p",
                "version": " ",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset({OperatorGroup.G1}),
            },
            "version must be non-empty",
        ),
        (
            {
                "name": "p",
                "version": "0.1.0-provisional",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset({OperatorGroup.G1, OperatorGroup.G3}),
                "validated": True,
                "provisional": True,
                "error_bounds": {"logp_abs_p99": 1e-3},
            },
            "validated=False",
        ),
        (
            {
                "name": "p",
                "version": "0.1.0",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset({OperatorGroup.G1, OperatorGroup.G3}),
                "validated": True,
                "provisional": False,
                "error_bounds": {},
            },
            "must declare error_bounds",
        ),
        (
            {
                "name": "p",
                "version": "0.1.0-provisional",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset({OperatorGroup.G1, OperatorGroup.G5}),
            },
            "G5 requires G2",
        ),
        (
            {
                "name": "p",
                "version": "0.1.0-provisional",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": DENSE_GROUPS,
            },
            "use strict",
        ),
        (
            {
                "name": "p",
                "version": "0.1.0-provisional",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset(),
            },
            "use off",
        ),
        (
            {
                "name": "p",
                "version": "0.1.0-provisional",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset({OperatorGroup.G6}),
            },
            "dense does not support G6",
        ),
        (
            {
                "name": "p",
                "version": "0.1.0-provisional",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset({OperatorGroup.G1}),
                "error_bounds": {"logp_abs_p99": -0.1},
            },
            "non-negative",
        ),
        (
            {
                "name": "p",
                "version": "0.1.0-provisional",
                "model_family": ModelFamily.DENSE,
                "rl_kernel_groups": frozenset({OperatorGroup.G1}),
                "error_bounds": {"logp_abs_p99": True},
            },
            "must be a number",
        ),
    ],
)
def test_provisional_preset_rejects_invalid_definitions(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ProvisionalGroupPreset(**kwargs)
