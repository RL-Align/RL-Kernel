# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for dual-granularity ablation group selection and default matrices."""

from __future__ import annotations

import itertools
import os
import sys
import types
from dataclasses import dataclass
from enum import Enum

import pytest

import rl_engine.validation.ablation as ablation_pkg
from rl_engine.validation.ablation.selection import (
    CASE_ENV_VARS,
    GROUP_DEPENDENCIES,
    GROUP_ENV_VARS,
    GROUP_IDS,
    GROUP_PRESETS,
    GROUP_SELECTION_SCHEMA_VERSION,
    GROUP_TO_SUMMARY_UNIT,
    PROVIDER_STRICT_ENV,
    RUNTIME_MODE_ENV,
    UNIT_IDS,
    AblationCase,
    Granularity,
    GroupGranularity,
    GroupSelection,
    GroupSelectionError,
    UnitGranularity,
    ablation_case_fingerprint,
    ablation_case_from_dict,
    ablation_matrix_fingerprint,
    build_default_matrix,
    get_granularity,
    group_selection_from_dict,
    selection_case_env,
    selection_fingerprint,
    selection_from_environment,
    selection_runtime_env,
)


def _unit_selection(units: dict[str, str]) -> GroupSelection:
    return GroupSelection(units=units)


def test_granularity_polymorphism_and_no_op_unit_boundary():
    group_g = get_granularity("group")
    unit_g = get_granularity("unit")

    assert isinstance(group_g, Granularity)
    assert isinstance(group_g, GroupGranularity)
    assert isinstance(unit_g, Granularity)
    assert isinstance(unit_g, UnitGranularity)
    assert get_granularity("group") is group_g
    assert get_granularity("unit") is unit_g
    assert group_g.name == "group" and group_g.keys == GROUP_IDS
    assert unit_g.name == "unit" and unit_g.keys == UNIT_IDS

    assert not hasattr(GroupSelection, "enabled_units")
    assert not hasattr(GroupSelection, "native_units")
    for name in (
        "Granularity",
        "GroupGranularity",
        "UnitGranularity",
        "get_granularity",
        "GroupSelection",
        "AblationCase",
        "build_default_matrix",
        "selection_runtime_env",
        "selection_from_environment",
        "selection_fingerprint",
        "ablation_matrix_fingerprint",
    ):
        assert hasattr(ablation_pkg, name)

    projected = group_g.to_unit_states(
        {
            "G1": "rl_kernel",
            "G2": "native",
            "G3": "rl_kernel",
            "G4": "native",
            "G5": "native",
        }
    )
    assert projected == {"attention": "rl_kernel", "ffn": "native", "logp": "native"}
    assert unit_g.to_unit_states(projected) == projected

    no_op_entry = {
        "actual_backend": "none",
        "call_count": 0,
        "fallback": False,
        "tp_world": 1,
        "cp_world": 1,
    }
    assert group_g.is_no_op_unit("G5", no_op_entry) is True
    assert unit_g.is_no_op_unit("G5", no_op_entry) is False
    assert unit_g.is_no_op_unit("attention", no_op_entry) is False
    assert group_g.is_no_op_unit("G2", no_op_entry) is False

    for bad_entry in (
        {"actual_backend": "none", "call_count": 0, "fallback": False, "cp_world": 1},
        {"actual_backend": "none", "call_count": 0, "fallback": False, "tp_world": 1},
        {
            "actual_backend": "native",
            "call_count": 0,
            "fallback": False,
            "tp_world": 1,
            "cp_world": 1,
        },
        {
            "actual_backend": "none",
            "call_count": 1,
            "fallback": False,
            "tp_world": 1,
            "cp_world": 1,
        },
        {
            "actual_backend": "none",
            "call_count": False,
            "fallback": False,
            "tp_world": 1,
            "cp_world": 1,
        },
        {
            "actual_backend": "none",
            "call_count": 0,
            "fallback": True,
            "tp_world": 1,
            "cp_world": 1,
        },
        {
            "actual_backend": "none",
            "call_count": 0,
            "fallback": False,
            "tp_world": 2,
            "cp_world": 1,
        },
        {
            "actual_backend": "none",
            "call_count": 0,
            "fallback": False,
            "tp_world": 1,
            "cp_world": 2,
        },
    ):
        assert group_g.is_no_op_unit("G5", bad_entry) is False


def test_unit_selection_validation():
    with pytest.raises(GroupSelectionError, match="exactly"):
        _unit_selection({"attention": "native"})
    with pytest.raises(GroupSelectionError, match="must be one of"):
        _unit_selection({unit: "maybe" for unit in UNIT_IDS})
    with pytest.raises(GroupSelectionError, match="granularity"):
        GroupSelection(units={unit: "native" for unit in UNIT_IDS}, granularity="mixed")
    with pytest.raises(GroupSelectionError, match="schema_version"):
        GroupSelection(
            units={unit: "native" for unit in UNIT_IDS},
            schema_version="ablation.group_selection.v0",
        )
    with pytest.raises(GroupSelectionError, match="preset"):
        GroupSelection(
            units={unit: "native" for unit in UNIT_IDS},
            granularity="unit",
            preset="dense-no-g5",
        )


def test_all_32_dense_group_subsets_and_g5_dependency():
    valid_count = 0
    invalid_count = 0
    for bits in itertools.product(("native", "rl_kernel"), repeat=len(GROUP_IDS)):
        mapping = dict(zip(GROUP_IDS, bits, strict=True))
        enabled = tuple(group for group, val in mapping.items() if val == "rl_kernel")
        requires_g2 = "G5" in enabled and "G2" not in enabled
        if requires_g2:
            invalid_count += 1
            with pytest.raises(GroupSelectionError, match="G5 requires G2"):
                GroupSelection(units=mapping, granularity="group")
            with pytest.raises(GroupSelectionError, match="G5 requires G2"):
                GroupSelection.from_groups(enabled)
        else:
            valid_count += 1
            direct = GroupSelection(units=mapping, granularity="group")
            built = GroupSelection.from_groups(enabled)
            assert direct.to_dict() == built.to_dict()
            assert built.enabled_groups() == enabled
            assert built.native_groups() == tuple(
                group for group in GROUP_IDS if group not in enabled
            )
    assert valid_count == 24
    assert invalid_count == 8
    assert GROUP_DEPENDENCIES["G5"] == frozenset({"G2"})


def test_from_groups_and_preset_validation():
    normalized = GroupSelection.from_groups([" g3 ", "g1"])
    assert normalized.enabled_groups() == ("G1", "G3")
    assert normalized.granularity == "group"
    assert not normalized.validated
    assert normalized.mode_name() == "relaxed"

    preset_sel = GroupSelection.from_groups(["G1", "G2", "G3", "G4"], preset="dense-no-g5")
    assert preset_sel.preset == "dense-no-g5"
    assert not preset_sel.validated
    assert preset_sel.mode_name() == "relaxed"
    assert GROUP_PRESETS["dense-no-g5"] == frozenset({"G1", "G2", "G3", "G4"})

    with pytest.raises(GroupSelectionError, match="iterable"):
        GroupSelection.from_groups("G1")
    with pytest.raises(GroupSelectionError, match="unknown group"):
        GroupSelection.from_groups(["G6"])
    with pytest.raises(GroupSelectionError, match="duplicate group"):
        GroupSelection.from_groups(["G1", "g1"])
    with pytest.raises(GroupSelectionError, match="unknown group preset"):
        GroupSelection.from_groups(["G1", "G2"], preset="unknown")
    with pytest.raises(GroupSelectionError, match="requires relaxed group set"):
        GroupSelection.from_groups(["G1"], preset="dense-no-g5")
    with pytest.raises(GroupSelectionError, match="model_family"):
        GroupSelection.from_groups(["G1"], model_family="moe")


def test_predicates_modes_summary_and_unit_case():
    native_unit = _unit_selection({unit: "native" for unit in UNIT_IDS})
    strict_unit = _unit_selection({unit: "rl_kernel" for unit in UNIT_IDS})
    mixed_unit = _unit_selection({"attention": "rl_kernel", "ffn": "native", "logp": "rl_kernel"})

    assert native_unit.is_native() and not native_unit.is_strict()
    assert native_unit.mode_name() == "off"
    assert native_unit.mode_name(observe_when_native=True) == "observe"
    assert native_unit.validated
    assert strict_unit.is_strict() and strict_unit.mode_name() == "strict" and strict_unit.validated
    assert mixed_unit.mode_name() == "relaxed" and not mixed_unit.validated
    assert strict_unit.enabled_groups() == UNIT_IDS
    assert mixed_unit.native_groups() == ("ffn",)
    assert mixed_unit.summary_unit_selection() is mixed_unit

    group_sel = GroupSelection.from_groups(["G1", "G3"])
    assert group_sel.enabled_groups() == ("G1", "G3")
    assert group_sel.native_groups() == ("G2", "G4", "G5")
    assert group_sel.unit_case("G1") == "R/R"
    assert group_sel.unit_case("G2") == "P/P"
    assert group_sel.unit_case("attention") == "R/R"
    assert group_sel.unit_case("ffn") == "P/P"
    assert group_sel.unit_case("logp") == "P/P"
    assert GROUP_TO_SUMMARY_UNIT == {"attention": "G3", "ffn": "G2", "logp": "G4"}

    summary = group_sel.summary_unit_selection()
    assert summary.granularity == "unit"
    assert summary.units == {"attention": "rl_kernel", "ffn": "native", "logp": "native"}
    with pytest.raises(GroupSelectionError, match="unknown"):
        group_sel.unit_case("unknown")


def test_case_env_and_runtime_env_across_granularities():
    unit_sel = _unit_selection({"attention": "rl_kernel", "ffn": "native", "logp": "rl_kernel"})
    assert selection_case_env(unit_sel) == {
        "RL_KERNEL_ATTENTION_CASE": "R/R",
        "RL_KERNEL_FFN_CASE": "P/P",
        "RL_KERNEL_LOGP_CASE": "R/R",
    }
    assert selection_runtime_env(unit_sel) == {
        "RL_KERNEL_ATTENTION_CASE": "R/R",
        "RL_KERNEL_FFN_CASE": "P/P",
        "RL_KERNEL_LOGP_CASE": "R/R",
        RUNTIME_MODE_ENV: "relaxed",
        PROVIDER_STRICT_ENV: "0",
    }

    g1_only = GroupSelection.from_groups(["G1"])
    assert selection_case_env(g1_only) == {
        "RL_KERNEL_ATTENTION_CASE": "P/P",
        "RL_KERNEL_FFN_CASE": "P/P",
        "RL_KERNEL_LOGP_CASE": "P/P",
    }
    assert selection_runtime_env(g1_only) == {
        "RL_KERNEL_ATTENTION_CASE": "P/P",
        "RL_KERNEL_FFN_CASE": "P/P",
        "RL_KERNEL_LOGP_CASE": "P/P",
        RUNTIME_MODE_ENV: "relaxed",
        PROVIDER_STRICT_ENV: "0",
        GROUP_ENV_VARS["groups"]: "G1",
        GROUP_ENV_VARS["mode"]: "relaxed",
        GROUP_ENV_VARS["model_family"]: "dense",
        GROUP_ENV_VARS["preset"]: "",
        GROUP_ENV_VARS["validated"]: "false",
    }

    native_group = GroupSelection.from_groups([])
    assert selection_runtime_env(native_group, observe_when_native=True) == {
        "RL_KERNEL_ATTENTION_CASE": "P/P",
        "RL_KERNEL_FFN_CASE": "P/P",
        "RL_KERNEL_LOGP_CASE": "P/P",
        RUNTIME_MODE_ENV: "observe",
        PROVIDER_STRICT_ENV: "0",
        GROUP_ENV_VARS["groups"]: "none",
        GROUP_ENV_VARS["mode"]: "observe",
        GROUP_ENV_VARS["model_family"]: "dense",
        GROUP_ENV_VARS["preset"]: "",
        GROUP_ENV_VARS["validated"]: "true",
    }

    preset_group = GroupSelection.from_groups(["G1", "G2", "G3", "G4"], preset="dense-no-g5")
    assert selection_runtime_env(preset_group)[GROUP_ENV_VARS["preset"]] == "dense-no-g5"
    assert selection_runtime_env(preset_group)[GROUP_ENV_VARS["validated"]] == "false"


def test_runtime_env_plan_overrides_stale_host_preset(monkeypatch):
    """A preset-less runtime env plan must defeat a stale host RL_KERNEL_PRESET.

    Runtime env plans are merged over the host environment, so a leftover
    RL_KERNEL_PRESET from an earlier run must not leak into the selection the
    scored process decodes when this plan pins preset=None.
    """

    monkeypatch.setenv(GROUP_ENV_VARS["preset"], "dense-no-g5")
    g1_only = GroupSelection.from_groups(["G1"])

    plan = selection_runtime_env(g1_only)
    assert plan[GROUP_ENV_VARS["preset"]] == ""

    merged = dict(os.environ)
    merged.update(plan)
    decoded = selection_from_environment(merged)
    assert decoded.preset is None
    assert decoded.enabled_groups() == ("G1",)


def test_selection_from_environment_round_trip_and_errors(monkeypatch):
    for case in build_default_matrix(granularity="group", include_g5=True):
        env = selection_runtime_env(case.selection)
        assert selection_from_environment(env).to_dict() == case.selection.to_dict()

    for case in build_default_matrix(granularity="unit"):
        env = selection_runtime_env(case.selection)
        assert selection_from_environment(env).to_dict() == case.selection.to_dict()

    native_observe_env = selection_runtime_env(
        GroupSelection.from_groups([]), observe_when_native=True
    )
    assert selection_from_environment(native_observe_env).is_native()

    empty_preset_decoded = selection_from_environment(
        {
            GROUP_ENV_VARS["groups"]: "G1",
            GROUP_ENV_VARS["mode"]: "relaxed",
            GROUP_ENV_VARS["preset"]: "",
        }
    )
    assert empty_preset_decoded.preset is None
    assert empty_preset_decoded.enabled_groups() == ("G1",)

    for name in (*CASE_ENV_VARS.values(), *GROUP_ENV_VARS.values()):
        monkeypatch.delenv(name, raising=False)
    default_sel = selection_from_environment()
    assert default_sel.granularity == "unit" and default_sel.is_native()

    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "R/P")
    with pytest.raises(GroupSelectionError, match="symmetric"):
        selection_from_environment()

    with pytest.raises(GroupSelectionError, match=GROUP_ENV_VARS["mode"]):
        selection_from_environment({GROUP_ENV_VARS["groups"]: "G1"})
    with pytest.raises(GroupSelectionError, match=GROUP_ENV_VARS["groups"]):
        selection_from_environment({GROUP_ENV_VARS["mode"]: "relaxed"})
    with pytest.raises(GroupSelectionError, match="G5 requires G2"):
        selection_from_environment(
            {GROUP_ENV_VARS["groups"]: "G5", GROUP_ENV_VARS["mode"]: "relaxed"}
        )
    with pytest.raises(GroupSelectionError, match="conflicts"):
        selection_from_environment(
            {GROUP_ENV_VARS["groups"]: "G1", GROUP_ENV_VARS["mode"]: "strict"}
        )
    with pytest.raises(GroupSelectionError, match="validated"):
        selection_from_environment(
            {
                GROUP_ENV_VARS["groups"]: "G1",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["validated"]: "true",
            }
        )
    with pytest.raises(GroupSelectionError, match="empty group entry"):
        selection_from_environment(
            {GROUP_ENV_VARS["groups"]: "G1,,G2", GROUP_ENV_VARS["mode"]: "relaxed"}
        )


def test_group_default_matrix_with_and_without_g5():
    full = build_default_matrix()
    assert [case.case_id for case in full] == [
        "native",
        "strict",
        "only-G1",
        "only-G2",
        "only-G3",
        "only-G4",
        "strict-no-G1",
        "strict-no-G3",
        "strict-no-G4",
        "strict-no-G5",
        "no-G5-no-G2",
    ]
    full_map = {case.case_id: case for case in full}
    assert full_map["native"].selection.is_native()
    assert full_map["strict"].selection.is_strict()
    assert full_map["strict-no-G5"].selection.preset == "dense-no-g5"
    assert not full_map["strict-no-G5"].selection.validated
    for group in ("G1", "G3", "G4"):
        single = set(full_map[f"only-{group}"].selection.enabled_groups())
        without = set(full_map[f"strict-no-{group}"].selection.enabled_groups())
        assert single == {group}
        assert without == set(GROUP_IDS) - {group}
        assert single | without == set(GROUP_IDS)
        assert single & without == set()
    assert set(full_map["only-G2"].selection.enabled_groups()) | set(
        full_map["no-G5-no-G2"].selection.enabled_groups()
    ) == {"G1", "G2", "G3", "G4"}

    single_gpu = build_default_matrix(granularity="group", include_g5=False)
    assert [case.case_id for case in single_gpu] == [
        "native",
        "dense-no-g5",
        "only-G1",
        "only-G2",
        "only-G3",
        "only-G4",
        "no-G5-no-G1",
        "no-G5-no-G2",
        "no-G5-no-G3",
        "no-G5-no-G4",
    ]
    sg_map = {case.case_id: case for case in single_gpu}
    assert sg_map["dense-no-g5"].category == "custom"
    assert sg_map["dense-no-g5"].selection.preset == "dense-no-g5"
    no_g5_set = {"G1", "G2", "G3", "G4"}
    for group in ("G1", "G2", "G3", "G4"):
        single = set(sg_map[f"only-{group}"].selection.enabled_groups())
        without = set(sg_map[f"no-G5-no-{group}"].selection.enabled_groups())
        assert single | without == no_g5_set
        assert single & without == set()


def test_unit_default_matrix_and_unknown_granularity():
    matrix = build_default_matrix(granularity="unit")
    assert [case.case_id for case in matrix] == [
        "native",
        "strict",
        "only-attention",
        "only-ffn",
        "only-logp",
        "strict-no-attention",
        "strict-no-ffn",
        "strict-no-logp",
    ]
    by_id = {case.case_id: case for case in matrix}
    for unit in UNIT_IDS:
        assert by_id[f"only-{unit}"].selection.enabled_groups() == (unit,)
        assert by_id[f"strict-no-{unit}"].selection.native_groups() == (unit,)
    with pytest.raises(GroupSelectionError, match="granularity"):
        build_default_matrix(granularity="operator")


def test_upstream_adapters_and_resolve_contract(monkeypatch):
    class FakeOperatorGroup(str, Enum):
        G1 = "G1"
        G2 = "G2"
        G3 = "G3"
        G4 = "G4"
        G5 = "G5"

    class Implementation(str, Enum):
        PRODUCTION = "production"
        RL_KERNEL = "rl_kernel"

    class ConsistencyMode(str, Enum):
        OFF = "off"
        OBSERVE = "observe"
        STRICT = "strict"
        RELAXED = "relaxed"

    @dataclass
    class FakePlan:
        enabled_groups: tuple[str, ...]
        mode: str = "relaxed"
        preset: str | None = None
        model_family: str = "dense"

    @dataclass
    class FakeConsistency:
        groups: dict[str, Implementation | str]
        mode: ConsistencyMode | str | None = None
        preset: str | None = None
        model_family: str = "dense"

    plan = FakePlan(
        enabled_groups=(
            FakeOperatorGroup.G1,
            FakeOperatorGroup.G2,
            FakeOperatorGroup.G3,
            FakeOperatorGroup.G4,
        ),
        preset="dense-no-g5",
    )
    from_plan = GroupSelection.from_group_switch_plan(plan)
    assert from_plan.enabled_groups() == ("G1", "G2", "G3", "G4")
    assert from_plan.preset == "dense-no-g5"

    with pytest.raises(GroupSelectionError, match="G5 requires G2"):
        GroupSelection.from_group_switch_plan(FakePlan(enabled_groups=(FakeOperatorGroup.G5,)))

    native_consistency = FakeConsistency(
        groups={group: Implementation.PRODUCTION for group in GROUP_IDS},
        mode=ConsistencyMode.OBSERVE,
    )
    mapped_native = GroupSelection.from_consistency_selection(native_consistency)
    assert mapped_native.granularity == "group"
    assert mapped_native.is_native()
    assert mapped_native.mode_name(observe_when_native=True) == "observe"

    off_consistency = FakeConsistency(
        groups={group: "production" for group in GROUP_IDS},
        mode="off",
    )
    assert GroupSelection.from_consistency_selection(off_consistency).is_native()

    mixed_consistency = FakeConsistency(
        groups={
            "G1": Implementation.RL_KERNEL,
            "G2": Implementation.PRODUCTION,
            "G3": Implementation.RL_KERNEL,
            "G4": "native",
            "G5": Implementation.PRODUCTION,
        },
        mode=ConsistencyMode.RELAXED,
    )
    mapped_mixed = GroupSelection.from_consistency_selection(mixed_consistency)
    assert mapped_mixed.granularity == "group"
    assert mapped_mixed.enabled_groups() == ("G1", "G3")

    unit_consistency = FakeConsistency(
        groups={
            "attention": Implementation.RL_KERNEL,
            "ffn": Implementation.PRODUCTION,
            "logp": Implementation.RL_KERNEL,
        },
        mode=ConsistencyMode.RELAXED,
    )
    mapped_unit = GroupSelection.from_consistency_selection(unit_consistency)
    assert mapped_unit.granularity == "unit"
    assert mapped_unit.enabled_groups() == ("attention", "logp")

    with pytest.raises(GroupSelectionError, match="unsupported consistency implementation"):
        GroupSelection.from_consistency_selection(
            FakeConsistency(
                groups={
                    "G1": "bogus",
                    "G2": Implementation.PRODUCTION,
                    "G3": Implementation.PRODUCTION,
                    "G4": Implementation.PRODUCTION,
                    "G5": Implementation.PRODUCTION,
                }
            )
        )
    with pytest.raises(GroupSelectionError, match="conflicts"):
        GroupSelection.from_consistency_selection(
            FakeConsistency(
                groups={group: Implementation.PRODUCTION for group in GROUP_IDS},
                mode=ConsistencyMode.STRICT,
            )
        )
    with pytest.raises(GroupSelectionError, match="unsupported consistency mode"):
        GroupSelection.from_consistency_selection(
            FakeConsistency(
                groups={group: Implementation.PRODUCTION for group in GROUP_IDS},
                mode="unknown",
            )
        )

    # Simulate the module being unavailable even after rl_engine.runtime.groups
    # exists on disk (#909): a None sys.modules entry makes importlib raise
    # ImportError instead of importing the real module.
    monkeypatch.setitem(sys.modules, "rl_engine.runtime.groups", None)
    with pytest.raises(ImportError, match="rl_engine.runtime.groups"):
        from_plan.to_group_switch_plan()
    with pytest.raises(GroupSelectionError, match="group granularity"):
        mapped_unit.to_group_switch_plan()

    calls: list[dict[str, object]] = []

    class FakeGroupSwitchPlan:
        @classmethod
        def resolve(
            cls,
            mode: str,
            *,
            model_family: str = "dense",
            groups_override=None,
            preset: str | None = None,
        ):
            if mode in {"strict", "off"} and groups_override is not None:
                raise ValueError("groups_override is forbidden for strict or off mode")
            if preset is not None and groups_override is not None:
                raise ValueError("groups_override is forbidden when preset is set")
            if mode == "relaxed" and preset is None and groups_override is None:
                raise ValueError("groups_override is required for relaxed mode without preset")
            calls.append(
                {
                    "mode": mode,
                    "model_family": model_family,
                    "groups_override": groups_override,
                    "preset": preset,
                }
            )
            if mode == "strict":
                resolved_groups = GROUP_IDS
            elif mode == "off":
                resolved_groups = ()
            elif preset == "dense-no-g5":
                resolved_groups = ("G1", "G2", "G3", "G4")
            else:
                resolved_groups = tuple(groups_override)
            return FakePlan(
                enabled_groups=resolved_groups,
                mode=mode,
                preset=preset,
                model_family=model_family,
            )

    strict_sel = GroupSelection.from_groups(GROUP_IDS)
    native_sel = GroupSelection.from_groups(())
    preset_sel = GroupSelection.from_groups(("G1", "G2", "G3", "G4"), preset="dense-no-g5")
    only_g1_sel = GroupSelection.from_groups(("G1",))

    assert strict_sel.to_group_switch_plan(FakeGroupSwitchPlan).enabled_groups == GROUP_IDS
    assert native_sel.to_group_switch_plan(FakeGroupSwitchPlan).enabled_groups == ()
    assert preset_sel.to_group_switch_plan(FakeGroupSwitchPlan).preset == "dense-no-g5"
    assert only_g1_sel.to_group_switch_plan(FakeGroupSwitchPlan).enabled_groups == ("G1",)

    assert calls == [
        {"mode": "strict", "model_family": "dense", "groups_override": None, "preset": None},
        {"mode": "off", "model_family": "dense", "groups_override": None, "preset": None},
        {
            "mode": "relaxed",
            "model_family": "dense",
            "groups_override": None,
            "preset": "dense-no-g5",
        },
        {
            "mode": "relaxed",
            "model_family": "dense",
            "groups_override": ("G1",),
            "preset": None,
        },
    ]

    fake_mod = types.ModuleType("rl_engine.runtime.groups")
    fake_mod.GroupSwitchPlan = FakeGroupSwitchPlan
    monkeypatch.setitem(sys.modules, "rl_engine.runtime.groups", fake_mod)
    assert from_plan.to_group_switch_plan().preset == "dense-no-g5"


def test_fingerprints_and_backward_compatible_serialization():
    g_a = GroupSelection.from_groups(["G1", "G2"])
    g_b = GroupSelection.from_groups(["G2", "G1"])
    g_c = GroupSelection.from_groups(["G1", "G2", "G3", "G4"])
    g_preset = GroupSelection.from_groups(["G1", "G2", "G3", "G4"], preset="dense-no-g5")

    assert selection_fingerprint(g_a) == selection_fingerprint(g_b)
    assert selection_fingerprint(g_c) != selection_fingerprint(g_preset)

    matrix = build_default_matrix()
    assert ablation_matrix_fingerprint(matrix) == ablation_matrix_fingerprint(
        build_default_matrix()
    )
    assert ablation_matrix_fingerprint(matrix) != ablation_matrix_fingerprint(
        tuple(reversed(matrix))
    )

    unit_sel = _unit_selection({"attention": "rl_kernel", "ffn": "native", "logp": "native"})
    first = AblationCase(case_id="a", selection=unit_sel, category="custom")
    second = AblationCase(case_id="a", selection=unit_sel, category="native-baseline")
    renamed = AblationCase(case_id="b", selection=unit_sel, category="custom")
    assert ablation_case_fingerprint(first) != ablation_case_fingerprint(second)
    assert ablation_case_fingerprint(first) != ablation_case_fingerprint(renamed)

    for selection in (unit_sel, g_preset):
        case = AblationCase(
            case_id="sample",
            selection=selection,
            category="custom",
            description="d",
        )
        assert group_selection_from_dict(selection.to_dict()).to_dict() == selection.to_dict()
        assert ablation_case_from_dict(case.to_dict()).to_dict() == case.to_dict()

    legacy_payload = {
        "units": {"attention": "rl_kernel", "ffn": "native", "logp": "native"},
        "granularity": "unit",
        "schema_version": GROUP_SELECTION_SCHEMA_VERSION,
    }
    legacy_rebuilt = group_selection_from_dict(legacy_payload)
    assert legacy_rebuilt.model_family == "dense"
    assert legacy_rebuilt.preset is None

    with pytest.raises(GroupSelectionError, match="schema"):
        group_selection_from_dict(
            {"units": {unit: "native" for unit in UNIT_IDS}, "schema_version": "v0"}
        )
    with pytest.raises(GroupSelectionError, match="path component"):
        AblationCase(case_id="a/b", selection=unit_sel, category="custom")


def test_provisional_relaxed_dense_v0_selection_reaches_groups_runtime():
    from rl_engine.runtime.groups import GROUP_PRESETS as RUNTIME_GROUP_PRESETS
    from rl_engine.runtime.plan import integration_plan_from_environment

    assert GROUP_PRESETS["relaxed-dense-v0"] == frozenset({"G1", "G3", "G4"})
    assert GROUP_PRESETS["relaxed-dense-v0"] == frozenset(
        group.value for group in RUNTIME_GROUP_PRESETS["relaxed-dense-v0"][1]
    )

    sel = GroupSelection.from_groups(("G1", "G3", "G4"), preset="relaxed-dense-v0")
    assert sel.granularity == "group"
    assert sel.preset == "relaxed-dense-v0"
    assert sel.mode_name() == "relaxed"
    assert sel.validated is False
    assert sel.enabled_groups() == ("G1", "G3", "G4")
    assert sel.native_groups() == ("G2", "G5")

    # Distinct from unpresetted no-G5-no-G2 in fingerprint, while default matrix stays unchanged.
    raw = GroupSelection.from_groups(("G1", "G3", "G4"))
    assert selection_fingerprint(sel) != selection_fingerprint(raw)
    full_map = {case.case_id: case for case in build_default_matrix(include_g5=True)}
    assert full_map["no-G5-no-G2"].selection.preset is None

    # Wrong group sets and unit-granularity requests are rejected.
    with pytest.raises(GroupSelectionError, match="requires relaxed group set"):
        GroupSelection.from_groups(("G1", "G2", "G3", "G4"), preset="relaxed-dense-v0")
    with pytest.raises(GroupSelectionError, match="requires relaxed group set"):
        GroupSelection.from_groups(("G1", "G3"), preset="relaxed-dense-v0")
    with pytest.raises(GroupSelectionError, match="preset is not supported for 'unit'"):
        GroupSelection(
            units={"attention": "rl_kernel", "ffn": "native", "logp": "rl_kernel"},
            granularity="unit",
            preset="relaxed-dense-v0",
        )

    # Resolves directly against the real GroupSwitchPlan from rl_engine.runtime.groups.
    switch_plan = sel.to_group_switch_plan()
    assert switch_plan.preset == "relaxed-dense-v0"
    assert switch_plan.validated is False
    assert switch_plan.bitwise_consistent_eligible is False
    assert {g.value for g in switch_plan.enabled_groups} == {"G1", "G3", "G4"}

    # Runtime env exports validated=false and round-trips through selection_from_environment
    # and integration_plan_from_environment.
    env = selection_runtime_env(sel)
    assert env[GROUP_ENV_VARS["groups"]] == "G1,G3,G4"
    assert env[GROUP_ENV_VARS["mode"]] == "relaxed"
    assert env[GROUP_ENV_VARS["preset"]] == "relaxed-dense-v0"
    assert env[GROUP_ENV_VARS["validated"]] == "false"
    assert env[RUNTIME_MODE_ENV] == "relaxed"
    assert env[PROVIDER_STRICT_ENV] == "0"

    round_tripped = selection_from_environment(env)
    assert round_tripped == sel
    assert round_tripped.validated is False

    old_env = {key: os.environ.get(key) for key in env}
    try:
        os.environ.update(env)
        runtime_plan = integration_plan_from_environment()
        assert runtime_plan.uses_group_routing is True
        assert runtime_plan.group_plan == switch_plan
    finally:
        for key, prev in old_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev

    for valid_false in ("false", " False ", "fAlSe"):
        decoded = selection_from_environment({**env, GROUP_ENV_VARS["validated"]: valid_false})
        assert decoded == sel
        assert decoded.validated is False

    for invalid_true in ("true", " True ", "tRuE"):
        with pytest.raises(GroupSelectionError, match="conflicts with selection validated=False"):
            selection_from_environment({**env, GROUP_ENV_VARS["validated"]: invalid_true})

    # Upstream G1-G5 ConsistencySelection adapter keeps relaxed-dense-v0 unvalidated.
    @dataclass
    class FakeGroupSelection:
        groups: dict[str, str]
        mode: str = "relaxed"
        preset: str = "relaxed-dense-v0"
        model_family: str = "dense"

    adapted = GroupSelection.from_consistency_selection(
        FakeGroupSelection(
            groups={
                "G1": "rl_kernel",
                "G2": "native",
                "G3": "rl_kernel",
                "G4": "rl_kernel",
                "G5": "native",
            }
        )
    )
    assert adapted == sel
    assert adapted.validated is False


@pytest.mark.parametrize(
    ("env", "match"),
    [
        # Non-string values for RL_KERNEL_GROUPS_VALIDATED must raise GroupSelectionError.
        (
            {
                GROUP_ENV_VARS["groups"]: "G1,G3,G4",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["preset"]: "relaxed-dense-v0",
                GROUP_ENV_VARS["validated"]: False,
            },
            "must be a string",
        ),
        (
            {
                GROUP_ENV_VARS["groups"]: "G1,G3,G4",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["preset"]: "relaxed-dense-v0",
                GROUP_ENV_VARS["validated"]: True,
            },
            "must be a string",
        ),
        (
            {
                GROUP_ENV_VARS["groups"]: "G1,G3,G4",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["preset"]: "relaxed-dense-v0",
                GROUP_ENV_VARS["validated"]: ["false"],
            },
            "must be a string",
        ),
        (
            {
                GROUP_ENV_VARS["groups"]: "G1,G3,G4",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["preset"]: "relaxed-dense-v0",
                GROUP_ENV_VARS["validated"]: None,
            },
            "must be a string",
        ),
        # Non-string values for mode, groups, model_family, preset, and unit CASE vars.
        (
            {GROUP_ENV_VARS["groups"]: "G1", GROUP_ENV_VARS["mode"]: True},
            "must be a string",
        ),
        (
            {GROUP_ENV_VARS["groups"]: "G1", GROUP_ENV_VARS["mode"]: None},
            "must be a string",
        ),
        (
            {GROUP_ENV_VARS["groups"]: ["G1"], GROUP_ENV_VARS["mode"]: "relaxed"},
            "must be a string",
        ),
        (
            {GROUP_ENV_VARS["groups"]: None, GROUP_ENV_VARS["mode"]: "relaxed"},
            "must be a string",
        ),
        (
            {GROUP_ENV_VARS["groups"]: None},
            GROUP_ENV_VARS["mode"],
        ),
        (
            {
                GROUP_ENV_VARS["groups"]: "G1",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["model_family"]: ["dense"],
            },
            "must be a string",
        ),
        (
            {
                GROUP_ENV_VARS["groups"]: "G1",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["model_family"]: None,
            },
            "must be a string",
        ),
        (
            {
                GROUP_ENV_VARS["groups"]: "G1,G3,G4",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["preset"]: None,
            },
            "must be a string",
        ),
        (
            {
                GROUP_ENV_VARS["groups"]: "G1,G3,G4",
                GROUP_ENV_VARS["mode"]: "relaxed",
                GROUP_ENV_VARS["preset"]: ["relaxed-dense-v0"],
            },
            "must be a string",
        ),
        (
            {CASE_ENV_VARS["attention"]: True},
            "must be a string",
        ),
        (
            {CASE_ENV_VARS["attention"]: ["R/R"]},
            "must be a string",
        ),
        (
            {CASE_ENV_VARS["attention"]: None},
            "must be a string",
        ),
    ],
)
def test_selection_from_environment_rejects_non_string_env_values(env, match):
    with pytest.raises(GroupSelectionError, match=match):
        selection_from_environment(env)


def test_selection_from_environment_normalizes_validated_and_rejects_non_mapping():
    with pytest.raises(GroupSelectionError, match="environment must be a mapping"):
        selection_from_environment(["RL_KERNEL_GROUPS=G1"])  # type: ignore[arg-type]

    # Strict selection has validated=True: mixed-case / padded true succeeds, false fails.
    for valid_true in (" True ", "tRuE"):
        decoded = selection_from_environment(
            {
                GROUP_ENV_VARS["groups"]: "G1,G2,G3,G4,G5",
                GROUP_ENV_VARS["mode"]: "strict",
                GROUP_ENV_VARS["validated"]: valid_true,
            }
        )
        assert decoded.is_strict()
        assert decoded.validated is True

    for invalid_false in (" False ", "fAlSe"):
        with pytest.raises(GroupSelectionError, match="conflicts with selection validated=True"):
            selection_from_environment(
                {
                    GROUP_ENV_VARS["groups"]: "G1,G2,G3,G4,G5",
                    GROUP_ENV_VARS["mode"]: "strict",
                    GROUP_ENV_VARS["validated"]: invalid_false,
                }
            )

    # Named presets (dense-no-g5, relaxed-dense-v0) both have validated=False under #909.
    for groups_str, preset_name in (
        ("G1,G2,G3,G4", "dense-no-g5"),
        ("G1,G3,G4", "relaxed-dense-v0"),
    ):
        for valid_false in (" False ", "fAlSe"):
            decoded = selection_from_environment(
                {
                    GROUP_ENV_VARS["groups"]: groups_str,
                    GROUP_ENV_VARS["mode"]: "relaxed",
                    GROUP_ENV_VARS["preset"]: preset_name,
                    GROUP_ENV_VARS["validated"]: valid_false,
                }
            )
            assert decoded.preset == preset_name
            assert decoded.validated is False

        for invalid_true in (" True ", "tRuE"):
            with pytest.raises(
                GroupSelectionError, match="conflicts with selection validated=False"
            ):
                selection_from_environment(
                    {
                        GROUP_ENV_VARS["groups"]: groups_str,
                        GROUP_ENV_VARS["mode"]: "relaxed",
                        GROUP_ENV_VARS["preset"]: preset_name,
                        GROUP_ENV_VARS["validated"]: invalid_true,
                    }
                )
