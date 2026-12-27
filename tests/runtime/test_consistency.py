# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Consistency modes resolve to validated, symmetric integration plans."""

from __future__ import annotations

import json
import os

import pytest

from rl_engine.runtime.consistency import (
    CONSISTENCY_ENV,
    CONSISTENCY_GROUPS,
    OFFICIAL_PRESETS,
    ConsistencyMode,
    ConsistencyPreset,
    ConsistencySelection,
    configure_consistency_environment,
    consistency_mode,
    consistency_selection_from_environment,
    resolve_consistency,
)
from rl_engine.runtime.plan import Implementation, integration_plan_from_environment
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode_policy, strict_contract_enabled

R = Implementation.RL_KERNEL
P = Implementation.PRODUCTION

_EXPORTED_ENV = (
    "RL_KERNEL_ATTENTION_CASE",
    "RL_KERNEL_FFN_CASE",
    "RL_KERNEL_LOGP_CASE",
    "RL_KERNEL_MODE",
    "RL_KERNEL_READBACK_DIR",
    CONSISTENCY_ENV,
)


@pytest.fixture
def clean_env(monkeypatch):
    for name in _EXPORTED_ENV:
        # setenv records the original state so teardown restores it.
        monkeypatch.setenv(name, "unset")
        monkeypatch.delenv(name)
    return monkeypatch


PRESETS = {
    "logp-only": ConsistencyPreset(
        name="logp-only",
        rl_kernel_groups=frozenset({"logp"}),
        validated=True,
        description="test preset",
        error_bounds={"logp_abs_p99": 1e-3, "importance_ratio_abs_p99": 2e-3},
    ),
    "draft": ConsistencyPreset(
        name="draft",
        rl_kernel_groups=frozenset({"attention", "logp"}),
        validated=False,
    ),
}


def _case_ids(selection) -> dict[str, str]:
    plan = selection.integration_plan()
    return {module: case.case_id for module, case in plan.cases.items()}


def test_groups_cover_every_integration_plan_module():
    assert {group.plan_module for group in CONSISTENCY_GROUPS.values()} == {
        "attention",
        "ffn",
        "logp",
    }


def test_strict_enables_every_group_and_fails_closed():
    selection = resolve_consistency("strict")

    assert set(selection.rl_kernel_groups) == set(CONSISTENCY_GROUPS)
    assert selection.native_groups == ()
    assert _case_ids(selection) == {"attention": "R/R", "ffn": "R/R", "logp": "R/R"}
    assert selection.fail_on_fallback
    assert selection.requires_bitwise_consistency
    assert selection.validated
    assert selection.runtime_mode is RLKernelMode.STRICT


@pytest.mark.parametrize(
    ("mode", "runtime_mode"),
    [("off", RLKernelMode.OFF), ("observe", RLKernelMode.OBSERVE)],
)
def test_off_and_observe_run_native_operators(mode, runtime_mode):
    selection = resolve_consistency(mode)

    assert selection.rl_kernel_groups == ()
    assert _case_ids(selection) == {"attention": "P/P", "ffn": "P/P", "logp": "P/P"}
    assert not selection.fail_on_fallback
    assert not selection.requires_bitwise_consistency
    assert selection.runtime_mode is runtime_mode


@pytest.mark.parametrize("mode", list(ConsistencyMode))
def test_each_consistency_mode_exports_its_own_runtime_mode(mode):
    assert (
        resolve_consistency(
            mode, overrides={"logp": "rl_kernel"} if mode is ConsistencyMode.RELAXED else None
        ).runtime_mode.value
        == mode.value
    )


def test_only_observe_collects_diagnostics_among_native_modes():
    assert not resolve_consistency("off").diagnostics
    assert resolve_consistency("observe").diagnostics


@pytest.mark.parametrize("mode", ["off", "observe", "strict"])
def test_non_relaxed_modes_reject_preset_and_overrides(mode):
    with pytest.raises(ValueError, match="does not accept"):
        resolve_consistency(mode, preset="logp-only", presets=PRESETS)
    with pytest.raises(ValueError, match="does not accept"):
        resolve_consistency(mode, overrides={"logp": "native"})


def test_relaxed_requires_a_preset_or_overrides():
    with pytest.raises(ValueError, match="requires a preset or group overrides"):
        resolve_consistency("relaxed")


def test_relaxed_preset_is_validated_and_symmetric():
    selection = resolve_consistency("relaxed", preset="logp-only", presets=PRESETS)

    assert selection.rl_kernel_groups == ("logp",)
    assert _case_ids(selection) == {"attention": "P/P", "ffn": "P/P", "logp": "R/R"}
    assert selection.validated
    assert not selection.fail_on_fallback
    assert not selection.requires_bitwise_consistency
    assert selection.runtime_mode is RLKernelMode.RELAXED


def test_unvalidated_preset_stays_unvalidated():
    selection = resolve_consistency("relaxed", preset="draft", presets=PRESETS)

    assert not selection.validated


def test_overrides_apply_on_top_of_preset_and_mark_unvalidated():
    selection = resolve_consistency(
        "relaxed",
        preset="logp-only",
        overrides={"FFN": "RL_KERNEL"},
        presets=PRESETS,
    )

    assert set(selection.rl_kernel_groups) == {"ffn", "logp"}
    assert dict(selection.overrides) == {"ffn": "rl_kernel"}
    assert not selection.validated


def test_overrides_alone_are_allowed_but_unvalidated():
    selection = resolve_consistency("relaxed", overrides={"attention": "rl_kernel"})

    assert selection.rl_kernel_groups == ("attention",)
    assert selection.preset is None
    assert not selection.validated


def test_relaxed_with_every_group_enabled_is_strict():
    with pytest.raises(ValueError, match="use strict"):
        resolve_consistency(
            "relaxed",
            overrides={name: "rl_kernel" for name in CONSISTENCY_GROUPS},
        )


def test_relaxed_with_no_group_enabled_is_rejected():
    with pytest.raises(ValueError, match="use off or observe"):
        resolve_consistency("relaxed", overrides={"logp": "native"})


def test_coupled_groups_must_switch_together():
    coupled = (frozenset({"attention", "ffn"}),)

    with pytest.raises(ValueError, match="must be switched together"):
        resolve_consistency("relaxed", overrides={"attention": "rl_kernel"}, coupled_groups=coupled)
    selection = resolve_consistency(
        "relaxed",
        overrides={"attention": "rl_kernel", "ffn": "rl_kernel"},
        coupled_groups=coupled,
    )
    assert set(selection.rl_kernel_groups) == {"attention", "ffn"}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"overrides": {"router": "rl_kernel"}}, "unknown consistency group"),
        ({"overrides": {"logp": "approximate"}}, "override must be one of"),
        ({"preset": "missing"}, "unknown consistency preset"),
    ],
)
def test_invalid_relaxed_inputs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        resolve_consistency("relaxed", presets=PRESETS, **kwargs)


def test_preset_with_unknown_group_is_rejected():
    presets = {
        "bad": ConsistencyPreset(
            name="bad", rl_kernel_groups=frozenset({"router"}), validated=False
        )
    }
    with pytest.raises(ValueError, match="unknown groups"):
        resolve_consistency("relaxed", preset="bad", presets=presets)


def test_mode_parsing_is_case_insensitive_and_strict():
    assert consistency_mode(" Strict ") is ConsistencyMode.STRICT
    assert consistency_mode(ConsistencyMode.RELAXED) is ConsistencyMode.RELAXED
    with pytest.raises(ValueError, match="must be one of"):
        consistency_mode("audit")


def test_selection_is_immutable():
    selection = resolve_consistency("strict")

    with pytest.raises(TypeError):
        selection.groups["logp"] = Implementation.PRODUCTION  # type: ignore[index]


def test_to_dict_is_json_serializable():
    selection = resolve_consistency("relaxed", preset="logp-only", presets=PRESETS)
    payload = json.loads(json.dumps(selection.to_dict()))

    assert payload["mode"] == "relaxed"
    assert payload["preset"] == "logp-only"
    assert payload["groups"] == {
        "attention": "native",
        "ffn": "native",
        "logp": "rl_kernel",
    }
    assert payload["validated"] is True
    assert payload["error_bounds"] == {"logp_abs_p99": 1e-3, "importance_ratio_abs_p99": 2e-3}
    assert payload["requires_bitwise_consistency"] is False
    assert payload["runtime_mode"] == "relaxed"
    assert set(payload["integration_plan"]["cases"]) == {"attention", "ffn", "logp"}


def test_strict_configuration_does_not_claim_a_verified_result():
    payload = resolve_consistency("strict").to_dict()

    assert payload["requires_bitwise_consistency"] is True
    assert payload["bitwise_verification"] == "unverified"
    assert "bitwise_consistent" not in payload


@pytest.mark.parametrize(
    ("mode", "groups", "kwargs", "message"),
    [
        (ConsistencyMode.STRICT, {}, {}, "must define every group"),
        (ConsistencyMode.STRICT, {"attention": R, "ffn": R}, {}, "must define every group"),
        (ConsistencyMode.STRICT, {"attention": R, "ffn": R, "logp": P}, {}, "enable every"),
        (ConsistencyMode.OFF, {"attention": R, "ffn": P, "logp": P}, {}, "keep every"),
        (ConsistencyMode.OBSERVE, {"attention": R, "ffn": R, "logp": R}, {}, "keep every"),
        (ConsistencyMode.RELAXED, {"attention": R, "ffn": R, "logp": R}, {}, "some native"),
        (ConsistencyMode.RELAXED, {"attention": P, "ffn": P, "logp": P}, {}, "some native"),
        (
            ConsistencyMode.STRICT,
            {"attention": R, "ffn": R, "logp": R},
            {"preset": "x"},
            "cannot carry",
        ),
        (
            ConsistencyMode.STRICT,
            {"attention": R, "ffn": R, "logp": R},
            {"validated": False},
            "always validated",
        ),
        (
            ConsistencyMode.RELAXED,
            {"attention": R, "ffn": P, "logp": P},
            {"overrides": {"attention": "rl_kernel"}},
            "cannot be validated",
        ),
        (
            ConsistencyMode.RELAXED,
            {"attention": R, "ffn": P, "logp": P},
            {"overrides": {"ffn": "rl_kernel"}, "validated": False},
            "disagrees",
        ),
        (ConsistencyMode.RELAXED, {"attention": "R/R", "ffn": P, "logp": P}, {}, "Implementation"),
    ],
)
def test_direct_construction_is_validated(mode, groups, kwargs, message):
    with pytest.raises(ValueError, match=message):
        ConsistencySelection(mode, groups, **kwargs)


def test_configure_environment_round_trips_through_the_plan(clean_env):
    selection = resolve_consistency("relaxed", overrides={"attention": "rl_kernel"})

    configure_consistency_environment(selection, readback_dir="/tmp/readback")

    assert integration_plan_from_environment() == selection.integration_plan()
    assert os.environ["RL_KERNEL_MODE"] == "relaxed"
    assert os.environ["RL_KERNEL_READBACK_DIR"] == "/tmp/readback"


def test_worker_sees_no_selection_when_none_was_exported(clean_env):
    assert consistency_selection_from_environment() is None


@pytest.mark.parametrize(
    ("mode", "kwargs"),
    [
        ("off", {}),
        ("observe", {}),
        ("strict", {}),
        ("relaxed", {"preset": "logp-only", "presets": PRESETS}),
        ("relaxed", {"overrides": {"ffn": "rl_kernel"}}),
    ],
)
def test_worker_rebuilds_the_exported_selection(clean_env, mode, kwargs):
    selection = resolve_consistency(mode, **kwargs)
    configure_consistency_environment(selection)

    assert consistency_selection_from_environment() == selection


def test_worker_keeps_relaxed_fallback_policy(clean_env):
    configure_consistency_environment(
        resolve_consistency("relaxed", overrides={"logp": "rl_kernel"})
    )
    worker = consistency_selection_from_environment()

    assert worker.mode is ConsistencyMode.RELAXED
    assert worker.fail_on_fallback is False
    assert worker.runtime_mode is RLKernelMode.RELAXED
    # The shared policy table agrees, so code reading it gets the same answer.
    assert os.environ["RL_KERNEL_MODE"] == "relaxed"
    assert rl_kernel_mode_policy().fail_on_fallback is False
    assert strict_contract_enabled() is True


@pytest.mark.parametrize(
    ("mode", "kwargs", "fail_on_fallback", "contract", "report_only"),
    [
        ("off", {}, False, False, False),
        ("observe", {}, False, False, True),
        ("strict", {}, True, True, False),
        ("relaxed", {"overrides": {"ffn": "rl_kernel"}}, False, True, False),
    ],
)
def test_worker_policy_matches_the_selection(
    clean_env, mode, kwargs, fail_on_fallback, contract, report_only
):
    selection = resolve_consistency(mode, **kwargs)
    configure_consistency_environment(selection)
    policy = rl_kernel_mode_policy()

    assert policy.fail_on_fallback is fail_on_fallback is selection.fail_on_fallback
    assert strict_contract_enabled() is contract
    assert policy.report_only is report_only


@pytest.mark.parametrize(
    ("mode", "enabled", "case_id", "fail_on_fallback", "report_only", "contract"),
    [
        (RLKernelMode.STRICT, True, "R/R", True, False, True),
        (RLKernelMode.AUDIT, True, "R/R", False, True, True),
        (RLKernelMode.AUTO, True, "P/P", False, False, False),
        (RLKernelMode.OFF, False, "P/P", False, False, False),
    ],
)
def test_existing_runtime_modes_are_unchanged(
    monkeypatch, mode, enabled, case_id, fail_on_fallback, report_only, contract
):
    policy = rl_kernel_mode_policy(mode)
    monkeypatch.setenv("RL_KERNEL_MODE", mode.value)

    assert (policy.enabled, policy.case_id) == (enabled, case_id)
    assert (policy.fail_on_fallback, policy.report_only) == (fail_on_fallback, report_only)
    assert strict_contract_enabled() is contract


def test_worker_distinguishes_observe_from_off(clean_env):
    seen = {}
    for mode in ("off", "observe"):
        configure_consistency_environment(resolve_consistency(mode), readback_dir="/tmp/rb")
        worker = consistency_selection_from_environment()
        seen[mode] = worker
        assert worker.rl_kernel_groups == ()
        assert integration_plan_from_environment().cases["logp"].case_id == "P/P"

    assert seen["off"].diagnostics is False
    assert seen["observe"].diagnostics is True


def test_worker_rejects_a_selection_that_disagrees_with_the_plan(clean_env):
    configure_consistency_environment(resolve_consistency("strict"))
    clean_env.setenv("RL_KERNEL_FFN_CASE", "P/P")

    with pytest.raises(RuntimeError, match="do not form a valid selection"):
        consistency_selection_from_environment()


def test_worker_rejects_a_selection_that_disagrees_with_the_mode(clean_env):
    configure_consistency_environment(resolve_consistency("strict"))
    clean_env.setenv("RL_KERNEL_MODE", "off")

    with pytest.raises(RuntimeError, match="do not form a valid selection"):
        consistency_selection_from_environment()


@pytest.mark.parametrize("runtime_mode", ["audit", "auto", ""])
def test_worker_rejects_a_non_consistency_runtime_mode(clean_env, runtime_mode):
    configure_consistency_environment(resolve_consistency("strict"))
    clean_env.setenv("RL_KERNEL_MODE", runtime_mode)

    with pytest.raises(RuntimeError, match="consistency mode must be one of"):
        consistency_selection_from_environment()


def test_worker_rejects_a_one_sided_case(clean_env):
    configure_consistency_environment(
        resolve_consistency("relaxed", overrides={"logp": "rl_kernel"})
    )
    clean_env.setenv("RL_KERNEL_ATTENTION_CASE", "P/R")

    with pytest.raises(RuntimeError, match="one-sided case P/R"):
        consistency_selection_from_environment()


def test_worker_rejects_overrides_that_disagree_with_the_plan(clean_env):
    configure_consistency_environment(
        resolve_consistency("relaxed", overrides={"logp": "rl_kernel"})
    )
    clean_env.setenv("RL_KERNEL_LOGP_CASE", "P/P")
    clean_env.setenv("RL_KERNEL_FFN_CASE", "R/R")

    with pytest.raises(RuntimeError, match="disagrees with the selected groups"):
        consistency_selection_from_environment()


def test_exported_payload_carries_only_what_mode_and_plan_cannot(clean_env):
    selection = resolve_consistency(
        "relaxed", preset="logp-only", overrides={"ffn": "rl_kernel"}, presets=PRESETS
    )
    configure_consistency_environment(selection)
    payload = json.loads(os.environ[CONSISTENCY_ENV])

    assert set(payload) == {"schema_version", "preset", "overrides", "validated", "error_bounds"}
    assert payload["error_bounds"] == dict(PRESETS["logp-only"].error_bounds)
    assert consistency_selection_from_environment() == selection


def test_validated_preset_must_declare_error_bounds():
    with pytest.raises(ValueError, match="must declare error_bounds"):
        ConsistencyPreset(name="p", rl_kernel_groups=frozenset({"logp"}), validated=True)
    preset = ConsistencyPreset(name="p", rl_kernel_groups=frozenset({"logp"}), validated=False)
    assert dict(preset.error_bounds) == {}


@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        ({"logp_abs_p99": -1.0}, "non-negative"),
        ({"logp_abs_p99": float("inf")}, "finite"),
        ({"logp_abs_p99": float("nan")}, "finite"),
        ({"logp_abs_p99": True}, "must be a number"),
        ({"logp_abs_p99": "1e-3"}, "must be a number"),
        ({" ": 1e-3}, "non-empty"),
    ],
)
def test_invalid_error_bounds_are_rejected(bounds, message):
    with pytest.raises(ValueError, match=message):
        ConsistencyPreset(
            name="p", rl_kernel_groups=frozenset({"logp"}), validated=True, error_bounds=bounds
        )


def test_selection_carries_the_preset_error_bounds():
    selection = resolve_consistency("relaxed", preset="logp-only", presets=PRESETS)
    overridden = resolve_consistency(
        "relaxed", preset="logp-only", overrides={"ffn": "rl_kernel"}, presets=PRESETS
    )

    assert dict(selection.error_bounds) == dict(PRESETS["logp-only"].error_bounds)
    # Overrides keep the preset bounds as reference but make the run unvalidated.
    assert dict(overridden.error_bounds) == dict(PRESETS["logp-only"].error_bounds)
    assert not overridden.validated
    assert dict(resolve_consistency("strict").error_bounds) == {}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "requires a preset or overrides"),
        ({"preset": "x"}, "requires a preset with error_bounds"),
        ({"preset": "x", "error_bounds": {}}, "requires a preset with error_bounds"),
    ],
)
def test_validated_relaxed_needs_a_preset_with_bounds(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ConsistencySelection(
            ConsistencyMode.RELAXED, {"attention": R, "ffn": P, "logp": P}, validated=True, **kwargs
        )


def test_unvalidated_relaxed_preset_may_omit_bounds():
    selection = ConsistencySelection(
        ConsistencyMode.RELAXED, {"attention": R, "ffn": P, "logp": P}, preset="x", validated=False
    )

    assert dict(selection.error_bounds) == {}


@pytest.mark.parametrize(
    "missing", ["RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE"]
)
def test_worker_requires_every_case_when_a_selection_is_exported(clean_env, missing):
    presets = {
        "af": ConsistencyPreset(
            name="af",
            rl_kernel_groups=frozenset({"attention", "ffn"}),
            validated=True,
            error_bounds={"logp_abs_p99": 1e-3},
        )
    }
    configure_consistency_environment(resolve_consistency("relaxed", preset="af", presets=presets))
    clean_env.delenv(missing)

    with pytest.raises(RuntimeError, match=f"{missing} is missing"):
        consistency_selection_from_environment()


def test_legacy_plan_still_defaults_missing_cases(clean_env):
    # Without RL_KERNEL_CONSISTENCY the existing default (P/P) is unchanged.
    assert consistency_selection_from_environment() is None
    assert integration_plan_from_environment().cases["ffn"].case_id == "P/P"


def test_case_variables_match_the_integration_plan(clean_env):
    configure_consistency_environment(resolve_consistency("strict"))

    assert {name for name in os.environ if name.endswith("_CASE")} >= {
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
    }
    for name in ("RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE"):
        clean_env.setenv(name, "P/P")
        with pytest.raises(RuntimeError):
            consistency_selection_from_environment()
        clean_env.setenv(name, "R/R")


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("[]", "expected a JSON object"),
        ('"strict"', "expected a JSON object"),
        ("not json", "invalid RL_KERNEL_CONSISTENCY"),
        (
            '{"schema_version": 1, "preset": 3, "overrides": {}, '
            '"validated": true, "error_bounds": {}}',
            "preset must be a string",
        ),
        (
            '{"schema_version": 1, "preset": null, "overrides": [], '
            '"validated": false, "error_bounds": {}}',
            "must be JSON objects",
        ),
        (
            '{"schema_version": 1, "preset": null, "overrides": {}, '
            '"validated": "yes", "error_bounds": {}}',
            "validated must be a boolean",
        ),
        (
            '{"schema_version": 2, "preset": null, "overrides": {}, '
            '"validated": true, "error_bounds": {}}',
            "unsupported schema_version",
        ),
    ],
)
def test_worker_reports_malformed_payloads_uniformly(clean_env, raw, message):
    configure_consistency_environment(resolve_consistency("strict"))
    clean_env.setenv(CONSISTENCY_ENV, raw)

    with pytest.raises(RuntimeError, match=message):
        consistency_selection_from_environment()


def test_error_bounds_require_a_preset():
    with pytest.raises(ValueError, match="come from a preset"):
        ConsistencySelection(
            ConsistencyMode.RELAXED,
            {"attention": R, "ffn": P, "logp": P},
            overrides={"attention": "rl_kernel"},
            validated=False,
            error_bounds={"logp_abs_p99": 1e-3},
        )


def test_worker_rejects_malformed_payload(clean_env):
    clean_env.setenv(CONSISTENCY_ENV, '{"schema_version": 1, "mode": "strict"}')

    with pytest.raises(RuntimeError, match=f"invalid {CONSISTENCY_ENV}"):
        consistency_selection_from_environment()


def test_official_presets_stay_empty_and_group_presets_fail_closed_on_3_unit_api():
    assert dict(OFFICIAL_PRESETS) == {}

    for preset in ("relaxed-dense-v0", "dense-no-g5"):
        pattern = rf"G1-G5 group preset.*IntegrationPlan\.from_mode\('relaxed', preset='{preset}'\)"
        with pytest.raises(ValueError, match=pattern):
            resolve_consistency("relaxed", preset=preset)

    # Unknown presets still report the standard error without leaking group presets.
    with pytest.raises(ValueError, match="unknown consistency preset 'missing'; available: none"):
        resolve_consistency("relaxed", preset="missing")
