# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import copy

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.protocol import (
    DEFAULT_PROTOCOL_PATH,
    SCHEMA_VERSION,
    ArmPilotResult,
    EvalPoint,
    ProtocolError,
    arm_overrides,
    break_even_step_fraction,
    classify_pilot_outcome,
    final_window_score,
    load_protocol,
    main,
    sustained_time_to_target,
    target_from_b0,
    validate_protocol,
)

pytest.importorskip("yaml")

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def protocol():
    return load_protocol()


def _errors_after(protocol, mutate):
    data = copy.deepcopy(protocol)
    mutate(data)
    return validate_protocol(data)


def test_shipped_protocol_is_valid(protocol):
    assert DEFAULT_PROTOCOL_PATH.is_file()
    assert protocol["schema_version"] == SCHEMA_VERSION
    assert validate_protocol(protocol) == []
    assert set(protocol["arms"]) == {"B0", "B0+", "B1", "B2"}
    # YAML 1.1 would read a bare `off` as False.
    assert protocol["arms"]["B0"]["consistency_mode"] == "off"
    assert protocol["data"]["prompt_suffix"] == "\n\n"


def test_shipped_protocol_matches_the_roadmap(protocol):
    benchmarks = {item["id"]: item for item in protocol["evaluation"]["benchmarks"]}
    assert protocol["data"]["train"]["name"] == "DAPO-Math-17k"
    assert benchmarks["math500"]["role"] == "primary"
    assert benchmarks["aime2024"]["role"] == "secondary"
    assert benchmarks["gsm8k"]["role"] == "smoke"
    assert protocol["phases"]["pilot_a"]["steps"] == 300
    assert protocol["phases"]["pilot_a"]["seeds"] == [1]
    assert len(protocol["phases"]["full_async"]["seeds"]) >= 3
    assert protocol["success"]["fewer_steps_alone_sufficient"] is False


def test_cli_reports_break_even(capsys):
    assert main([str(DEFAULT_PROTOCOL_PATH)]) == 0
    out = capsys.readouterr().out
    assert "break-even step saving (sync_step_time 1.19): 16.0%" in out
    assert "break-even step saving (async_step_time 1.27): 21.3%" in out


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(schema_version="v1"), "schema_version"),
        (lambda d: d.pop("protocol_id"), "protocol_id"),
        (lambda d: d["time_to_target"].update(clock="wall"), "time_to_target.clock"),
        (lambda d: d.pop("arms"), "missing section 'arms'"),
        (lambda d: d["arms"].pop("B0+"), "arms must define B0+"),
        (lambda d: d["arms"]["B0"].update(consistency_mode=False), "consistency_mode"),
        (lambda d: d["arms"]["B1"].update(groups=["G1", "G2"]), "strict enables exactly"),
        (lambda d: d["arms"]["B2"].pop("preset"), "relaxed requires a preset"),
        (
            lambda d: d["arms"]["B1"]["areal_overrides"].update({"actor.optimizer.lr": 2e-6}),
            "only mismatch-correction keys may differ",
        ),
        (
            lambda d: d["training"]["areal_overrides"].update({"actor.use_decoupled_loss": True}),
            "arm-only keys",
        ),
        (
            lambda d: d["arms"]["B0"]["areal_overrides"].update({"actor.use_decoupled_loss": True}),
            "B0 must be native",
        ),
        (
            lambda d: d["arms"]["B0+"]["areal_overrides"].update(
                {"actor.rejection_sampling": None}
            ),
            "cap the behavior weight",
        ),
        (lambda d: d["training"]["derived"].update(responses_per_step=1), "responses_per_step"),
        (lambda d: d["training"].update(dynamic_sampling=True), "dynamic_sampling"),
        (
            lambda d: d["data"]["train"].update(decontamination_ignore_grams_in_min_prompts=0),
            "decontamination_ignore_grams_in_min_prompts",
        ),
        (lambda d: d["data"].pop("prompt_suffix"), "prompt_suffix"),
        (lambda d: d["evaluation"].pop("grader"), "evaluation.grader"),
        (lambda d: d["evaluation"]["benchmarks"][1].update(role="primary"), "exactly one primary"),
        (lambda d: d["targets"].update(fraction_of_b0_gain=1.5), "fraction_of_b0_gain"),
        (lambda d: d["targets"]["frozen_targets"].update(math500=0.7), "status 'accepted'"),
        (lambda d: d["targets"]["frozen_targets"].update(gsm8k=0.7), "frozen_targets.gsm8k"),
        (lambda d: d["score_margin"].update(math500=0.5), "score_margin.math500"),
        (lambda d: d["phases"]["full_async"].update(seeds=[1, 2]), "3 paired seeds"),
        (lambda d: d["phases"]["pilot_a"].update(steps=20), "too few evaluations"),
        (lambda d: d["phases"]["pilot_b"].update(arms=["B9"]), "unknown arm 'B9'"),
        (lambda d: d["phases"]["full_sync_control"].update(steps=300), "shorter than"),
        (
            lambda d: d["phases"]["full_sync_control"]["areal_overrides"].update(
                {"rollout.max_head_offpolicyness": 1}
            ),
            "sync requires",
        ),
        (lambda d: d["pilot_decision"]["outcomes"].pop(), "pilot_decision.outcomes"),
        (lambda d: d.update(protocol_version="0.2.0"), "last changelog entry"),
        (lambda d: d["success"]["faster"].update(min_faster_seeds=4), "min_faster_seeds"),
        (lambda d: d["budget_rules"]["calibration"].update(arm="B1"), "calibration must run B0"),
    ],
)
def test_validator_rejects_protocol_violations(protocol, mutate, message):
    errors = _errors_after(protocol, mutate)
    assert any(message in error for error in errors), errors


def test_load_protocol_raises_with_all_errors(protocol, tmp_path):
    import yaml

    data = copy.deepcopy(protocol)
    data["schema_version"] = "v1"
    data["arms"].pop("B2")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ProtocolError) as excinfo:
        load_protocol(path)
    assert len(excinfo.value.errors) >= 2
    assert main([str(path)]) == 1


def test_arm_overrides_merge_shared_arm_and_phase(protocol):
    b0 = arm_overrides(protocol, "B0", "pilot_a", 1)
    corrected = arm_overrides(protocol, "B0+", "full_async", 2)
    sync = arm_overrides(protocol, "B0", "full_sync_control", 1)

    assert b0["seed"] == 1
    assert b0["actor.use_decoupled_loss"] is False
    assert corrected["actor.use_decoupled_loss"] is True
    assert corrected["actor.rejection_sampling"]["action"] == "clamp"
    assert b0["rollout.max_head_offpolicyness"] == 1
    assert sync["rollout.max_head_offpolicyness"] == 0
    shared = set(b0) - {"actor.use_decoupled_loss", "actor.rejection_sampling"}
    assert all(b0[key] == corrected[key] for key in shared - {"seed"})

    with pytest.raises(ValueError, match="seed 4"):
        arm_overrides(protocol, "B0", "full_async", 4)
    with pytest.raises(ValueError, match="not part of phase"):
        arm_overrides(protocol, "B2", "pilot_a", 1)


def test_break_even_and_targets():
    assert break_even_step_fraction(1.19) == pytest.approx(0.1597, abs=1e-4)
    assert break_even_step_fraction(1.0) == 0.0
    with pytest.raises(ValueError):
        break_even_step_fraction(0.0)

    assert final_window_score([0.1, 0.5, 0.6, 0.7], 3) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        final_window_score([0.5], 3)

    assert target_from_b0(0.50, 0.75, 0.8, 0.05) == pytest.approx(0.70)
    with pytest.raises(ValueError, match="below the minimum"):
        target_from_b0(0.50, 0.53, 0.8, 0.05)


def _curve(scores, cadence=10, step_s=60.0, startup_s=450.0):
    return [
        EvalPoint(step=i * cadence, clock_s=startup_s + i * cadence * step_s, score=s)
        for i, s in enumerate(scores)
    ]


def test_sustained_time_to_target_requires_consecutive_evals():
    # A single early spike at step 20 does not count; the sustained crossing is at 50.
    curve = _curve([0.50, 0.60, 0.72, 0.66, 0.69, 0.71, 0.73, 0.70, 0.74])
    hit = sustained_time_to_target(curve, target=0.70, consecutive=3)
    assert hit is not None and hit.step == 50
    assert hit.clock_s == pytest.approx(450.0 + 50 * 60.0)

    # Order of the input does not matter.
    assert sustained_time_to_target(list(reversed(curve)), 0.70, 3) == hit
    # A crossing that cannot be confirmed before the run ends is censored.
    assert sustained_time_to_target(_curve([0.5, 0.6, 0.71, 0.72]), 0.70, 3) is None
    assert sustained_time_to_target(_curve([0.5, 0.71]), 0.70, 1).step == 10


def _arm(arm, within=True, steps=None, time=None):
    return ArmPilotResult(arm=arm, within_margin=within, steps_ratio=steps, time_ratio=time)


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ([_arm("B1", steps=0.7, time=0.85)], ("confirm_arm", ["B1"])),
        (
            [_arm("B1", steps=0.85, time=1.05), _arm("B2", steps=0.88, time=0.9)],
            ("confirm_relaxed_first", ["B2"]),
        ),
        (
            [_arm("B1", steps=0.85, time=1.05), _arm("B2", steps=1.0, time=1.1)],
            ("optimize_strict_first", ["B1"]),
        ),
        ([_arm("B1", within=False, steps=0.7, time=0.8)], ("no_gain", [])),
        ([_arm("B1"), _arm("B2")], ("no_gain", [])),
    ],
)
def test_pilot_decision_table(protocol, results, expected):
    decision = protocol["pilot_decision"]
    assert (
        classify_pilot_outcome(
            results, decision["faster_time_ratio"], decision["fewer_steps_ratio"]
        )
        == expected
    )
