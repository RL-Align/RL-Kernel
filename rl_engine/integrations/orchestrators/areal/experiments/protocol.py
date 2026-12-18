# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Load and validate the AReaL training-quality protocol (RFC #872, task 16).

The protocol file (``configs/integrations/orchestrators/areal/protocol_v0.yaml``)
fixes the task, held-out targets, score margin, evaluation cadence, sustained
time-to-target rule, arms, seeds and budgets before the pilots start. This
module checks that file and implements the protocol's scoring rules, so that
launchers and reports (task 17 onwards) share one definition of them.

Everything here is CPU-only and has no RL-Kernel runtime dependency.
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

SCHEMA_VERSION = "rlkernel.areal.training_protocol.v0"
DEFAULT_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[5]
    / "configs"
    / "integrations"
    / "orchestrators"
    / "areal"
    / "protocol_v0.yaml"
)

REQUIRED_SECTIONS = (
    "model",
    "hardware",
    "data",
    "training",
    "evaluation",
    "targets",
    "score_margin",
    "time_to_target",
    "arms",
    "phases",
    "prototype_cost",
    "pilot_decision",
    "success",
    "controls",
    "stability",
    "reporting",
    "budget_rules",
)
REQUIRED_ARMS = ("B0", "B0+", "B1", "B2")
CONSISTENCY_MODES = ("off", "observe", "strict", "relaxed")
DENSE_GROUPS = ("G1", "G2", "G3", "G4", "G5")
STATUSES = ("proposal", "accepted", "superseded")
BENCHMARK_ROLES = ("primary", "secondary", "smoke")
# Only the mismatch-correction settings may differ between arms; everything
# else in the AReaL config is a matched control.
ARM_ONLY_KEYS = frozenset(
    {"actor.use_decoupled_loss", "actor.rejection_sampling", "actor.prox_logp_method"}
)
SELECTED = "selected"
CLOCK = "launch_to_step_end_minus_eval_and_save"
PILOT_OUTCOMES = ("confirm_arm", "confirm_relaxed_first", "optimize_strict_first", "no_gain")
_SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


class ProtocolError(ValueError):
    """Raised when a protocol file violates the schema."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("invalid training protocol:\n- " + "\n- ".join(self.errors))


def _is_number(value: Any) -> TypeGuard[float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_fraction(value: Any) -> TypeGuard[float]:
    return _is_number(value) and 0.0 <= value <= 1.0


def _positive_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _benchmarks(data: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    evaluation = data.get("evaluation")
    items = evaluation.get("benchmarks") if isinstance(evaluation, Mapping) else None
    if not isinstance(items, list):
        return {}
    return {
        str(item["id"]): item
        for item in items
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    }


def _validate_header(data: Mapping[str, Any], errors: list[str]) -> None:
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")
    version = data.get("protocol_version")
    if not isinstance(version, str) or not _SEMVER.match(version):
        errors.append("protocol_version must be MAJOR.MINOR.PATCH")
    if not isinstance(data.get("protocol_id"), str) or not data.get("protocol_id"):
        errors.append("protocol_id must be a non-empty string")
    if data.get("status") not in STATUSES:
        errors.append(f"status must be one of {STATUSES}")
    changelog = data.get("changelog")
    if not isinstance(changelog, list) or not changelog:
        errors.append("changelog must list at least one entry")
    elif isinstance(changelog[-1], Mapping) and changelog[-1].get("version") != version:
        errors.append("the last changelog entry must match protocol_version")
    for section in REQUIRED_SECTIONS:
        if not isinstance(data.get(section), Mapping):
            errors.append(f"missing section {section!r}")


def _validate_training(data: Mapping[str, Any], errors: list[str]) -> None:
    training = data.get("training")
    if not isinstance(training, Mapping):
        return
    overrides = training.get("areal_overrides")
    if not isinstance(overrides, Mapping):
        errors.append("training.areal_overrides must be a mapping")
        return
    shared_arm_keys = sorted(ARM_ONLY_KEYS & set(overrides))
    if shared_arm_keys:
        errors.append(f"training.areal_overrides must not set arm-only keys {shared_arm_keys}")
    batch = overrides.get("train_dataset.batch_size")
    samples = overrides.get("gconfig.n_samples")
    if not (_positive_int(batch) and _positive_int(samples)):
        errors.append("train_dataset.batch_size and gconfig.n_samples must be positive integers")
    else:
        derived = training.get("derived")
        expected = batch * samples
        if not isinstance(derived, Mapping) or derived.get("responses_per_step") != expected:
            errors.append(f"training.derived.responses_per_step must be {expected}")
    staleness = overrides.get("rollout.max_head_offpolicyness")
    if not isinstance(staleness, int) or isinstance(staleness, bool) or staleness < 0:
        errors.append("rollout.max_head_offpolicyness must be a non-negative integer")
    data_section = data.get("data")
    train = data_section.get("train") if isinstance(data_section, Mapping) else None
    if not isinstance(train, Mapping) or not _positive_int(
        train.get("decontamination_ignore_grams_in_min_prompts")
    ):
        errors.append(
            "data.train.decontamination_ignore_grams_in_min_prompts must be a positive integer"
        )
    if not isinstance(data_section, Mapping) or not isinstance(
        data_section.get("prompt_suffix"), str
    ):
        errors.append("data.prompt_suffix must be a string")
    if training.get("dynamic_sampling") is not False:
        errors.append("training.dynamic_sampling must be false (fixed effective batch)")


def _validate_evaluation(data: Mapping[str, Any], errors: list[str]) -> None:
    evaluation = data.get("evaluation")
    if not isinstance(evaluation, Mapping):
        return
    if not _positive_int(evaluation.get("cadence_steps")):
        errors.append("evaluation.cadence_steps must be a positive integer")
    if evaluation.get("eval_at_step_0") is not True:
        errors.append("evaluation.eval_at_step_0 must be true (shared starting score)")
    grader = evaluation.get("grader")
    if not isinstance(grader, Mapping) or not all(
        isinstance(grader.get(key), str) and grader.get(key)
        for key in ("id", "extraction", "equivalence")
    ):
        errors.append("evaluation.grader needs id, extraction and equivalence")
    sampling = evaluation.get("sampling")
    if not isinstance(sampling, Mapping):
        errors.append("evaluation.sampling must be a mapping")
    else:
        temperature = sampling.get("temperature")
        if not (_is_number(temperature) and temperature >= 0):
            errors.append("evaluation.sampling.temperature must be a non-negative number")
        top_p = sampling.get("top_p")
        if not (_is_number(top_p) and 0 < top_p <= 1):
            errors.append("evaluation.sampling.top_p must be in (0, 1]")
        if not _positive_int(sampling.get("max_new_tokens")):
            errors.append("evaluation.sampling.max_new_tokens must be a positive integer")
    items = evaluation.get("benchmarks")
    if not isinstance(items, list) or not items:
        errors.append("evaluation.benchmarks must be a non-empty list")
        return
    ids = [item.get("id") for item in items if isinstance(item, Mapping)]
    if len(ids) != len(items) or len(set(ids)) != len(ids):
        errors.append("evaluation.benchmarks ids must be present and unique")
    roles = [item.get("role") for item in items if isinstance(item, Mapping)]
    if roles.count("primary") != 1:
        errors.append("evaluation.benchmarks must have exactly one primary benchmark")
    for item in items:
        if not isinstance(item, Mapping):
            continue
        name = item.get("id")
        if item.get("role") not in BENCHMARK_ROLES:
            errors.append(f"benchmark {name}: role must be one of {BENCHMARK_ROLES}")
        for key in ("problems", "samples_per_problem"):
            if not _positive_int(item.get(key)):
                errors.append(f"benchmark {name}: {key} must be a positive integer")


def _validate_targets(data: Mapping[str, Any], errors: list[str]) -> None:
    targets = data.get("targets")
    if not isinstance(targets, Mapping):
        return
    benchmarks = _benchmarks(data)
    graded = {name for name, item in benchmarks.items() if item.get("role") != "smoke"}
    primary = targets.get("primary_benchmark")
    if primary not in benchmarks or benchmarks[primary].get("role") != "primary":
        errors.append("targets.primary_benchmark must name the primary benchmark")
    if targets.get("rule") != "fraction_of_b0_gain":
        errors.append("targets.rule must be 'fraction_of_b0_gain'")
    fraction = targets.get("fraction_of_b0_gain")
    if not (_is_number(fraction) and 0 < fraction <= 1):
        errors.append("targets.fraction_of_b0_gain must be in (0, 1]")
    if targets.get("baseline_arm") != "B0":
        errors.append("targets.baseline_arm must be B0")
    if not _positive_int(targets.get("final_window_evals")):
        errors.append("targets.final_window_evals must be a positive integer")
    min_gain = targets.get("min_b0_gain")
    if not isinstance(min_gain, Mapping) or primary not in min_gain:
        errors.append("targets.min_b0_gain must cover the primary benchmark")
    else:
        for name, value in min_gain.items():
            if name not in graded or not (_is_fraction(value) and value > 0):
                errors.append(f"targets.min_b0_gain.{name} must be a graded benchmark in (0, 1]")
    frozen = targets.get("frozen_targets")
    if not isinstance(frozen, Mapping):
        errors.append("targets.frozen_targets must be a mapping (empty before the pilot)")
    else:
        for name, value in frozen.items():
            if name not in graded or not _is_fraction(value):
                errors.append(f"targets.frozen_targets.{name} must be a graded benchmark in [0, 1]")
        if frozen and data.get("status") == "proposal":
            errors.append("frozen targets require status 'accepted'")

    margins = data.get("score_margin")
    if isinstance(margins, Mapping):
        if primary not in margins:
            errors.append("score_margin must cover the primary benchmark")
        for name, value in margins.items():
            if name not in graded or not (_is_number(value) and 0 < value < 0.2):
                errors.append(f"score_margin.{name} must be a graded benchmark in (0, 0.2)")


def _validate_time_to_target(data: Mapping[str, Any], errors: list[str]) -> None:
    rule = data.get("time_to_target")
    if not isinstance(rule, Mapping):
        return
    if not _positive_int(rule.get("consecutive_evals")):
        errors.append("time_to_target.consecutive_evals must be a positive integer")
    if rule.get("clock") != CLOCK:
        errors.append(f"time_to_target.clock must be {CLOCK!r}")
    if rule.get("censored_if_not_reached") is not True:
        errors.append("time_to_target.censored_if_not_reached must be true")


def _validate_arms(data: Mapping[str, Any], errors: list[str]) -> None:
    arms = data.get("arms")
    if not isinstance(arms, Mapping):
        return
    for name in REQUIRED_ARMS:
        if name not in arms:
            errors.append(f"arms must define {name}")
    for name, arm in arms.items():
        if not isinstance(arm, Mapping):
            errors.append(f"arm {name} must be a mapping")
            continue
        mode = arm.get("consistency_mode")
        if mode not in CONSISTENCY_MODES:
            errors.append(f"arm {name}: consistency_mode must be one of {CONSISTENCY_MODES}")
        if arm.get("fused_native_kernels") is not True:
            errors.append(f"arm {name}: fused_native_kernels must be true (matched native ops)")
        groups = arm.get("groups")
        if mode == "strict" and (not isinstance(groups, list) or set(groups) != set(DENSE_GROUPS)):
            errors.append(f"arm {name}: strict enables exactly the Dense groups {DENSE_GROUPS}")
        if mode == "relaxed" and not isinstance(arm.get("preset"), str):
            errors.append(f"arm {name}: relaxed requires a preset name")
        if mode in ("off", "observe") and (groups or arm.get("preset")):
            errors.append(f"arm {name}: mode {mode!r} takes no groups or preset")
        overrides = arm.get("areal_overrides", {})
        if not isinstance(overrides, Mapping):
            errors.append(f"arm {name}: areal_overrides must be a mapping")
            continue
        extra = sorted(set(overrides) - ARM_ONLY_KEYS)
        if extra:
            errors.append(f"arm {name}: only mismatch-correction keys may differ, got {extra}")
    baseline = arms.get("B0")
    if isinstance(baseline, Mapping):
        overrides = baseline.get("areal_overrides") or {}
        if baseline.get("consistency_mode") != "off" or overrides.get("actor.use_decoupled_loss"):
            errors.append("arm B0 must be native (mode 'off') without the decoupled loss")
    corrected = arms.get("B0+")
    if isinstance(corrected, Mapping):
        overrides = corrected.get("areal_overrides") or {}
        if corrected.get("consistency_mode") != "off" or not overrides.get(
            "actor.use_decoupled_loss"
        ):
            errors.append("arm B0+ must be native (mode 'off') with the decoupled loss")
        sampling = overrides.get("actor.rejection_sampling")
        if not isinstance(sampling, Mapping) or not _is_number(sampling.get("upper")):
            errors.append("arm B0+ must cap the behavior weight (rejection_sampling.upper)")


def _validate_phases(data: Mapping[str, Any], errors: list[str]) -> None:
    phases = data.get("phases")
    arms = data.get("arms")
    if not isinstance(phases, Mapping) or not isinstance(arms, Mapping):
        return
    for name in ("pilot_a", "pilot_b", "full_async", "full_sync_control"):
        if not isinstance(phases.get(name), Mapping):
            errors.append(f"phases must define {name}")
    evaluation = data.get("evaluation") or {}
    cadence = evaluation.get("cadence_steps") if isinstance(evaluation, Mapping) else None
    rule = data.get("time_to_target") or {}
    targets = data.get("targets") or {}
    consecutive = rule.get("consecutive_evals") if isinstance(rule, Mapping) else None
    window = targets.get("final_window_evals") if isinstance(targets, Mapping) else None
    for name, phase in phases.items():
        if not isinstance(phase, Mapping):
            continue
        for arm in phase.get("arms") or []:
            if arm != SELECTED and arm not in arms:
                errors.append(f"phase {name}: unknown arm {arm!r}")
        if not phase.get("arms"):
            errors.append(f"phase {name}: arms must be a non-empty list")
        if phase.get("rollout_mode") not in ("async", "sync"):
            errors.append(f"phase {name}: rollout_mode must be 'async' or 'sync'")
        steps = phase.get("steps")
        seeds = phase.get("seeds")
        if not _positive_int(steps):
            errors.append(f"phase {name}: steps must be a positive integer")
        elif _positive_int(cadence) and _positive_int(consecutive) and _positive_int(window):
            needed = cadence * max(consecutive, window)
            if steps < needed:
                errors.append(f"phase {name}: {steps} steps leave too few evaluations")
        if (
            not isinstance(seeds, list)
            or not seeds
            or not all(_positive_int(seed) for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            errors.append(f"phase {name}: seeds must be unique positive integers")
        overrides = phase.get("areal_overrides") or {}
        if phase.get("rollout_mode") == "sync" and (
            overrides.get("rollout.max_head_offpolicyness") != 0
        ):
            errors.append(f"phase {name}: sync requires rollout.max_head_offpolicyness 0")
    pilot_a = phases.get("pilot_a")
    if isinstance(pilot_a, Mapping) and set(pilot_a.get("arms") or []) != {"B0", "B1"}:
        errors.append("phase pilot_a compares B0 and B1")
    full = phases.get("full_async")
    if isinstance(full, Mapping):
        if len(full.get("seeds") or []) < 3 or full.get("paired") is not True:
            errors.append("phase full_async needs at least 3 paired seeds")
        if not {"B0", "B0+", SELECTED} <= set(full.get("arms") or []):
            errors.append("phase full_async runs B0, B0+ and the selected arms")
    sync = phases.get("full_sync_control")
    if isinstance(full, Mapping) and isinstance(sync, Mapping):
        if _positive_int(full.get("steps")) and _positive_int(sync.get("steps")):
            if sync["steps"] >= full["steps"]:
                errors.append("phase full_sync_control must be shorter than full_async")


def _validate_decision(data: Mapping[str, Any], errors: list[str]) -> None:
    cost = data.get("prototype_cost")
    if isinstance(cost, Mapping):
        ratios = cost.get("strict_vs_fused_native")
        if not isinstance(ratios, Mapping) or not ratios:
            errors.append("prototype_cost.strict_vs_fused_native must list ratios")
        else:
            for key, value in ratios.items():
                if not (_is_number(value) and value > 0):
                    errors.append(f"prototype_cost.strict_vs_fused_native.{key} must be > 0")
    decision = data.get("pilot_decision")
    if isinstance(decision, Mapping):
        for key in ("faster_time_ratio", "fewer_steps_ratio"):
            value = decision.get(key)
            if not (_is_number(value) and 0 < value <= 1):
                errors.append(f"pilot_decision.{key} must be in (0, 1]")
        outcomes = decision.get("outcomes")
        ids = [o.get("id") for o in outcomes or [] if isinstance(o, Mapping)]
        if tuple(ids) != PILOT_OUTCOMES:
            errors.append(f"pilot_decision.outcomes must be {PILOT_OUTCOMES} in order")
    success = data.get("success")
    if isinstance(success, Mapping):
        if success.get("fewer_steps_alone_sufficient") is not False:
            errors.append("success.fewer_steps_alone_sufficient must be false")
        faster = success.get("faster")
        ratio = faster.get("max_ratio") if isinstance(faster, Mapping) else None
        if not (_is_number(ratio) and 0 < ratio <= 1):
            errors.append("success.faster.max_ratio must be in (0, 1]")
        seeds = (data.get("phases") or {}).get("full_async") or {}
        needed = faster.get("min_faster_seeds") if isinstance(faster, Mapping) else None
        if not _positive_int(needed) or (
            isinstance(seeds, Mapping) and needed > len(seeds.get("seeds") or [])
        ):
            errors.append("success.faster.min_faster_seeds must fit the full_async seeds")
    rules = data.get("budget_rules")
    if isinstance(rules, Mapping):
        calibration = rules.get("calibration")
        if not isinstance(calibration, Mapping) or calibration.get("arm") != "B0":
            errors.append("budget_rules.calibration must run B0")
        extend = rules.get("extend_full_if_b0_target_after_fraction")
        if not (_is_number(extend) and 0 < extend <= 1):
            errors.append("budget_rules.extend_full_if_b0_target_after_fraction must be in (0, 1]")


def validate_protocol(data: Any) -> list[str]:
    """Return every schema violation in ``data``; an empty list means valid."""

    if not isinstance(data, Mapping):
        return ["protocol must be a mapping"]
    errors: list[str] = []
    _validate_header(data, errors)
    _validate_training(data, errors)
    _validate_evaluation(data, errors)
    _validate_targets(data, errors)
    _validate_time_to_target(data, errors)
    _validate_arms(data, errors)
    _validate_phases(data, errors)
    _validate_decision(data, errors)
    return errors


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    """Load a protocol YAML file and raise :class:`ProtocolError` if invalid."""

    import yaml  # type: ignore[import-untyped]

    protocol_path = Path(path) if path is not None else DEFAULT_PROTOCOL_PATH
    with protocol_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    errors = validate_protocol(data)
    if errors:
        raise ProtocolError(errors)
    return dict(data)


def arm_overrides(protocol: Mapping[str, Any], arm: str, phase: str, seed: int) -> dict[str, Any]:
    """Return the flat AReaL overrides for one run: shared, then arm, then phase."""

    phase_spec = protocol["phases"][phase]
    if seed not in phase_spec["seeds"]:
        raise ValueError(f"seed {seed} is not registered for phase {phase}")
    if arm not in protocol["arms"]:
        raise ValueError(f"unknown arm {arm!r}")
    if arm not in phase_spec["arms"] and SELECTED not in phase_spec["arms"]:
        raise ValueError(f"arm {arm} is not part of phase {phase}")
    merged: dict[str, Any] = {"seed": seed}
    merged.update(protocol["training"]["areal_overrides"])
    merged.update(protocol["arms"][arm].get("areal_overrides") or {})
    merged.update(phase_spec.get("areal_overrides") or {})
    return merged


def break_even_step_fraction(step_time_ratio: float) -> float:
    """Fraction of steps an arm must save to match baseline wall-clock."""

    if not (_is_number(step_time_ratio) and step_time_ratio > 0):
        raise ValueError("step_time_ratio must be a positive number")
    return 1.0 - 1.0 / step_time_ratio


def final_window_score(scores: Sequence[float], window: int) -> float:
    """Mean of the last ``window`` evaluation scores."""

    if window <= 0 or len(scores) < window:
        raise ValueError(f"need at least {window} evaluations")
    return sum(scores[-window:]) / window


def target_from_b0(
    start_score: float, b0_final_score: float, fraction: float, min_gain: float
) -> float:
    """Pre-registered target: ``start + fraction * (B0 final - start)``.

    Raises ``ValueError`` when B0's gain is below ``min_gain``; the protocol
    then calls the task uninformative instead of setting a target.
    """

    gain = b0_final_score - start_score
    if gain < min_gain:
        raise ValueError(f"B0 gain {gain:.4f} is below the minimum {min_gain:.4f}")
    return start_score + fraction * gain


@dataclass(frozen=True)
class EvalPoint:
    """One held-out evaluation of a run."""

    step: int
    clock_s: float
    score: float


def sustained_time_to_target(
    evals: Sequence[EvalPoint], target: float, consecutive: int
) -> EvalPoint | None:
    """First evaluation that starts ``consecutive`` evaluations at or above target.

    ``None`` means the run did not reach the target (censored), including a
    crossing too close to the end of the run to be confirmed.
    """

    if consecutive <= 0:
        raise ValueError("consecutive must be positive")
    ordered = sorted(evals, key=lambda point: point.step)
    run = 0
    for index, point in enumerate(ordered):
        run = run + 1 if point.score >= target else 0
        if run == consecutive:
            return ordered[index - consecutive + 1]
    return None


@dataclass(frozen=True)
class ArmPilotResult:
    """Pilot summary of one RL-Kernel arm relative to B0 (same seed)."""

    arm: str
    within_margin: bool
    steps_ratio: float | None  # arm steps-to-target / B0; None if either is censored
    time_ratio: float | None  # arm time-to-target / B0; None if either is censored


def classify_pilot_outcome(
    results: Sequence[ArmPilotResult], faster_time_ratio: float, fewer_steps_ratio: float
) -> tuple[str, list[str]]:
    """Map pilot results onto the decision table; returns (outcome id, arms)."""

    def faster(result: ArmPilotResult) -> bool:
        return result.time_ratio is not None and result.time_ratio <= faster_time_ratio

    def fewer(result: ArmPilotResult) -> bool:
        return result.steps_ratio is not None and result.steps_ratio <= fewer_steps_ratio

    by_arm = {result.arm: result for result in results}
    strict = by_arm.get("B1")
    relaxed = by_arm.get("B2")
    if (
        strict is not None
        and relaxed is not None
        and fewer(strict)
        and not faster(strict)
        and relaxed.within_margin
        and faster(relaxed)
    ):
        return "confirm_relaxed_first", ["B2"]
    winners = [r.arm for r in results if r.within_margin and faster(r)]
    if winners:
        return "confirm_arm", winners
    step_winners = [r.arm for r in results if r.within_margin and fewer(r)]
    if step_winners:
        return "optimize_strict_first", step_winners
    return "no_gain", []


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PROTOCOL_PATH)
    args = parser.parse_args(argv)
    try:
        protocol = load_protocol(args.path)
    except ProtocolError as exc:
        print(exc)
        return 1
    ratios = protocol["prototype_cost"]["strict_vs_fused_native"]
    print(f"OK {protocol['schema_version']} {protocol['protocol_version']}")
    for key, ratio in ratios.items():
        if key.endswith("step_time"):
            print(f"break-even step saving ({key} {ratio}): {break_even_step_fraction(ratio):.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
