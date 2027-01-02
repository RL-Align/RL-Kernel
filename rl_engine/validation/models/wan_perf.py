# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Paired Wan measurements for one fixture and profile at a time."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite

from rl_engine.validation.models.native_reference import measure_steps


@dataclass(frozen=True)
class Arm:
    """Bind fresh callbacks on the current GPU. Do not warm up before returning.

    Hash the weights, starting adapter, prompts, noise and step selection together.
    The training callback includes both CFG branches and backward. Keep optimizer
    state separate so timing optimizer steps cannot change the measured inputs.
    """

    inputs_sha256: str
    compile_mode: str
    first_request: Callable[[], None]
    denoise: Callable[[], None]
    train: Callable[[], None]
    optimizer: Callable[[], None]


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value


def compare(fixture: str, profile: str, mode: str, arms: Mapping[str, Arm]) -> dict:
    """Return one JSON record. Call separately for eager and compiled runs.

    All arms share a device and timing protocol. A request is the first call
    on a fresh binding, not a cold process or an empty compiler cache.
    """
    if not fixture or not profile or mode not in ("eager", "compile"):
        raise ValueError("Missing fixture, profile or compile mode")
    if set(arms) != {"native", "aligned", "strict"}:
        raise ValueError("Expected native, aligned and strict arms")
    digest = _digest(arms["native"].inputs_sha256)
    if any(a.inputs_sha256 != digest or a.compile_mode != mode for a in arms.values()):
        raise ValueError("Unmatched inputs or compile modes")

    results = {}
    for field in ("first_request", "denoise", "train", "optimizer"):
        steps = {name: getattr(arm, field) for name, arm in arms.items()}
        options = dict(warmup=0, repeats=1, rounds=1) if field == "first_request" else {}
        stats = measure_steps(steps, **options)
        times = stats["median_ms"]
        if any(not isfinite(t) or t <= 0 for samples in stats["step_ms"].values() for t in samples):
            raise ValueError("Invalid elapsed time")
        stats["ratio_to_native"] = {name: t / times["native"] for name, t in times.items()}
        peaks = stats["peak_allocated_bytes"]
        if peaks["native"] > 0:
            stats["peak_ratio_to_native"] = {name: p / peaks["native"] for name, p in peaks.items()}
        extra = stats["peak_extra_bytes"]
        if extra["native"] > 0:
            stats["peak_extra_ratio_to_native"] = {
                name: value / extra["native"] for name, value in extra.items()
            }
        results[field] = stats
    return dict(
        fixture=fixture,
        profile=profile,
        compile_mode=mode,
        inputs_sha256=digest,
        order=list(arms),
        measurements=results,
    )


def paired_report(seeds, updates: int, run: Callable, *, row22: bool = False) -> dict:
    """Run the predeclared sign-off plan. Keep every observation, including regressions.

    run(arm, seed, updates) returns the actual seed, initial input digest and
    per-update measurements. The digest covers the same inputs as Arm.
    """
    seeds = tuple(seeds)
    if (
        not seeds
        or any(type(s) is not int for s in seeds)
        or len(set(seeds)) != len(seeds)
        or type(updates) is not int
        or updates < 1
    ):
        raise ValueError("Expected distinct integer seeds and a positive update count")
    if row22 and (len(seeds) != 3 or updates <= 3):
        raise ValueError("Expected three distinct integer seeds and more than three updates")

    results = []
    for index, seed in enumerate(seeds):
        pair = {}
        digest = None
        for arm in ("native", "strict") if index % 2 == 0 else ("strict", "native"):
            result = run(arm, seed, updates)
            current = _digest(result["inputs_sha256"])
            if digest is not None and current != digest:
                raise ValueError("Mismatched initial inputs")
            digest = current
            records = result["updates"]
            if type(result["seed"]) is not int or result["seed"] != seed or len(records) != updates:
                raise ValueError("Seed or update count differs from the plan")
            pair[arm] = []
            for step, row in enumerate(records):
                if type(row["step"]) is not int or row["step"] != step:
                    raise ValueError("Missing or reordered update")
                fields = ("reward", "rollout_corr/logprob_abs_diff_max", "seconds")
                values = {k: row[k] for k in fields}
                if (
                    any(type(x) not in (int, float) or not isfinite(x) for x in values.values())
                    or values["rollout_corr/logprob_abs_diff_max"] < 0
                    or values["seconds"] <= 0
                ):
                    raise ValueError("Invalid reward, replay error or time")
                pair[arm].append(dict(step=step, **values))
        results.append(dict(seed=seed, inputs_sha256=digest, observations=pair))
    return dict(seeds=list(seeds), updates=updates, results=results)


def compare_modes(fixture: str, profile: str, build: Callable) -> dict:
    """Build fresh arms for each mode and never pool their timings."""
    reports = {}
    for mode in ("eager", "compile"):
        reports[mode] = compare(fixture, profile, mode, build(mode))
    if reports["eager"]["inputs_sha256"] != reports["compile"]["inputs_sha256"]:
        raise ValueError("Inputs changed between modes")
    return reports
