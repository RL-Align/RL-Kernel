# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run plan of the full comparison (RFC #872, task 20): arms, seeds, pairs, time limits, budget.

The full comparison (protocol phases ``full_async`` and ``full_sync_control``) runs the arms the
pilots selected plus B0+ (correction baseline) and B0 (native), with a native run for every
seed. This module turns the protocol, the selected arms and measured H100 timings into:

- the **selection**: the arm list, taken from the task 19 pilot summary
  (``pilot_summary.json``: ``decision.next_runs``) or given explicitly with a reason; never
  hard-coded. A provisional pilot decision is refused unless accepted with a reason. If B2 is
  selected, the task 14 preset is pinned from pilot b's ``preset_selection.json`` (name,
  version, sha256, groups); every B2 run must reproduce it. The **frozen targets** (protocol
  ``targets.freeze_after: pilot_a_b0``) are pinned too: from the protocol's
  ``targets.frozen_targets`` or, while that is still empty, computed from the pilot a B0
  ``run_record.json`` with the report's own rule; full-comparison seeds never recompute them;
- the **matrix**: one cell per (phase, arm, seed), run id ``<phase>-<arm>-s<seed>``
  (``B0+`` is written ``B0plus`` in ids and paths). In each phase and seed, B0 runs first (the
  pair reference); the other arms follow in an order rotated by seed, so no arm is always
  last in an allocation;
- the **budget**: per-arm time limits and expected minutes from measured runs (a B0 record of
  the same mode; arm/B0 step-time ratios measured on paired records where they exist), the
  evaluation time per checkpoint, a split into fixed-length allocations that follows the
  queue's own rule (a run starts only if its limit fits in the time left), and GPU-hours.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.full_plan budget \\
        (--pilot-summary pilot_summary.json | --arms B1[,B2] --arms-reason TEXT) \\
        [--target-record PILOT_A_B0_RECORD] --b0-async RECORD --b0-sync RECORD \\
        [--ratio-record B1=RECORD ...] [--json out.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import report
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)
from rl_engine.integrations.orchestrators.areal.experiments.protocol import SELECTED

PLAN_SCHEMA = "rlkernel.areal.outcome.full_plan.v1"
ASYNC_PHASE = "full_async"
SYNC_PHASE = "full_sync_control"
PHASES = (ASYNC_PHASE, SYNC_PHASE)
NATIVE = "B0"
CORRECTION = "B0+"
PRESET_ARM = "B2"
ARM_TOKEN = {"B0+": "B0plus"}
# Pilot-summary outcomes that lead to the full comparison (pilot_summary.next_runs).
FULL_OUTCOMES = ("confirm_arm", "confirm_relaxed_first")
AFTER_TASK22_OUTCOME = "optimize_strict_first"

# --------------------------------------------------------------------------- selection


def _sha256_json(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Selection:
    """The arms the full comparison confirms, and where that choice came from."""

    arms: tuple[str, ...]
    source: str  # pilot_summary | explicit
    outcome: str | None = None
    summary_sha256: str | None = None
    provisional: tuple[str, ...] = ()
    accepted_provisional: str | None = None
    reason: str | None = None
    preset_pin: Mapping[str, Any] | None = None
    # {"values": {bench: target}, "source": "protocol" | "pilot_a_b0", ...}
    frozen_targets: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["arms"] = list(self.arms)
        payload["provisional"] = list(self.provisional)
        payload["preset_pin"] = None if self.preset_pin is None else dict(self.preset_pin)
        payload["frozen_targets"] = (
            None if self.frozen_targets is None else json.loads(json.dumps(self.frozen_targets))
        )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Selection:
        return cls(
            arms=tuple(payload["arms"]),
            source=str(payload["source"]),
            outcome=payload.get("outcome"),
            summary_sha256=payload.get("summary_sha256"),
            provisional=tuple(payload.get("provisional") or ()),
            accepted_provisional=payload.get("accepted_provisional"),
            reason=payload.get("reason"),
            preset_pin=payload.get("preset_pin"),
            frozen_targets=payload.get("frozen_targets"),
        )


class SelectionError(ValueError):
    """The pilot summary does not (yet) select arms for the full comparison."""


def selection_from_summary(
    summary: Mapping[str, Any],
    *,
    accept_provisional: str | None = None,
    after_task22: bool = False,
) -> Selection:
    """Arms from ``pilot_summary.json`` (task 19): ``decision.next_runs.arms`` minus B0/B0+."""

    decision = summary.get("decision") or {}
    outcome = decision.get("outcome")
    nxt = decision.get("next_runs") or {}
    if outcome == AFTER_TASK22_OUTCOME:
        if not after_task22:
            raise SelectionError(
                f"pilot outcome {outcome}: task 22 comes first; pass after_task22 once the "
                "strict-path speed-ups are in the tree"
            )
    elif outcome not in FULL_OUTCOMES or nxt.get("phase") != ASYNC_PHASE:
        raise SelectionError(
            f"pilot outcome {outcome!r} (next phase {nxt.get('phase')!r}) does not lead to the "
            f"full comparison; expected one of {FULL_OUTCOMES} with next phase {ASYNC_PHASE}"
        )
    arms = tuple(a for a in nxt.get("arms") or () if a not in (NATIVE, CORRECTION))
    if not arms:
        raise SelectionError("pilot summary selects no RL-Kernel arm")
    provisional = tuple(decision.get("provisional") or ())
    if provisional and not accept_provisional:
        raise SelectionError(
            "pilot decision is provisional: "
            + "; ".join(provisional)
            + " (accept it only with a recorded reason)"
        )
    return Selection(
        arms=arms,
        source="pilot_summary",
        outcome=outcome,
        summary_sha256=_sha256_json(summary),
        provisional=provisional,
        accepted_provisional=accept_provisional if provisional else None,
    )


def explicit_selection(arms: Sequence[str], reason: str) -> Selection:
    if not reason:
        raise SelectionError("an explicit arm list needs a reason (who decided, where)")
    picked = tuple(a for a in arms if a not in (NATIVE, CORRECTION))
    if not picked:
        raise SelectionError("no RL-Kernel arm given")
    return Selection(arms=picked, source="explicit", reason=reason)


PIN_KEYS = ("name", "version", "sha256")


def preset_pin_from(selection_file: Mapping[str, Any]) -> dict[str, Any]:
    """The identity of B2's preset from a run's ``preset_selection.json`` (task 19)."""

    preset = selection_file.get("preset") or {}
    missing = [key for key in PIN_KEYS if not preset.get(key)]
    if missing:
        raise SelectionError(f"preset_selection.json has no preset {missing}")
    return {
        **{key: preset[key] for key in PIN_KEYS},
        "groups": dict(selection_file.get("groups") or {}),
        "rl_kernel_groups": list(selection_file.get("rl_kernel_groups") or []),
        "native_groups": list(selection_file.get("native_groups") or []),
    }


def preset_differences(pin: Mapping[str, Any], selection_file: Mapping[str, Any]) -> list[str]:
    """Where a run's ``preset_selection.json`` differs from the pin (empty = same preset)."""

    try:
        got = preset_pin_from(selection_file)
    except SelectionError as exc:
        return [str(exc)]
    return [
        f"{key}: pinned {pin.get(key)!r}, run {got.get(key)!r}"
        for key in (*PIN_KEYS, "groups")
        if pin.get(key) != got.get(key)
    ]


def with_preset_pin(selection: Selection, pin: Mapping[str, Any] | None) -> Selection:
    return Selection(**{**selection.__dict__, "preset_pin": None if pin is None else dict(pin)})


# --------------------------------------------------------------------------- frozen targets

TARGET_PHASE = "pilot_a"  # protocol targets.freeze_after: pilot_a_b0


def targets_from_record(record: Mapping[str, Any], view: ProtocolView) -> dict[str, Any]:
    """Targets from the pilot a B0 record, by the report's rule (``report.resolve_targets``)."""

    if record.get("arm") != view.baseline_arm or record.get("phase") != TARGET_PHASE:
        raise SelectionError(
            f"target record is {record.get('phase')}/{record.get('arm')}, not "
            f"{TARGET_PHASE}/{view.baseline_arm} (protocol freeze_after)"
        )
    # the record's own targets: the protocol's frozen ones (if any) are compared, not used
    data = {**view.data, "targets": {**view.data["targets"], "frozen_targets": {}}}
    own = ProtocolView(data, view.source)
    summary = report.summarize_run(record, own, {})
    values, notes = report.resolve_targets(own, [summary])
    missing = [b for b in view.scored_benchmarks if values.get(b) is None]
    if missing:
        raise SelectionError(
            "no target from the pilot a B0 record for "
            + ", ".join(f"{b} ({notes.get(b)})" for b in missing)
        )
    return {
        "values": {b: float(v) for b, v in values.items() if v is not None},
        "source": "pilot_a_b0",
        "run_id": record.get("run_id"),
        "record_sha256": _sha256_json(record),
        "notes": notes,
    }


def frozen_targets(
    view: ProtocolView, record: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """The protocol's frozen targets if complete, else from the pilot a B0 record, else None.

    If both exist they must agree: the protocol file is the place the targets are frozen.
    """

    from_record = None if record is None else targets_from_record(record, view)
    protocol = {b: float(v) for b, v in view.frozen_targets.items()}
    if all(b in protocol for b in view.scored_benchmarks):
        if from_record is not None:
            differ = {
                b: (protocol[b], from_record["values"][b])
                for b in view.scored_benchmarks
                if abs(protocol[b] - from_record["values"][b]) > 1e-9
            }
            if differ:
                raise SelectionError(
                    f"protocol frozen_targets differ from the pilot a B0 record: {differ}"
                )
        return {"values": protocol, "source": "protocol"}
    return from_record


def with_targets(selection: Selection, targets: Mapping[str, Any] | None) -> Selection:
    return Selection(
        **{**selection.__dict__, "frozen_targets": None if targets is None else dict(targets)}
    )


def pin_problems(selection: Selection | None, view: ProtocolView) -> list[str]:
    """Why the comparison may not start yet (empty = arms, B2's preset and targets pinned)."""

    if selection is None:
        return ["arm list not pinned (no selection: run `init` with the pilot summary)"]
    problems: list[str] = []
    arms = view.data["arms"]
    for arm in selection.arms:
        if arm not in arms:
            problems.append(f"selected arm {arm} is not a protocol arm")
        elif arms[arm].get("role") != "candidate":
            problems.append(f"selected arm {arm} has role {arms[arm].get('role')}, not candidate")
    if PRESET_ARM in selection.arms:
        wanted = arms.get(PRESET_ARM, {}).get("preset")
        pin = selection.preset_pin
        if not pin:
            problems.append(
                f"{PRESET_ARM} selected but its preset ({wanted}, task 14) is not pinned"
            )
        elif pin.get("name") != wanted:
            problems.append(f"pinned preset {pin.get('name')} is not the protocol's {wanted}")
    if selection.provisional and not selection.accepted_provisional:
        problems.append("pilot decision provisional and not accepted")
    values = (selection.frozen_targets or {}).get("values") or {}
    missing = [b for b in view.scored_benchmarks if b not in values]
    if missing:
        problems.append(
            "targets not frozen for "
            + ", ".join(missing)
            + " (protocol targets.frozen_targets, or the pilot a B0 record as --target-record)"
        )
    protocol = view.frozen_targets
    changed = {
        b: (values.get(b), v)
        for b, v in protocol.items()
        if b in values and float(v) != float(values[b])
    }
    if changed:
        problems.append(f"pinned targets differ from the protocol's frozen_targets: {changed}")
    return problems


# --------------------------------------------------------------------------- matrix


def arm_token(arm: str) -> str:
    return ARM_TOKEN.get(arm, arm)


def run_id(phase: str, arm: str, seed: int, attempt: int = 1) -> str:
    base = f"{phase}-{arm_token(arm)}-s{seed}"
    return base if attempt == 1 else f"{base}-a{attempt}"


@dataclass(frozen=True)
class Cell:
    """One (phase, arm, seed) of the comparison; attempts are tracked by the queue."""

    phase: str
    arm: str
    seed: int
    mode: str
    steps: int
    order: int
    time_limit_min: int = 0
    expected_min: float = 0.0
    eval_expected_min: float = 0.0

    @property
    def cell_id(self) -> str:
        return run_id(self.phase, self.arm, self.seed)

    @property
    def native_cell_id(self) -> str:
        return run_id(self.phase, NATIVE, self.seed)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "cell_id": self.cell_id,
            "native_cell_id": self.native_cell_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Cell:
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in payload.items() if k in names})


def phase_arms(view: ProtocolView, phase: str, selected: Sequence[str]) -> list[str]:
    arms: list[str] = []
    for arm in view.phase(phase)["arms"]:
        for name in selected if arm == SELECTED else [arm]:
            if name not in arms:
                arms.append(name)
    if NATIVE not in arms:
        raise ValueError(f"phase {phase} has no native arm: every seed needs one")
    return arms


def build_matrix(view: ProtocolView, selected: Sequence[str]) -> list[Cell]:
    """Cells in queue order: per phase (async first), per seed: B0, then the rotated others."""

    cells: list[Cell] = []
    for phase in PHASES:
        spec = view.phase(phase)
        arms = phase_arms(view, phase, selected)
        others = [a for a in arms if a != NATIVE]
        for index, seed in enumerate(spec["seeds"]):
            shift = index % len(others) if others else 0
            ordered = [NATIVE, *others[shift:], *others[:shift]]
            for arm in ordered:
                cells.append(
                    Cell(
                        phase=phase,
                        arm=arm,
                        seed=int(seed),
                        mode=str(spec["rollout_mode"]),
                        steps=int(spec["steps"]),
                        order=len(cells),
                    )
                )
    return cells


def pairs(cells: Sequence[Cell]) -> list[dict[str, Any]]:
    """Every non-native cell with the native cell of its phase and seed."""

    ids = {c.cell_id for c in cells}
    out = []
    for cell in cells:
        if cell.arm == NATIVE:
            continue
        if cell.native_cell_id not in ids:
            raise ValueError(f"{cell.cell_id} has no native run for seed {cell.seed}")
        out.append(
            {
                "cell": cell.cell_id,
                "native": cell.native_cell_id,
                "seed": cell.seed,
                "phase": cell.phase,
                "arm": cell.arm,
            }
        )
    return out


# --------------------------------------------------------------------------- budget

# Evaluation of one checkpoint (3 benchmarks, 8 GPUs), from task 17 on H100 (2026-12-04):
# async 94 min for 31 models, sync 53 min for 16 models (t17.log, EA / ES).
EVAL_MIN_PER_CHECKPOINT = {"async": 94 / 31, "sync": 53 / 16}
RUN_OVERHEAD_MIN = 3.0  # fresh Ray, probe, driver start, final capture (t17.log: 305 vs 303 min)
RATIO_HEADROOM = 1.15  # limit ratio = expected ratio x this (t18: 1.40 measured -> 1.6)
MINUTES_HEADROOM = 1.15  # on top, as t18_project.from_b0
FIT_MARGIN_MIN = 15  # the queue starts a run only with limit + this left
EVAL_FIT_FACTOR = 1.2
ALLOCATION_MIN = 24 * 60
SETUP_MIN = 15  # build check, pins, Ray clean-up per allocation
FIRST_SETUP_EXTRA_MIN = 40  # one smoke per arm in the first allocation
GPUS = 8
# Step-time ratios vs B0 that are not measured yet; replaced by a measured ratio when a paired
# record is given. B0+ adds the decoupled loss on a recomputed proximal logp the arms compute
# anyway (actor.recompute_logprob: true); B2 is bounded by strict until pilot b measures it.
ASSUMED_RATIOS = {
    NATIVE: (1.0, "reference"),
    CORRECTION: (
        1.05,
        "assumed: decoupled loss on the recomputed logp, no extra forward",
    ),
    "B1": (1.40, "T18 attempt 1, updates 2-28, B1/B0 (pilot a)"),
    "B2": (1.40, "assumed: bounded by strict (B1) until pilot b measures B2"),
}


@dataclass(frozen=True)
class Timing:
    """A B0 run of one mode, reduced to what a projection needs."""

    mode: str
    steps: int
    startup_s: float
    steady_s: float  # mean per-update time, first update skipped, eval/save excluded
    save_s_per_update: float
    elapsed_min: float | None
    source: str

    def minutes(self, steps: int, ratio: float) -> float:
        seconds = self.startup_s + steps * (self.steady_s * ratio + self.save_s_per_update)
        return seconds / 60


def timing_from_record(record: Mapping[str, Any], source: str = "") -> Timing:
    steps = list(record.get("steps") or [])
    if len(steps) < 2:
        raise ValueError(f"{source or record.get('run_id')}: needs at least 2 updates")
    steady = [float(s["duration_s"]) - float(s.get("excluded_s") or 0.0) for s in steps[1:]]
    saves = sum(float((s.get("timeperf") or {}).get("save") or 0.0) for s in steps)
    elapsed = record.get("elapsed_s")
    return Timing(
        mode=str(record.get("mode")),
        steps=len(steps),
        startup_s=float(record.get("startup_s") or 0.0),
        steady_s=statistics.fmean(steady),
        save_s_per_update=saves / len(steps),
        elapsed_min=None if elapsed is None else float(elapsed) / 60,
        source=source or str(record.get("run_id")),
    )


def step_ratio(
    native: Mapping[str, Any], arm: Mapping[str, Any], skip: int = 1
) -> tuple[float, int]:
    """Mean arm/native per-update time over the updates both have (first ``skip`` dropped)."""

    a = [float(s["duration_s"]) for s in arm.get("steps") or []]
    b = [float(s["duration_s"]) for s in native.get("steps") or []]
    n = min(len(a), len(b))
    if n <= skip:
        raise ValueError("too few common updates for a ratio")
    return statistics.fmean(a[skip:n]) / statistics.fmean(b[skip:n]), n - skip


@dataclass(frozen=True)
class ArmCost:
    arm: str
    expected_ratio: float
    limit_ratio: float
    basis: str


def arm_costs(
    arms: Sequence[str], measured: Mapping[str, tuple[float, str]] | None = None
) -> dict[str, ArmCost]:
    measured = dict(measured or {})
    out = {}
    for arm in arms:
        ratio, basis = measured.get(arm) or ASSUMED_RATIOS.get(arm, (1.40, "assumed: as strict"))
        out[arm] = ArmCost(arm, round(ratio, 3), round(ratio * RATIO_HEADROOM, 3), basis)
    return out


def checkpoints(steps: int, cadence: int) -> int:
    """HF checkpoints a run evaluates (updates-0 results are copied from the base model)."""

    return steps // cadence


def cost_cells(
    cells: Sequence[Cell],
    timings: Mapping[str, Timing],
    costs: Mapping[str, ArmCost],
    cadence: int,
) -> list[Cell]:
    """The cells with their time limit, expected minutes and expected evaluation minutes."""

    out = []
    for cell in cells:
        timing = timings[cell.mode]
        cost = costs[cell.arm]
        expected = timing.minutes(cell.steps, cost.expected_ratio) + RUN_OVERHEAD_MIN
        limit = math.ceil(timing.minutes(cell.steps, cost.limit_ratio) * MINUTES_HEADROOM)
        evals = checkpoints(cell.steps, cadence) * EVAL_MIN_PER_CHECKPOINT[cell.mode]
        out.append(
            Cell(
                **{
                    **cell.__dict__,
                    "time_limit_min": limit,
                    "expected_min": round(expected, 1),
                    "eval_expected_min": round(evals, 1),
                }
            )
        )
    return out


@dataclass
class Allocation:
    index: int
    items: list[dict[str, Any]] = field(default_factory=list)
    used_min: float = 0.0


def split_allocations(
    cells: Sequence[Cell],
    *,
    allocation_min: int = ALLOCATION_MIN,
    setup_min: int = SETUP_MIN,
    first_setup_extra_min: int = FIRST_SETUP_EXTRA_MIN,
) -> list[Allocation]:
    """Simulate the queue: per (phase, seed) its training runs, then their evaluations.

    A training run starts only if ``limit + FIT_MARGIN_MIN`` fits in the time left and then
    takes its expected minutes; an evaluation needs ``EVAL_FIT_FACTOR`` x its expected minutes.
    An item that does not fit opens the next allocation (the queue stops; nothing is cut short).
    """

    items: list[dict[str, Any]] = []
    group: list[Cell] = []

    def flush() -> None:
        for c in group:
            items.append(
                {
                    "kind": "train",
                    "id": c.cell_id,
                    "need": c.time_limit_min + FIT_MARGIN_MIN,
                    "takes": c.expected_min,
                }
            )
        for c in group:
            items.append(
                {
                    "kind": "eval",
                    "id": c.cell_id,
                    "need": c.eval_expected_min * EVAL_FIT_FACTOR,
                    "takes": c.eval_expected_min,
                }
            )
        group.clear()

    for cell in cells:
        if group and (group[0].phase, group[0].seed) != (cell.phase, cell.seed):
            flush()
        group.append(cell)
    flush()

    allocations = [Allocation(0, used_min=setup_min + first_setup_extra_min)]
    for item in items:
        current = allocations[-1]
        if allocation_min - current.used_min < item["need"]:
            current = Allocation(len(allocations), used_min=setup_min)
            allocations.append(current)
            if allocation_min - current.used_min < item["need"]:
                raise ValueError(
                    f"{item['kind']} {item['id']} needs {item['need']:.0f} min, more "
                    f"than one allocation of {allocation_min} min"
                )
        current.items.append(item)
        current.used_min += item["takes"]
    return allocations


def budget(
    view: ProtocolView,
    selection: Selection,
    timings: Mapping[str, Timing],
    measured: Mapping[str, tuple[float, str]] | None = None,
    *,
    allocation_min: int = ALLOCATION_MIN,
) -> dict[str, Any]:
    cells = build_matrix(view, selection.arms)
    costs = arm_costs(sorted({c.arm for c in cells}), measured)
    cells = cost_cells(cells, timings, costs, view.cadence)
    allocations = split_allocations(cells, allocation_min=allocation_min)
    train = sum(c.expected_min for c in cells)
    evals = sum(c.eval_expected_min for c in cells)
    setup = sum(SETUP_MIN for _ in allocations) + FIRST_SETUP_EXTRA_MIN
    expected_total = train + evals + setup
    reserve = max(c.time_limit_min for c in cells)
    return {
        "schema": PLAN_SCHEMA + ".budget",
        "protocol": view.label,
        "selection": selection.to_dict(),
        "timings": {mode: asdict(t) for mode, t in timings.items()},
        "arm_costs": {arm: asdict(c) for arm, c in costs.items()},
        "cells": [c.to_dict() for c in cells],
        "runs": {phase: sum(1 for c in cells if c.phase == phase) for phase in PHASES},
        "allocations": [
            {
                "index": a.index,
                "used_min": round(a.used_min, 1),
                "items": [f"{i['kind']} {i['id']}" for i in a.items],
            }
            for a in allocations
        ],
        "allocation_min": allocation_min,
        "totals": {
            "train_expected_h": round(train / 60, 1),
            "eval_expected_h": round(evals / 60, 1),
            "setup_h": round(setup / 60, 1),
            "expected_h": round(expected_total / 60, 1),
            "expected_gpu_h": round(expected_total / 60 * GPUS, 0),
            "limits_h": round(sum(c.time_limit_min for c in cells) / 60, 1),
            "allocations": len(allocations),
            "allocated_gpu_h": len(allocations) * allocation_min / 60 * GPUS,
            "rerun_reserve_min": reserve,
        },
    }


def budget_lines(result: Mapping[str, Any]) -> list[str]:
    lines = ["| run | limit min | expected min | eval min |", "|---|---:|---:|---:|"]
    for c in result["cells"]:
        lines.append(
            f"| {c['cell_id']} | {c['time_limit_min']} | {c['expected_min']:.0f} | "
            f"{c['eval_expected_min']:.0f} |"
        )
    t = result["totals"]
    lines += [
        "",
        f"allocations of {result['allocation_min'] // 60} h: {t['allocations']} "
        f"({t['allocated_gpu_h']:.0f} GPU-h allocated); expected {t['expected_h']} h "
        f"= {t['expected_gpu_h']:.0f} GPU-h (training {t['train_expected_h']} h, evaluation "
        f"{t['eval_expected_h']} h, setup {t['setup_h']} h); sum of limits {t['limits_h']} h; "
        f"rerun reserve {t['rerun_reserve_min']} min",
    ]
    for a in result["allocations"]:
        lines.append(
            f"- allocation {a['index'] + 1} ({a['used_min'] / 60:.1f} h): " + ", ".join(a["items"])
        )
    return lines


def _load(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _kv_path(raw: str) -> tuple[str, Path]:
    arm, sep, path = raw.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected ARM=RECORD, got {raw!r}")
    return arm, Path(path)


def add_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pilot-summary", type=Path, help="task 19 pilot_summary.json")
    parser.add_argument("--arms", help="explicit arm list, e.g. B1,B2 (needs --arms-reason)")
    parser.add_argument("--arms-reason", default="")
    parser.add_argument("--accept-provisional", help="reason to accept a provisional decision")
    parser.add_argument(
        "--after-task22",
        action="store_true",
        help="outcome optimize_strict_first, with task 22 in the tree",
    )
    parser.add_argument(
        "--preset-selection",
        type=Path,
        help="pilot b's preset_selection.json: pins B2's preset",
    )
    parser.add_argument(
        "--target-record",
        type=Path,
        help="pilot a B0 run_record.json: frozen targets while the protocol has none",
    )


def selection_from_args(args: argparse.Namespace, view: ProtocolView | None = None) -> Selection:
    if args.pilot_summary is not None:
        selection = selection_from_summary(
            _load(args.pilot_summary),
            accept_provisional=args.accept_provisional,
            after_task22=args.after_task22,
        )
    elif args.arms:
        selection = explicit_selection(args.arms.split(","), args.arms_reason)
    else:
        raise SelectionError("give --pilot-summary or --arms")
    if args.preset_selection is not None:
        selection = with_preset_pin(selection, preset_pin_from(_load(args.preset_selection)))
    if view is not None:
        record = None if args.target_record is None else _load(args.target_record)
        selection = with_targets(selection, frozen_targets(view, record))
    return selection


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("budget", help="time limits, allocation split and GPU-hours")
    add_selection_args(b)
    b.add_argument("--protocol", type=Path)
    b.add_argument("--b0-async", type=Path, required=True, help="B0 async run_record.json")
    b.add_argument("--b0-sync", type=Path, required=True, help="B0 sync run_record.json")
    b.add_argument(
        "--ratio-record",
        type=_kv_path,
        action="append",
        default=[],
        help="ARM=run_record.json paired with --b0-async (same seed and phase)",
    )
    b.add_argument("--allocation-hours", type=int, default=24)
    b.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    view = load_view(args.protocol)
    try:
        selection = selection_from_args(args, view)
    except SelectionError as exc:
        raise SystemExit(f"[full_plan] {exc}") from None
    b0_async = _load(args.b0_async)
    timings = {
        "async": timing_from_record(b0_async, args.b0_async.parent.name),
        "sync": timing_from_record(_load(args.b0_sync), args.b0_sync.parent.name),
    }
    measured = {}
    for arm, path in args.ratio_record:
        ratio, n = step_ratio(b0_async, _load(path))
        measured[arm] = (
            ratio,
            f"measured: {path.parent.name} vs {args.b0_async.parent.name}, " f"{n} common updates",
        )
    result = budget(view, selection, timings, measured, allocation_min=args.allocation_hours * 60)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("\n".join(budget_lines(result)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ASYNC_PHASE",
    "ArmCost",
    "Cell",
    "NATIVE",
    "PHASES",
    "Selection",
    "SelectionError",
    "SYNC_PHASE",
    "Timing",
    "arm_costs",
    "budget",
    "build_matrix",
    "cost_cells",
    "explicit_selection",
    "pairs",
    "pin_problems",
    "preset_differences",
    "preset_pin_from",
    "run_id",
    "selection_from_summary",
    "split_allocations",
    "step_ratio",
    "timing_from_record",
]
