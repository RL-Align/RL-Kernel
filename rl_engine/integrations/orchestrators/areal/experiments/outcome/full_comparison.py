# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Full comparison (RFC #872, task 20): a resumable multi-seed, multi-arm queue over ``run_arm``.

The plan (``full_plan``: selected arms + B0+ + B0, seeds 1-3 async, a shorter sync control) is
pinned once in ``<root>/queue/plan.json``; ``<root>/queue/state.json`` records every attempt.
One cell = (phase, arm, seed); every non-native cell is paired with the B0 cell of its phase and
seed. A cell is launched like a pilot-a arm (task 18, ``pilot_a``): a matched-controls preflight
against its seed's B0 (the B0 run once it has completed, B0's dry-run plan before), ``run_arm``,
then the consistency gate and the matched check of the launched run. Differences an arm needs by
construction (B2's preset export) are named in the plan and listed apart, never dropped.

After every run the queue classifies it and applies the protocol's rerun policy (one rerun per
failed run with the same seed; both runs reported):

- ``done`` (completed, gate not failed, matched, check TRUSTED if present): evaluate it;
- ``failed`` (crash, non-zero exit, missing updates): one rerun (``counts_as: rerun``); a second
  failure leaves the cell ``exhausted`` (kept and reported);
- ``cancelled`` (stopped by hand or by scheduling): a new attempt that does not use the rerun;
- ``timeout`` (stopped at its limit or projection), ``gate_failed`` (strict mismatch),
  ``not_matched``, ``not_trusted``: ``needs_owner``, the queue stops until ``requeue`` or
  ``retain`` (with a reason).

A cell reports its ``done`` attempt, or its last one if the owner retained the cell; until then its
``primary`` is null. A seed whose B0 failed twice waits for the owner too: its arms have no pair.

``start`` keeps the order of ``next`` when it is called directly: it refuses while another cell is
running or waits for its owner, and refuses an arm before its seed's B0 is done or retained.
``--force --reason`` overrides that and is recorded. ``finish-eval`` adds the evaluation scores to
``run_record.json``, which was captured when the training ended.

Nothing is deleted: every attempt keeps its run directory and is listed in ``comparison.json``,
the file task 21 reads. Run directories: ``<root>/runs/<run id>/`` (``run_arm``'s layout plus
``manifest.json``).

    python -m ...outcome.full_comparison init --root R \\
        (--pilot-summary S | --arms B1 --arms-reason T) [--preset-selection P] \\
        --b0-async REC --b0-sync REC [--ratio-record B1=REC]
    python -m ...outcome.full_comparison gate --root R           # exit 3 until arms/preset pinned
    python -m ...outcome.full_comparison next --root R [--shell] # the next work item
    python -m ...outcome.full_comparison start --root R --cell ID
    python -m ...outcome.full_comparison launch --root R --run-id ID [--reference-tree T] \\
        -- <run_arm args>
    python -m ...outcome.full_comparison finish --root R --run-id ID
    python -m ...outcome.full_comparison finish-eval --root R --run-id ID
    python -m ...outcome.full_comparison requeue|retain --root R --cell ID --reason TEXT \\
        [--limit-min N]
    python -m ...outcome.full_comparison status|check --root R
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    capture,
    full_plan,
    matching,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.full_plan import (
    NATIVE,
    PRESET_ARM,
    Cell,
    Selection,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)
from rl_engine.integrations.orchestrators.areal.experiments.protocol import DEFAULT_PROTOCOL_PATH

STATE_SCHEMA = "rlkernel.areal.outcome.full_queue.v1"
MANIFEST_SCHEMA = "rlkernel.areal.outcome.full_run_manifest.v1"
COMPARISON_SCHEMA = "rlkernel.areal.outcome.full_comparison.v1"
QUEUE = "queue"
RUNS = "runs"
EXIT_NOT_PINNED = 3
EXIT_BLOCKED = 4
EXIT_NOT_MATCHED = 2
# Differences an arm has against B0 by construction, compared as "<source>.<key>" prefixes.
DEFAULT_EXPECTED = {PRESET_ARM: ("spec.extra_env.RL_KERNEL_",)}  # the preset export (task 19)
# STOP.txt lines the run script writes when it stops a run itself (not an operator).
LIMIT_STOP = re.compile(r"longer than|projected|no stats row", re.I)
GATE_STOP = re.compile(r"zero-mismatch gate|gate failed", re.I)
OWNER_OUTCOMES = ("timeout", "gate_failed", "not_matched", "not_trusted")
MAX_RERUNS = 1
MAX_EVAL_TRIES = 2
SETTLED = ("done", "retained")  # cells that report an attempt


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- queue files


class Queue:
    """``<root>/queue/{plan,state}.json`` with a lock around every read-modify-write."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.dir = self.root / QUEUE
        self.runs = self.root / RUNS

    @property
    def plan_path(self) -> Path:
        return self.dir / "plan.json"

    @property
    def state_path(self) -> Path:
        return self.dir / "state.json"

    def plan(self) -> dict[str, Any]:
        plan = _read(self.plan_path)
        if plan is None:
            raise SystemExit(f"[full] no plan in {self.dir}: run `init` first")
        return dict(plan)

    def cells(self) -> list[Cell]:
        return [Cell.from_dict(c) for c in self.plan()["cells"]]

    def cell(self, cell_id: str) -> Cell:
        for cell in self.cells():
            if cell.cell_id == cell_id:
                return cell
        raise SystemExit(f"[full] unknown cell {cell_id}")

    def selection(self) -> Selection | None:
        plan = _read(self.plan_path)
        return None if plan is None else Selection.from_dict(plan["selection"])

    def state(self) -> dict[str, Any]:
        state = _read(self.state_path)
        if state is None:
            return {"schema": STATE_SCHEMA, "cells": {}, "evals": {}, "history": []}
        return dict(state)

    @contextlib.contextmanager
    def locked(self) -> Iterator[dict[str, Any]]:
        """Yield the state for modification; written back atomically on success."""

        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / ".lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            state = self.state()
            yield state
            _write(self.state_path, state)

    def run_dir(self, run_id: str) -> Path:
        return self.runs / run_id


def cell_state(state: Mapping[str, Any], cell_id: str) -> dict[str, Any]:
    return dict(state.get("cells", {}).get(cell_id) or {"state": "pending", "attempts": []})


def _cell_of_run(queue: Queue, state: Mapping[str, Any], run_id: str) -> tuple[Cell, int]:
    for cell in queue.cells():
        for index, attempt in enumerate(cell_state(state, cell.cell_id)["attempts"]):
            if attempt["run_id"] == run_id:
                return cell, index
    raise SystemExit(f"[full] run {run_id} is not an attempt of any cell (use `start` first)")


def _history(state: dict[str, Any], event: str, **fields: Any) -> None:
    state.setdefault("history", []).append({"at": _now(), "event": event, **fields})


# --------------------------------------------------------------------------- init / gate


def make_plan(
    view: ProtocolView,
    selection: Selection,
    cells: Sequence[Cell],
    *,
    protocol_sha256: str,
    expected: Mapping[str, Sequence[str]] | None = None,
    allowed_revision_keys: Sequence[str] = (),
    budget: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    expected = {
        **{k: list(v) for k, v in DEFAULT_EXPECTED.items()},
        **{k: list(v) for k, v in (expected or {}).items()},
    }
    return {
        "schema": full_plan.PLAN_SCHEMA,
        "protocol": view.label,
        "protocol_sha256": protocol_sha256,
        "selection": selection.to_dict(),
        "cells": [c.to_dict() for c in cells],
        "pairs": full_plan.pairs(cells),
        "expected_differences": {
            a: p for a, p in expected.items() if any(c.arm == a for c in cells)
        },
        "allowed_revision_keys": list(allowed_revision_keys),
        "rerun_policy": view.data["controls"]["rerun_policy"],
        "budget": (
            None
            if budget is None
            else {k: budget[k] for k in ("timings", "arm_costs", "allocations", "totals")}
        ),
    }


def init(queue: Queue, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Write the plan once; a second ``init`` must produce the same plan (pinned)."""

    existing = _read(queue.plan_path)
    if existing is not None:
        if existing != json.loads(json.dumps(plan, default=str)):
            changed = sorted(k for k in set(existing) | set(plan) if existing.get(k) != plan.get(k))
            raise SystemExit(
                f"[full] plan already pinned in {queue.plan_path}; differs in "
                f"{changed}. Start a new root for a new plan."
            )
        return dict(existing)
    _write(queue.plan_path, plan)
    with queue.locked() as state:
        _history(state, "init", selection=plan["selection"]["arms"])
    return dict(plan)


def gate(queue: Queue, view: ProtocolView) -> list[str]:
    """Empty when the comparison may start: plan pinned, arms valid, B2's preset pinned."""

    problems = full_plan.pin_problems(queue.selection(), view)
    plan = _read(queue.plan_path)
    if plan is not None and plan.get("protocol") != view.label:
        problems.append(f"plan protocol {plan.get('protocol')} is not {view.label}")
    return problems


# --------------------------------------------------------------------------- classification


def apply_expected(result: dict[str, Any], prefixes: Sequence[str]) -> dict[str, Any]:
    """Move differences under ``prefixes`` to ``expected_differences``; recompute the verdict."""

    result = copy.deepcopy(result)
    moved = list(result.get("expected_differences") or [])
    for control in result["controls"].values():
        keep: list[dict[str, Any]] = []
        for diff in control["differences"]:
            (moved if any(diff["key"].startswith(p) for p in prefixes) else keep).append(diff)
        control["differences"] = keep
        control["matched"] = not keep
    result["expected_differences"] = moved
    result["mismatched_controls"] = [n for n, c in result["controls"].items() if not c["matched"]]
    result["matched"] = not result["mismatched_controls"]
    return result


def seed_filter(result: dict[str, Any], seeds: tuple[int, int]) -> dict[str, Any]:
    """Across seeds only the seed itself may differ (``*.seed`` keys holding the two seeds)."""

    result = copy.deepcopy(result)
    allowed: list[dict[str, Any]] = []
    for control in result["controls"].values():
        keep: list[dict[str, Any]] = []
        for diff in control["differences"]:
            last = diff["key"].rsplit(".", 1)[-1]
            pair = (diff.get("reference"), diff.get("candidate"))
            (allowed if last == "seed" and pair == seeds else keep).append(diff)
        control["differences"] = keep
        control["matched"] = not keep
    result["seed_differences"] = allowed
    result["mismatched_controls"] = [n for n, c in result["controls"].items() if not c["matched"]]
    result["matched"] = not result["mismatched_controls"]
    return result


def stop_note(run_dir: Path) -> str | None:
    stop = run_dir / "STOP.txt"
    if not stop.is_file():
        return None
    lines = stop.read_text(encoding="utf-8").splitlines()
    return lines[0].strip() if lines else ""


def classify(run_dir: Path, expected: Sequence[str] = ()) -> tuple[str, str]:
    """(outcome, reason) of one attempt from its directory only."""

    record = _read(run_dir / "run_record.json")
    preflight = _read(run_dir / "matching-preflight.json")
    gate_result = _read(run_dir / "consistency.json")
    after = _read(run_dir / "matching.json")
    check = _read(run_dir / "check.json")
    note = stop_note(run_dir)
    launched = (run_dir / "launch" / "stats.jsonl").is_file() or record is not None
    if (
        preflight is not None
        and not apply_expected(preflight, expected)["matched"]
        and not launched
    ):
        return (
            "not_matched",
            f"preflight: {apply_expected(preflight, expected)['mismatched_controls']}",
        )
    if gate_result is not None and gate_result.get("verdict") == "FAIL":
        return "gate_failed", f"consistency gate FAIL {gate_result.get('problems')}"
    if note is not None and GATE_STOP.search(note):
        return "gate_failed", note
    if record is None:
        if not launched:
            return (
                "cancelled",
                note or "never launched (stopped before the first update)",
            )
        return "failed", "no run_record.json"
    status = record.get("status")
    if status in ("timeout", "cancelled", "running"):
        if note is not None and LIMIT_STOP.search(note):
            return "timeout", note
        if note is not None:
            return "cancelled", note
        if status == "timeout":
            return "timeout", "launcher timeout"
        return "cancelled", "interrupted (no final status)"
    if status != "completed":
        return (
            "failed",
            f"status {status}, "
            f"{record.get('steps_completed')}/{record.get('steps_planned')} updates",
        )
    if after is not None and not apply_expected(after, expected)["matched"]:
        return (
            "not_matched",
            f"after run: {apply_expected(after, expected)['mismatched_controls']}",
        )
    if check is not None and check.get("verdict") != "TRUSTED":
        return "not_trusted", f"check: {check.get('problems')}"
    return "done", "completed"


def next_counts_as(attempts: Sequence[Mapping[str, Any]]) -> str:
    return "first" if not attempts else str(attempts[-1].get("next_counts_as") or "rerun")


def failures(attempts: Sequence[Mapping[str, Any]]) -> int:
    """Failed attempts of a cell; cancelled attempts are not counted (they are replaced)."""

    return sum(1 for a in attempts if a.get("outcome") == "failed")


def transition(cell: dict[str, Any], outcome: str) -> None:
    """Apply the rerun policy to a cell whose last attempt ended with ``outcome``."""

    attempts = cell["attempts"]
    last = attempts[-1]
    if outcome == "done":
        cell["state"] = "done"
    elif outcome == "cancelled":
        cell["state"] = "pending"
        last["next_counts_as"] = "requeue_after_cancel"
    elif outcome == "failed":
        if failures(attempts) <= MAX_RERUNS:
            cell["state"] = "pending"
            last["next_counts_as"] = "rerun"
        else:
            cell["state"] = "exhausted"
    else:
        cell["state"] = "needs_owner"


# --------------------------------------------------------------------------- work items


def eval_expected(view: ProtocolView, steps_completed: int) -> set[tuple[str, int]]:
    """The (benchmark, update) pairs a run of ``steps_completed`` updates is evaluated at."""

    updates = range(0, steps_completed + 1, view.cadence)
    return {(bench, update) for bench in view.benchmark_ids for update in updates}


def evaluable(attempt: Mapping[str, Any], primary: str | None = None) -> bool:
    """Attempts that count are evaluated, also when they did not reach their budget.

    ``primary``, the run its cell reports, always counts: an owner may retain any outcome.
    """

    counts = attempt.get("outcome") in ("done", "failed", "timeout") or (
        primary is not None and attempt.get("run_id") == primary
    )
    return counts and bool(attempt.get("steps"))


def next_item(queue: Queue, view: ProtocolView) -> dict[str, Any] | None:
    """The next thing to do, in plan order, or a blocking item, or ``None`` when finished."""

    state = queue.state()
    cells = queue.cells()
    for cell in cells:
        info = cell_state(state, cell.cell_id)
        if info["state"] == "running":
            return {
                "kind": "running",
                "cell": cell.cell_id,
                "run_id": info["attempts"][-1]["run_id"],
                "note": "marked running: check the job for its steps, then `finish`",
            }
        if info["state"] == "needs_owner":
            last = info["attempts"][-1]
            return {
                "kind": "blocked",
                "cell": cell.cell_id,
                "run_id": last["run_id"],
                "note": f"{last.get('outcome')}: {last.get('reason')}; owner: requeue or retain",
            }
    groups: dict[tuple[str, int], list[Cell]] = {}
    for cell in cells:
        groups.setdefault((cell.phase, cell.seed), []).append(cell)
    for group in groups.values():
        for cell in group:
            info = cell_state(state, cell.cell_id)
            if info["state"] == "pending":
                native = cell_state(state, cell.native_cell_id)
                if cell.arm != NATIVE and native["state"] == "exhausted":
                    return {
                        "kind": "blocked",
                        "cell": cell.native_cell_id,
                        "run_id": native["attempts"][-1]["run_id"],
                        "note": f"native failed {failures(native['attempts'])} times, so the "
                        f"arms of seed {cell.seed} have no pair; owner: requeue or retain",
                    }
                attempt = len(info["attempts"]) + 1
                limit = info.get("time_limit_min") or cell.time_limit_min
                return {
                    "kind": "train",
                    "cell": cell.cell_id,
                    "arm": cell.arm,
                    "phase": cell.phase,
                    "seed": cell.seed,
                    "attempt": attempt,
                    "run_id": full_plan.run_id(cell.phase, cell.arm, cell.seed, attempt),
                    "counts_as": next_counts_as(info["attempts"]),
                    "time_limit_min": limit,
                    "expected_min": cell.expected_min,
                    "reference": reference_dir(queue, state, cell),
                    "expect": "strict" if cell.arm == "B1" else "observe",
                }
        for cell in group:
            primary = primary_run(state, cell.cell_id)
            for ended in cell_state(state, cell.cell_id)["attempts"]:
                if not evaluable(ended, primary):
                    continue
                ev = state.get("evals", {}).get(ended["run_id"]) or {}
                if ev.get("done"):
                    continue
                if int(ev.get("tries") or 0) >= MAX_EVAL_TRIES:
                    return {
                        "kind": "blocked",
                        "cell": cell.cell_id,
                        "run_id": ended["run_id"],
                        "note": f"evaluation incomplete after {ev['tries']} tries "
                        f"({ev.get('files')}/{ev.get('expected')} files)"
                        + (f": {ev['problem']}" if ev.get("problem") else ""),
                    }
                return {
                    "kind": "eval",
                    "cell": cell.cell_id,
                    "run_id": ended["run_id"],
                    "native_run_id": primary_run(state, cell.native_cell_id),
                    "expected_files": len(eval_expected(view, int(ended["steps"]))),
                    "expected_min": cell.eval_expected_min,
                }
    return None


def primary_run(state: Mapping[str, Any], cell_id: str) -> str | None:
    """The attempt a cell reports: the done one, or the last one of a cell the owner retained.

    ``None`` otherwise: a failed gate, a mismatch, a timeout or a second failure is no result
    until the owner has decided.
    """

    info = cell_state(state, cell_id)
    if info["state"] not in SETTLED:
        return None
    for attempt in reversed(info["attempts"]):
        if attempt.get("outcome") not in (None, "cancelled"):
            return str(attempt["run_id"])
    return None


def reference_dir(queue: Queue, state: Mapping[str, Any], cell: Cell) -> str | None:
    """The B0 run of the cell's phase and seed (done or retained), else ``None`` (B0's plan)."""

    if cell.arm == NATIVE:
        return None
    native = native_run_dir(queue, state, cell.native_cell_id)
    return None if native is None else str(native)


def native_run_dir(queue: Queue, state: Mapping[str, Any], cell_id: str) -> Path | None:
    run = primary_run(state, cell_id)
    if run is None:
        return None
    path = queue.run_dir(run)
    # A retained run may have stopped before it wrote the settings the matched check reads.
    if cell_state(state, cell_id)["state"] != "done" and not (path / "run_spec.json").is_file():
        return None
    return path


def start_problem(queue: Queue, state: Mapping[str, Any], cell: Cell) -> str | None:
    """Why ``cell`` may not start now, by the rules of ``next_item``; ``None`` if it may."""

    own = cell_state(state, cell.cell_id)["state"]
    if own != "pending":
        return f"{cell.cell_id} is {own}, not pending"
    for other in queue.cells():
        if (busy := cell_state(state, other.cell_id)["state"]) in ("running", "needs_owner"):
            return f"{cell.cell_id} cannot start: {other.cell_id} is {busy}"
    native = cell_state(state, cell.native_cell_id)["state"]
    if cell.arm != NATIVE and native not in SETTLED:
        return f"{cell.cell_id} cannot start: its native cell {cell.native_cell_id} is {native}"
    return None


def start(queue: Queue, cell_id: str, force_reason: str | None = None) -> dict[str, Any]:
    """Start the next attempt; ``force_reason`` overrides the order, not the cell's own state."""

    cell = queue.cell(cell_id)
    with queue.locked() as state:
        info = cell_state(state, cell_id)
        problem = start_problem(queue, state, cell)
        if problem and not (force_reason and info["state"] == "pending"):
            raise SystemExit(f"[full] {problem}")
        forced = {"forced": {"reason": force_reason, "over": problem}} if problem else {}
        attempt = len(info["attempts"]) + 1
        rid = full_plan.run_id(cell.phase, cell.arm, cell.seed, attempt)
        if queue.run_dir(rid).exists():
            raise SystemExit(f"[full] {queue.run_dir(rid)} exists; move it aside with a reason")
        info["attempts"].append(
            {
                "run_id": rid,
                "attempt": attempt,
                "started": _now(),
                "counts_as": next_counts_as(info["attempts"]),
                "time_limit_min": info.get("time_limit_min") or cell.time_limit_min,
                **forced,
            }
        )
        info["state"] = "running"
        state.setdefault("cells", {})[cell_id] = info
        _history(state, "start", cell=cell_id, run_id=rid, **forced)
    write_manifest(queue, rid)
    return info["attempts"][-1]


def finish(queue: Queue, run_id: str, view: ProtocolView) -> dict[str, Any]:
    plan = queue.plan()
    run_dir = queue.run_dir(run_id)
    with queue.locked() as state:
        cell, index = _cell_of_run(queue, state, run_id)
        info = cell_state(state, cell.cell_id)
        if index != len(info["attempts"]) - 1:
            raise SystemExit(f"[full] {run_id} is not the last attempt of {cell.cell_id}")
        expected = plan["expected_differences"].get(cell.arm, [])
        outcome, reason = classify(run_dir, expected)
        preset = preset_check(plan, cell.arm, run_dir)
        if outcome == "done" and preset:
            outcome, reason = (
                "not_matched",
                "preset differs from the pin: " + "; ".join(preset),
            )
        record = _read(run_dir / "run_record.json") or {}
        attempt = info["attempts"][index]
        attempt.update(
            outcome=outcome,
            reason=reason,
            finished=_now(),
            status=record.get("status"),
            steps=record.get("steps_completed"),
        )
        transition(info, outcome)
        state["cells"][cell.cell_id] = info
        _history(state, "finish", cell=cell.cell_id, run_id=run_id, outcome=outcome)
    write_manifest(queue, run_id)
    write_comparison(queue, view)
    return attempt


def refresh_evals(run_dir: Path) -> tuple[set[tuple[str, int]], str | None]:
    """Put the evaluation scores into ``run_record.json``: (benchmark, update) pairs, problem.

    Only ``evals`` changes. The pairs are those of the record, so the queue never calls an
    evaluation done that the report cannot see.
    """

    try:
        evals = capture.read_evals(run_dir / "eval")
    except (KeyError, TypeError, ValueError) as exc:
        return set(), f"unreadable evaluation file: {type(exc).__name__}: {exc}"
    record = _read(run_dir / "run_record.json")
    if record is None:
        return set(), "no run_record.json"
    _write(run_dir / "run_record.json", {**record, "evals": evals})
    return {(bench, point["updates"]) for bench, points in evals.items() for point in points}, None


def _eval_names(pairs: set[tuple[str, int]]) -> list[str]:
    return [f"{bench}/step_{update}" for bench, update in sorted(pairs)]


def finish_eval(queue: Queue, run_id: str, view: ProtocolView) -> dict[str, Any]:
    with queue.locked() as state:
        cell, index = _cell_of_run(queue, state, run_id)
        attempt = cell_state(state, cell.cell_id)["attempts"][index]
        expected = eval_expected(view, int(attempt.get("steps") or 0))
        found, problem = refresh_evals(queue.run_dir(run_id))
        missing, unexpected = _eval_names(expected - found), _eval_names(found - expected)
        if problem is None:
            # The report scores every evaluation in the record, so an unexpected one counts too.
            problem = "; ".join(
                f"{what} {', '.join(names[:3])}" + (", ..." if names[3:] else "")
                for what, names in (("missing", missing), ("unexpected", unexpected))
                if names
            )
        ev = dict(state.setdefault("evals", {}).get(run_id) or {})
        ev.update(
            files=len(expected & found),
            problem=problem or None,
            missing=missing,
            unexpected=unexpected,
            expected=len(expected),
            tries=int(ev.get("tries") or 0) + 1,
            done=not problem,
            at=_now(),
        )
        state["evals"][run_id] = ev
        _history(state, "eval", run_id=run_id, files=ev["files"], expected=ev["expected"])
    write_manifest(queue, run_id)
    write_comparison(queue, view)
    return ev


def owner_decision(
    queue: Queue,
    cell_id: str,
    action: str,
    reason: str,
    view: ProtocolView,
    limit_min: int | None = None,
    counts_as: str = "rerun",
) -> dict[str, Any]:
    """Requeue or retain a cell, and write the files that report its state and primary run."""

    if not reason:
        raise SystemExit("[full] a reason is required")
    queue.cell(cell_id)
    with queue.locked() as state:
        info = cell_state(state, cell_id)
        if info["state"] not in ("needs_owner", "exhausted"):
            raise SystemExit(f"[full] {cell_id} is {info['state']}; only needs_owner or exhausted")
        if action == "requeue":
            info["state"] = "pending"
            info["attempts"][-1]["next_counts_as"] = counts_as
            if limit_min:
                info["time_limit_min"] = int(limit_min)
        else:
            info["state"] = "retained"
        info.setdefault("decisions", []).append(
            {"at": _now(), "action": action, "reason": reason, "limit_min": limit_min}
        )
        state["cells"][cell_id] = info
        _history(state, action, cell=cell_id, reason=reason)
    # The decision can change the cell's primary run, which its arms' manifests name.
    for cell in queue.cells():
        if cell_id in (cell.cell_id, cell.native_cell_id):
            for attempt in cell_state(state, cell.cell_id)["attempts"]:
                write_manifest(queue, attempt["run_id"])
    write_comparison(queue, view)
    return info


def preset_check(plan: Mapping[str, Any], arm: str, run_dir: Path) -> list[str]:
    if arm != PRESET_ARM:
        return []
    pin = (plan["selection"] or {}).get("preset_pin")
    chosen = _read(run_dir / "preset_selection.json")
    if pin is None:
        return ["no preset pin"]
    if chosen is None:
        return ["preset_selection.json missing"]
    return full_plan.preset_differences(pin, chosen)


# --------------------------------------------------------------------------- launch (driver)


def launch(
    queue: Queue,
    run_id: str,
    passthrough: list[str],
    *,
    reference_tree: Path | None = None,
) -> int:
    """One attempt, inside the job: preflight vs the seed's B0, ``run_arm``, gate, matched check."""

    from rl_engine.integrations.orchestrators.areal.experiments.outcome import pilot_a, run_arm

    plan = queue.plan()
    state = queue.state()
    cell, index = _cell_of_run(queue, state, run_id)
    if cell_state(state, cell.cell_id)["state"] != "running":
        raise SystemExit(f"[full] {run_id}: cell not started (`start` first)")
    passthrough = pilot_a._strip(
        passthrough, "--arm", "--run-id", "--out", "--dry-run", "--phase", "--seed"
    )
    passthrough += ["--phase", cell.phase, "--seed", str(cell.seed)]
    protocol = pilot_a._protocol(passthrough)
    reference = reference_dir(queue, state, cell)
    args = argparse.Namespace(
        arm=cell.arm,
        run_id=run_id,
        out=queue.runs.resolve(),
        reference=None if reference is None else Path(reference),
        reference_arm=NATIVE,
        reference_tree=reference_tree,
        allow_revision_key=list(plan.get("allowed_revision_keys") or []),
    )
    expected = plan["expected_differences"].get(cell.arm, [])
    run_dir = queue.run_dir(run_id)
    result = apply_expected(pilot_a.preflight(args, passthrough, protocol), expected)
    _write(run_dir / "matching-preflight.json", result)
    if not result["matched"]:
        print(f"[full] {run_id} NOT MATCHED {result['mismatched_controls']}: not launching")
        return EXIT_NOT_MATCHED
    code = run_arm.main(
        ["--arm", cell.arm, "--run-id", run_id, "--out", str(args.out), *passthrough]
    )
    gate_result, after = pilot_a.after_run(args, protocol)
    if after is not None:
        after = apply_expected(after, expected)
        _write(run_dir / "matching.json", after)
    write_manifest(queue, run_id)
    failed = (
        code != 0
        or gate_result["verdict"] == "FAIL"
        or (after is not None and not after["matched"])
    )
    return 1 if failed else 0


# --------------------------------------------------------------------------- records


def write_manifest(queue: Queue, run_id: str) -> dict[str, Any]:
    plan = queue.plan()
    state = queue.state()
    cell, index = _cell_of_run(queue, state, run_id)
    attempt = cell_state(state, cell.cell_id)["attempts"][index]
    run_dir = queue.run_dir(run_id)

    def verdict(name: str, key: str) -> Any:
        payload = _read(run_dir / name)
        return None if payload is None else payload.get(key)

    pin = (plan["selection"] or {}).get("preset_pin")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "run_id": run_id,
        "cell": cell.cell_id,
        "phase": cell.phase,
        "arm": cell.arm,
        "seed": cell.seed,
        "mode": cell.mode,
        "attempt": attempt["attempt"],
        "counts_as": attempt["counts_as"],
        "pair": (
            None
            if cell.arm == NATIVE
            else {
                "native_cell": cell.native_cell_id,
                "native_run_id": primary_run(state, cell.native_cell_id),
            }
        ),
        "time_limit_min": attempt.get("time_limit_min"),
        "started": attempt.get("started"),
        "finished": attempt.get("finished"),
        "outcome": attempt.get("outcome"),
        "reason": attempt.get("reason"),
        "status": attempt.get("status"),
        "steps": [attempt.get("steps"), cell.steps],
        "matched_preflight": verdict("matching-preflight.json", "matched"),
        "matched_after_run": verdict("matching.json", "matched"),
        "consistency": verdict("consistency.json", "verdict"),
        "check": verdict("check.json", "verdict"),
        "expected_differences": plan["expected_differences"].get(cell.arm, []),
        "eval": (state.get("evals") or {}).get(run_id),
        "protocol": plan["protocol"],
        "protocol_sha256": plan["protocol_sha256"],
        "selection_arms": plan["selection"]["arms"],
        "selection_sha256": plan["selection"].get("summary_sha256"),
        "frozen_targets": (plan["selection"].get("frozen_targets") or {}).get("values"),
        "preset_pin_sha256": (None if pin is None or cell.arm != PRESET_ARM else pin.get("sha256")),
    }
    if run_dir.is_dir():
        _write(run_dir / "manifest.json", manifest)
    return manifest


def _compare_dirs(
    a: Path, b: Path, protocol: Mapping[str, Any], plan: Mapping[str, Any]
) -> dict[str, Any]:
    return matching.compare(
        matching.RunArtefacts.from_dir(a),
        matching.RunArtefacts.from_dir(b),
        protocol=protocol,
        allow_revision_keys=plan.get("allowed_revision_keys") or [],
    )


def _brief(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "reference": result["reference"]["run"],
        "candidate": result["candidate"]["run"],
        "matched": result["matched"],
        "mismatched_controls": result["mismatched_controls"],
        "expected_differences": [d["key"] for d in result.get("expected_differences") or []],
        "seed_differences": [d["key"] for d in result.get("seed_differences") or []],
        "allowed_revision_differences": [
            d["key"] for d in result.get("allowed_revision_differences") or []
        ],
        "notes": result.get("notes") or [],
    }


def matched_checks(queue: Queue, view: ProtocolView) -> dict[str, Any]:
    """Every arm vs its seed's B0; every B0 vs the first seed's B0 (only the seed may differ)."""

    plan = queue.plan()
    state = queue.state()
    out: dict[str, Any] = {}
    for phase in full_plan.PHASES:
        cells = [c for c in queue.cells() if c.phase == phase]
        seeds = sorted({c.seed for c in cells})
        per_seed: dict[str, Any] = {}
        natives: dict[int, Path] = {}
        for seed in seeds:
            native = native_run_dir(queue, state, full_plan.run_id(phase, NATIVE, seed))
            if native is None:
                per_seed[str(seed)] = {"native": None, "arms": {}}
                continue
            natives[seed] = native
            arms: dict[str, Any] = {}
            for cell in cells:
                if cell.seed != seed or cell.arm == NATIVE:
                    continue
                run = primary_run(state, cell.cell_id)
                if run is None or not queue.run_dir(run).is_dir():
                    continue
                result = apply_expected(
                    _compare_dirs(natives[seed], queue.run_dir(run), view.data, plan),
                    plan["expected_differences"].get(cell.arm, []),
                )
                arms[cell.arm] = _brief(result)
            per_seed[str(seed)] = {"native": native.name, "arms": arms}
        cross: dict[str, Any] = {}
        if seeds and seeds[0] in natives:
            first = seeds[0]
            for seed in seeds[1:]:
                if seed in natives:
                    result = seed_filter(
                        _compare_dirs(natives[first], natives[seed], view.data, plan),
                        (first, seed),
                    )
                    cross[str(seed)] = _brief(result)
        out[phase] = {"per_seed": per_seed, "cross_seed_native": cross}
    return out


def comparison(queue: Queue, view: ProtocolView, *, checks: bool = True) -> dict[str, Any]:
    plan = queue.plan()
    state = queue.state()
    phases: dict[str, Any] = {}
    for cell in queue.cells():
        info = cell_state(state, cell.cell_id)
        seed = phases.setdefault(cell.phase, {"seeds": {}})["seeds"].setdefault(
            str(cell.seed), {"native_cell": cell.native_cell_id, "arms": {}}
        )
        seed["arms"][cell.arm] = {
            "cell": cell.cell_id,
            "state": info["state"],
            "primary": primary_run(state, cell.cell_id),
            "decisions": info.get("decisions") or [],
            "attempts": [
                {
                    k: a.get(k)
                    for k in (
                        "run_id",
                        "attempt",
                        "counts_as",
                        "outcome",
                        "reason",
                        "status",
                        "steps",
                        "forced",
                    )
                    if k != "forced" or k in a
                }
                | {
                    "evaluated": bool(
                        ((state.get("evals") or {}).get(a["run_id"]) or {}).get("done")
                    )
                }
                for a in info["attempts"]
            ],
        }
    return {
        "schema": COMPARISON_SCHEMA,
        "protocol": plan["protocol"],
        "protocol_sha256": plan["protocol_sha256"],
        "selection": plan["selection"],
        # frozen before the comparison (protocol freeze_after); seeds never recompute them
        "frozen_targets": (plan["selection"].get("frozen_targets") or {}).get("values"),
        "frozen_targets_source": plan["selection"].get("frozen_targets"),
        "pairs": plan["pairs"],
        "rerun_policy": plan["rerun_policy"],
        "phases": phases,
        "matched": matched_checks(queue, view) if checks else None,
        "updated": _now(),
    }


def write_comparison(queue: Queue, view: ProtocolView) -> Path:
    path = queue.root / "comparison.json"
    _write(path, comparison(queue, view))
    return path


def status_lines(queue: Queue) -> list[str]:
    state = queue.state()
    lines = ["| cell | state | attempts | limit min |", "|---|---|---|---:|"]
    for cell in queue.cells():
        info = cell_state(state, cell.cell_id)
        attempts = ", ".join(
            f"{a['run_id']}:{a.get('outcome') or 'running'}" for a in info["attempts"]
        )
        lines.append(
            f"| {cell.cell_id} | {info['state']} | {attempts or '—'} | "
            f"{info.get('time_limit_min') or cell.time_limit_min} |"
        )
    return lines


# --------------------------------------------------------------------------- CLI


def _shell(item: Mapping[str, Any]) -> str:
    def quote(value: Any) -> str:
        return "'" + str("" if value is None else value).replace("'", "'\\''") + "'"

    keys = (
        "kind",
        "cell",
        "run_id",
        "arm",
        "phase",
        "seed",
        "attempt",
        "counts_as",
        "time_limit_min",
        "expected_min",
        "reference",
        "expect",
        "native_run_id",
        "expected_files",
        "note",
    )
    return "\n".join(f"T20_{k.upper()}={quote(item.get(k))}" for k in keys)


def _init(args: argparse.Namespace, view: ProtocolView) -> int:
    try:
        selection = full_plan.selection_from_args(args, view)
    except full_plan.SelectionError as exc:
        print(f"[full] not pinned: {exc}")
        return EXIT_NOT_PINNED
    b0_async = json.loads(args.b0_async.read_text())
    timings = {
        "async": full_plan.timing_from_record(b0_async, args.b0_async.parent.name),
        "sync": full_plan.timing_from_record(
            json.loads(args.b0_sync.read_text()), args.b0_sync.parent.name
        ),
    }
    measured = {}
    for arm, path in args.ratio_record:
        ratio, n = full_plan.step_ratio(b0_async, json.loads(path.read_text()))
        measured[arm] = (
            ratio,
            f"measured: {path.parent.name} vs {args.b0_async.parent.name}, {n} updates",
        )
    budget = full_plan.budget(view, selection, timings, measured)
    cells = [Cell.from_dict(c) for c in budget["cells"]]
    expected: dict[str, list[str]] = {}
    for raw in args.expected_difference:
        arm, _, prefix = raw.partition(":")
        expected.setdefault(arm, list(DEFAULT_EXPECTED.get(arm, ()))).append(prefix)
    sha = _sha256_file(args.protocol or DEFAULT_PROTOCOL_PATH)
    plan = make_plan(
        view,
        selection,
        cells,
        protocol_sha256=sha,
        expected=expected,
        allowed_revision_keys=args.allow_revision_key,
        budget=budget,
    )
    print("\n".join(full_plan.budget_lines(budget)))
    problems = full_plan.pin_problems(selection, view)
    for line in problems:
        print(f"[full] NOT PINNED: {line}")
    if problems:  # nothing is written: a later init with the pins starts from a clean root
        return EXIT_NOT_PINNED
    init(Queue(args.root), plan)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--root", type=Path, required=True, help="comparison output root")
        p.add_argument("--protocol", type=Path)
        return p

    p = add("init", "pin the selection and write plan.json")
    full_plan.add_selection_args(p)
    p.add_argument("--b0-async", type=Path, required=True)
    p.add_argument("--b0-sync", type=Path, required=True)
    p.add_argument("--ratio-record", type=full_plan._kv_path, action="append", default=[])
    p.add_argument(
        "--expected-difference",
        action="append",
        default=[],
        help="ARM:PREFIX allowed to differ from B0 by construction",
    )
    p.add_argument("--allow-revision-key", action="append", default=[])
    add("gate", "exit 3 unless the arm list (and B2's preset) are pinned")
    p = add("next", "print the next work item")
    p.add_argument("--shell", action="store_true", help="T20_*=... lines for eval in bash")
    p = add("start", "start the next attempt of a cell")
    p.add_argument("--cell", required=True)
    p.add_argument("--force", action="store_true", help="start out of order; needs --reason")
    p.add_argument("--reason", help="why the order does not apply (recorded)")
    p = add("launch", "run one attempt (inside the job)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--reference-tree", type=Path)
    p.add_argument("passthrough", nargs=argparse.REMAINDER)
    for name in ("finish", "finish-eval"):
        p = add(name, f"{name} of one attempt")
        p.add_argument("--run-id", required=True)
    for name in ("requeue", "retain"):
        p = add(name, f"owner decision: {name} a blocked cell")
        p.add_argument("--cell", required=True)
        p.add_argument("--reason", required=True)
        if name == "requeue":
            p.add_argument("--limit-min", type=int)
            p.add_argument(
                "--counts-as",
                default="rerun",
                choices=("rerun", "requeue_after_cancel"),
            )
    add("status", "cells and attempts")
    add("check", "matched checks across arms and seeds; writes comparison.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    view = load_view(args.protocol)
    queue = Queue(args.root)
    if args.command == "init":
        return _init(args, view)
    if args.command == "gate":
        problems = gate(queue, view)
        for line in problems:
            print(f"[full] NOT PINNED: {line}")
        return EXIT_NOT_PINNED if problems else 0
    if args.command == "next":
        if gate(queue, view):
            print("T20_KIND='not_pinned'" if args.shell else "not pinned")
            return EXIT_NOT_PINNED
        item = next_item(queue, view)
        if item is None:
            print("T20_KIND='done'" if args.shell else "done")
            return 0
        print(_shell(item) if args.shell else json.dumps(item, indent=2, sort_keys=True))
        return EXIT_BLOCKED if item["kind"] in ("blocked", "running") else 0
    if args.command == "start":
        if args.force != bool(args.reason):
            raise SystemExit("[full] --force and --reason go together")
        print(json.dumps(start(queue, args.cell, args.reason), sort_keys=True))
        return 0
    if args.command == "launch":
        rest = list(args.passthrough)
        if rest[:1] == ["--"]:
            rest = rest[1:]
        return launch(queue, args.run_id, rest, reference_tree=args.reference_tree)
    if args.command == "finish":
        attempt = finish(queue, args.run_id, view)
        print(f"[full] {args.run_id}: {attempt['outcome']} ({attempt['reason']})")
        return 0
    if args.command == "finish-eval":
        ev = finish_eval(queue, args.run_id, view)
        note = f" ({ev['problem']})" if ev["problem"] else ""
        print(f"[full] eval {args.run_id}: {ev['files']}/{ev['expected']} files{note}")
        return 0
    if args.command in ("requeue", "retain"):
        info = owner_decision(
            queue,
            args.cell,
            args.command,
            args.reason,
            view,
            getattr(args, "limit_min", None),
            getattr(args, "counts_as", "rerun"),
        )
        print(f"[full] {args.cell}: {info['state']}")
        return 0
    if args.command == "status":
        print("\n".join(status_lines(queue)))
        return 0
    if args.command == "check":
        path = write_comparison(queue, view)
        print(json.dumps(_read(path)["matched"], indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Queue",
    "apply_expected",
    "classify",
    "comparison",
    "eval_expected",
    "finish",
    "finish_eval",
    "gate",
    "init",
    "launch",
    "make_plan",
    "matched_checks",
    "next_item",
    "owner_decision",
    "primary_run",
    "refresh_evals",
    "seed_filter",
    "start",
    "start_problem",
    "transition",
    "write_comparison",
    "write_manifest",
]
