# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""What arm B2 (relaxed) selected, and whether its workers ran it (RFC #872, task 19).

``preset_selection.json`` is written before the launch: the preset's identity (name, version,
sha256, from its registry in ``rl_engine.runtime.groups``) and the implementation of every
group. A run on a group list instead of a preset (a smoke run) has no preset identity; the
pilot summary then does not count it as pilot b.

``preset_evidence.json`` is written after the run from the worker readbacks
(``launch/readback/*.json``): per group and side the backends, calls and fallbacks, and one
status:

- ``as_preset``: every enabled group ran on both sides, without a fallback, in every worker;
- ``deviated``: a fallback, a native group that ran RL-Kernel, or sides switched apart;
- ``evidence_missing``: no contradiction, but a worker, a group or a required path of it left
  no evidence;
- ``no_evidence``: no readback at all.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.relaxed RUN_DIR
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_engine.integrations.common.runtime import _REQUIRED_SUBPATHS
from rl_engine.integrations.orchestrators.areal.experiments.outcome.arms import ArmUnavailable
from rl_engine.runtime.groups import MODEL_GROUPS, GroupSwitchPlan, OperatorGroup

EVIDENCE_SCHEMA = "rlkernel.areal.outcome.preset_evidence.v1"
SELECTION_FILE = "preset_selection.json"
EVIDENCE_FILE = "preset_evidence.json"
READBACK_DIR = Path("launch") / "readback"
RL_KERNEL = "rl_kernel"
NATIVE = "native"
SIDES = ("training", "rollout")


def selection_record(plan: GroupSwitchPlan | None) -> dict[str, Any]:
    """The ``preset_selection.json`` record of a relaxed group plan."""

    if plan is None:
        raise ValueError("a relaxed arm needs a group plan")
    if plan.preset is not None:
        # The registry owns the preset's version and hash (task 14).
        to_record = getattr(plan, "to_preset_selection_record", None)
        if to_record is None:
            raise ArmUnavailable(f"preset {plan.preset} has no recorded version and hash")
        try:
            return dict(to_record())
        except ValueError as error:
            raise ArmUnavailable(str(error)) from error
    family = sorted(MODEL_GROUPS[plan.model_family])
    groups = {g.value: RL_KERNEL if g in plan.enabled_groups else NATIVE for g in family}
    return {
        "schema_version": 1,
        "mode": plan.mode.value,
        "preset": None,
        "model_family": plan.model_family.value,
        "rl_kernel_groups": [name for name, impl in groups.items() if impl == RL_KERNEL],
        "native_groups": [name for name, impl in groups.items() if impl == NATIVE],
        "groups": groups,
        "validated": False,
        "requires_bitwise_consistency": False,
        "bitwise_claim": False,
    }


def read_readbacks(directory: Path) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """(grouped worker readbacks, files that are not one)."""

    readbacks: list[tuple[str, dict[str, Any]]] = []
    unreadable: list[str] = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("groups"), dict)
            and payload.get("target") in SIDES
        ):
            readbacks.append((path.name, payload))
        else:
            unreadable.append(path.name)
    return readbacks, unreadable


def _collect(
    group: str, side: str, readbacks: Sequence[tuple[str, Mapping[str, Any]]]
) -> dict[str, Any]:
    """One group on one side, over its workers."""

    enabled: set[bool] = set()
    backends: set[str] = set()
    calls: dict[str, int] = {}
    ran_in: dict[str, int] = {}
    fallbacks: list[dict[str, Any]] = []
    workers = 0
    for name, payload in readbacks:
        evidence = payload["groups"].get(group)
        if payload["target"] != side or not isinstance(evidence, Mapping):
            continue
        workers += 1
        enabled.add(evidence.get("enabled") is True)
        for path, item in (evidence.get("subpaths") or {}).items():
            calls[path] = calls.get(path, 0) + int(item.get("call_count") or 0)
            if item.get("call_count"):
                ran_in[path] = ran_in.get(path, 0) + 1
                backends.add(str(item.get("actual_backend", "unobserved")))
            if item.get("fallback") or item.get("fallback_reason"):
                fallbacks.append(
                    {"worker": name, "subpath": path, "reason": item.get("fallback_reason")}
                )
    return {
        "workers": workers,
        "enabled": sorted(enabled),
        "backends": sorted(backends),
        "calls": sum(calls.values()),
        "subpath_calls": dict(sorted(calls.items())),
        "subpath_workers": dict(sorted(ran_in.items())),
        "fallbacks": fallbacks,
    }


def evidence_from_readbacks(
    requested: Mapping[str, str],
    readbacks: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    expected_workers: Mapping[str, int] | None = None,
    unreadable: Sequence[str] = (),
) -> dict[str, Any]:
    """Per group and side what ran, and whether the run kept its selection."""

    groups: dict[str, Any] = {}
    reasons: list[str] = []
    missing: list[str] = [f"unreadable readback {name}" for name in unreadable]
    for side, count in (expected_workers or {}).items():
        found = sum(payload["target"] == side for _, payload in readbacks)
        if found < count:
            missing.append(f"{side}: {found} of {count} workers left a readback")
    for name, implementation in requested.items():
        wanted = implementation == RL_KERNEL
        required = _REQUIRED_SUBPATHS.get(OperatorGroup(name), ())
        entry: dict[str, Any] = {"requested": implementation}
        for side in SIDES:
            seen = entry[side] = _collect(name, side, readbacks)
            if not seen["workers"]:
                missing.append(f"{name}/{side}")
                continue
            if seen["enabled"] != [wanted]:
                reasons.append(f"{name} {side}: enabled {seen['enabled']}, requested {wanted}")
            ran = [backend for backend in seen["backends"] if backend.startswith("rlkernel.")]
            if not wanted:
                if ran:
                    reasons.append(f"{name} {side}: native group ran {', '.join(ran)}")
                continue
            if seen["fallbacks"]:
                reasons.append(f"{name} {side}: {len(seen['fallbacks'])} fallback(s) to native")
            if not seen["calls"]:
                missing.append(f"{name}/{side}")
                continue
            # Every tensor-parallel rank runs every path, sampling included. Processes that run no
            # model may leave a readback too, so the count is a minimum, not an equality.
            count = (expected_workers or {}).get(side, 1)
            for path in required or seen["subpath_workers"]:
                ran_in = seen["subpath_workers"].get(path, 0)
                if not ran_in:
                    missing.append(f"{name}.{path}/{side}")
                elif ran_in < count:
                    missing.append(f"{name}.{path}/{side}: ran in {ran_in} of {count} workers")
        groups[name] = entry
    flagged = [name for name, payload in readbacks if payload.get("deviated_from_preset")]
    if flagged and not any(entry[side]["fallbacks"] for entry in groups.values() for side in SIDES):
        reasons.append(f"workers report a deviation: {', '.join(flagged)}")
    if not readbacks:
        status = "no_evidence"
    elif reasons:
        status = "deviated"
    elif missing:
        status = "evidence_missing"
    else:
        status = "as_preset"
    return {
        "schema": EVIDENCE_SCHEMA,
        "status": status,
        "deviates_from_preset": bool(reasons),
        "adherence_verified": status == "as_preset",
        "reasons": reasons,
        "evidence_missing": missing,
        "workers": [name for name, _ in readbacks],
        "groups": groups,
    }


def _expected_workers(run_dir: Path) -> dict[str, int]:
    """One readback per GPU worker of each side, from the run's layout."""

    path = run_dir / "run_spec.json"
    if not path.is_file():
        return {}
    spec = json.loads(path.read_text(encoding="utf-8"))
    return {
        "training": int(spec["train_tp"]) * int(spec["train_cp"]),
        "rollout": int(spec["rollout_tp"]) * int(spec["rollout_dp"]),
    }


def write_evidence(run_dir: Path) -> dict[str, Any]:
    """Judge the finished run against its ``preset_selection.json``; returns the record."""

    selection_path = run_dir / SELECTION_FILE
    if not selection_path.is_file():
        raise FileNotFoundError(f"{run_dir.name}: no {SELECTION_FILE}, not a relaxed run")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    readbacks, unreadable = read_readbacks(run_dir / READBACK_DIR)
    evidence = evidence_from_readbacks(
        selection["groups"],
        readbacks,
        expected_workers=_expected_workers(run_dir),
        unreadable=unreadable,
    )
    preset = selection.get("preset") or {}
    evidence["preset"] = {key: preset.get(key) for key in ("name", "version", "sha256")}
    text = json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    (run_dir / EVIDENCE_FILE).write_text(text, encoding="utf-8")
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args(argv).run_dir
    evidence = write_evidence(run_dir)
    details = evidence["reasons"] + evidence["evidence_missing"]
    print(f"[relaxed] {run_dir.name}: {evidence['status']} {details}")
    return 0 if evidence["adherence_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EVIDENCE_FILE",
    "SELECTION_FILE",
    "evidence_from_readbacks",
    "read_readbacks",
    "selection_record",
    "write_evidence",
]
