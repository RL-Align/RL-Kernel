# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Judge a finished AReaL run by the readbacks its workers left behind.

`assert_strict_ready` can only run inside the process that produced the
evidence.  A run is judged afterwards, by whoever reads the directory -- and at
that point the processes are gone, so the verdict has to come from the JSON.

This module answers one question per run: *did every route the mode claims
actually execute, on the intended backend, with no fallback?*  It is deliberately
separate from the launch wrapper: the wrapper starts things, this decides whether
the result may be called strict.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rl_engine.integrations.common.readiness import selected_modules, strict_readiness_issues
from rl_engine.integrations.common.runtime import _REQUIRED_SUBPATHS
from rl_engine.runtime.groups import OperatorGroup

#: Both sides of one run have to agree on which tokens are "the same version";
#: a strict claim needs evidence from both.
DEFAULT_EXPECTED_TARGETS = ("training", "rollout")


@dataclass(frozen=True)
class FileVerdict:
    path: Path
    target: str
    framework: str
    selected: tuple[str, ...]
    issues: tuple[str, ...]
    call_counts: Mapping[str, int] = field(default_factory=dict)
    deviations: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "target": self.target,
            "framework": self.framework,
            "selected": list(self.selected),
            "issues": list(self.issues),
            "call_counts": dict(self.call_counts),
            "ok": self.ok,
            **({"deviations": list(self.deviations)} if self.deviations else {}),
        }


@dataclass(frozen=True)
class RunVerdict:
    directory: Path
    files: tuple[FileVerdict, ...] = ()
    missing_targets: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = field(default=())
    expected_targets: tuple[str, ...] = DEFAULT_EXPECTED_TARGETS
    layout_issues: tuple[str, ...] = field(default=())
    expected_worker_counts: Mapping[str, int] = field(default_factory=dict)
    worker_count_issues: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return (
            not self.missing_targets
            and not self.unreadable
            and not self.layout_issues
            and not self.worker_count_issues
            and all(f.ok for f in self.files)
        )

    def deviations(self) -> list[str]:
        """Recorded fallbacks of a relaxed run: findings, not failures."""
        return [
            f"{verdict.path.name} ({verdict.target}): {deviation}"
            for verdict in self.files
            for deviation in verdict.deviations
        ]

    def failures(self) -> list[str]:
        problems: list[str] = []
        for target in self.missing_targets:
            problems.append(f"no readback for target {target}")
        for problem in self.unreadable:
            problems.append(f"unreadable readback: {problem}")
        for verdict in self.files:
            for issue in verdict.issues:
                problems.append(f"{verdict.path.name} ({verdict.target}): {issue}")
        problems.extend(self.layout_issues)
        problems.extend(self.worker_count_issues)
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "directory": str(self.directory),
            "ok": self.ok,
            "expected_targets": list(self.expected_targets),
            "missing_targets": list(self.missing_targets),
            "unreadable": list(self.unreadable),
            "layout_issues": list(self.layout_issues),
            "expected_worker_counts": dict(self.expected_worker_counts),
            "worker_count_issues": list(self.worker_count_issues),
            "failures": self.failures(),
            "files": [verdict.to_dict() for verdict in self.files],
        }


def _load(path: Path) -> Mapping[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, Mapping) else None


def _is_local_collective(evidence: Mapping[str, Any]) -> bool:
    """A TP1/CP1 group has nothing to reduce and records backend ``none`` with its size."""
    return evidence.get("actual_backend") == "none" and bool(evidence.get("tp_world"))


def group_evidence(
    payload: Mapping[str, Any], expected_groups: Iterable[str]
) -> tuple[list[str], list[str]]:
    """``(issues, deviations)`` of one grouped readback against the groups launched.

    An issue means the readback does not show the selection: another plan, an enabled
    group that was not hooked or never ran, or a native group that ran RL-Kernel. A
    deviation is a recorded fallback: the worker ran the native path and said why.
    """
    expected = set(expected_groups)
    groups = payload.get("groups")
    if not isinstance(groups, Mapping) or not all(isinstance(g, Mapping) for g in groups.values()):
        return ["no operator-group evidence"], []
    enabled = {name for name, evidence in groups.items() if evidence.get("enabled") is True}
    issues: list[str] = []
    deviations: list[str] = []
    if enabled != expected:
        issues.append(f"worker enabled groups {sorted(enabled)}, launched {sorted(expected)}")
    for name, evidence in sorted(groups.items()):
        paths = evidence.get("subpaths") or {}
        if name not in expected:
            ran = sorted(
                path
                for path, item in paths.items()
                if str(item.get("actual_backend", "")).startswith("rlkernel.")
            )
            if ran:
                issues.append(f"native group {name} ran RL-Kernel: {', '.join(ran)}")
            continue
        required = _REQUIRED_SUBPATHS.get(OperatorGroup(name), ())
        if not evidence.get("installed_hooks"):
            issues.append(f"{name} was not installed")
        if not required and not evidence.get("call_count") and not _is_local_collective(evidence):
            issues.append(f"{name} never ran")
        for path in dict.fromkeys((*required, *paths)):
            item = paths.get(path) or {}
            if item.get("fallback"):
                deviations.append(f"{name}.{path} fell back: {item.get('fallback_reason')}")
            elif path in required and not item.get("call_count"):
                issues.append(f"{name}.{path} never ran")
    if payload.get("deviated_from_preset") and not deviations:
        deviations.append("worker reports a deviation from its groups")
    return issues, deviations


def check_directory(
    directory: str | Path,
    *,
    expected_targets: Iterable[str] | None = None,
    expected_worker_counts: Mapping[str, int] | None = None,
    require_strict: bool = True,
    expected_routes: Iterable[str] | None = None,
    expected_layout: Mapping[str, Any] | None = None,
    require_observation: bool = False,
    expected_groups: Iterable[str] | None = None,
) -> RunVerdict:
    """Read every ``*.json`` readback in ``directory`` and judge the run.

    ``require_strict`` refuses a run whose plan selects no RL-Kernel route at
    all. When supplied, the launch plan defines the required strict routes
    and the canonical layout each expected target must record.

    ``expected_groups`` are the operator groups launched. Under ``require_strict`` a
    fallback in one of them fails the run; otherwise (relaxed) it is a deviation.
    """
    launched = None if expected_groups is None else tuple(expected_groups)
    root = Path(directory)
    counts = dict(expected_worker_counts or {})
    if any(type(count) is not int or count < 0 for count in counts.values()):
        raise ValueError("expected worker counts must be nonnegative integers")
    targets = DEFAULT_EXPECTED_TARGETS if expected_targets is None else expected_targets
    expected = tuple(dict.fromkeys((*targets, *counts)))
    check_empty = (
        require_strict
        or require_observation
        or launched is not None
        or expected_targets is not None
        or bool(counts)
    )
    required_routes = set(expected_routes) if expected_routes is not None else set()
    verdicts: list[FileVerdict] = []
    layouts: dict[str, list[Any]] = {}
    unreadable = [] if root.is_dir() else [f"{root} is not a directory"]
    by_target: Counter[str] = Counter()
    for path in sorted(root.rglob("*.json")):
        payload = _load(path)
        if payload is None:
            unreadable.append(str(path))
            continue
        target = payload.get("target")
        if not isinstance(target, str) or not target:
            unreadable.append(f"{path}: missing target")
            continue
        operators = payload.get("operators")
        issues: list[str] = []
        if not isinstance(operators, Mapping) or not operators:
            # A relaxed run may enable only G1, which has no module of its own.
            if (check_empty and (launched is None or require_strict)) or not target:
                issues.append("empty or missing operators")
        call_counts = (
            {
                module: operator["call_count"]
                for module, operator in operators.items()
                if isinstance(operator, Mapping)
                and isinstance(operator.get("call_count"), int)
                and not isinstance(operator["call_count"], bool)
                and operator["call_count"] >= 0
            }
            if isinstance(operators, Mapping)
            else {}
        )
        if target not in expected:
            if counts or not target:
                issues.append("unexpected readback target")
            if issues:
                verdicts.append(
                    FileVerdict(
                        path,
                        target,
                        str(payload.get("framework", "")),
                        (),
                        tuple(issues),
                        call_counts,
                    )
                )
            continue
        by_target[target] += 1
        layout = payload.get("canonical_layout")
        layouts.setdefault(target, []).append(layout)
        selected: tuple[str, ...] = ()
        deviations: list[str] = []
        try:
            selected = tuple(selected_modules(payload))
            if launched is None or require_strict:
                issues.extend(strict_readiness_issues(payload))
            if launched is not None:
                group_issues, deviations = group_evidence(payload, launched)
                issues.extend(group_issues)
                if require_strict:
                    issues.extend(deviations)
                    deviations = []
        except (AttributeError, TypeError, ValueError) as error:
            issues.append(f"invalid readback: {error}")
        if not isinstance(payload.get("framework"), str) or not payload["framework"]:
            issues.append("missing framework")
        if require_observation:
            if selected:
                issues.append("observation selected RL-Kernel routes")
            if not any(count > 0 for count in call_counts.values()):
                issues.append("observation recorded no operator calls")
        if require_strict:
            if not selected:
                issues.append("plan selects no RL-Kernel route")
            missing_routes = required_routes.difference(selected)
            if missing_routes:
                issues.append(
                    "plan is missing expected RL-Kernel routes: "
                    + ", ".join(sorted(missing_routes))
                )
            if expected_routes is not None:
                unexpected_routes = set(selected).difference(required_routes)
                if unexpected_routes:
                    issues.append(
                        "plan selects unexpected RL-Kernel routes: "
                        + ", ".join(sorted(unexpected_routes))
                    )
        if expected_layout is not None and layout != expected_layout:
            issues.append(
                f"canonical layout {layout!r} does not match expected {expected_layout!r}"
            )
        verdicts.append(
            FileVerdict(
                path=path,
                target=target,
                framework=str(payload.get("framework", "")),
                selected=selected,
                issues=tuple(issues),
                call_counts=call_counts,
                deviations=tuple(deviations),
            )
        )

    missing = tuple(
        target for target in expected if not by_target[target] and counts.get(target, 1)
    )
    count_issues = tuple(
        f"{target}: expected {count} worker readbacks, found {by_target[target]}"
        for target, count in counts.items()
        if by_target[target] != count
    )
    layout_issues = (
        _layout_issues(layouts, expected) if require_strict and expected_layout is None else ()
    )
    return RunVerdict(
        directory=root,
        files=tuple(verdicts),
        missing_targets=missing,
        unreadable=tuple(unreadable),
        expected_targets=expected,
        layout_issues=layout_issues,
        expected_worker_counts=counts,
        worker_count_issues=count_issues,
    )


def _layout_issues(recorded: Mapping[str, list[Any]], expected: Sequence[str]) -> tuple[str, ...]:
    """Both sides must have recorded the same reduction layout.

    Route execution can be perfect and the numbers still incomparable: a run whose
    training side reduced over four shards and whose rollout side reduced over two
    executed every route and matched nothing. The launcher refuses that pair before
    starting, and this is the after-the-fact half -- what the processes actually
    read, not what the configuration declared.
    """
    present = [target for target in expected if recorded.get(target)]
    problems: list[str] = []
    for target in present:
        values = recorded[target]
        distinct = {json.dumps(value, sort_keys=True) for value in values}
        if len(distinct) > 1:
            problems.append(f"{target} recorded more than one reduction layout: {sorted(distinct)}")
        elif values and values[0] is None:
            problems.append(
                f"{target} records no canonical layout (RL_KERNEL_STRICT_CANONICAL_TP), "
                "so its reduction tree cannot be compared with the other side"
            )
    if problems:
        return tuple(problems)
    shapes = {target: json.dumps(recorded[target][0], sort_keys=True) for target in present}
    if len(set(shapes.values())) > 1:
        described = ", ".join(f"{target}={json.loads(value)}" for target, value in shapes.items())
        return (f"the two sides reduce in different trees: {described}",)
    return ()


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rl_engine.integrations.orchestrators.areal.verify",
        description=(
            "Judge an AReaL run from its readbacks: did every route the mode "
            "claims actually execute?"
        ),
    )
    parser.add_argument("--readbacks", required=True, help="Directory holding the readback JSON")
    parser.add_argument(
        "--expect-target",
        action="append",
        dest="targets",
        default=None,
        help="Target that must appear in the directory (default: training and rollout)",
    )
    parser.add_argument(
        "--allow-native",
        action="store_true",
        help="Do not require the plan to select an RL-Kernel route",
    )
    for target in DEFAULT_EXPECTED_TARGETS:
        parser.add_argument(f"--expected-{target}-workers", type=int)
    parser.add_argument("--json", action="store_true", help="Print the verdict as JSON")
    args = parser.parse_args(list(argv))
    args.worker_counts = {
        target: count
        for target in DEFAULT_EXPECTED_TARGETS
        if (count := getattr(args, f"expected_{target}_workers")) is not None
    }
    if any(count < 0 for count in args.worker_counts.values()):
        parser.error("expected worker counts must be nonnegative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    verdict = check_directory(
        args.readbacks,
        expected_targets=args.targets,
        expected_worker_counts=args.worker_counts or None,
        require_strict=not args.allow_native,
    )
    if args.json:
        print(json.dumps(verdict.to_dict(), indent=2, sort_keys=True))
    elif verdict.ok:
        print(f"strict-ready: {len(verdict.files)} readback(s) in {verdict.directory}")
    else:
        print(f"NOT strict-ready: {verdict.directory}")
        for problem in verdict.failures():
            print(f"  - {problem}")
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_EXPECTED_TARGETS",
    "FileVerdict",
    "RunVerdict",
    "check_directory",
    "group_evidence",
    "main",
]
