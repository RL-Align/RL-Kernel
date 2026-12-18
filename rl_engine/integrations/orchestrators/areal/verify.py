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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rl_engine.integrations.common.readiness import selected_modules, strict_readiness_issues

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
            "ok": self.ok,
        }


@dataclass(frozen=True)
class RunVerdict:
    directory: Path
    files: tuple[FileVerdict, ...] = ()
    missing_targets: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = field(default=())
    expected_targets: tuple[str, ...] = DEFAULT_EXPECTED_TARGETS
    layout_issues: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return (
            not self.missing_targets
            and not self.unreadable
            and not self.layout_issues
            and all(f.ok for f in self.files)
        )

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
            "failures": self.failures(),
            "files": [verdict.to_dict() for verdict in self.files],
        }


def _load(path: Path) -> Mapping[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, Mapping) else None


def check_directory(
    directory: str | Path,
    *,
    expected_targets: Iterable[str] = DEFAULT_EXPECTED_TARGETS,
    require_strict: bool = True,
    expected_routes: Iterable[str] | None = None,
    expected_layout: Mapping[str, Any] | None = None,
) -> RunVerdict:
    """Read every ``*.json`` readback in ``directory`` and judge the run.

    ``require_strict`` refuses a run whose plan selects no RL-Kernel route at
    all. When supplied, the launch plan defines the required strict routes
    and the canonical layout each expected target must record.
    """
    root = Path(directory)
    expected = tuple(expected_targets)
    required_routes = set(expected_routes) if expected_routes is not None else set()
    if not root.is_dir():
        return RunVerdict(
            directory=root,
            missing_targets=expected,
            unreadable=(f"{root} is not a directory",),
            expected_targets=expected,
        )

    verdicts: list[FileVerdict] = []
    layouts: dict[str, list[Any]] = {}
    unreadable: list[str] = []
    for path in sorted(root.glob("*.json")):
        payload = _load(path)
        if payload is None:
            unreadable.append(str(path))
            continue
        target_value = payload.get("target")
        target = target_value if isinstance(target_value, str) else ""
        if not target:
            unreadable.append(f"{path}: missing target")
            continue
        if target not in expected:
            # A readback for another role is not evidence for this claim, but it
            # is not a failure either; it is simply out of scope.
            continue
        layout = payload.get("canonical_layout")
        layouts.setdefault(target, []).append(layout)
        selected = tuple(selected_modules(payload))
        issues = list(strict_readiness_issues(payload))
        if not isinstance(payload.get("framework"), str) or not payload["framework"]:
            issues.append("missing framework")
        if require_strict:
            if not selected:
                issues.append("plan selects no RL-Kernel route")
            missing_routes = required_routes.difference(selected)
            if missing_routes:
                issues.append(
                    "plan is missing expected RL-Kernel routes: "
                    + ", ".join(sorted(missing_routes))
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
            )
        )

    present = {verdict.target for verdict in verdicts}
    missing = tuple(target for target in expected if target not in present)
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
    parser.add_argument("--json", action="store_true", help="Print the verdict as JSON")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    verdict = check_directory(
        args.readbacks,
        expected_targets=tuple(args.targets) if args.targets else DEFAULT_EXPECTED_TARGETS,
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
    "main",
]
