# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Cross-process audit of the per-worker integration readback files.

Each Megatron worker writes a JSON file named for its framework, target, PID,
node, and process identity when the
integration is installed; this module reads a directory of those files and
answers the two questions a single-process check cannot: did every worker
install, and did every RL-Kernel route it selected actually execute.

The strict execution checks are the ones ``strict_route_problems`` also applies in
``FrameworkOperatorIntegration.assert_strict_ready``: a recorded route must use an
RL-Kernel backend, must not fall back to Triton, and must report a supported CUDA or
ROCm runtime platform.

Usage:
    python -m rl_engine.integrations.orchestrators.miles.readback DIR [--expect-workers N]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl_engine.integrations.common.runtime import strict_route_problems

_MODULES = ("attention", "ffn", "logp")
# The two characters in a case id describe training and rollout in that order, so
# the segment that predicts execution depends on which target is being audited.
_TARGET_ROUTE_INDEX = {"training": 0, "rollout": 1}
_CASE_ID_PATTERN = re.compile(r"^[PR]/[PR]$")


@dataclass(frozen=True)
class WorkerRecord:
    path: Path
    framework: str
    target: str
    pid: int | None
    cases: dict[str, str]
    hooks: tuple[str, ...]
    operators: dict[str, str]
    fallbacks: tuple[Any, ...]
    problems: tuple[str, ...]


@dataclass(frozen=True)
class AuditReport:
    directory: Path
    workers: tuple[WorkerRecord, ...]
    expected_workers: int | None
    problems: tuple[str, ...]

    @property
    def healthy(self) -> bool:
        return not self.problems and all(not worker.problems for worker in self.workers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": str(self.directory),
            "healthy": self.healthy,
            "expected_workers": self.expected_workers,
            "problems": list(self.problems),
            "workers": [
                {
                    "path": str(worker.path),
                    "framework": worker.framework,
                    "target": worker.target,
                    "pid": worker.pid,
                    "cases": worker.cases,
                    "hooks": list(worker.hooks),
                    "operators": worker.operators,
                    "fallbacks": list(worker.fallbacks),
                    "problems": list(worker.problems),
                }
                for worker in self.workers
            ],
        }


def _route_for_target(case_id: str, target: str) -> str:
    """Return the ``P``/``R`` segment that the audited target executes."""

    try:
        index = _TARGET_ROUTE_INDEX[target]
    except KeyError as exc:
        raise ValueError("target must be 'training' or 'rollout'") from exc
    return case_id.split("/")[index].strip().upper()


def _parse_name(path: Path) -> tuple[str, str, int | None, list[str]]:
    stem = path.name[: -len(".json")] if path.name.endswith(".json") else path.name
    parts = stem.split("--", 1)[0].split("-")
    pid = parts[2] if len(parts) == 3 else ""
    if not (pid.isascii() and pid.isdigit()) or int(pid) <= 0:
        return "", "", None, [f"unexpected readback file name {path.name!r}"]
    return parts[0], parts[1], int(pid), []


def _names_another_target(path: Path, target: str) -> bool:
    """Whether a well-formed file name names a known target other than ``target``."""

    _, file_target, _, name_problems = _parse_name(path)
    return not name_problems and file_target in _TARGET_ROUTE_INDEX and file_target != target


def _plan_cases(payload: dict[str, Any], problems: list[str]) -> dict[str, str]:
    """Read the plan strictly; every malformed shape becomes an audit problem."""

    plan = payload.get("plan")
    if not isinstance(plan, dict):
        problems.append("plan is missing or not an object")
        return {}
    cases_payload = plan.get("cases")
    if not isinstance(cases_payload, dict):
        problems.append("plan.cases is missing or not an object")
        return {}
    cases: dict[str, str] = {}
    for module, case in cases_payload.items():
        name = str(module)
        if not isinstance(case, dict):
            problems.append(f"{name}: case record is not an object")
            cases[name] = ""
            continue
        raw_case_id = case.get("case_id")
        case_id = raw_case_id.strip() if isinstance(raw_case_id, str) else ""
        if not _CASE_ID_PATTERN.match(case_id):
            problems.append(
                f"{name}: invalid case_id {raw_case_id!r}; expected one of " "P/P, P/R, R/P or R/R"
            )
        cases[name] = case_id
    return cases


def _validate_framework(
    payload: dict[str, Any],
    file_framework: str,
    expected_target: str,
    problems: list[str],
) -> None:
    """Require the payload to agree with the file name and with Megatron."""

    raw_framework = payload.get("framework")
    if not isinstance(raw_framework, str) or not raw_framework.strip():
        problems.append("framework is missing or not a non-empty string")
        return
    framework = raw_framework.strip()
    if file_framework and framework != file_framework:
        problems.append(
            f"payload framework {framework!r} does not match file name "
            f"framework {file_framework!r}"
        )
    if expected_target == "training" and framework != "megatron":
        problems.append(f"training readback framework must be 'megatron', got {framework!r}")


def _worker_record(
    path: Path,
    payload: dict[str, Any],
    expected_target: str,
    require_execution: bool,
) -> WorkerRecord:
    framework, target, pid, problems = _parse_name(path)
    if target and target != expected_target:
        problems.append(f"file name target {target!r} is not {expected_target!r}")
    _validate_framework(payload, framework, expected_target, problems)
    payload_target = payload.get("target")
    if not isinstance(payload_target, str) or not payload_target:
        problems.append("target is missing or not a non-empty string")
    elif payload_target != expected_target:
        problems.append(f"payload target {payload_target!r} is not {expected_target!r}")

    cases = _plan_cases(payload, problems)
    if set(cases) != set(_MODULES):
        problems.append(f"plan modules are {sorted(cases)}, expected {list(_MODULES)}")

    hooks_payload = payload.get("installed_hooks")
    if not isinstance(hooks_payload, dict):
        problems.append("installed_hooks is missing or not an object")
        hooks_payload = {}
    hooks = tuple(sorted(str(module) for module in hooks_payload))

    operators_payload = payload.get("operators")
    if not isinstance(operators_payload, dict):
        problems.append("operators is missing or not an object")
        operators_payload = {}
    operators: dict[str, str] = {}
    for module, record in operators_payload.items():
        name = str(module)
        if not isinstance(record, dict):
            problems.append(f"{name}: operator record is not an object")
            continue
        operators[name] = str(record.get("backend_id", ""))

    raw_fallbacks = payload.get("fallbacks")
    if not isinstance(raw_fallbacks, list):
        problems.append("fallbacks is missing or not a list")
        fallbacks: tuple[Any, ...] = ()
    else:
        fallbacks = tuple(raw_fallbacks)
        if fallbacks:
            problems.append(f"fallbacks recorded: {list(fallbacks)}")

    for module, case_id in cases.items():
        if not _CASE_ID_PATTERN.match(case_id):
            continue
        if _route_for_target(case_id, expected_target) != "R":
            continue
        hook = hooks_payload.get(module)
        if module not in hooks_payload:
            problems.append(f"{module}: RL-Kernel route selected but no installed hook")
        elif not isinstance(hook, str) or not hook.strip():
            problems.append(
                f"{module}: RL-Kernel route selected but installed hook {hook!r} "
                "is not a non-empty string"
            )
        if not require_execution:
            continue
        record = operators_payload.get(module)
        if not isinstance(record, dict):
            problems.append(f"{module}: RL-Kernel route selected but never executed")
            continue
        problems.extend(problem.description for problem in strict_route_problems(module, record))

    return WorkerRecord(
        path=path,
        framework=framework,
        target=target,
        pid=pid,
        cases=cases,
        hooks=hooks,
        operators=operators,
        fallbacks=fallbacks,
        problems=tuple(problems),
    )


def _load(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"unreadable readback file: {exc}"]
    if not isinstance(payload, dict):
        return None, ["readback file is not a JSON object"]
    return payload, []


def audit_readbacks(
    directory: str | Path,
    *,
    expected_workers: int | None = None,
    target: str = "training",
    require_execution: bool = False,
) -> AuditReport:
    """Audit every readback file in ``directory`` for one training target.

    By default this checks the installation of ``target`` only: files named for
    another known target are ignored, every expected worker left a file under its own
    PID, the workers agree on one plan, no fallback was recorded, and each RL-Kernel
    route has an installed hook. ``require_execution`` additionally demands an
    execution record per RL-Kernel route, which is only meaningful once training has
    run.
    """
    normalized_target = str(target).strip().lower()
    if normalized_target not in _TARGET_ROUTE_INDEX:
        raise ValueError(f"target must be 'training' or 'rollout', got {target!r}")
    root = Path(directory)
    paths = sorted(root.glob("*.json")) if root.is_dir() else []
    paths = [path for path in paths if not _names_another_target(path, normalized_target)]
    problems: list[str] = []
    if not root.is_dir():
        problems.append(f"readback directory {root} does not exist")
    elif not paths:
        problems.append(f"no readback files in {root}")

    workers: list[WorkerRecord] = []
    for path in paths:
        payload, load_problems = _load(path)
        if payload is None:
            workers.append(
                WorkerRecord(
                    path=path,
                    framework="",
                    target="",
                    pid=None,
                    cases={},
                    hooks=(),
                    operators={},
                    fallbacks=(),
                    problems=tuple(load_problems),
                )
            )
            continue
        workers.append(_worker_record(path, payload, normalized_target, require_execution))

    plans = {tuple(sorted(worker.cases.items())) for worker in workers if worker.cases}
    if len(plans) > 1:
        problems.append("workers disagree on the integration plan")

    workers_by_pid: dict[int, list[WorkerRecord]] = {}
    for worker in workers:
        if worker.pid is not None:
            workers_by_pid.setdefault(worker.pid, []).append(worker)
    duplicated = any(len(group) > 1 for group in workers_by_pid.values())
    for pid, group in sorted(workers_by_pid.items()):
        if len(group) > 1:
            problems.append(
                f"duplicate worker readback files for pid {pid}: "
                + ", ".join(worker.path.name for worker in group)
            )
    if expected_workers is not None:
        if len(workers_by_pid) != expected_workers:
            problems.append(
                f"expected {expected_workers} distinct worker PIDs, found {len(workers_by_pid)}"
            )
        elif len(paths) != expected_workers and not duplicated:
            problems.append(
                f"expected {expected_workers} worker readback files, found {len(paths)}"
            )

    return AuditReport(
        directory=root,
        workers=tuple(workers),
        expected_workers=expected_workers,
        problems=tuple(problems),
    )


def _format_table(report: AuditReport) -> str:
    header = f"{'file':<44} {'pid':>7} {'target':<9} {'plan':<22} {'hooks':>5} {'ops':>4}  status"
    lines = [header, "-" * len(header)]
    for worker in report.workers:
        plan = " ".join(f"{module}={worker.cases.get(module, '?')}" for module in _MODULES)
        status = "ok" if not worker.problems else "; ".join(worker.problems)
        lines.append(
            f"{worker.path.name:<44} {worker.pid if worker.pid is not None else '-':>7} "
            f"{worker.target:<9} {plan:<22} {len(worker.hooks):>5} "
            f"{len(worker.operators):>4}  {status}"
        )
    lines.append("")
    healthy = sum(1 for worker in report.workers if not worker.problems)
    lines.append(f"{healthy}/{len(report.workers)} workers healthy")
    if report.problems:
        lines.append("")
        lines.extend(f"PROBLEM: {problem}" for problem in report.problems)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Miles worker readback files for one integration plan."
    )
    parser.add_argument("directory", help="directory holding worker readback JSON files")
    parser.add_argument("--expect-workers", type=int, default=None)
    parser.add_argument("--target", default="training", choices=tuple(_TARGET_ROUTE_INDEX))
    parser.add_argument(
        "--require-execution",
        action="store_true",
        help="also require an execution record for every RL-Kernel route",
    )
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = parser.parse_args(argv)

    report = audit_readbacks(
        args.directory,
        expected_workers=args.expect_workers,
        target=args.target,
        require_execution=args.require_execution,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(_format_table(report))
    return 0 if report.healthy else 1


if __name__ == "__main__":
    sys.exit(main())
