# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Cross-process audit of the per-worker integration readback files.

Each worker writes ``<framework>-<target>-<pid>--<node-key>--<process-id>.json`` when the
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

from rl_engine.integrations.common.runtime import strict_route_problems, worker_node_key

_MODULES = ("attention", "ffn", "logp")
# The two characters in a case id describe training and rollout in that order, so
# the segment that predicts execution depends on which target is being audited.
_TARGET_ROUTE_INDEX = {"training": 0, "rollout": 1}
_FRAMEWORKS = {"training": {"megatron"}, "rollout": {"sglang", "vllm"}}
_FILE_NAME = re.compile(
    r"(?P<framework>[a-z]+)-(?P<target>[a-z]+)-(?P<pid>[0-9]+)"
    r"(?:--(?P<node_key>[A-Za-z0-9_-]{1,65})--"
    r"(?P<process_id>[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*))?\.json"
)
WorkerIdentity = tuple[int] | tuple[str, int, str]

_CASE_ID_PATTERN = re.compile(r"^[PR]/[PR]$")


@dataclass(frozen=True)
class WorkerRecord:
    path: Path
    framework: str
    target: str
    pid: int | None
    identity: WorkerIdentity | None
    worker: dict[str, Any] | None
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
                    "worker": worker.worker,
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


def _names_another_target(path: Path, target: str) -> bool:
    match = _FILE_NAME.fullmatch(path.name)
    if match is None:
        return False
    framework, file_target = match.group("framework", "target")
    return framework in _FRAMEWORKS.get(file_target, ()) and file_target != target


def _worker_identity(
    payload: dict[str, Any],
    pid: int,
    node_key: str | None,
    process_id: str | None,
    problems: list[str],
) -> tuple[WorkerIdentity | None, dict[str, Any] | None]:
    if node_key is None or process_id is None:
        if "worker" in payload:
            problems.append("legacy file name cannot carry a structured worker identity")
            return None, None
        return (pid,), None

    worker = payload.get("worker")
    if not isinstance(worker, dict):
        problems.append("structured file name requires a worker object")
        return None, None
    for key, value in (("pid", pid), ("node_key", node_key), ("process_id", process_id)):
        actual = worker.get(key)
        if type(actual) is not type(value) or actual != value:
            problems.append(f"worker.{key} {actual!r} does not match file name {value!r}")
            return None, worker
    node = worker.get("node")
    if not isinstance(node, str) or not node or worker_node_key(node) != node_key:
        problems.append("worker.node does not match worker.node_key")
        return None, worker
    rank = worker.get("global_rank")
    if "global_rank" not in worker or (rank is not None and (type(rank) is not int or rank < 0)):
        problems.append("worker.global_rank must be a non-negative integer or null")
        return None, worker
    return (node_key, pid, process_id), worker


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


def _worker_record(
    path: Path,
    payload: dict[str, Any],
    expected_target: str,
    require_execution: bool,
) -> WorkerRecord:
    problems: list[str] = []
    match = _FILE_NAME.fullmatch(path.name)
    framework, target, pid = "", "", None
    identity, worker = None, None
    if match is None or int(match["pid"]) <= 0:
        problems.append(f"unexpected readback file name {path.name!r}")
    else:
        framework, target = match.group("framework", "target")
        pid = int(match["pid"])
        identity, worker = _worker_identity(
            payload, pid, match["node_key"], match["process_id"], problems
        )
        if target != expected_target:
            problems.append(f"file name target {target!r} is not {expected_target!r}")
        if framework not in _FRAMEWORKS[expected_target]:
            allowed = ", ".join(repr(name) for name in sorted(_FRAMEWORKS[expected_target]))
            problems.append(
                f"{expected_target} readback framework must be {allowed}, got {framework!r}"
            )
        for field, value in (("framework", framework), ("target", target)):
            actual = payload.get(field)
            if not isinstance(actual, str) or not actual:
                problems.append(f"{field} is missing or not a non-empty string")
            elif actual != value:
                problems.append(
                    f"payload {field} {actual!r} does not match file name {field} {value!r}"
                )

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
        identity=identity,
        worker=worker,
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
    """Audit every readback file in ``directory`` for one target.

    By default this checks the installation of ``target`` only: files named for
    another known target are ignored, every expected worker left a file under its own
    identity, the workers agree on one plan, no fallback was recorded, and each RL-Kernel
    route has an installed hook. ``require_execution`` additionally demands an
    execution record per RL-Kernel route, which is meaningful once the target has run.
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
                    identity=None,
                    worker=None,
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

    by_identity: dict[WorkerIdentity, list[str]] = {}
    by_pid: dict[int, list[str]] = {}
    for record in workers:
        if record.identity is not None and record.pid is not None:
            by_identity.setdefault(record.identity, []).append(record.path.name)
            by_pid.setdefault(record.pid, []).append(record.path.name)
    for identity, filenames in by_identity.items():
        if len(filenames) > 1:
            problems.append(f"duplicate worker identity {identity!r}: " + ", ".join(filenames))
    for pid, filenames in by_pid.items():
        legacy = by_identity.get((pid,), [])
        if legacy and len(filenames) > len(legacy):
            problems.append(
                f"ambiguous legacy and structured readbacks for pid {pid}: " + ", ".join(filenames)
            )
    if expected_workers is not None and len(by_identity) != expected_workers:
        problems.append(f"expected {expected_workers} distinct workers, found {len(by_identity)}")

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
    parser.add_argument("directory", help="directory holding worker readback files")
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
