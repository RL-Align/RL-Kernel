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
ROCm runtime platform, or NPU for a module that has an Ascend route.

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

from rl_engine.integrations.common.runtime import (
    OPERATOR_EXECUTION_MODES,
    execution_platform_problem,
    strict_route_problems,
    worker_node_key,
)
from rl_engine.runtime.plan import Implementation, IntegrationPlan, OperatorAblationCase

_MODULES = ("attention", "ffn", "logp")
_FRAMEWORKS = {"training": {"megatron"}, "rollout": {"sglang", "vllm"}}
_FILE_NAME = re.compile(
    r"(?P<framework>[a-z]+)-(?P<target>[a-z]+)-(?P<pid>[0-9]+)"
    r"(?:--(?P<node_key>[A-Za-z0-9_-]{1,65})--"
    r"(?P<process_id>[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*))?\.json"
)
WorkerIdentity = tuple[int] | tuple[str, int, str]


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
    if not isinstance(node, str) or worker_node_key(node) != node_key:
        problems.append("worker.node does not match worker.node_key")
        return None, worker
    rank = worker.get("global_rank")
    if "global_rank" not in worker or (rank is not None and (type(rank) is not int or rank < 0)):
        problems.append("worker.global_rank must be a non-negative integer or null")
        return None, worker
    return (node_key, pid, process_id), worker


def _execution_record_problems(
    record: dict[str, Any],
    case: OperatorAblationCase,
    framework: str,
    target: str,
) -> list[str]:
    path = f"operators.{case.module}"
    problems = []
    for field, expected in (
        ("framework", framework),
        ("target", target),
        ("module", case.module),
        ("case_id", case.case_id),
    ):
        actual = record.get(field)
        if actual != expected:
            problems.append(f"{path}.{field}: expected {expected!r}, got {actual!r}")

    expected_implementation = case.implementation_for(target).value
    implementation = record.get("implementation")
    if implementation != expected_implementation:
        problems.append(
            f"{path}.implementation: executed as {implementation!r}, "
            f"not {expected_implementation!r}"
        )
    backend_id = record.get("backend_id")
    if not isinstance(backend_id, str) or not backend_id.strip():
        problems.append(f"{path}.backend_id: must be a non-empty string, got {backend_id!r}")
    call_count = record.get("call_count")
    if type(call_count) is not int:
        problems.append(f"{path}.call_count: must be an integer, got {call_count!r}")
    elif call_count <= 0:
        problems.append(f"{path}: execution record has non-positive call_count {call_count}")
    execution_mode = record.get("execution_mode")
    if not isinstance(execution_mode, str) or execution_mode not in OPERATOR_EXECUTION_MODES:
        problems.append(f"{path}.execution_mode: invalid execution mode {execution_mode!r}")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        problems.append(f"{path}.provenance: must be an object")
    elif expected_implementation == Implementation.PRODUCTION.value:
        platform_problem = execution_platform_problem(execution_mode, provenance)
        if platform_problem is not None:
            problems.append(f"{path}.{platform_problem}")
    return problems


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

    try:
        plan = IntegrationPlan.from_dict(payload.get("plan"))
    except ValueError as exc:
        plan = None
        problems.append(str(exc))
    cases = (
        {module: case.case_id for module, case in plan.cases.items()} if plan is not None else {}
    )

    hooks_payload = payload.get("installed_hooks")
    if not isinstance(hooks_payload, dict):
        problems.append("installed_hooks is missing or not an object")
        hooks_payload = {}
    for module, hook in hooks_payload.items():
        if module not in _MODULES:
            problems.append(f"installed_hooks has unknown module {module!r}")
        if not isinstance(hook, str) or not hook.strip():
            problems.append(f"installed_hooks.{module}: hook ID {hook!r} is not a non-empty string")
    hooks = tuple(sorted(hooks_payload))

    operators_payload = payload.get("operators")
    if not isinstance(operators_payload, dict):
        problems.append("operators is missing or not an object")
        operators_payload = {}
    operators: dict[str, str] = {}
    for module, record in operators_payload.items():
        if not isinstance(record, dict):
            problems.append(f"operators.{module}: operator record is not an object")
            continue
        operators[module] = str(record.get("backend_id", ""))
        if not require_execution or plan is None:
            continue
        case = plan.cases.get(module)
        if case is None:
            problems.append(f"operators.{module}: unknown operator")
            continue
        record_problems = _execution_record_problems(record, case, framework, expected_target)
        problems.extend(record_problems)
        if (
            not record_problems
            and case.implementation_for(expected_target) is Implementation.RL_KERNEL
        ):
            problems.extend(
                problem.description for problem in strict_route_problems(module, record)
            )

    raw_fallbacks = payload.get("fallbacks")
    if not isinstance(raw_fallbacks, list):
        problems.append("fallbacks is missing or not a list")
        fallbacks: tuple[Any, ...] = ()
    else:
        fallbacks = tuple(raw_fallbacks)

    if fallbacks:
        problems.append(f"fallbacks recorded: {list(fallbacks)}")

    if plan is not None:
        for module, case in plan.cases.items():
            if case.implementation_for(expected_target) is not Implementation.RL_KERNEL:
                continue
            if module not in hooks_payload:
                problems.append(f"{module}: RL-Kernel route selected but no installed hook")
            if require_execution and module not in operators_payload:
                problems.append(f"{module}: RL-Kernel route selected but never executed")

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
    if "readback_error" in payload:
        return None, [f"readback persistence error: {payload['readback_error']}"]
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
    execution record per RL-Kernel route and checks every reported operator against the plan.
    """
    normalized_target = str(target).strip().lower()
    if normalized_target not in _FRAMEWORKS:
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

    plans = {tuple(sorted(worker.cases.items())) for worker in workers if not worker.problems}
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
    parser.add_argument("--target", default="training", choices=tuple(_FRAMEWORKS))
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
