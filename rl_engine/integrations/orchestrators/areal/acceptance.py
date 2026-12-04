# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run task 4's two arms and report what each one produced.

The acceptance line in issue #872 is comparative -- "sync and async runs pass with
zero same-version mismatches in strict; native arm unchanged" -- so the thing worth
automating is not a pass/fail but the pair: run the same configuration twice, once
with the integration off and once strict, and lay the two readbacks side by side.

This module only orchestrates: it calls :func:`launch.main` for each arm and then
summarises the readback directory each arm wrote. Judging those readbacks is
:mod:`verify`'s job, and comparing two runs is task 9's.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Callable, Mapping, Sequence

from rl_engine.integrations.orchestrators.areal import launch

DEFAULT_MODES = ("off", "strict")
COMPARISON_NAME = "acceptance.json"


def summarise(readbacks: pathlib.Path) -> dict[str, Any]:
    """What one arm left behind: per-target file counts, calls and backends."""
    rows: dict[str, Any] = {
        "files": 0,
        "targets": {},
        "calls": {},
        "backends": {},
        "plans": {},
    }
    for path in sorted(readbacks.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        target = str(payload.get("target", "?"))
        rows["files"] += 1
        rows["targets"][target] = rows["targets"].get(target, 0) + 1
        cases = payload.get("plan", {}).get("cases", {})
        rows["plans"][target] = {module: case.get("case_id") for module, case in cases.items()}
        for module, operator in payload.get("operators", {}).items():
            key = f"{target}/{module}"
            rows["calls"][key] = operator.get("call_count")
            rows["backends"][key] = operator.get("backend_id")
    return rows


def run_arms(
    *,
    areal_config: pathlib.Path,
    work_dir: pathlib.Path,
    modes: Sequence[str] = DEFAULT_MODES,
    script: str | None = None,
    run: Callable[[Sequence[str], Mapping[str, str]], int] | None = None,
) -> dict[str, Any]:
    """Run each mode into its own directory and return {mode: summary}."""
    result: dict[str, Any] = {"modes": {}, "config": str(areal_config)}
    for mode in modes:
        arm = work_dir / mode
        readbacks = arm / "readbacks"
        readbacks.mkdir(parents=True, exist_ok=True)
        argv = [
            "--areal-config",
            str(areal_config),
            "--mode",
            mode,
            "--readback-dir",
            str(readbacks),
            "--work-dir",
            str(arm / "generated"),
        ]
        if script:
            argv += ["--script", script]
        exit_code = launch.main(argv, run=run)
        summary = summarise(readbacks)
        summary["exit_code"] = exit_code
        result["modes"][mode] = summary
    comparison = work_dir / COMPARISON_NAME
    comparison.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["comparison"] = str(comparison)
    return result


def describe(result: Mapping[str, Any]) -> str:
    """One line per arm: what it wrote, how often each route ran, on which backend."""
    lines: list[str] = []
    for mode, summary in result.get("modes", {}).items():
        lines.append(
            f"{mode:>7}: exit={summary['exit_code']} files={summary['files']} "
            f"targets={summary['targets']}"
        )
        if summary["calls"]:
            lines.append(f"{'':>7}  calls={summary['calls']}")
            lines.append(f"{'':>7}  backends={summary['backends']}")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str]) -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m rl_engine.integrations.orchestrators.areal.acceptance",
        description="Run the native and strict arms of one AReaL configuration.",
    )
    parser.add_argument("--areal-config", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--script", default=None)
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES))
    return parser.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    modes = tuple(mode.strip() for mode in args.modes.split(",") if mode.strip())
    result = run_arms(
        areal_config=pathlib.Path(args.areal_config),
        work_dir=pathlib.Path(args.work_dir),
        modes=modes,
        script=args.script,
    )
    print(describe(result))
    print(f"comparison: {result['comparison']}")
    return 0


__all__ = ["COMPARISON_NAME", "DEFAULT_MODES", "describe", "main", "run_arms", "summarise"]


if __name__ == "__main__":
    raise SystemExit(main())
