# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run the AReaL acceptance matrix and record launch and verification results."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Callable, Mapping, Sequence

from rl_engine.integrations.orchestrators.areal import launch
from rl_engine.integrations.orchestrators.areal.config import MODES, VARIANTS
from rl_engine.integrations.orchestrators.areal.injection import STRATEGIES
from rl_engine.integrations.orchestrators.areal.preflight import validate_output_paths
from rl_engine.integrations.orchestrators.areal.verify import RunVerdict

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
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("readback must be an object")
            if not isinstance(payload.get("target"), str) or not payload["target"]:
                raise ValueError("readback has no target")
            if not isinstance(payload.get("framework"), str) or not payload["framework"]:
                raise ValueError("readback has no framework")
            if not isinstance(payload.get("installed_hooks"), dict) or not isinstance(
                payload.get("fallbacks"), list
            ):
                raise ValueError("readback has invalid hooks or fallbacks")
            plan = payload.get("plan")
            operators = payload.get("operators")
            if (
                not isinstance(plan, dict)
                or not isinstance(plan.get("cases"), dict)
                or not plan["cases"]
            ):
                raise ValueError("readback has invalid plan cases")
            if (
                not isinstance(operators, dict)
                or any(not isinstance(value, dict) for value in operators.values())
                or any(not isinstance(value, dict) for value in plan["cases"].values())
            ):
                raise ValueError("readback has invalid operators or cases")
            if any(not isinstance(case.get("case_id"), str) for case in plan["cases"].values()):
                raise ValueError("readback has incomplete cases")
            if any(
                type(operator.get("call_count")) is not int
                or operator["call_count"] < 0
                or not isinstance(operator.get("backend_id"), str)
                for operator in operators.values()
            ):
                raise ValueError("readback has invalid operator evidence")
        except (OSError, UnicodeError, ValueError) as error:
            rows.setdefault("errors", []).append(f"{path}: {error}")
            continue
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
    variants: Mapping[str, pathlib.Path] | None = None,
    real_vocab_size: int | None = None,
    canonical_vocab_size: int | None = None,
    canonical_tp: int | None = None,
    injection: str = "auto",
    areal_overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Run every (variant, mode) pair into its own directory.

    The acceptance line is a matrix, not a single comparison: the two arithmetic
    arms crossed with the scheduling variants a run can use (synchronous and
    asynchronous rollout).  ``variants`` maps a name to a configuration; with none
    given the single configuration is used and the arms are named by mode alone.
    Explicit vocabulary sizes apply to strict arms. The launcher resolves omitted sizes.
    """
    configurations: Mapping[str, pathlib.Path] = (
        {"": areal_config} if not variants else dict(variants)
    )
    comparison = work_dir / COMPARISON_NAME
    inputs = (areal_config, *configurations.values())
    outputs = [(COMPARISON_NAME, comparison)]
    directories = [("--work-dir", work_dir)]
    validate_output_paths(inputs=inputs, outputs=outputs, directories=directories)
    for variant, config in configurations.items():
        additional = launch.strategy_artifacts(config, injection, areal_overrides)
        for mode in modes:
            label = f"{mode}-{variant}" if variant else mode
            arm = work_dir / label
            generated = arm / "generated"
            directories.extend((("--readback-dir", arm / "readbacks"), ("--work-dir", generated)))
            artifacts = launch.generated_paths(
                generated / launch.CONFIG_YAML_NAME,
                default_output=True,
                additional=additional,
            )
            outputs.extend((f"{label} {kind}", path) for kind, path in artifacts.items())
    validate_output_paths(inputs=inputs, outputs=outputs, directories=directories)

    strict_args: list[str] = []
    if canonical_tp is not None:
        strict_args.extend(("--canonical-tp", str(canonical_tp)))
    if real_vocab_size is not None:
        strict_args.extend(("--real-vocab-size", str(real_vocab_size)))
    if canonical_vocab_size is not None:
        strict_args.extend(("--canonical-vocab-size", str(canonical_vocab_size)))

    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"arms": {}, "configs": {}, "modes": list(modes)}
    for variant, config in configurations.items():
        result["configs"][variant or "base"] = str(config)
        for mode in modes:
            label = f"{mode}-{variant}" if variant else mode
            arm = work_dir / label
            readbacks = arm / "readbacks"
            readbacks.mkdir(parents=True, exist_ok=True)
            argv = [
                "--areal-config",
                str(config),
                "--mode",
                mode,
                "--injection",
                injection,
                "--readback-dir",
                str(readbacks),
                "--work-dir",
                str(arm / "generated"),
            ]
            if script:
                argv += ["--script", script]
            for override in areal_overrides:
                argv.extend(("--areal-override", override))
            if mode == "strict":
                argv.extend(strict_args)
                if variant in VARIANTS:
                    argv.extend(("--variant", variant))
            verdicts: list[RunVerdict] = []
            launch_error: str | None
            try:
                exit_code = launch.main(argv, run=run, on_verify=verdicts.append)
            except (OSError, ValueError, SystemExit) as error:
                print(f"{label}: {error}", file=sys.stderr)
                exit_code = 1
                launch_error = str(error)
            else:
                launch_error = None

            summary = summarise(readbacks)
            if launch_error is not None:
                summary.setdefault("errors", []).append(f"launch: {launch_error}")
            if summary.get("errors"):
                exit_code = exit_code or 1
            if verdicts:
                summary["verify"] = verdicts[0].to_dict()
            summary["exit_code"] = exit_code
            summary["mode"] = mode
            summary["variant"] = variant or "base"
            result["arms"][label] = summary
    comparison.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["comparison"] = str(comparison)
    return result


def describe(result: Mapping[str, Any]) -> str:
    """One line per arm: what it wrote, how often each route ran, on which backend."""
    lines: list[str] = []
    for label, summary in result.get("arms", {}).items():
        lines.append(
            f"{label:>14}: exit={summary['exit_code']} files={summary['files']} "
            f"targets={summary['targets']}"
        )
        if summary["calls"]:
            lines.append(f"{'':>14}  calls={summary['calls']}")
            lines.append(f"{'':>14}  backends={summary['backends']}")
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
    parser.add_argument("--injection", choices=STRATEGIES, default="auto")
    parser.add_argument("--canonical-tp", type=int)
    parser.add_argument("--areal-override", action="append", default=[], metavar="KEY=VAL")
    parser.add_argument(
        "--real-vocab-size", type=int, help="Real vocabulary size forwarded to strict arms"
    )
    parser.add_argument(
        "--canonical-vocab-size",
        type=int,
        help="Canonical padded vocabulary size forwarded to strict arms",
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="NAME[=CONFIG]",
        help="add default, strict-no-attention, or a named configuration; repeatable",
    )
    return parser.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    modes = tuple(mode.strip() for mode in args.modes.split(",") if mode.strip())
    if not modes or any(mode not in MODES for mode in modes) or len(set(modes)) != len(modes):
        raise SystemExit(f"--modes expects distinct values from {', '.join(MODES)}")
    variants: dict[str, pathlib.Path] = {}
    for item in args.variant:
        name, separator, path = item.partition("=")
        if not name.replace("-", "").replace("_", "").isalnum() or name in variants:
            raise SystemExit(f"invalid or duplicate --variant name: {name!r}")
        if not separator and name in VARIANTS:
            path = args.areal_config
        if not path:
            raise SystemExit(f"--variant expects {', '.join(VARIANTS)} or NAME=CONFIG")
        variants[name] = pathlib.Path(path)
    result = run_arms(
        areal_config=pathlib.Path(args.areal_config),
        work_dir=pathlib.Path(args.work_dir),
        modes=modes,
        script=args.script,
        variants=variants or None,
        real_vocab_size=args.real_vocab_size,
        canonical_vocab_size=args.canonical_vocab_size,
        canonical_tp=args.canonical_tp,
        injection=args.injection,
        areal_overrides=args.areal_override,
    )
    print(describe(result))
    print(f"comparison: {result['comparison']}")
    return int(any(arm["exit_code"] != 0 for arm in result["arms"].values()))


__all__ = ["COMPARISON_NAME", "DEFAULT_MODES", "describe", "main", "run_arms", "summarise"]


if __name__ == "__main__":
    raise SystemExit(main())
