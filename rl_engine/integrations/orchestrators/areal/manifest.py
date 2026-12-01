# SPDX-License-Identifier: Apache-2.0
"""Build a per-run AReaL manifest from the plan and worker execution snapshots."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from rl_engine.runtime.plan import Implementation
from rl_engine.runtime.provenance.dispatch import fallback_reasons, resolve_observed_backend


def _requested_operators(cases: Mapping[str, Any], target: str | None) -> set[str]:
    return {
        name
        for name, case in cases.items()
        if case.get(f"{target}_implementation") == Implementation.RL_KERNEL.value
    }


def _observed_phase(
    execution: Mapping[str, Any], provenance: object, target: str | None
) -> str | None:
    if target == "training":
        return "train"
    for record in (execution, provenance):
        if isinstance(record, Mapping):
            phase = record.get("phase") or record.get("attention_mode")
            if phase in ("train", "prefill", "decode"):
                return phase
    return None


def _worker_dispatch(
    source: str, readback: Mapping[str, Any], plan: Mapping[str, Any]
) -> dict[str, Any]:
    target = readback.get("target")
    framework = readback.get("framework")
    operators = readback.get("operators", {})
    hooks = readback.get("installed_hooks", {})
    cases = plan.get("cases", {})
    # The prototype writes separate RoPE first-call records with no generic hooks.
    rope_readback = readback.get("module") == "rope" and readback.get("role") in (
        "training",
        "rollout",
    )
    if rope_readback:
        target = readback["role"]
        framework = "cuda-rope"
        operators = {}
        if readback.get("first_call") is True:
            operators["rope"] = {"backend_id": readback.get("backend_id"), "call_count": 1}

    expected = set() if rope_readback else _requested_operators(cases, target)
    fallbacks = dict.fromkeys(
        (entry["module"], entry.get("reason"))
        for key in ("fallbacks", "observed_fallbacks")
        for entry in readback.get(key, ())
    )
    executed = {}
    for name, record in sorted(operators.items()):
        if record.get("call_count", 0) <= 0:
            continue
        provenance = record.get("provenance")
        execution = dict(record)
        if "observed_backend" in execution:
            backend = execution.pop("observed_backend")
        else:
            backend = resolve_observed_backend(
                provenance, execution.get("backend_id"), framework, name
            )
        execution["observed_backends"] = (
            [{"backend": backend, "phase": _observed_phase(execution, provenance, target)}]
            if backend
            else []
        )
        execution["requested_implementation"] = cases.get(name, {}).get(f"{target}_implementation")
        executed[name] = execution
        if "observed_fallbacks" not in readback:
            for reason in fallback_reasons(provenance):
                fallbacks.setdefault((name, reason), None)

    named_fallbacks = {module for module, reason in fallbacks if reason}
    return {
        "source": source,
        "framework": framework,
        "target": target,
        "worker_plan": readback.get("plan"),
        "installed_hooks": dict(hooks),
        "operators": executed,
        "missing_hooks": sorted(expected - hooks.keys()),
        "missing_execution": sorted((expected | hooks.keys()) - executed.keys()),
        "fallbacks": [
            {"module": module, "reason": reason}
            for module, reason in fallbacks
            if reason or module not in named_fallbacks
        ],
    }


def build_run_manifest(
    *,
    configuration: Mapping[str, Any],
    versions: Mapping[str, str],
    layout: Mapping[str, Any],
    readbacks: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize a serialized consistency selection, dispatch snapshots, and fallbacks."""
    configuration = dict(configuration)
    if configuration.get("overrides"):
        configuration["validated"] = False
    plan = configuration["integration_plan"]
    workers = [
        _worker_dispatch(source, record, plan) for source, record in sorted(readbacks.items())
    ]
    observed = {"training": set(), "rollout": set()}
    for worker in workers:
        target = worker["target"]
        if target in observed:
            observed[target].update(worker["operators"])
    cases = plan.get("cases", {})
    missing_execution_by_target = {
        target: sorted(_requested_operators(cases, target) - operators)
        for target, operators in observed.items()
    }
    return {
        "schema_version": 1,
        "configuration": configuration,
        "versions": dict(versions),
        "layout": dict(layout),
        "dispatch": {
            "workers": workers,
            "missing_targets": sorted(
                target for target, operators in observed.items() if not operators
            ),
            "missing_execution_by_target": missing_execution_by_target,
        },
    }


def write_run_manifest(run_dir: Path, manifest: Mapping[str, Any]) -> Path:
    """Publish a complete JSON file in the run directory and return its path."""
    text = json.dumps(dict(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n"
    run_dir.mkdir(parents=True, exist_ok=True)
    destination = run_dir / "run_manifest.json"
    pending = NamedTemporaryFile(
        dir=run_dir, suffix=".tmp", mode="w", encoding="utf-8", newline="\n", delete=False
    )
    temporary = Path(pending.name)
    try:
        with pending:
            pending.write(text)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write an AReaL run manifest from worker readbacks."
    )
    parser.add_argument("run_dir", type=Path, help="run directory containing readback/*.json")
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="JSON with configuration (ConsistencySelection.to_dict()), versions, and layout",
    )
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        parser.error(f"run directory does not exist: {args.run_dir}")
    try:
        metadata = _read_json_object(args.metadata)
        for key in ("configuration", "versions", "layout"):
            if not isinstance(metadata.get(key), dict):
                raise ValueError(f"{args.metadata}: expected an object for {key!r}")
        readbacks = {
            path.name: _read_json_object(path)
            for path in (args.run_dir / "readback").glob("*.json")
        }
        manifest = build_run_manifest(
            configuration=metadata["configuration"],
            versions=metadata["versions"],
            layout=metadata["layout"],
            readbacks=readbacks,
        )
        output = write_run_manifest(args.run_dir, manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
