# SPDX-License-Identifier: Apache-2.0
"""Build a per-run AReaL manifest from the plan and worker execution snapshots."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.runtime.plan import Implementation
from rl_engine.runtime.provenance.dispatch import (
    fallback_reasons,
    resolve_backend_evidence,
    resolve_observed_phase,
)


def _requested_operators(cases: Mapping[str, Any], target: str | None) -> set[str]:
    return {
        name
        for name, case in cases.items()
        if case.get(f"{target}_implementation") == Implementation.RL_KERNEL.value
    }


def _plan_cases(plan: Any) -> Mapping[str, Any]:
    cases = plan.get("cases") if isinstance(plan, Mapping) else None
    if (
        not isinstance(cases, Mapping)
        or not cases
        or not all(isinstance(case, Mapping) for case in cases.values())
    ):
        raise ValueError("expected a non-empty plan.cases mapping of operator records")
    return cases


def _worker_dispatch(
    source: str, readback: Mapping[str, Any], plan: Mapping[str, Any]
) -> dict[str, Any]:
    cases = plan["cases"]
    canonical_layout = readback.get("canonical_layout")
    if canonical_layout is not None and not isinstance(canonical_layout, Mapping):
        raise ValueError(f"{source}: invalid canonical_layout")
    worker_plan = readback.get("plan")
    worker_cases = _plan_cases(worker_plan) if worker_plan is not None else {}
    target = readback.get("target")
    framework = readback.get("framework")
    operators = readback.get("operators", {})
    hooks = readback.get("installed_hooks", {})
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

    if target not in ("training", "rollout"):
        raise ValueError(f"{source}: missing or invalid worker target")
    if not isinstance(operators, Mapping) or not isinstance(hooks, Mapping):
        raise ValueError(f"{source}: expected operator and hook mappings")
    expected = set() if rope_readback else _requested_operators(cases, target)
    expected.update(_requested_operators(worker_cases, target))
    fallbacks = dict.fromkeys(
        (entry["module"], entry.get("reason"))
        for key in ("fallbacks", "observed_fallbacks")
        for entry in readback.get(key, ())
    )
    executed = {}
    for name, record in sorted(operators.items()):
        count = record.get("call_count", 0) if isinstance(record, Mapping) else None
        if type(count) is not int or count < 0:
            raise ValueError(f"{source}: invalid call_count for {name}")
        if count == 0:
            continue
        provenance = record.get("provenance")
        execution = dict(record)
        recorded_backend = execution.pop("observed_backend", record.get("backend_id"))
        # Older snapshots may contain only the latest execution, or a history
        # without an explicit marker for conflicting backend evidence.
        backend, ambiguous = resolve_backend_evidence(provenance, recorded_backend, framework, name)
        execution["has_ambiguous_execution"] = ambiguous or execution.get(
            "has_ambiguous_execution", False
        )
        if "observed_backends" not in execution:
            phase = resolve_observed_phase(target, execution, provenance)
            execution["observed_backends"] = (
                [{"backend": backend, "phase": phase}] if backend else []
            )
        execution["requested_implementation"] = cases.get(name, {}).get(f"{target}_implementation")
        execution["worker_requested_implementation"] = worker_cases.get(name, {}).get(
            f"{target}_implementation"
        )
        executed[name] = execution
        if "observed_fallbacks" not in readback:
            for reason in fallback_reasons(provenance):
                fallbacks.setdefault((name, reason), None)

    named_fallbacks = {module for module, reason in fallbacks if reason}
    return {
        "source": source,
        "framework": framework,
        "target": target,
        "worker_plan": worker_plan,
        "plan_matches_metadata": worker_plan == plan if worker_plan is not None else None,
        "canonical_layout": canonical_layout,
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


def _canonical_layout_matches(
    workers: Sequence[Mapping[str, Any]], layout: Mapping[str, Any]
) -> bool | None:
    """Compare reduction trees, independently of each target's physical TP."""
    recorded = [w["canonical_layout"] for w in workers if w["framework"] != "cuda-rope"]
    if not recorded:
        return None
    if any(value != recorded[0] for value in recorded):
        return False
    actual = recorded[0]
    if layout.get("canonical_layout") is not None:
        return actual == layout["canonical_layout"]
    fields = ((CANONICAL_TP_ENV, "canonical_tp"), (CANONICAL_VOCAB_ENV, "canonical_vocab_size"))
    for env, field in fields:
        expected = layout.get(env, layout.get(field))
        if expected is not None and (not actual or actual.get(env) != str(expected)):
            return False
    return True if actual else None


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
    cases = _plan_cases(plan)
    workers = [
        _worker_dispatch(source, record, plan) for source, record in sorted(readbacks.items())
    ]
    observed: dict[str, set[str]] = {"training": set(), "rollout": set()}
    requested = {target: _requested_operators(cases, target) for target in observed}
    for worker in workers:
        target = worker["target"]
        observed[target].update(worker["operators"])
        if worker["worker_plan"] is not None:
            requested[target].update(_requested_operators(worker["worker_plan"]["cases"], target))
    missing_execution_by_target = {
        target: sorted(requested[target] - operators) for target, operators in observed.items()
    }
    return {
        "schema_version": 1,
        "configuration": configuration,
        "versions": dict(versions),
        "layout": dict(layout),
        "dispatch": {
            "workers": workers,
            "canonical_layout_consistent": _canonical_layout_matches(workers, layout),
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
    parser.add_argument(
        "run_dir", type=Path, help="run directory with readback/ or launch/readback/"
    )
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
        direct = sorted((args.run_dir / "readback").glob("*.json"))
        outcome = sorted((args.run_dir / "launch" / "readback").glob("*.json"))
        if direct and outcome:
            raise ValueError("found readbacks in both readback/ and launch/readback/")
        if not direct and not outcome:
            raise ValueError("no readbacks found in readback/ or launch/readback/")
        readbacks = {path.name: _read_json_object(path) for path in direct or outcome}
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
