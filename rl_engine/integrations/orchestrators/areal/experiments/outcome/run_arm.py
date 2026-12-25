# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Launch one training-outcome run (one arm, one protocol phase, one seed) and capture it.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.run_arm \\
        --arm B0 --phase pilot_a --seed 1 --run-id pilot_a-B0-s1 --out <runs root> \\
        --model <Qwen3-8B-Base HF dir> --data <prepare_data root> --areal-root <AReaL> \\
        [--protocol protocol_v0.yaml] [--pins pins.json] [--dry-run]

Steps, mode, sampling, batch, staleness and every AReaL training key come from the protocol
(``arm_overrides(protocol, arm, phase, seed)``). ``--steps``, ``--set`` and ``--override``
exist for smoke and calibration runs; each one is recorded in ``run_spec.json`` under
``deviations_from_protocol``, and the report marks such runs.

Writes ``<out>/<run-id>/``::

    run_spec.json      the resolved RunSpec (arm, seed, layout, sampling, budget)
    arm.json           the arm definition and the launcher used
    revisions.json     AReaL / RL-Kernel / engine revisions of this process
    launch/            config.yaml, run.json, stats.jsonl, trainer.log, fileroot/ (checkpoints)
    run_record.json    written by capture after the run, also when it failed
    preset_selection.json, preset_evidence.json    B2: the preset, and whether it ran as such

The arm is a parameter. B2 needs ``--launcher adapter``, which also runs B0 and B1; its preset
comes from the protocol, and ``--groups`` replaces it for a smoke run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    capture,
    launcher,
    relaxed,
    revisions,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.arms import (
    ArmUnavailable,
    check_against_protocol,
    get_arm,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.spec import (
    build_spec,
    load_baseline,
)


def _kv(raw: str) -> tuple[str, Any]:
    key, sep, value = raw.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {raw!r}")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# RunSpec field -> the AReaL key the protocol sets for it.
KEY_FOR_FIELD = {
    "batch_size": "train_dataset.batch_size",
    "n_samples": "gconfig.n_samples",
    "max_new_tokens": "gconfig.max_new_tokens",
    "temperature": "gconfig.temperature",
    "top_p": "gconfig.top_p",
    "max_offpolicyness": "rollout.max_head_offpolicyness",
}


def protocol_run_values(
    view: ProtocolView, arm: str, phase: str, seed: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(RunSpec fields, flat AReaL overrides) of one protocol run."""

    flat = view.arm_overrides(arm, phase, seed)
    phase_spec = view.phase(phase)
    fields: dict[str, Any] = {
        "phase": phase,
        "seed": seed,
        "mode": phase_spec["rollout_mode"],
        "steps": int(phase_spec["steps"]),
        "max_prompt_length": view.max_prompt_tokens,
        "checkpoint_every": view.cadence,
        "protocol_id": view.protocol_id,
        "protocol_version": view.version,
        "model_name": view.model_name,
    }
    for field, key in KEY_FOR_FIELD.items():
        if key in flat:
            fields[field] = flat[key]
    return fields, flat


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", required=True, help="B0, B0+, B1 or B2")
    parser.add_argument("--phase", default="pilot_a", help="protocol phase (default pilot_a)")
    parser.add_argument("--seed", type=int, help="default: the phase's first seed")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True, help="runs root")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="prepare_data.py --out root")
    parser.add_argument("--areal-root", type=Path, required=True)
    parser.add_argument(
        "--base-config", type=Path, help=f"default: <areal-root>/{launcher.EXAMPLE_CONFIG}"
    )
    parser.add_argument("--baseline", type=Path, help="default: baseline_v0.yaml")
    parser.add_argument("--protocol", type=Path, help="default: protocol_v0.yaml")
    parser.add_argument("--launcher", default="prototype", choices=sorted(launcher.LAUNCHERS))
    parser.add_argument(
        "--groups",
        help="deviation: a relaxed arm runs these groups, not the protocol's preset (G1,G3,G4)",
    )
    parser.add_argument("--steps", type=int, help="deviation: override the phase's steps")
    parser.add_argument(
        "--set",
        type=_kv,
        action="append",
        default=[],
        help="deviation: RunSpec field, e.g. --set max_new_tokens=1024",
    )
    parser.add_argument(
        "--override",
        type=_kv,
        action="append",
        default=[],
        help="deviation: AReaL config key, e.g. --override actor.ppo_n_minibatches=1",
    )
    parser.add_argument("--pins", type=Path, help="refuse to launch if revisions differ")
    parser.add_argument("--timeout-minutes", type=float, default=0)
    parser.add_argument("--dry-run", action="store_true", help="write the plan only")
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="skip loading the config with AReaL's parser before launch",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    view = load_view(args.protocol)
    seed = args.seed if args.seed is not None else int(view.phase(args.phase)["seeds"][0])
    fields, flat = protocol_run_values(view, args.arm, args.phase, seed)
    deviations: dict[str, Any] = {}
    if args.steps is not None:
        fields["steps"] = deviations["steps"] = args.steps
    for field, value in args.set:
        fields[field] = deviations[field] = value
        if field in KEY_FOR_FIELD:
            flat[KEY_FOR_FIELD[field]] = value
    for key, value in args.override:
        flat[key] = deviations[key] = value
    arm = get_arm(args.arm)
    if arm.numerics == "relaxed":
        if args.groups is None:
            arm = replace(arm, preset=view.data["arms"][args.arm].get("preset"))
        else:
            names = tuple(name.strip() for name in args.groups.split(","))
            arm = replace(arm, groups=names)
            deviations["groups"] = list(names)
    elif args.groups is not None:
        raise SystemExit(f"[run_arm] --groups selects a relaxed arm's groups, not {arm.name}'s")
    baseline = load_baseline(args.baseline)
    flat = {**(baseline.get("config_overrides") or {}), **flat}
    spec = build_spec(
        run_id=args.run_id,
        arm=args.arm,
        model=str(args.model.resolve()),
        train_data=str((args.data / "dapo-math-17k").resolve()),
        baseline={k: v for k, v in baseline.items() if k != "config_overrides"},
        config_overrides=flat,
        **fields,
    )
    check_against_protocol(arm, view.data["arms"][args.arm])
    run_dir = (args.out / spec.run_id).resolve()
    if (run_dir / "launch" / "stats.jsonl").exists() and not args.dry_run:
        raise SystemExit(f"{run_dir} already has stats; pick a new --run-id")
    chosen = launcher.get_launcher(args.launcher)
    base_config_path = args.base_config or args.areal_root / launcher.EXAMPLE_CONFIG
    import yaml

    base_config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    try:
        plan = chosen.plan(
            spec, arm, run_dir, areal_root=args.areal_root.resolve(), base_config=base_config
        )
    except ArmUnavailable as exc:
        raise SystemExit(f"[run_arm] {exc}") from None

    _write_json(
        run_dir / "run_spec.json",
        {**spec.to_dict(), "deviations_from_protocol": deviations, "protocol": view.label},
    )
    _write_json(run_dir / "arm.json", {**arm.to_dict(), "launcher": chosen.name})
    if plan.selection is not None:
        _write_json(run_dir / relaxed.SELECTION_FILE, plan.selection)
    snap = revisions.snapshot(args.areal_root, model=args.model)
    _write_json(run_dir / "revisions.json", snap)
    if args.pins:
        problems = revisions.check(json.loads(args.pins.read_text()), snap)
        if problems:
            for line in problems:
                print(f"[run_arm] PIN MISMATCH {line}")
            raise SystemExit("[run_arm] revisions differ from the pins; not launching")
    if not args.no_validate:
        resolved = launcher.validate_with_areal(launcher.write_plan(plan))
        print(f"[run_arm] AReaL config OK: {json.dumps(resolved, sort_keys=True)}")
    record = launcher.execute(plan, timeout_minutes=args.timeout_minutes, dry_run=args.dry_run)
    print(f"[run_arm] {spec.run_id}: {record['status']} returncode={record['returncode']}")
    if args.dry_run:
        return 0
    captured = capture.capture(run_dir)
    capture.write_record(run_dir, captured)
    print(
        f"[run_arm] {spec.run_id}: status={captured['status']} "
        f"steps={captured['steps_completed']}/{captured['steps_planned']}"
    )
    if plan.selection is not None:
        evidence = relaxed.write_evidence(run_dir)
        print(
            f"[run_arm] {spec.run_id}: groups {evidence['status']} "
            f"{evidence['reasons'] + evidence['evidence_missing']}"
        )
    return 0 if captured["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
