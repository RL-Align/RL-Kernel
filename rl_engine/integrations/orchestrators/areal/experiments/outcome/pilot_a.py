# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Launch one pilot-a arm (task 18) with a matched-controls preflight and the strict gate.

Pilot a (protocol ``phases.pilot_a``): B0 native (fused kernels) against B1 strict (G1-G5),
async, seed 1, 300 updates. Both arms launch through ``run_arm`` with the same protocol,
baseline, data, model and pins; this wrapper adds what a comparison needs on top:

1. **Preflight** (before any GPU time): ``run_arm --dry-run`` writes the arm's resolved run
   spec, AReaL config and revisions to ``<run>/preflight/<run-id>/``; ``matching.compare``
   checks them against the reference run (B0 of the same phase and seed, or, before B0 has
   run, B0's own dry-run plan). Any difference outside the arm-only keys stops the launch
   (exit 2) with ``<run>/matching-preflight.json``.
2. **Launch**: ``run_arm`` unchanged.
3. **After the run**: ``consistency.json`` (strict arms: the same-version zero-mismatch gate;
   native arms: the observed mismatch) and ``matching.json`` (the launched config against the
   reference). Exit 1 if the run failed, the gate failed or the run is not matched.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_a \\
        --arm B1 --run-id pilot_a-B1-s1 --out <runs root> --reference <runs root>/pilot_a-B0-s1 \\
        [--reference-tree <B0's RL-Kernel tree>] [--allow-revision-key rl_kernel.git ...] \\
        -- --model <ckpt> --data <data> --areal-root <AReaL> --pins pins.json [run_arm options]

Everything after ``--`` goes to ``run_arm`` as it is (``--phase``/``--seed`` default to
the arm's phase and that phase's seed). The arm is a parameter: B2 (pilot b, task 19) uses the
same command with ``--launcher adapter``. Pilot a's B0 is its reference, so the differences the
pilot summary exempts for B2 (``pilot_summary.B2_EXPECTED``) are listed and not counted.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    consistency_gate,
    matching,
    pilot_summary,
    run_arm,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.spec import REPO_ROOT

PREFLIGHT = "preflight"
EXIT_NOT_MATCHED = 2


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def _strip(argv: list[str], *names: str) -> list[str]:
    """``argv`` without ``--name value`` / ``--name=value`` for the given names."""

    out: list[str] = []
    skip = False
    for item in argv:
        if skip:
            skip = False
            continue
        if item in names:
            skip = True
            continue
        if any(item.startswith(f"{name}=") for name in names):
            continue
        out.append(item)
    return out


def _protocol(argv: list[str]) -> dict[str, Any]:
    from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol

    known, _ = run_arm.build_parser().parse_known_args(
        ["--arm", "x", "--run-id", "x", "--out", ".", "--model", ".", "--data", ".",
         "--areal-root", ".", *argv]
    )  # fmt: skip
    return load_protocol(known.protocol)


def dry_run(arm: str, run_id: str, root: Path, passthrough: list[str]) -> Path:
    """``run_arm --dry-run`` of one arm into ``root/<run_id>``; returns that directory."""

    target = root / run_id
    if target.exists():
        shutil.rmtree(target)
    code = run_arm.main(
        ["--arm", arm, "--run-id", run_id, "--out", str(root), *passthrough, "--dry-run"]
    )
    if code != 0:
        raise SystemExit(f"[pilot_a] dry run of {arm} failed (exit {code})")
    _write(target / "code_fingerprint.json", matching.code_fingerprint(REPO_ROOT))
    return target


def compare(
    args: argparse.Namespace,
    reference: matching.RunArtefacts,
    candidate: matching.RunArtefacts,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Matched controls; pilot b's B2 against pilot a's B0 goes through the summary's exemptions.

    In any other phase the arms run from one tree, so B2 gets no exemption there.
    """

    result = matching.compare(
        reference, candidate, protocol=protocol, allow_revision_keys=args.allow_revision_key
    )
    if args.arm != "B2" or candidate.spec.get("phase") != pilot_summary.PHASE_OF_ARM["B2"]:
        return result
    problem = pilot_summary.b2_areal_problem(candidate.revisions)
    if problem:
        control = result["controls"]["software_revisions"]
        control["differences"].append(
            {"key": "revisions.areal.commit", "reference": "a recorded commit", "candidate": None}
        )
        result["notes"].append(problem)
    return pilot_summary.b2_view(result)


def preflight(
    args: argparse.Namespace, passthrough: list[str], protocol: dict[str, Any]
) -> dict[str, Any]:
    run_dir = args.out / args.run_id
    root = run_dir / PREFLIGHT
    candidate = matching.RunArtefacts.from_dir(dry_run(args.arm, args.run_id, root, passthrough))
    if args.reference is not None:
        if not (args.reference / "run_spec.json").is_file():
            raise SystemExit(f"[pilot_a] reference {args.reference} has no run_spec.json")
        reference = matching.RunArtefacts.from_dir(args.reference, tree=args.reference_tree)
        source = "run"
    else:
        # No B0 run yet: compare with B0's own plan from this tree and these settings. An arm in
        # its pilot phase is compared with B0 in B0's pilot phase, any other with B0 in its own.
        phase = candidate.spec["phase"]
        if phase == pilot_summary.PHASE_OF_ARM.get(args.arm):
            phase = pilot_summary.PHASE_OF_ARM.get(args.reference_arm, phase)
        planned = [*_strip(passthrough, "--phase", "--groups"), "--phase", phase]
        plan_dir = dry_run(args.reference_arm, f"{args.run_id}-ref-plan", root, planned)
        reference = matching.RunArtefacts.from_dir(plan_dir)
        source = "plan"
    result = compare(args, reference, candidate, protocol)
    result["reference"]["source"] = source
    result["stage"] = "preflight"
    _write(run_dir / "matching-preflight.json", result)
    print("\n".join(f"[pilot_a] {line}" for line in matching.summary_lines(result)))
    return result


def after_run(args: argparse.Namespace, protocol: dict[str, Any]) -> tuple[dict, dict | None]:
    run_dir = args.out / args.run_id
    _write(run_dir / "code_fingerprint.json", matching.code_fingerprint(REPO_ROOT))
    arm_file = run_dir / "arm.json"
    arm = json.loads(arm_file.read_text()) if arm_file.is_file() else {}
    gate = consistency_gate.gate_run(run_dir, expect=consistency_gate.expectation_for(arm))
    _write(run_dir / "consistency.json", gate)
    print(
        f"[pilot_a] consistency {gate['verdict']}: same-version tokens "
        f"{gate['same_version_tokens']:.0f}, mismatching {gate['same_version_mismatch']:.0f} "
        f"{gate['problems']}"
    )
    result = None
    if args.reference is not None:
        result = compare(
            args,
            matching.RunArtefacts.from_dir(args.reference, tree=args.reference_tree),
            matching.RunArtefacts.from_dir(run_dir),
            protocol,
        )
        result["stage"] = "after_run"
        _write(run_dir / "matching.json", result)
        print("\n".join(f"[pilot_a] {line}" for line in matching.summary_lines(result)))
    return gate, result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", required=True, help="the arm to launch (B1 in pilot a)")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True, help="runs root")
    parser.add_argument("--reference", type=Path, help="the B0 run of the same phase and seed")
    parser.add_argument("--reference-arm", default="B0", help="arm of the plan without a run")
    parser.add_argument("--reference-tree", type=Path, help="RL-Kernel tree B0 ran from")
    parser.add_argument(
        "--allow-revision-key",
        action="append",
        default=[],
        help="revisions.json key (prefix) allowed to differ, e.g. rl_kernel.git",
    )
    parser.add_argument("--preflight-only", action="store_true", help="stop after the check")
    parser.add_argument("passthrough", nargs=argparse.REMAINDER, help="-- run_arm options")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    passthrough = list(args.passthrough)
    if passthrough[:1] == ["--"]:
        passthrough = passthrough[1:]
    passthrough = _strip(passthrough, "--arm", "--run-id", "--out", "--dry-run")
    if "--phase" not in passthrough:
        passthrough += ["--phase", pilot_summary.PHASE_OF_ARM.get(args.arm, "pilot_a")]
    args.out = args.out.resolve()
    protocol = _protocol(passthrough)
    run_dir = args.out / args.run_id
    if (run_dir / "launch" / "stats.jsonl").exists():
        raise SystemExit(f"[pilot_a] {run_dir} already has stats; pick a new --run-id")
    check = preflight(args, passthrough, protocol)
    if not check["matched"]:
        print(f"[pilot_a] NOT MATCHED {check['mismatched_controls']}: not launching")
        return EXIT_NOT_MATCHED
    if args.preflight_only:
        return 0
    code = run_arm.main(
        ["--arm", args.arm, "--run-id", args.run_id, "--out", str(args.out), *passthrough]
    )
    gate, result = after_run(args, protocol)
    failed = (
        code != 0 or gate["verdict"] == "FAIL" or (result is not None and not result["matched"])
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
