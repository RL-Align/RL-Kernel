#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""QW4-53: Strict Qwen4-35B-A3B rollout-vs-actor logprob gate CLI (cf. check_dsv4_vllm_gate.py)."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import torch

from rl_engine.contracts.profiles.precision.qwen4 import PrecisionPair
from rl_engine.validation.models.qwen4_strict_logp_gate import (
    WeightVersionMeta,
    evaluate_qwen4_strict_logp_gate,
    evaluate_rollout_logprob_diff_payload,
    merge_gate_reports,
    resolve_token_mask,
)


def _load_payload(path: Path) -> dict[str, Any]:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError:
            raise ValueError(
                f"{path}: save tensors and plain dictionaries. Convert records with "
                "dataclasses.asdict or to_dict before saving."
            ) from None
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a dictionary payload")
    return payload


def _reconcile_dump_meta(
    rollout: dict[str, Any], actor: dict[str, Any]
) -> tuple[torch.Tensor | None, WeightVersionMeta, PrecisionPair | None]:
    r_wv, a_wv = rollout.get("weight_version"), actor.get("weight_version")
    r_mask, a_mask = resolve_token_mask(rollout), resolve_token_mask(actor)
    r_prec, a_prec = rollout.get("precision_pair"), actor.get("precision_pair")

    for name, r_val, a_val in (
        ("active_mask", r_mask, a_mask),
        ("weight_version", r_wv, a_wv),
        ("precision_pair", r_prec, a_prec),
    ):
        if (r_val is None) != (a_val is None):
            raise ValueError(
                f"rollout.pt and actor.pt disagree on presence of {name!r}: "
                f"rollout={r_val is not None}, actor={a_val is not None}"
            )

    if r_wv is None or a_wv is None:
        raise ValueError("rollout.pt and actor.pt are both missing 'weight_version'")
    # Parse independently so aliases normalize and True cannot stand in for an integer.
    weight = WeightVersionMeta.from_mapping(r_wv)
    if weight != WeightVersionMeta.from_mapping(a_wv):
        raise ValueError(f"rollout.pt and actor.pt weight_version disagree: {r_wv!r} != {a_wv!r}")
    if r_mask is not None and a_mask is not None and not torch.equal(r_mask, a_mask):
        raise ValueError("rollout.pt and actor.pt active_mask disagree")
    precision = None
    if r_prec is not None and a_prec is not None:
        precision = PrecisionPair.from_dict(r_prec)
        if precision != PrecisionPair.from_dict(a_prec):
            raise ValueError("rollout.pt and actor.pt precision_pair disagree")

    return r_mask, weight, precision


def _compare_one_dir(
    dump_dir: Path, *, require_release_profile: bool, num_layers: int
) -> dict[str, Any]:
    rollout = _load_payload(dump_dir / "rollout.pt")
    actor = _load_payload(dump_dir / "actor.pt")
    active_mask, weight_version, precision_pair = _reconcile_dump_meta(rollout, actor)
    return evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=rollout["selected_logprobs"],
        actor_logprobs=actor["selected_logprobs"],
        active_mask=active_mask,
        weight_version=weight_version,
        rollout_traces=rollout.get("traces", ()),
        actor_traces=actor.get("traces", ()),
        precision_pair=precision_pair,
        require_release_profile=require_release_profile,
        num_layers=num_layers,
    )


def _print_summary(report: dict[str, Any], *, non_bi: bool = False) -> None:
    verdict = "PASS" if report["passed"] else "FAIL"
    if non_bi:
        verdict = f"non-invariant ablation, byte-identical: {report['passed']}"
    lp = report["logprobs"]
    wv = report["weight_version"]
    print(f"Qwen4-35B-A3B strict logprob gate: {verdict}")
    if wv is not None:
        print(
            f"  weight_version: actor={wv['actor_weight_version']} "
            f"rollout={wv['rollout_weight_version']} mode={wv['trainer_mode']} "
            f"acked={wv['refit_acked']}"
        )
    print(
        f"  selected-token logprobs differ {lp['mismatch_count']} / {lp['tokens_compared']} "
        f"(max |diff|={lp['max_abs_diff']:.3e}, k3_kl={lp['k3_kl']:.3e}, "
        f"pearson={lp['pearson']:.6f})"
    )
    if report["first_drift"] is not None:
        fd = report["first_drift"]
        print(
            f"  first_drift: layer={fd['layer_id']} ({fd['layer_type']}) "
            f"sublayer={fd['sublayer']} role={fd['tensor_role']} reason={fd['reason']} "
            f"kernels=({fd['rollout_kernel_id']} vs {fd['actor_kernel_id']})"
        )
    for row in report["layers"]:
        print(
            f"  layer {row['layer_id']:>3} [{row['layer_type']:<9}] "
            f"nodes_differ={row['nodes_differ']}/{row['nodes_compared']} "
            f"route_diff={row['route_mismatches']} block_diff={row['block_selection_mismatches']}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="compare rollout.pt and actor.pt dump directory")
    p_cmp.add_argument("--dump", required=True, help="dump dir (or parent of dp0..dpN-1)")
    p_cmp.add_argument("--dp", type=int, default=1, help="number of DP rank subdirectories")
    p_diff = sub.add_parser("logprob-diff", help="evaluate verl rollout_logprob_diff.py payload")
    p_diff.add_argument(
        "--input",
        required=True,
        help="path to .pt or .json payload (release requires FP32 tensors in .pt)",
    )
    p_merge = sub.add_parser("merge", help="merge per-rank JSON gate reports")
    p_merge.add_argument("reports", nargs="+", help="input JSON report files")
    for parser in (p_cmp, p_diff, p_merge):
        parser.add_argument("--require-release-profile", action="store_true")
        parser.add_argument(
            "--num-layers",
            type=int,
            choices=(4, 40),
            default=40,
            help="release backbone size (40 by default, 4 for the test fixture)",
        )
        parser.add_argument("--out", help="optional JSON report output path")
    for parser in (p_cmp, p_diff):
        parser.add_argument(
            "--non-bi", action="store_true", help="diagnostic only, exit 0 even on drift"
        )

    args = ap.parse_args(argv)
    non_bi = bool(getattr(args, "non_bi", False))
    if non_bi and getattr(args, "require_release_profile", False):
        ap.error("--non-bi cannot be combined with --require-release-profile")

    policy = dict(require_release_profile=args.require_release_profile, num_layers=args.num_layers)
    if args.cmd == "compare":
        if args.dp < 1:
            ap.error("--dp must be >= 1")
        dump = Path(args.dump)
        if args.dp == 1:
            report = _compare_one_dir(dump, **policy)
        else:
            ranks = [_compare_one_dir(dump / f"dp{r}", **policy) for r in range(args.dp)]
            report = merge_gate_reports(ranks, **policy)
    elif args.cmd == "logprob-diff":
        report = evaluate_rollout_logprob_diff_payload(_load_payload(Path(args.input)), **policy)
    else:
        ranks = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reports]
        report = merge_gate_reports(ranks, **policy)

    if non_bi:
        report["diagnostic_only"] = True
        print(
            "--non-bi is diagnostic only. Check report.passed for parity even on exit 0.",
            file=sys.stderr,
        )
    _print_summary(report, non_bi=non_bi)
    if args.out:
        # Failed comparisons can have undefined statistics. Keep the report valid JSON.
        for key, value in report["logprobs"].items():
            if isinstance(value, float) and not math.isfinite(value):
                report["logprobs"][key] = None
        Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return 0 if report["passed"] or non_bi else 1


if __name__ == "__main__":
    raise SystemExit(main())
