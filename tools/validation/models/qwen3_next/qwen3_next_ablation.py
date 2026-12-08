#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One Qwen3-Next ablation row on the l2 raw-bit matrix of a passed certified l2 run.

Run it from the l2 run's own source clone (the clone holds the l2 build of ``rl_engine._C``):

    <l2 run>/source/tools/validation/models/qwen3_next/qwen3_next_ablation.py \\
        --l2-run <passed l2 run dir> --row A4 --out <dir>

The row (``rl_engine/models/qwen3_next/qwen3_next_ablation.py``) replaces one strict
component by each engine's own provider. The run reuses the l2 stage machinery unchanged:
the same 16 cells (prompt 8/64/256/1024 x batch 1/4 x full/chunked prefill, 16
teacher-forced response tokens of the l2 run's frozen fixture), one independent rollout
process (vLLM, actual scheduler) and one recompute process (VIME), the same per-layer and
per-sub-node digests, and the l2 stage's first-divergence capture. Differences from the
l2 stage:

- the identity's ``provider_config`` carries ``"ablation": <row>`` and no scheduler
  certificate, and the processes run in qualification mode (``VLLM_BATCH_INVARIANT=0``);
  ``profile.activate_for_identity`` refuses any other combination;
- a failed raw-bit comparison is the measurement, not an error. The output is
  ``ablation-result.json``; no ``result.json`` is written, so the run can never be a
  predecessor of any stage;
- a profile capture reruns one cell (``p1024-b4-chunked``) on both sides with all 48
  layers traced, for the per-layer relative L2 of the drift (``--skip-profile`` leaves it out:
  the matrix and the first drift are unchanged).

A1 (``VLLM_BATCH_INVARIANT=0`` with every strict component) is run the same way; the
certified l2 run itself is A0.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/validation/models/qwen3_next"))

PROFILE_CASE = (1024, 4, "chunked")
SCHEMA_VERSION = 1


def _git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def load_l2(run_dir):
    """The passed certified l2 run, its attempt directory, and a clean matching clone."""
    run_dir = Path(run_dir).resolve()
    manifest = json.loads((run_dir / "run.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    if manifest.get("stage") != "l2" or result.get("full_model_l2") != "passed":
        raise SystemExit("--l2-run must be a passed l2 stage run")
    if "ablation" in manifest["provider_config"]:
        raise SystemExit("--l2-run must be the strict certified l2 run, not an ablation")
    if Path(manifest["source"]).resolve() != ROOT:
        raise SystemExit(f"Run this tool from the l2 run's source clone {manifest['source']}")
    if _git("rev-parse", "HEAD^{tree}") != manifest["source_tree"] or _git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise SystemExit("The l2 run's source clone changed since the run")
    attempt = (run_dir / result["evidence"]["l2_matrix"]["path"]).parent
    return run_dir, manifest, attempt


def ablation_manifest(l2_dir, l2_manifest, attempt, row, out):
    from qwen3_next_runtime import file_digest

    from rl_engine.models.qwen3_next import qwen3_next_ablation as ablation

    ablation.parse(row)
    fixture = l2_dir / "inputs/frozen.pt"
    binary = attempt / "provider-binary.json"
    manifest = {
        key: value
        for key, value in l2_manifest.items()
        if key not in ("scheduler_profile_certificate", "full_model_l2", "status")
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    execution_id = uuid4().hex
    manifest.update(
        stage="ablation",
        ablation=row,
        label=ablation.label(row),
        run_id=f"{stamp}-ablation-{row}-{l2_manifest['source_commit'][:8]}-{execution_id[:8]}",
        execution_id=execution_id,
        previous=str(l2_dir),
        provider_config={**l2_manifest["provider_config"], "ablation": row},
        input_fixture=str(fixture),
        input_fixture_sha256=file_digest(fixture),
        prebuilt_provider_binary={"path": str(binary), "sha256": file_digest(binary)},
    )
    path = Path(out) / "run.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path, manifest


def ablation_environment(l2_manifest, out):
    """The l2 stage's environment in qualification mode: BI=0, no certificate."""
    from qwen3_next_run import stage_environment

    env = stage_environment(l2_manifest, Path(out), "1")
    env["VLLM_BATCH_INVARIANT"] = "0"
    env.pop("QWEN_SHARED_PROFILE_RESULT", None)
    return env


# --------------------------------------------------------------------------- metrics


def _float_stats(left, right):
    import torch

    left, right = left.float(), right.float()
    delta = (right - left).abs()
    norm = left.norm().item()
    return {
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": delta.max().item() if delta.numel() else 0.0,
        "mean_abs": delta.mean().item() if delta.numel() else 0.0,
        "relative_l2": (right - left).norm().item() / norm if norm else 0.0,
    }


def case_metrics(record):
    """Magnitudes of one cell's rollout/recompute difference, beside the l2 verdict."""
    from rl_engine.validation.models.qwen3_next.qwen3_next_chain_report import family_of
    from rl_engine.validation.models.qwen3_next.qwen3_next_l2 import load_tensor_artifact

    rollout, recompute = (
        load_tensor_artifact(record["artifacts"][role]["path"]) for role in ("rollout", "recompute")
    )
    node = record.get("first_divergent_node")
    if node is None and not record["comparisons"]["logprobs"]:
        node = {"layer": None, "node": "logprobs"}
    logits = _float_stats(rollout["logits"], recompute["logits"])
    logprobs = _float_stats(rollout["logprobs"], recompute["logprobs"])
    argmax_equal = rollout["logits"].float().argmax(-1) == recompute["logits"].float().argmax(-1)
    return {
        "raw_bit_equal": record["comparisons"],
        "first_divergent_node": node,
        "first_drift_family": None if node is None else family_of(node["layer"], node["node"]),
        "batch_prefill_invariant": {
            role: all(checks.values()) for role, checks in record["batch_prefill"].items()
        },
        "logits": logits,
        "logprobs": logprobs,
        "argmax_agreement": argmax_equal.float().mean().item(),
    }


def summarize(report, cases):
    order = list(report["case_ids"])
    drifted = [case for case in order if not cases[case]["raw_bit_equal"]["logprobs"]]
    first = None
    for case in order:
        node = cases[case]["first_divergent_node"]
        if node is not None and node.get("layer") is not None:
            if first is None or (node["layer"], case) < (first["layer"], first["case"]):
                first = {**node, "case": case, "family": cases[case]["first_drift_family"]}
    if first is None and drifted:
        first = {"layer": None, "node": "logprobs", "case": drifted[0], "family": "lm_head_logprob"}
    return {
        "cells": len(order),
        "cells_logprobs_bitwise_equal": len(order) - len(drifted),
        "cells_all_bitwise_equal": sum(1 for case in order if report["cases"][case]["passed"]),
        "first_drift": first,
        "max_abs_logprob_delta": max(cases[c]["logprobs"]["max_abs"] for c in order),
        "mean_abs_logprob_delta": sum(cases[c]["logprobs"]["mean_abs"] for c in order) / len(order),
        "max_relative_l2_logits": max(cases[c]["logits"]["relative_l2"] for c in order),
        "min_argmax_agreement": min(cases[c]["argmax_agreement"] for c in order),
        "batch_prefill_invariant_cells": {
            role: sum(1 for c in order if cases[c]["batch_prefill_invariant"][role])
            for role in ("rollout", "recompute")
        },
    }


def layer_profile(paths):
    """Relative L2 per traced layer output and sub-node, rollout vs recompute."""
    from rl_engine.models.qwen3_next.qwen3_next_subnode import SUBNODES
    from rl_engine.validation.models.qwen3_next.qwen3_next_l2 import load_tensor_artifact

    rollout, recompute = (load_tensor_artifact(paths[role]) for role in ("rollout", "recompute"))
    left, right = rollout["debug_tensors"], recompute["debug_tensors"]
    layers = []
    for layer in range(48):
        names = {"output": f"layer.{layer}.output"}
        names.update({node: f"layer.{layer}.subnode.{node}" for node in SUBNODES})
        entry = {"layer": layer}
        for key, name in names.items():
            if name in left and name in right and left[name].is_floating_point():
                entry[key] = _float_stats(left[name], right[name])
        layers.append(entry)
    return {
        "layers": layers,
        "logprobs": _float_stats(rollout["logprobs"], recompute["logprobs"]),
    }


# --------------------------------------------------------------------------- execution


def execute(manifest_path, out, profile=True):
    """In the qualification environment: the matrix, the profile capture, the summary."""
    import qwen3_next_l2 as l2tool
    from qwen3_next_contract import atomic_json

    from rl_engine.validation.models.qwen3_next.qwen3_next_l2 import (
        L2Case,
        load_tensor_artifact,
        worker_request,
    )

    manifest = json.loads(Path(manifest_path).read_text())
    out = Path(out)
    fixture_path = Path(manifest["input_fixture"])
    report = l2tool.run_matrix(manifest_path, out / "matrix", fixture_path)
    cases = {case: case_metrics(record) for case, record in report["cases"].items()}
    result = {
        "schema_version": SCHEMA_VERSION,
        "row": manifest["ablation"],
        "label": manifest["label"],
        "run_id": manifest["run_id"],
        "source_commit": manifest["source_commit"],
        "l2_run": manifest["previous"],
        "l2_matrix_status": report["status"],
        "summary": summarize(report, cases),
        "cases": cases,
    }
    atomic_json(out / "ablation-result.json", result)
    if not profile:
        return result

    identity = l2tool.model_identity(manifest)
    fixture = load_tensor_artifact(fixture_path)
    binary = json.loads((out / "matrix/provider-binary.json").read_text())
    from qwen3_next_runtime import file_digest

    binary_record = {
        "path": str(out / "matrix/provider-binary.json"),
        "sha256": file_digest(out / "matrix/provider-binary.json"),
    }
    if binary.get("schema_version") != 1:
        raise RuntimeError("Unexpected provider binary evidence")
    case = L2Case(*PROFILE_CASE)
    paths = {}
    for role in ("rollout", "recompute"):
        directory = out / "profile" / role
        directory.mkdir(parents=True, exist_ok=True)
        request = worker_request(
            case, fixture, role=role, identity=identity, trace_layers=list(range(48))
        )
        atomic_json(directory / "request.json", request)
        l2tool.run_process(
            [
                manifest["python"],
                str(Path(l2tool.__file__)),
                "--worker",
                role,
                "--manifest",
                str(manifest_path),
                "--output",
                str(directory),
                "--fixture",
                str(fixture_path),
                "--debug-request",
                str(directory / "request.json"),
                "--provider-binary",
                json.dumps(binary_record),
            ],
            log_path=directory / "worker.log",
        )
        paths[role] = directory / "debug.pt"
    result["profile"] = {"case": case.case_id, **layer_profile(paths)}
    atomic_json(out / "ablation-result.json", result)
    return result


def launch(args):
    l2_dir, l2_manifest, attempt = load_l2(args.l2_run)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest_path, _ = ablation_manifest(l2_dir, l2_manifest, attempt, args.row, out)
    env = ablation_environment(l2_manifest, out)
    log = out / "ablation.log"
    with log.open("w") as stream:
        code = subprocess.run(
            [
                l2_manifest["python"],
                str(Path(__file__)),
                "--execute",
                str(manifest_path),
                "--out",
                str(out),
                *(["--skip-profile"] if args.skip_profile else []),
            ],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        ).returncode
    if code:
        raise SystemExit(f"Ablation {args.row} failed with exit code {code}; see {log}")
    summary = json.loads((out / "ablation-result.json").read_text())["summary"]
    print(json.dumps({"row": args.row, **summary}, indent=2, default=_json_default))
    return 0


def _json_default(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    raise TypeError(type(value))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l2-run", type=Path)
    parser.add_argument("--row")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--skip-profile",
        action="store_true",
        help="matrix and first drift only (no 48-layer capture)",
    )
    args = parser.parse_args(argv)
    if args.execute is not None:
        if os.environ.get("VLLM_BATCH_INVARIANT") != "0":
            raise SystemExit("Ablation rows execute in qualification mode (BI=0)")
        execute(args.execute, args.out, profile=not args.skip_profile)
        return 0
    if args.l2_run is None or args.row is None:
        parser.error("--l2-run and --row are required")
    return launch(args)


if __name__ == "__main__":
    raise SystemExit(main())
