# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 rows 53/57: write one arm's ``kimi-k31.comparison-run.v1`` manifest (#992's schema).

Everything comes from what the run resolved and recorded, not from the requested plan:

* ``launch.json`` (``scripts/kimi_k31_miles_perf_arm.py``): Miles' resolved script arguments, the
  exact ``train.py`` argument string, the derived trainer / rollout layout, the arm environment;
* ``env.json`` / ``revisions.json`` (the job's in-image probe): ``rl_engine._C`` digest, torch,
  Triton, SGLang, and the full Megatron-LM / SGLang commits of the image;
* the fixture's ``fixture_manifest.json`` (row 54's ``kimi-k31.hf-fixture.v1``) and the dataset
  file (SHA-256);
* for the strict arm, the item-39 / item-40 readback directory (actual backends per operator
  group, fallbacks, overrides; rollout ledger implementation IDs).

``model_revision`` is the fixture's weight digest (``fixture:<weights_sha256>``), not the
Kimi-K3.1 Hub revision. A full-checkpoint arm (row 53, no ``fixture_manifest.json``) takes the Hub
revision from ``--checkpoint-report``: item 04's full verification report
(``kimi_k31.checkpoint_verification_report.v1``, mode ``full``, every shard byte-verified).
``rlk_revision`` is the RL-Kernel commit the job ran.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "kimi-k31.comparison-run.v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def parse_flags(train_args: str) -> dict[str, Any]:
    """``--flag value`` / bare ``--flag`` pairs of a Miles argument string (last one wins)."""
    tokens = shlex.split(train_args)
    flags: dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            values = []
            j = i + 1
            while j < len(tokens) and not tokens[j].startswith("--"):
                values.append(tokens[j])
                j += 1
            flags[tok[2:]] = True if not values else (values[0] if len(values) == 1 else values)
            i = j
        else:
            i += 1
    return flags


def _first_int(value: Any) -> int:
    return int(value[0] if isinstance(value, list) else value)


def workload_and_sampling(
    launch: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    flags = parse_flags(launch["train_args"])
    sa = launch["script_args"]
    keys = (
        "lora-rank", "lora-alpha", "lora-dropout", "target-modules", "rollout-batch-size",
        "n-samples-per-prompt", "global-batch-size", "rollout-max-response-len", "rm-type",
        "input-key", "label-key", "apply-chat-template", "rollout-shuffle", "balance-data",
        "loss-type", "score-centering-is", "use-rollout-logprobs", "use-rollout-routing-replay",
        "disable-grpo-std-normalization", "calculate-per-token-loss", "advantage-estimator",
        "kl-loss-coef", "entropy-coef", "eps-clip", "eps-clip-high", "optimizer", "lr",
        "lr-decay-style", "weight-decay", "adam-beta1", "adam-beta2", "max-tokens-per-gpu",
        "use-dynamic-batch-size", "use-dynamic-global-batch-size", "num-rollout",
        "experts-shared-outer-loras", "dynamic-sampling-filter-path", "over-sampling-batch-size",
        "sglang-mem-fraction-static", "sglang-kv-cache-dtype", "sglang-chunked-prefill-size",
        "sglang-disable-radix-cache", "sglang-moe-runner-backend", "sglang-max-total-tokens",
        "colocate", "offload-train", "update-weight-buffer-size", "megatron-to-hf-mode",
    )  # fmt: skip
    workload = {k: flags.get(k, False) for k in keys}
    workload["model"] = sa["model_name"]
    workload["layers"] = launch["layers"]
    workload["dataset"] = Path(str(flags.get("prompt-data", ""))).name
    sampling = {
        "temperature": float(flags.get("rollout-temperature", 1.0)),
        "top_p": float(flags.get("rollout-top-p", 1.0)),
        "top_k": int(flags.get("rollout-top-k", -1)),
        "top_logprobs": int(flags.get("rollout-top-logprobs-num", 0)),
        "max_response_len": int(flags["rollout-max-response-len"]),
        "rollout_seed": int(flags["rollout-seed"]),
        "max_concurrency": int(sa["rollout_max_concurrency"]),
    }
    d = launch["derived"]
    tp, ep = int(d["tensor_parallel_size"]), int(d["expert_parallel_size"])
    pp, cp = int(d["pipeline_parallel_size"]), int(d["context_parallel_size"])
    topology = {
        # launch.json before the --hardware option carries no "hardware": those runs were B200
        "gpu": str(launch.get("hardware", "B200")),
        "nodes": int(launch["num_nodes"]),
        "gpus_per_node": int(d["num_gpus"]) // int(launch["num_nodes"]),
        "actor": {
            "tp": tp,
            "pp": pp,
            "cp": cp,
            "ep": ep,
            "dp": int(d["num_gpus"]) // (tp * pp * cp),
        },
        "rollout": {
            "tp": int(d["rollout_tp_size"]),
            "ep": int(d["rollout_ep_size"]),
            "attention_dp": int(d["rollout_attn_dp_size"]),
            "engines": int(d["num_gpus"]) // int(d["rollout_tp_size"]),
        },
        "colocated": bool(flags.get("colocate", False)),
    }
    return workload, sampling, topology


def strict_provenance(readback_dir: Path) -> dict[str, Any]:
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import readback

    trainer_records: list[Mapping[str, Any]] = list(readback.load(readback_dir, side="trainer"))
    trainer = readback.summarize(trainer_records)
    rollout_records: list[Mapping[str, Any]] = list(readback.load(readback_dir, side="rollout"))
    rollout = readback.summarize(rollout_records)
    train_ids = sorted(
        f"{op}:{backend}"
        for op, info in trainer.get("ops", {}).items()
        if info["visits"] > 0
        for backend in info["actual"]
    )
    rollout_ids: set[str] = set()
    native_calls = 0
    # item 40 ledger: {"forwards": N, "seams": {seam: {"impl_id", "strict", "native", ...}}};
    # counters are cumulative per process, so the last record of each process counts
    last: dict[Any, Mapping[str, Any]] = {}
    for record in rollout_records:
        last[(record.get("pid"), record.get("rank"))] = record
    for record in last.values():
        seams = (record.get("ledger") or {}).get("seams") or {}
        for seam, info in seams.items():
            if not isinstance(info, dict):
                continue
            impl = info.get("impl_id")
            if impl and int(info.get("strict", 0) or 0) > 0:
                rollout_ids.add(f"{seam}:{impl}")
            native_calls += int(info.get("native", 0) or 0)
    fallbacks = len(trainer.get("fallbacks", [])) + len(rollout.get("fallbacks", [])) + native_calls
    modes = set(trainer.get("modes", [])) | set(rollout.get("modes", []))
    return {
        "actual_mode": "strict" if modes == {"strict"} else ",".join(sorted(modes)) or "missing",
        "fallback_count": fallbacks,
        "train_backend_ids": train_ids,
        "rollout_backend_ids": sorted(rollout_ids),
        "independent_logp": any(
            op == "logp" and info["visits"] > 0 and info["actual"] == [info["requested"]]
            for op, info in trainer.get("ops", {}).items()
        ),
        "trainer_readback": {
            k: trainer.get(k) for k in ("processes", "complete", "fallback_free", "overrides")
        },
        "rollout_readback": {
            k: rollout.get(k) for k in ("processes", "complete", "fallback_free", "overrides")
        },
        "rollout_native_calls_on_bound_seams": native_calls,
        "unbound": sorted(set(trainer.get("unbound", []))),
        "rollout_bound_seams": sorted(
            {s for r in last.values() for s in r.get("bound_seams") or []}
        ),
        "rollout_pending_seams": sorted(
            {str(s) for r in last.values() for s in r.get("pending_seams") or []}
        ),
        "rollout_unbound_seams": sorted(
            {str(s) for r in last.values() for s in r.get("unbound_seams") or []}
        ),
    }


def build(
    arm_dir: Path,
    arm: str,
    run_root: Path,
    image_digest: str,
    dataset: Path,
    checkpoint_report: Path | None = None,
) -> dict[str, Any]:
    launch = json.loads((arm_dir / "launch.json").read_text())
    revisions = json.loads((run_root / "revisions.json").read_text())
    if revisions.get("miles_dirty"):
        raise ValueError("the Miles checkout had local changes; it is not the recorded revision")
    env = json.loads((run_root / "env.json").read_text())
    fixture_path = Path(launch["script_args"]["hf_checkpoint"]) / "fixture_manifest.json"
    fixture: dict[str, Any] | None = None
    checkpoint: dict[str, Any] | None = None
    if fixture_path.is_file():
        loaded: dict[str, Any] = json.loads(fixture_path.read_text())
        if loaded.get("schema") != "kimi-k31.hf-fixture.v1":
            raise ValueError("expected a kimi-k31.hf-fixture.v1 fixture manifest")
        fixture = loaded
        model_revision = f"fixture:{loaded['weights_sha256']}"
    else:
        if checkpoint_report is None:
            raise ValueError("full checkpoint (no fixture manifest): pass --checkpoint-report")
        checkpoint = verified_checkpoint(json.loads(checkpoint_report.read_text()))
        model_revision = checkpoint["commit_sha"]
    workload, sampling, topology = workload_and_sampling(launch)
    flags = parse_flags(launch["train_args"])
    match = {
        "model_revision": model_revision,
        "miles_revision": revisions["miles"],
        "megatron_revision": revisions["megatron"],
        "sglang_revision": revisions["sglang"],
        "image_digest": image_digest,
        "dataset_sha256": sha256_file(dataset),
        "topology": topology,
        "workload": workload,
        "sampling": sampling,
        "precision": "W4A16",
        "seed": _first_int(flags["seed"]),
        "steps": _first_int(flags["num-rollout"]),
        "algorithm": str(flags["loss-type"]),
    }
    if arm == "strict":
        provenance = strict_provenance(arm_dir / "readback")
    else:
        provenance = {
            "actual_mode": (
                "native"
                if not launch.get("arm_env", {}).get("RL_KERNEL_KIMI_K31_STRICT")
                else "unexpected"
            )
        }
    provenance["rl_engine_c_sha256"] = env.get("c_sha256")
    provenance["arm_env"] = sorted(launch.get("arm_env", {}))
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "run_id": launch["run_id"],
        "arm": arm,
        "state": "observed",
        "rlk_revision": (run_root / "commit.txt").read_text().strip(),
        "match": match,
        "provenance": provenance,
    }
    if fixture is not None:
        manifest["fixture"] = {
            k: fixture.get(k)
            for k in (
                "schema", "layers", "seed", "roles", "num_tensors", "total_bytes",
                "keyset_sha256", "weights_sha256",
            )
        }  # fmt: skip
    else:
        manifest["checkpoint"] = checkpoint
    return manifest


CHECKPOINT_REPORT = "kimi_k31.checkpoint_verification_report.v1"


def verified_checkpoint(report: Mapping[str, Any]) -> dict[str, Any]:
    """The Hub identity of a fully byte-verified checkpoint, or ``ValueError``."""
    if report.get("schema_version") != CHECKPOINT_REPORT or report.get("mode") != "full":
        raise ValueError(f"expected a full {CHECKPOINT_REPORT}")
    total = report.get("total_shards")
    if not (
        report.get("all_shards_verified_locally") is True
        and report.get("shard_digests_verified") is True
        and report.get("index_verified") is True
        and report.get("unverified_shards_count") == 0
        and isinstance(total, int)
        and total > 0
        and report.get("verified_shards_count") == total
    ):
        raise ValueError("checkpoint report does not byte-verify every shard")
    identity = report.get("expected_identity") or {}
    sha = str(identity.get("commit_sha", ""))
    if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("checkpoint report has no full Hub commit")
    return {
        "schema": CHECKPOINT_REPORT,
        "repo_id": identity.get("repo_id"),
        "commit_sha": sha,
        "manifest_digest": report.get("manifest_digest"),
        "verified_shards": total,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--arm-dir", type=Path, required=True)
    p.add_argument("--arm", choices=("native", "strict"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--image-digest", required=True, help="sha256:<hex> of the container image file")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument(
        "--checkpoint-report",
        type=Path,
        default=None,
        help="full-checkpoint arms: item 04's full verification report",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    manifest = build(a.arm_dir, a.arm, a.run_root, a.image_digest, a.dataset, a.checkpoint_report)
    with a.out.open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
