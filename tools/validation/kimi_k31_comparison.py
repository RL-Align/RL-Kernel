"""Validate matched CUDA comparison manifests and report their conditions."""

import argparse
import json
import re
from pathlib import Path

MODEL_REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
MILES_REV = "e48b55133a96758c4c3de47a21c4aa14882faa47"
MATCH_KEYS = (
    "model_revision", "miles_revision", "megatron_revision", "sglang_revision",
    "image_digest", "dataset_sha256", "topology", "workload", "sampling",
    "precision", "seed", "steps", "algorithm",
)


def validate_run(run, arm):
    if run.get("schema") != "kimi-k31.comparison-run.v1" or run.get("arm") != arm:
        raise ValueError(f"Expected {arm} comparison manifest")
    if not isinstance(run.get("run_id"), str) or not run["run_id"]:
        raise ValueError("Missing run identity")
    if not re.fullmatch(r"[0-9a-f]{40}", run.get("rlk_revision", "")):
        raise ValueError("Missing RL-Kernel revision")
    if run.get("state") != "observed":
        raise ValueError("Use resolved observed run conditions, not requested plans")
    match = run["match"]
    for key in MATCH_KEYS:
        if key not in match or match[key] is None or match[key] == "":
            raise ValueError(f"Missing match field: {key}")
    if match["model_revision"] != MODEL_REV:
        raise ValueError("Wrong model revision")
    if match["miles_revision"] != MILES_REV:
        raise ValueError("Wrong Miles baseline revision")
    for key in ("megatron_revision", "sglang_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", match[key]):
            raise ValueError(f"Unpinned {key}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", match["image_digest"]):
        raise ValueError("Unpinned image")
    if not re.fullmatch(r"[0-9a-f]{64}", match["dataset_sha256"]):
        raise ValueError("Unpinned dataset")
    for key in ("topology", "workload", "sampling"):
        if not isinstance(match[key], dict) or not match[key]:
            raise ValueError(f"Missing resolved {key}")
    topology = match["topology"]
    if (topology.get("gpu"), topology.get("nodes"), topology.get("gpus_per_node")) != (
        "H200", 4, 8
    ):
        raise ValueError("This full-model comparison is scoped to 32 H200s")
    for key, expected in (
        ("actor", {"tp": 4, "pp": 4, "cp": 2, "ep": 8}),
        ("rollout", {"tp": 32, "ep": 32, "attention_dp": 4}),
    ):
        if not isinstance(topology.get(key), dict) or any(
            topology[key].get(k) != v for k, v in expected.items()
        ):
            raise ValueError(f"Unexpected {key} topology")
    if type(match["steps"]) is not int or match["steps"] < 2:
        raise ValueError("Need at least two rollouts")
    if type(match["seed"]) is not int or match["seed"] < 0:
        raise ValueError("Invalid seed")
    if match["precision"] != "W4A16" or match["algorithm"] != "score_centering":
        raise ValueError("Do not substitute a different native workload")
    provenance = run["provenance"]
    if arm == "strict":
        fallback_count = provenance.get("fallback_count")
        if (provenance.get("actual_mode") != "strict"
                or type(fallback_count) is not int or fallback_count != 0):
            raise ValueError("Strict path not demonstrated")
        for key in ("train_backend_ids", "rollout_backend_ids"):
            ids = provenance.get(key)
            if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids):
                raise ValueError(f"Missing {key}")
        if provenance.get("independent_logp") is not True:
            raise ValueError("Independent trainer recomputation required")
    elif provenance.get("actual_mode") not in ("off", "native"):
        raise ValueError("Native arm must remain native")
    return match


def compare(native, strict):
    a = validate_run(native, "native")
    b = validate_run(strict, "strict")
    if native["run_id"] == strict["run_id"]:
        raise ValueError("Two independent run IDs required")
    if native["rlk_revision"] != strict["rlk_revision"]:
        raise ValueError("RL-Kernel revisions differ")
    different = sorted(k for k in set(a) | set(b)
                       if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True))
    if different:
        raise ValueError("Unmatched conditions: " + ", ".join(different))
    return {
        "schema": "kimi-k31.comparison-check.v1",
        "native_run_id": native["run_id"], "strict_run_id": strict["run_id"],
        "conditions_match": True, "match": a,
        "acceptance": "conditions_only; numerical and performance evidence separate",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--strict", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = compare(json.loads(args.native.read_text()), json.loads(args.strict.read_text()))
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
