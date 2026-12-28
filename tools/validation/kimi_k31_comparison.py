"""Validate matched CUDA comparison manifests and report their conditions."""

import argparse
import json
import re
from pathlib import Path

MODEL_REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
# #1111 pins the published image's Miles revision. The post-recipe PR head is
# retained only for explicitly recorded native-versus-strict pairs on that build.
MILES_REVISIONS = frozenset({
    "921999cc037adad1eb8f7d10216e7aa8ae52e95b",
    "e48b55133a96758c4c3de47a21c4aa14882faa47",
})
MATCH_KEYS = (
    "model_revision", "miles_revision", "megatron_revision", "sglang_revision",
    "image_digest", "dataset_sha256", "topology", "workload", "sampling",
    "precision", "seed", "steps", "algorithm",
)


def validate_run(run, arm):
    if (
        not isinstance(run, dict)
        or run.get("schema") != "kimi-k31.comparison-run.v1"
        or run.get("arm") != arm
    ):
        raise ValueError(f"Expected {arm} comparison manifest")
    if not isinstance(run.get("run_id"), str) or not run["run_id"].strip():
        raise ValueError("Missing run identity")
    if (
        not isinstance(run.get("rlk_revision"), str)
        or not re.fullmatch(r"[0-9a-f]{40}", run["rlk_revision"])
    ):
        raise ValueError("Missing RL-Kernel revision")
    if run.get("state") != "observed":
        raise ValueError("Use resolved observed run conditions, not requested plans")
    match = run.get("match")
    provenance = run.get("provenance")
    if not isinstance(match, dict) or not match:
        raise ValueError("Missing match section")
    if not isinstance(provenance, dict):
        raise ValueError("Missing provenance section")
    for key in MATCH_KEYS:
        if key not in match or match[key] is None or match[key] == "":
            raise ValueError(f"Missing match field: {key}")
    if match["model_revision"] != MODEL_REV:
        raise ValueError("Wrong model revision")
    if (
        not isinstance(match["miles_revision"], str)
        or match["miles_revision"] not in MILES_REVISIONS
    ):
        raise ValueError("Wrong Miles baseline revision")
    for key in ("megatron_revision", "sglang_revision"):
        if not isinstance(match[key], str) or not re.fullmatch(r"[0-9a-f]{40}", match[key]):
            raise ValueError(f"Unpinned {key}")
    for key, pattern in (("image_digest", r"sha256:[0-9a-f]{64}"),
                         ("dataset_sha256", r"[0-9a-f]{64}")):
        if not isinstance(match[key], str) or not re.fullmatch(pattern, match[key]):
            raise ValueError(f"Unpinned {key}")
    for key in ("topology", "workload", "sampling"):
        if not isinstance(match[key], dict) or not match[key]:
            raise ValueError(f"Missing resolved {key}")
    topology = match["topology"]
    if (
        topology.get("gpu") != "H200"
        or type(topology.get("nodes")) is not int
        or type(topology.get("gpus_per_node")) is not int
        or topology["nodes"] != 4
        or topology["gpus_per_node"] != 8
    ):
        raise ValueError("This recipe requires four eight-GPU nodes (H200 recipe layout)")
    actual = topology.get("gpu_actual")
    if actual not in ("H200", "B200"):
        raise ValueError("Record the actual GPU SKU (H200 or B200)")
    inventory = topology.get("gpu_nodes")
    if not isinstance(inventory, list) or len(inventory) != 4:
        raise ValueError("Require four observed node inventories")
    seen_nodes, seen_devices = set(), set()
    for node in inventory:
        if (
            not isinstance(node, dict)
            or not isinstance(node.get("node_id"), str)
            or not node["node_id"].strip()
        ):
            raise ValueError("Missing node identity")
        if node["node_id"] in seen_nodes:
            raise ValueError("Duplicate node identity")
        seen_nodes.add(node["node_id"])
        devices = node.get("devices")
        if not isinstance(devices, list) or len(devices) != 8:
            raise ValueError("Require eight observed devices per node")
        for device in devices:
            if (
                not isinstance(device, dict)
                or not isinstance(device.get("uuid"), str)
                or not device["uuid"].strip()
                or not isinstance(device.get("name"), str)
                or actual not in device["name"]
            ):
                raise ValueError("Missing or mismatched actual GPU identity")
            if device["uuid"] in seen_devices:
                raise ValueError("Duplicate GPU identity")
            seen_devices.add(device["uuid"])
    for key, expected in (
        ("actor", {"tp": 4, "pp": 4, "cp": 2, "ep": 8}),
        ("rollout", {"tp": 32, "ep": 32, "attention_dp": 4}),
    ):
        if not isinstance(topology.get(key), dict) or any(
            type(topology[key].get(k)) is not int or topology[key][k] != v
            for k, v in expected.items()
        ):
            raise ValueError(f"Unexpected {key} topology")
    if type(match["steps"]) is not int or match["steps"] < 2:
        raise ValueError("Need at least two rollouts")
    if type(match["seed"]) is not int or match["seed"] < 0:
        raise ValueError("Invalid seed")
    if match["precision"] != "W4A16" or match["algorithm"] != "score_centering":
        raise ValueError("Do not substitute a different native workload")
    if arm == "strict":
        fallback_count = provenance.get("fallback_count")
        if (provenance.get("actual_mode") != "strict"
                or type(fallback_count) is not int or fallback_count != 0):
            raise ValueError("Strict path not demonstrated")
        for key in ("train_backend_ids", "rollout_backend_ids"):
            ids = provenance.get(key)
            if (
                not isinstance(ids, list)
                or not ids
                or any(not isinstance(x, str) or not x.strip() for x in ids)
            ):
                raise ValueError(f"Missing {key}")
        if provenance.get("independent_logp") is not True:
            raise ValueError("Independent trainer recomputation required")
    elif provenance.get("actual_mode") not in ("off", "native"):
        raise ValueError("Native arm must remain native")
    return match


def _canonical_match(match):
    """Canonical inventory order with all node/device metadata retained."""
    normalized = dict(match)
    topology = dict(match["topology"])
    topology["gpu_nodes"] = sorted(
        [
            {
                **node,
                "devices": sorted(node["devices"], key=lambda device: device["uuid"]),
            }
            for node in topology["gpu_nodes"]
        ],
        key=lambda node: node["node_id"],
    )
    normalized["topology"] = topology
    return normalized


def compare(native, strict):
    native_match = validate_run(native, "native")
    strict_match = validate_run(strict, "strict")
    a = _canonical_match(native_match)
    b = _canonical_match(strict_match)
    # #995 verifies raw run["match"] against comparison.json["match"].
    # Requiring canonical manifests keeps the complete bundle independently
    # verifiable, rather than reporting a normalized match that differs on disk.
    if native_match != a or strict_match != b:
        raise ValueError("GPU inventories must be sorted by node_id and device uuid")
    if native["run_id"] == strict["run_id"]:
        raise ValueError("Two independent run IDs required")
    if native["rlk_revision"] != strict["rlk_revision"]:
        raise ValueError("RL-Kernel revisions differ")
    different = sorted(
        key for key in set(a) | set(b)
        if json.dumps(a.get(key), sort_keys=True)
        != json.dumps(b.get(key), sort_keys=True)
    )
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
    report = compare(
        json.loads(args.native.read_text(encoding="utf-8")),
        json.loads(args.strict.read_text(encoding="utf-8")),
    )
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
