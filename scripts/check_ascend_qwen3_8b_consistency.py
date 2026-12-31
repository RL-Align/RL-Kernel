# SPDX-License-Identifier: Apache-2.0
"""Audit a pair of saved Qwen3-8B Ascend runs on CPU using only the standard library."""

import argparse
import json
import math
import struct
from pathlib import Path


def bits(score):
    if not math.isfinite(score):
        raise ValueError("non-finite score")
    return struct.pack("<f", score)


def audit(report, role):
    config = report["config"]
    if config["role"] != role or "error" in report:
        raise ValueError(f"missing or incomplete {role} run")
    v0 = report["phases"]["v0"]["actor"]
    if (
        not 0 < v0["changed_elements"] <= v0["total_elements"]
        or v0["weight"] == v0["updated_weight"]
    ):
        raise ValueError("no verified weight change")
    seen = set()
    total = 0
    for phase, weight in (("v0", v0["weight"]), ("v1", v0["updated_weight"])):
        entry = report["phases"][phase]
        actor = entry["actor"]
        (worker,) = entry["workers"]
        if worker["version"] != phase or actor["phase"] != phase:
            raise ValueError("stale version")
        if worker["weight"] != weight or actor["weight"] != weight:
            raise ValueError("weight mismatch")
        if entry["inflight_at_boundary"] or (phase == "v1" and not entry["prefix_cache_reset"]):
            raise ValueError("unsafe weight boundary")
        rows = entry["rows"]
        if not rows or len(rows) != config["tokens"] or len(rows) != entry["valid_tokens"]:
            raise ValueError("incomplete token coverage")
        prefix = config["prompt"].copy()
        differences = []
        for i, (row, score) in enumerate(zip(rows, actor["logprobs"], strict=True)):
            if row["request_id"] in seen or row["prefix"] != prefix:
                raise ValueError("reused request or wrong prefix")
            seen.add(row["request_id"])
            prefix.append(row["target"])
            if bits(row["logp"]) != bits(score):
                differences.append(i)
        if role == "rl_kernel" and entry["verified_head_calls"] != len(seen):
            raise ValueError("missing RL-Kernel head calls")
        first = differences[0] if differences else None
        if len(differences) != entry["bit_mismatches"] or first != entry["first_difference"]:
            raise ValueError("recorded differences disagree with token data")
        total += len(differences)
        print(f"{role} {phase}  {len(differences)}/{len(rows)} mismatches  first={first}")
    if total != report["bit_mismatches"] or report["passed"] != (total == 0):
        raise ValueError("inconsistent verdict")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("rl_kernel", type=Path)
    args = parser.parse_args()
    native, strict = [json.loads(p.read_text()) for p in (args.native, args.rl_kernel)]
    for key in (
        "schema",
        "snapshot",
        "model_revision",
        "source_sha256",
        "chip",
        "cann",
        "software",
        "topology",
    ):
        if native[key] != strict[key]:
            raise ValueError(f"unpaired {key}")
    if {**native["config"], "role": "rl_kernel"} != strict["config"]:
        raise ValueError("unpaired configurations")
    for phase in ("v0", "v1"):
        left = native["phases"][phase]["actor"]
        right = strict["phases"][phase]["actor"]
        if left["software"] != right["software"] or (
            phase == "v0" and left["weight"] != right["weight"]
        ):
            raise ValueError("different actor software or initial weights")
    audit(native, "native")
    return int(audit(strict, "rl_kernel") != 0)


if __name__ == "__main__":
    raise SystemExit(main())
