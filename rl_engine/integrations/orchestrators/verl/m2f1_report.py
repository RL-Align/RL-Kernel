# SPDX-License-Identifier: Apache-2.0
"""Check retained M2F-1 receipts; CPU checks are not independent GPU execution."""

import argparse
import json
import math
from pathlib import Path

from .generated_batches import request_seed
from .m2f1 import recipe_profile, validate_actor_placement, validate_rollout_receipts
from .plugin_launch import load_profile


def validate_readbacks(receipts, policy, rollout=None):
    version, manifest = policy["weight_version"], policy["manifest"]
    rollout = rollout or recipe_profile()["rollout"]
    validate_rollout_receipts(receipts, version, rollout)
    ordered = {(r["engine"], r["tp_rank"]): r for r in receipts}
    for r in receipts:
        if r["checkpoint"] != policy["checkpoint"]:
            raise ValueError("Rollout checkpoint identity differs from Actor")
        if set(r["verified_original_tensors"]) != set(manifest):
            raise ValueError("Rollout worker did not verify the complete export")
    for name, spec in manifest.items():
        partitions = []
        for tp in range(rollout["tp"]):
            left = ordered[0, tp]["verified_original_tensors"][name]
            for engine in range(1, rollout["instances"]):
                right = ordered[engine, tp]["verified_original_tensors"][name]
                for key in ("shape", "dtype", "sha256", "tp_partition", "logical_sha256"):
                    if left.get(key) != right.get(key):
                        raise ValueError(f"Rollout engines disagree on {name}, TP{tp}")
            if left["dtype"] != spec["dtype"]:
                raise ValueError(f"Rollout dtype differs: {name}")
            part = left.get("tp_partition")
            if part is None:
                if any(left[k] != spec[k] for k in ("shape", "dtype", "sha256")):
                    raise ValueError(f"replicated readback differs: {name}")
            else:
                if (
                    part["axis"] != 0
                    or part["logical_shape"] != spec["shape"]
                    or left["logical_sha256"] != spec["sha256"]
                    or left["shape"] != [part["stop"] - part["start"], *spec["shape"][1:]]
                ):
                    raise ValueError(f"invalid TP readback partition: {name}")
                partitions.append((part["start"], part["stop"]))
        if partitions:
            if (
                len(partitions) != rollout["tp"]
                or partitions[0][0] != 0
                or partitions[-1][1] != spec["shape"][0]
                or any(a >= b for a, b in partitions)
                or any(a[1] != b[0] for a, b in zip(partitions, partitions[1:], strict=False))
            ):
                raise ValueError(f"TP readback does not cover original tensor: {name}")


def validate_raw_records(root, profile, version, last_stage_ranks, seeded=True, all_ranks=()):
    """The raw data a later comparison needs must exist in the run directory, not only summaries."""
    grpo = profile["grpo"]
    batch = json.loads((root / f"v{version - 1}-generate" / "generated-batch.json").read_text())
    samples = batch["samples"]
    expected = grpo["train_batch_prompts"] * grpo["responses_per_prompt"]
    if batch["weight_version"] != version - 1 or len(samples) != expected:
        raise ValueError(f"generated batch for v{version - 1} must hold {expected} samples")
    if len({s["sample_key"] for s in samples}) != expected:
        raise ValueError("sample keys are not unique")
    if any(
        s["seed"] != (request_seed(s["sample_index"], s["rollout_n"]) if seeded else None)
        for s in samples
    ):
        raise ValueError("recorded seeds differ from the launch mode")
    for sample in samples:
        logprobs = sample["rollout_logprobs"]
        if (
            not sample["prompt_ids"]
            or not sample["response_ids"]
            or logprobs is None
            or len(logprobs) != len(sample["response_ids"])
            or sample["raw_reward"] is None
            or len(sample["engine_index"]) != 1
            or not 0 <= sample["engine_index"][0] < profile["rollout"]["instances"]
        ):
            raise ValueError(f"incomplete raw generated sample: {sample['id']}")
    for rank in all_ranks:
        gradients = json.loads((root / f"actor-gradients-rank{rank}-v{version}.json").read_text())
        if not gradients or any(
            entry is None or not entry["sha256"] or not math.isfinite(entry["l2_norm"])
            for entry in gradients.values()
        ):
            raise ValueError(f"missing or unreadable gradient hashes on rank {rank}")
        order = json.loads((root / f"micro-batch-order-rank{rank}-v{version}.json").read_text())
        if not order or any(call["rows"] <= 0 for call in order):
            raise ValueError(f"missing micro-batch order on rank {rank}")
    for rank in last_stage_ranks:
        calls = json.loads((root / f"native-loss-rank{rank}-v{version}.json").read_text())
        if not calls or any(not math.isfinite(c["value"]) for c in calls):
            raise ValueError(f"missing or nonfinite micro-batch losses on rank {rank}")
        if not (root / f"update-forward-rank{rank}-v{version}-micro0.pt").is_file():
            raise ValueError(f"missing update-forward tensors on rank {rank}")


def hbm_samples_status(root, node_ips):
    """VERIFIED, MISSING or INVALID for the HBM sampler's files, one ``hbm-<node ip>.jsonl`` per node.

    MISSING: a file is absent or has no records. INVALID: a file cannot be read, a record is not a JSON object,
    a record carries an error, or no record names a phase. INVALID wins over MISSING. This never raises: the sampler
    is a debug aid and its files must not decide whether a finished run gets its report.
    """  # noqa: E501
    missing, invalid = [], []
    for ip in node_ips:
        path = root / f"hbm-{ip}.jsonl"
        try:
            if not path.is_file():
                missing.append(f"{path.name} is absent")
                continue
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            records = [json.loads(line) for line in lines]
        except (OSError, ValueError) as error:
            invalid.append(f"{path.name} is unreadable: {type(error).__name__}: {error}")
            continue
        if not records:
            missing.append(f"{path.name} has no records")
        elif not all(isinstance(record, dict) for record in records):
            invalid.append(f"{path.name} has a record that is not a JSON object")
        elif any("error" in record for record in records):
            invalid.append(f"{path.name} has an error record")
        elif not any(record.get("phases") for record in records):
            invalid.append(f"{path.name} has no record with phase names")
    if invalid:
        return dict(status="INVALID", reason="; ".join(invalid + missing))
    if missing:
        return dict(status="MISSING", reason="; ".join(missing))
    return dict(status="VERIFIED")


def verify_run(directory, *, warmup=0, measured=3):
    root = Path(directory)

    def read(name):
        return json.loads((root / name).read_text())

    launch = read("launch.json")
    profile = load_profile(launch.get("profile", "M2F-1"))
    record = launch.get("record_raw_data", False)
    rollout, actor_shape = profile["rollout"], profile["actor"]
    world = actor_shape["pp"] * actor_shape["dense_dp"]
    last_stage = world - actor_shape["dense_dp"]
    steps = launch["steps"]
    if warmup < 0 or measured < 3 or warmup + measured > steps:
        raise ValueError("require at least three measured updates after the requested warmup")
    placement = read("actor-placement.json")["ranks"]
    validate_actor_placement(placement, launch["node_ips"], profile)
    placements = {r["rank"]: r for r in placement}
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    by_step = {r["step"]: r["data"] for r in metrics}
    summaries = []
    for version in range(steps + 1):
        policy = read(f"policy-v{version}.json")
        if policy["weight_version"] != version:
            raise ValueError("stale policy manifest")
        receipts = [
            read(f"rollout-engine{e}-tp{t}-v{version}.json")
            for e in range(rollout["instances"])
            for t in range(rollout["tp"])
        ]
        validate_readbacks(receipts, policy, rollout)
        if record and any(r.get("gpu_memory_utilization") is None for r in receipts):
            raise ValueError("Rollout receipt lacks gpu_memory_utilization")
        for r in receipts:
            node, gpu = rollout["engine_rank_map"][r["engine"]][r["tp_rank"]]
            actor = placements[node * profile["hardware"]["gpus_per_node"] + gpu]
            if any(r[k] != actor[k] for k in ("runtime", "node_ip", "physical_gpu")) or any(
                r["device"].get(k) != actor["device"].get(k)
                for k in ("pci_bus_id", "architecture", "device_name")
            ):
                raise ValueError("Rollout readback placement/runtime differs from Actor")
        if version == 0:
            continue
        actors = [read(f"actor-rank{rank}-v{version}.json") for rank in range(world)]
        for rank, actor in enumerate(actors):
            if (
                actor["rank"] != rank
                or actor["weight_version"] != version
                or actor["placement"] != placements[rank]
                or not actor["gradients_finite"]
                or not actor["gradients_nonzero"]
                or not actor["changed_parameters"]
            ):
                raise ValueError("ineffective or unverified native optimizer update")
        if record:
            if any(
                not math.isfinite(a["grad_norm_before_clipping"]) or not a["timers"] for a in actors
            ):
                raise ValueError("missing gradient norm or timers in an Actor receipt")
            validate_raw_records(
                root,
                profile,
                version,
                range(last_stage, world),
                launch.get("per_request_seed", True),
                range(world),
            )
        parity = [p for a in actors[last_stage:] for p in a["parity"]]
        if (
            any(not a["parity"] for a in actors[last_stage:])
            or not parity
            or any(
                p["compared_tokens"] <= 0
                or p["mismatch_count"] != 0
                or p["mean_abs_logprob_diff"] != 0
                for p in parity
            )
            or not sum(p["nonzero_advantages"] for p in parity)
        ):
            raise ValueError("missing/nonzero raw FP32 parity or zero GRPO advantages")
        values = by_step[version]
        times = {k: v for k, v in values.items() if k.startswith("timing_s/")}
        numeric = [
            values["perf/throughput"],
            values["perf/time_per_step"],
            *times.values(),
            *(r["sync_seconds"] for r in receipts),
        ]
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in numeric):
            raise ValueError("missing/invalid native performance metrics")
        peaks = [a["peak_allocated_bytes"] for a in actors + receipts]
        if min(peaks) <= 0:
            raise ValueError("missing GPU peak memory")
        summaries.append(
            dict(
                step=version,
                compared_tokens=sum(p["compared_tokens"] for p in parity),
                tokens_per_second=values["perf/throughput"] * world,
                step_seconds=values["perf/time_per_step"],
                phase_seconds=times,
                sync_max_seconds=max(r["sync_seconds"] for r in receipts),
                peak_allocated_bytes=max(peaks),
            )
        )
    hbm = hbm_samples_status(root, launch["node_ips"]) if record else None
    selected = summaries[warmup : warmup + measured]
    report = dict(
        status="RECEIPTS_VERIFIED",
        effective_updates=steps,
        mismatch_count=0,
        mean_abs_logprob_diff=0.0,
        warmup=warmup,
        measured=measured,
        steps=selected,
        amd_historical_comparison="NOT_RUN: matched AMD run artifacts unavailable",
        note="Receipt consistency checks; retain native logs and review on AMD hardware.",
    )
    if hbm is not None:
        report["hbm_samples"] = hbm
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--measured", type=int, default=3)
    args = parser.parse_args()
    report = verify_run(args.directory, warmup=args.warmup, measured=args.measured)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
