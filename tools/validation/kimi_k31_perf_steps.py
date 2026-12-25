# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 55: turn one arm's probe and memory samples into ``kimi-k31.perf-step.v1`` rows.

Inputs (one Miles run, either arm):

* ``--probe``: the ``RL_KERNEL_KIMI_K31_PERF_DIR`` of the run (``perf-*.jsonl`` written by
  ``rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.perf_probe``);
* ``--mem``: the directory of ``tools.validation.kimi_k31_node_sampler`` (``mem-<host>.jsonl``).

Step ``k`` runs from the end of the driver's previous weight sync (the initial sync for step 0) to
the end of its own sync (``update_weights(rollout_id=k)``). Miles skips the sync after the last
rollout, so the last step ends with its last trainer ``train`` phase and has ``sync_s = 0``. All
step boundaries are driver awaits, so they are synchronised over every rank and engine.

Per step: ``rollout_s`` = the rollout manager's ``rollout`` timer, ``train_s`` = the span of the
trainer ranks' ``train`` timers (earliest start to latest end; ``train`` includes Miles'
``log_probs`` pass when it runs), ``logprob_s`` = the span of ``log_probs`` / ``ref_log_probs``
(zero with ``--use-rollout-logprobs``), ``sync_s`` = the driver sync. Token counts come from Miles'
``log_rollout_data`` (global, not per rank). ``peak_hbm_bytes_by_rank`` is the maximum NVML
``used`` of each GPU inside the step window, in node order then NVML order;
``peak_host_bytes_by_node``
the maximum node-wide ``MemTotal - MemAvailable``. The sampler's cgroup counter is not used: inside
the Pyxis container ``/proc/self/cgroup`` resolves to the node's root memory cgroup, whose v1
``usage_in_bytes`` is dominated by page cache (about 1.6 TB on an idle B200 node), so it measures
neither the job nor its resident memory. Node-wide memory includes other tenants; the launcher
records the co-tenant job count per node next to the run. The writer also adds the trainer
processes' cumulative CUDA allocator peaks (``trainer_allocator_peak_bytes``) as a non-required
field, the shortest and longest response of the step, and, when the sampler ran with
``--per-process``, the HBM peak of the step, the rollout and the train phase split by process role
(``hbm_by_role``).

Writes ``<out>`` (JSONL, the schema of ``tools.validation.kimi_k31_perf_report``) and
``<out>.meta.json`` (methods, node count, GPUs, phase counts). Host names are not written.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

STEP_SCHEMA = "kimi-k31.perf-step.v1"
LOGPROB_PHASES = ("log_probs", "ref_log_probs")


def _read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(paths):
        with path.open() as stream:
            for line in stream:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def load_probe(probe_dir: Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(list(probe_dir.glob("perf-*.jsonl")))
    if not rows:
        raise ValueError(f"no probe records under {probe_dir}")
    return rows


def load_mem(mem_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    headers: dict[str, dict[str, Any]] = {}
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _read_jsonl(list(mem_dir.glob("mem-*.jsonl"))):
        if row.get("kind") == "header":
            headers[row["host"]] = row
        elif row.get("kind") == "sample":
            samples[row["host"]].append(row)
    if not samples:
        raise ValueError(f"no memory samples under {mem_dir}")
    return headers, samples


def load_titles(mem_dir: Path) -> dict[tuple[str, int], str]:
    """Last recorded process title per (host, pid); empty without ``--per-process``."""
    return {
        (row["host"], int(row["pid"])): str(row["title"])
        for row in _read_jsonl(list(mem_dir.glob("mem-*.jsonl")))
        if row.get("kind") == "process"
    }


def hbm_by_role(
    mem_samples: dict[str, list[dict[str, Any]]],
    window: tuple[float, float],
    trainers: set[tuple[str, int]],
    titles: dict[tuple[str, int], str],
) -> dict[str, int] | None:
    """The highest NVML ``used`` of any GPU inside ``window``, split by the role of its processes.

    ``trainer``: the pids that recorded a ``train`` phase; ``sglang``: titles starting with
    ``sglang``; ``other``: any other process; ``unattributed``: NVML ``used`` minus their sum
    (driver reservation). ``None`` when the samples carry no per-process memory.
    """
    best: tuple[int, str, list[list[int]]] | None = None
    for host, samples in mem_samples.items():
        for sample in samples:
            if "gpu_processes" not in sample or not window[0] <= sample["t"] <= window[1]:
                continue
            for used, procs in zip(sample["gpu_used_bytes"], sample["gpu_processes"]):
                if best is None or used > best[0]:
                    best = (int(used), host, procs)
    if best is None:
        return None
    used, host, procs = best
    out = {"used": used, "trainer": 0, "sglang": 0, "other": 0}
    for pid, size in procs:
        if (host, pid) in trainers:
            role = "trainer"
        elif titles.get((host, pid), "").startswith("sglang"):
            role = "sglang"
        else:
            role = "other"
        out[role] += int(size)
    out["unattributed"] = used - out["trainer"] - out["sglang"] - out["other"]
    return out


def _per_process(
    rows: list[dict[str, Any]], name: str
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    """Phase records of ``name`` per (host, pid), in time order."""
    out: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("kind") == "phase" and row.get("name") == name:
            out[(row["host"], row["pid"])].append(row)
    for events in out.values():
        events.sort(key=lambda r: r["t0"])
    return out


def _span(events: list[dict[str, Any]]) -> float:
    if not events:
        return 0.0
    return max(e["t1"] for e in events) - min(e["t0"] for e in events)


def build_rows(
    probe: list[dict[str, Any]],
    mem_samples: dict[str, list[dict[str, Any]]],
    run_id: str,
    steps: int,
    host_order: list[str] | None = None,
    titles: dict[tuple[str, int], str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    syncs = sorted((r for r in probe if r.get("kind") == "sync"), key=lambda r: r["t0"])
    initial = [s for s in syncs if s.get("rollout_id") is None]
    by_step = {s["rollout_id"]: s for s in syncs if s.get("rollout_id") is not None}
    if not initial:
        raise ValueError("missing the driver's initial weight sync")
    tokens = {r["rollout_id"]: r for r in probe if r.get("kind") == "tokens"}

    rollout_procs = _per_process(probe, "rollout")
    if len(rollout_procs) != 1:
        raise ValueError(f"expected one rollout-manager process, found {len(rollout_procs)}")
    (rollouts,) = rollout_procs.values()
    train_procs = _per_process(probe, "train")
    if not train_procs:
        raise ValueError("no trainer 'train' phases")
    logprob_procs: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for name in LOGPROB_PHASES:
        for key, events in _per_process(probe, name).items():
            logprob_procs[key].extend(events)

    for name, events in (
        ("rollout", rollouts),
        *((f"train{k}", v) for k, v in train_procs.items()),
    ):
        if len(events) < steps:
            raise ValueError(f"{name}: {len(events)} phases for {steps} steps")

    hosts = host_order or sorted(mem_samples)
    missing = set(hosts) - set(mem_samples)
    if missing:
        raise ValueError(f"memory samples missing for {len(missing)} node(s)")
    gpus_per_node = {h: len(mem_samples[h][0]["gpu_used_bytes"]) for h in hosts}

    rows: list[dict[str, Any]] = []
    start = initial[0]["t1"]
    for step in range(steps):
        train_events = [events[step] for events in train_procs.values()]
        sync = by_step.get(step)
        end = sync["t1"] if sync is not None else max(e["t1"] for e in train_events)
        if step < steps - 1 and sync is None:
            raise ValueError(f"step {step}: missing driver sync (only the last step may skip it)")
        if step not in tokens:
            raise ValueError(f"step {step}: no token counts")
        rollout = rollouts[step]
        if not (start - 1e-3 <= rollout["t0"] and rollout["t1"] <= end + 1e-3):
            raise ValueError(f"step {step}: rollout phase lies outside the step window")
        lp_events: list[dict[str, Any]] = []
        for events in logprob_procs.values():
            lp_events.extend(e for e in events if start <= e["t0"] and e["t1"] <= end)
        hbm: list[int] = []
        host_peak: list[int] = []
        for host in hosts:
            window = [s for s in mem_samples[host] if start <= s["t"] <= end]
            if not window:
                raise ValueError(f"step {step}: no memory sample inside the window on a node")
            for gpu in range(gpus_per_node[host]):
                hbm.append(max(int(s["gpu_used_bytes"][gpu]) for s in window))
            host_peak.append(max(int(s["host_used_bytes"]) for s in window))
        alloc = [
            e["cuda"]["max_allocated"]
            for e in train_events
            if isinstance(e.get("cuda"), dict) and e["cuda"].get("max_allocated")
        ]
        rows.append(
            {
                "schema": STEP_SCHEMA,
                "run_id": run_id,
                "step": step,
                "clock": "synchronized_wall",
                "step_s": end - start,
                "rollout_s": rollout["t1"] - rollout["t0"],
                "train_s": _span(train_events),
                "logprob_s": _span(lp_events),
                "sync_s": 0.0 if sync is None else sync["t1"] - sync["t0"],
                "generated_tokens": int(tokens[step]["generated_tokens"]),
                "optimized_tokens": int(tokens[step]["optimized_tokens"]),
                "samples": int(tokens[step]["samples"]),
                "peak_hbm_bytes_by_rank": hbm,
                "peak_host_bytes_by_node": host_peak,
                "trainer_allocator_peak_bytes": max(alloc) if alloc else None,
            }
        )
        lengths = tokens[step].get("response_lengths")
        if lengths:
            rows[-1]["response_length_min"] = int(min(lengths))
            rows[-1]["response_length_max"] = int(max(lengths))
        train_window = (min(e["t0"] for e in train_events), max(e["t1"] for e in train_events))
        by_phase = {
            name: hbm_by_role(
                {h: mem_samples[h] for h in hosts}, window, set(train_procs), titles or {}
            )
            for name, window in (
                ("step", (start, end)),
                ("rollout", (rollout["t0"], rollout["t1"])),
                ("train", train_window),
            )
        }
        if by_phase["step"] is not None:
            rows[-1]["hbm_by_role"] = by_phase
        start = end
    meta = {
        "schema": "kimi-k31.perf-steps-meta.v1",
        "run_id": run_id,
        "steps": steps,
        "nodes": len(hosts),
        "gpus_per_node": [gpus_per_node[h] for h in hosts],
        "trainer_processes": len(train_procs),
        "logprob_phase_processes": len(logprob_procs),
        "initial_sync_s": initial[0]["t1"] - initial[0]["t0"],
        "last_step_has_sync": (steps - 1) in by_step,
        "phase_definitions": {
            "step_s": (
                "driver sync end (k-1) to driver sync end (k); "
                "last step ends at its last train phase"
            ),
            "rollout_s": "rollout manager Timer 'rollout'",
            "train_s": "span of trainer Timer 'train' over ranks",
            "logprob_s": "span of trainer Timer 'log_probs'/'ref_log_probs' inside the step",
            "sync_s": "driver miles.ray.placement_group.update_weights",
        },
    }
    return rows, meta


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--mem", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _, samples = load_mem(args.mem)
    rows, meta = build_rows(
        load_probe(args.probe), samples, args.run_id, args.steps, titles=load_titles(args.mem)
    )
    for header_path in sorted(args.mem.glob("mem-*.jsonl")):
        with header_path.open() as stream:
            first = json.loads(stream.readline())
        meta.setdefault("memory_methods", []).append(
            {k: first.get(k) for k in ("gpu_method", "host_method", "interval_s")}
        )
    meta["host_peak_method"] = (
        "node-wide /proc/meminfo MemTotal-MemAvailable (cgroup counter unused)"
    )
    with args.out.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    Path(f"{args.out}.meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
