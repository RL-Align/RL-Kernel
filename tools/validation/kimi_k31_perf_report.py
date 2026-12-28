"""Summarize actual paired CUDA measurements and optionally render charts."""

import argparse
import json
import math
import statistics
from pathlib import Path

PHASES = ("rollout_s", "train_s", "logprob_s", "sync_s")


def positive(value, label, zero=False):
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value < 0 or (not zero and value == 0)):
        raise ValueError(f"Invalid {label}: {value}")
    return float(value)


def summarize(rows, run_id, gpus, nodes, warmup):
    if type(gpus) is not int or type(nodes) is not int or gpus <= 0 or nodes <= 0:
        raise ValueError("Invalid allocation")
    if type(warmup) is not int or warmup < 0:
        raise ValueError("Invalid warmup count")
    if not isinstance(rows, list) or len(rows) <= warmup:
        raise ValueError("No measured steps after warmup")
    for step, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get("step")) is not int:
            raise ValueError("Steps must be contiguous integers")
        if row["step"] != step:
            raise ValueError("Steps must be contiguous integers")
        if row.get("schema") != "kimi-k31.perf-step.v1" or row.get("run_id") != run_id:
            raise ValueError("Mixed or unknown run")
        if row.get("clock") != "synchronized_wall":
            raise ValueError("Require synchronized wall-clock measurement")
        if positive(row.get("step_s"), "step time") < max(
            positive(row.get(key), key, zero=True) for key in PHASES
        ):
            raise ValueError("A phase exceeds the step duration")
        for key in ("generated_tokens", "optimized_tokens"):
            if type(row.get(key)) is not int or row[key] <= 0:
                raise ValueError(f"Invalid token count: {key}")
        hbm = row.get("peak_hbm_bytes_by_rank")
        host = row.get("peak_host_bytes_by_node")
        if (
            not isinstance(hbm, list) or len(hbm) != gpus
            or not isinstance(host, list) or len(host) != nodes
        ):
            raise ValueError("Missing rank/node memory measurements")
        for value in hbm + host:
            if type(value) is not int or value <= 0:
                raise ValueError("Memory measurements must be positive integer bytes")
    selected = rows[warmup:]
    wall = sum(r["step_s"] for r in selected)
    return {
        "run_id": run_id, "measured_steps": len(selected), "warmup_steps": warmup,
        "wall_s": wall, "measured_gpu_hours": gpus * wall / 3600,
        "generated_tokens_per_e2e_s": sum(r["generated_tokens"] for r in selected) / wall,
        "optimized_tokens_per_e2e_s": sum(r["optimized_tokens"] for r in selected) / wall,
        "median_step_s": statistics.median(r["step_s"] for r in selected),
        "median_phases_s": {k: statistics.median(r[k] for r in selected) for k in PHASES},
        "peak_hbm_gib_per_rank": max(
            max(r["peak_hbm_bytes_by_rank"]) for r in selected
        ) / 2**30,
        "peak_host_gib_per_node": max(
            max(r["peak_host_bytes_by_node"]) for r in selected
        ) / 2**30,
    }

def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def chart(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Native", "RL-Kernel Strict"]
    values = [report["native"], report["strict"]]
    metrics = [
        ("median_step_s", "Median RL step", "s"),
        ("generated_tokens_per_e2e_s", "Generated tokens / E2E second", "tokens/s"),
        ("peak_hbm_gib_per_rank", "Peak HBM per rank", "GiB"),
        ("peak_host_gib_per_node", "Peak host memory per node", "GiB"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    for ax, (key, title, unit) in zip(axes.flat, metrics):
        bars = ax.bar(names, [x[key] for x in values], color=["#6B7F91", "#167C80"])
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(unit)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.margins(y=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Kimi K3.1 Pro | matched CUDA measurements", fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--conditions", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--strict", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chart", type=Path)
    args = p.parse_args()
    conditions = json.loads(args.conditions.read_text(encoding="utf-8"))
    if (
        not isinstance(conditions, dict)
        or conditions.get("schema") != "kimi-k31.comparison-check.v1"
        or conditions.get("conditions_match") is not True
    ):
        raise ValueError("Require item 53 matched conditions")
    match = conditions.get("match")
    if not isinstance(match, dict) or not isinstance(match.get("topology"), dict):
        raise ValueError("Missing comparison topology")
    topo = match["topology"]
    nodes = topo.get("nodes")
    per_node = topo.get("gpus_per_node")
    if (type(nodes) is not int or nodes <= 0
            or type(per_node) is not int or per_node <= 0):
        raise ValueError("Invalid node/GPU counts in comparison conditions")
    steps = match.get("steps")
    if type(steps) is not int or steps <= 0:
        raise ValueError("Invalid step count in comparison conditions")
    for arm in ("native", "strict"):
        if not isinstance(conditions.get(f"{arm}_run_id"), str) or not conditions[f"{arm}_run_id"]:
            raise ValueError(f"Missing {arm} run ID")
    gpus = nodes * per_node
    native_rows, strict_rows = read_rows(args.native), read_rows(args.strict)
    if len(native_rows) != len(strict_rows) or len(native_rows) != steps:
        raise ValueError("Runs must cover the same declared step window")
    native = summarize(native_rows, conditions["native_run_id"], gpus, nodes, args.warmup)
    strict = summarize(strict_rows, conditions["strict_run_id"], gpus, nodes, args.warmup)
    report = {
        "schema": "kimi-k31.perf-report.v1", "native": native, "strict": strict,
        "strict_over_native_median_step": strict["median_step_s"] / native["median_step_s"],
        "scope": "measured window only; phase clocks may overlap; not billed GPU-hours",
    }
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if args.chart:
        if args.chart.exists():
            raise FileExistsError(args.chart)
        chart(report, args.chart)


if __name__ == "__main__":
    main()
