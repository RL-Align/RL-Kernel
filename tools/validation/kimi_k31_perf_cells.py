# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 55: performance / memory report over several matched cells, with deltas.

A *cell* is one fixture x topology (``4L-1node``, ``13L-2node`` ...) with a row-53 conditions
report and ``kimi-k31.perf-step.v1`` rows per arm (``tools.validation.kimi_k31_perf_steps``).
Each arm is summarised with #994's ``tools.validation.kimi_k31_perf_report.summarize`` unchanged
(weighted throughput, median step and phases, measured-window GPU-hours, max per-rank HBM and
per-node host peaks). This tool adds what row 55 asks on top:

* deltas of strict against native, and against each already-aligned arm present
  (``aligned-*``, separately labelled; arms other than native / strict are not part of the row-53
  condition match and carry their own conditions note): ratio and absolute difference for step,
  throughput, each phase, GPU-hours per million generated tokens and the memory peaks;
* the trainer processes' CUDA allocator peak (non-required ``trainer_allocator_peak_bytes``);
* kernel latency per bound seam from ``benchmarks/benchmark_kimi_k31_miles_seams.py``;
* charts (``--charts DIR``): per-cell step / phase small multiples, throughput, memory and
  seam latency.

Cell spec (``--cell``, repeatable): ``label=<name>,conditions=<json>,native=<jsonl>,strict=<jsonl>
[,aligned-<name>=<jsonl>...][,perf_note=<reason>]``.

``perf_note`` marks a cell whose arms were not measured under comparable conditions (for example
a JIT cache shared between arms that run one after the other). Its conditions and provenance are
reported as usual and its per-arm numbers are kept, labelled, but it gets no deltas, its chart says
"not comparable" and it is left out of the ratio chart.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tools.validation import kimi_k31_perf_report as report994

SCHEMA = "kimi-k31.perf-cells.v1"
GIB = 2**30
DELTA_KEYS = (
    "median_step_s",
    "generated_tokens_per_e2e_s",
    "optimized_tokens_per_e2e_s",
    "gpu_hours_per_million_generated_tokens",
    "peak_hbm_gib_per_rank",
    "peak_host_gib_per_node",
    "trainer_allocator_peak_gib",
)
WORKLOAD_KEYS = (
    "model",
    "layers",
    "rollout-batch-size",
    "n-samples-per-prompt",
    "rollout-max-response-len",
)
CONDITION_SCHEMAS = (
    "kimi-k31.comparison-check.v1",  # #992 accepted (upstream or labelled B200 scope mode)
    "kimi-k31.comparison-conditions-only.v1",  # #992 rejected the strict provenance only
)
COLORS = {"native": "#257de0", "strict": "#f47230", "aligned": "#00b894"}


def parse_cell(spec: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in spec.split(","):
        key, _, value = item.partition("=")
        if not value:
            raise ValueError(f"bad cell item {item!r}")
        out[key.strip()] = value.strip()
    for key in ("label", "conditions", "native", "strict"):
        if key not in out:
            raise ValueError(f"cell needs {key}=")
    return out


def summarize_arm(
    rows: list[dict[str, Any]], run_id: str, gpus: int, nodes: int, warmup: int
) -> dict[str, Any]:
    summary = report994.summarize(rows, run_id, gpus, nodes, warmup)
    selected = rows[warmup:]
    tokens = sum(r["generated_tokens"] for r in selected)
    summary["gpu_hours_per_million_generated_tokens"] = summary["measured_gpu_hours"] / tokens * 1e6
    alloc: list[int] = [
        int(r["trainer_allocator_peak_bytes"])
        for r in selected
        if r.get("trainer_allocator_peak_bytes")
    ]
    summary["trainer_allocator_peak_gib"] = max(alloc) / GIB if alloc else None
    summary["median_other_s"] = _median(
        [r["step_s"] - r["rollout_s"] - r["train_s"] - r["sync_s"] for r in selected]
    )
    summary["steps_s"] = [r["step_s"] for r in rows]
    return summary


def _median(values: list[float]) -> float:
    import statistics

    return float(statistics.median(values))


def delta(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in DELTA_KEYS:
        a, b = base.get(key), other.get(key)
        if a is None or b is None:
            continue
        out[key] = {"ratio": b / a if a else None, "diff": b - a}
    for phase, a in base["median_phases_s"].items():
        b = other["median_phases_s"][phase]
        out[f"median_{phase}"] = {"ratio": b / a if a else None, "diff": b - a}
    return out


def build_cell(spec: dict[str, str], warmup: int) -> dict[str, Any]:
    conditions = json.loads(Path(spec["conditions"]).read_text())
    if (
        conditions.get("schema") not in CONDITION_SCHEMAS
        or conditions.get("conditions_match") is not True
    ):
        raise ValueError(f"{spec['label']}: matched conditions report required")
    topo = conditions["match"]["topology"]
    nodes, gpus = int(topo["nodes"]), int(topo["nodes"]) * int(topo["gpus_per_node"])
    steps = int(conditions["match"]["steps"])
    arms: dict[str, Any] = {}
    for arm, path in spec.items():
        if arm in ("label", "conditions", "perf_note"):
            continue
        rows = report994.read_rows(Path(path))
        if len(rows) != steps:
            raise ValueError(f"{spec['label']}/{arm}: {len(rows)} rows for {steps} declared steps")
        if arm in ("native", "strict"):
            run_id = conditions[f"{arm}_run_id"]
        elif arm.startswith("aligned-"):
            run_id = rows[0]["run_id"]
        else:
            raise ValueError(f"unknown arm {arm!r}")
        arms[arm] = summarize_arm(rows, run_id, gpus, nodes, warmup)
    perf_note = spec.get("perf_note")
    deltas = {} if perf_note else {"strict_vs_native": delta(arms["native"], arms["strict"])}
    for arm in arms if not perf_note else ():
        if arm.startswith("aligned-"):
            deltas[f"{arm}_vs_native"] = delta(arms["native"], arms[arm])
            deltas[f"strict_vs_{arm}"] = delta(arms[arm], arms["strict"])
    return {
        "cell": spec["label"],
        "checker_mode": conditions.get("checker_mode", "upstream"),
        "substituted_fields": conditions.get("substituted_fields", []),
        "substituted_diffs": conditions.get("substituted_diffs", {}),
        "conditions_schema": conditions["schema"],
        # set when #992 rejected only the strict arm's provenance (conditions-only record)
        "strict_provenance": conditions.get("strict_provenance", {"accepted": True}),
        "algorithm": conditions["match"]["algorithm"],
        "topology": topo,
        "workload": {k: conditions["match"]["workload"].get(k) for k in WORKLOAD_KEYS},
        "steps": steps,
        "warmup": warmup,
        "arms": arms,
        "perf_comparable": not perf_note,
        "perf_note": perf_note,
        "deltas": deltas,
    }  # fmt: skip


def charts(result: dict[str, Any], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    written: list[Path] = []

    def color(arm: str) -> str:
        return COLORS["aligned" if arm.startswith("aligned-") else arm]

    def bars(ax: Any, labels: list[str], values: list[float], arms: list[str], fmt: str) -> None:
        bar = ax.bar(
            labels,
            values,
            color=[color(a) for a in arms],
            width=0.62,
            edgecolor="white",
            linewidth=2,
        )
        ax.bar_label(bar, fmt=fmt, padding=3, fontsize=8, color="#333333")
        ax.margins(y=0.2)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)

    cells = result["cells"]
    panels = (
        ("median_step_s", "E2E step (median)", "s", "%.1f"),
        ("rollout_s", "Rollout phase", "s", "%.1f"),
        ("train_s", "Train phase", "s", "%.1f"),
        ("sync_s", "Weight sync phase", "s", "%.2f"),
        ("generated_tokens_per_e2e_s", "Generated tokens / E2E s", "tokens/s", "%.0f"),
        (
            "gpu_hours_per_million_generated_tokens",
            "GPU-hours / 1M generated tokens",
            "GPU-h",
            "%.2f",
        ),
        ("peak_hbm_gib_per_rank", "Peak HBM per GPU (NVML, all processes)", "GiB", "%.1f"),
        ("peak_host_gib_per_node", "Peak host memory per node", "GiB", "%.0f"),
    )
    for cell in cells:
        arms = list(cell["arms"])
        fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
        for ax, (key, title, unit, fmt) in zip(axes.flat, panels):
            vals = [
                cell["arms"][a]["median_phases_s"][key] if key.endswith("_s") and key in
                cell["arms"][a]["median_phases_s"] else cell["arms"][a][key] for a in arms
            ]  # fmt: skip
            bars(ax, arms, vals, arms, fmt)
            ax.set_title(title, loc="left", fontsize=10)
            ax.set_ylabel(unit)
        topo = cell["topology"]
        title = (
            f"Kimi-K3.1 fixture | Miles W4A16 LoRA, {cell.get('algorithm', 'score_centering')} "
            f"| {cell['cell']} | "
            f"{topo['nodes']}x{topo['gpus_per_node']} {topo['gpu']} | "
            f"medians of {cell['steps'] - cell['warmup']} measured steps"
        )
        if "algorithm" in cell.get("substituted_fields", []):
            title += (
                f"\nloss substituted for #992's pinned score_centering ({cell['checker_mode']}); "
                "conditions only"
            )
        provenance = cell.get("strict_provenance") or {}
        if provenance.get("accepted") is False:
            title += (
                "\nstrict arm: #992 strict provenance not accepted ("
                + "; ".join(provenance.get("failures", []))
                + ")"
            )
        if cell.get("perf_comparable") is False:
            title += f"\nPERF NOT COMPARABLE ({cell['perf_note']}): conditions / provenance only"
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
        path = out_dir / f"perf-{cell['cell']}.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        written.append(path)

    comparable = [c for c in cells if c.get("perf_comparable", True)]
    if comparable and len(cells) > 1:
        # one row per cell (long labels stay readable); a stem from the 1.0 parity line to the
        # ratio, so the axis need not start at 0 without exaggerating bar lengths
        height = 1.2 + 0.32 * len(comparable)
        fig, axes = plt.subplots(1, 4, figsize=(15, height), sharey=True, constrained_layout=True)
        labels = [c["cell"] for c in comparable][::-1]
        ys = list(range(len(labels)))
        for ax, (key, title) in zip(
            axes, (("median_step_s", "E2E step (median)"),
                   ("median_rollout_s", "Rollout phase (median)"),
                   ("median_train_s", "Train phase (median)"),
                   ("peak_hbm_gib_per_rank", "Peak HBM per GPU"))
        ):  # fmt: skip
            vals = [c["deltas"]["strict_vs_native"][key]["ratio"] for c in comparable][::-1]
            ax.axvline(1.0, color="#9c9c9c", linewidth=1)
            ax.hlines(ys, 1.0, vals, color=COLORS["strict"], linewidth=2)
            ax.plot(vals, ys, "o", color=COLORS["strict"], markersize=8)
            for y, v in zip(ys, vals):
                ax.annotate(
                    f"{v:.2f}x", (v, y), xytext=(8 if v >= 1.0 else -8, 0),
                    textcoords="offset points", va="center", ha="left" if v >= 1.0 else "right",
                    fontsize=8, color="#333333",
                )  # fmt: skip
            lo, hi = min(vals + [1.0]), max(vals + [1.0])
            pad = max(0.04, 0.25 * (hi - lo))
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_yticks(ys, labels)
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", labelsize=8)
            ax.set_title(f"{title}, strict / native", loc="left", fontsize=10)
            ax.set_xlabel("ratio (< 1: strict lower)")
        path = out_dir / "perf-cells-ratio.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        written.append(path)

    seams = result.get("kernel_latency")
    if seams:
        rows = seams["rows"]
        labels = [f"{r['op']}\n{r['case'].replace('_', ' ')}" for r in rows]
        fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), constrained_layout=True)
        for ax, (suffix, title) in zip(
            axes, (("fwd", "Forward"), ("fwdbwd", "Forward + backward"))
        ):
            idx = [i for i, r in enumerate(rows) if f"native_{suffix}_ms" in r]
            width = 0.38
            xs = list(range(len(idx)))
            for shift, arm in ((-width / 2, "native"), (width / 2, "strict")):
                vals = [rows[i][f"{arm}_{suffix}_ms"] for i in idx]
                bar = ax.bar([x + shift for x in xs], vals, width, color=COLORS[arm], label=arm,
                             edgecolor="white", linewidth=2)  # fmt: skip
                ax.bar_label(bar, fmt="%.2f", padding=2, fontsize=7, color="#333333")
            ax.set_xticks(xs, [labels[i] for i in idx], fontsize=7)
            ax.set_yscale("log")
            ax.set_ylabel("ms per call (median, log)")
            ax.set_title(
                f"Seam latency, {title.lower()} ({seams['device']})", loc="left", fontsize=10
            )
            ax.legend(frameon=False, fontsize=8)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        path = out_dir / "seam-latency.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        written.append(path)
    return written


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--cell", action="append", required=True)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--kernel-latency", type=Path)
    p.add_argument("--pending", action="append", default=[], help="pending cell / metric notes")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--charts", type=Path)
    a = p.parse_args()
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "cells": [build_cell(parse_cell(spec), a.warmup) for spec in a.cell],
        "pending": a.pending,
        "scope": (
            "reduced-fixture B200 cells; measured window only; phases may overlap; "
            "not billed GPU-hours"
        ),
    }
    if a.kernel_latency:
        lat = json.loads(a.kernel_latency.read_text())
        result["kernel_latency"] = {
            **{
                k: lat[k]
                for k in (
                    "device",
                    "capability",
                    "torch",
                    "warmup",
                    "iters",
                    "tokens",
                    "tp",
                    "timing",
                )
            },
            "rows": [
                {k: v for k, v in r.items() if not k.endswith("samples_ms")} for r in lat["rows"]
            ],
        }
    with a.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    if a.charts:
        for path in charts(result, a.charts):
            print(path)


if __name__ == "__main__":
    main()
