# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Figures of the training-outcome report (needs matplotlib; called by ``report``).

- ``heldout_<benchmark>.png``: score against updates, generated tokens, wall-clock hours and
  GPU-hours (protocol ``reporting.axes``), one line per run, targets as dashed lines;
- ``training.png``: per-update training reward, step time and train/rollout logp gap.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
)

ARM_COLORS = {"B0": "#7f7f7f", "B0+": "#2ca02c", "B1": "#1f77b4", "B2": "#ff7f0e"}
MODE_STYLES = {"async": "-", "sync": ":"}
AXES = (
    ("updates", "updates (optimizer steps)", 1.0),
    ("tokens", "generated tokens (M)", 1e-6),
    ("hours", "wall-clock (h)", 1.0),
    ("gpu_hours", "GPU-hours", 1.0),
)


def _x(point: Any, key: str) -> float | None:
    if key == "hours":
        return None if point.clock_s is None else point.clock_s / 3600
    return getattr(point, key)


def _style(run: Any) -> dict[str, Any]:
    label = f"{run.arm} {run.phase} {run.mode} s{run.seed}"
    if run.status != "completed":
        label += f" ({run.status})"
    return {
        "color": ARM_COLORS.get(str(run.arm), "#9467bd"),
        "linestyle": MODE_STYLES.get(str(run.mode), "-"),
        "marker": "o",
        "markersize": 3,
        "linewidth": 1.5,
        "label": label,
    }


def heldout_figure(
    runs: Sequence[Any], view: ProtocolView, bench: str, groups: Sequence[Mapping], path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(AXES), figsize=(4.2 * len(AXES), 3.4), sharey=True)
    for ax, (key, label, scale) in zip(axes, AXES):
        for run in runs:
            xs, ys = [], []
            for point in run.points:
                x, y = _x(point, key), point.scores.get(bench)
                if x is not None and y is not None:
                    xs.append(x * scale)
                    ys.append(y)
            if xs:
                ax.plot(xs, ys, **_style(run))
        for group in groups:
            target = group["targets"].get(bench)
            if target is not None:
                ax.axhline(
                    target,
                    color="black",
                    linestyle=MODE_STYLES.get(group["mode"], "--"),
                    linewidth=0.8,
                    alpha=0.6,
                )
        ax.set_xlabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"{bench} avg@{view.benchmark(bench).samples_per_problem}")
    if axes[-1].get_legend_handles_labels()[0]:
        axes[-1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Held-out {bench} ({view.benchmark(bench).role}), protocol {view.label}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def training_figure(runs: Sequence[Any], records: Mapping[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("reward", "training reward"),
        ("step_s", "step wall time (s)"),
        ("train_infer_logp_abs_diff", "|train - rollout logp| (mean)"),
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.4))
    for ax, (key, label) in zip(axes, panels):
        for run in runs:
            xs, ys = [], []
            for step in records[run.run_id].get("steps", []):
                if key == "step_s":
                    value = step["duration_s"] - step.get("excluded_s", 0.0)
                else:
                    value = step.get(key)
                if value is not None:
                    xs.append(step["updates"])
                    ys.append(value)
            if xs:
                style = _style(run)
                style["marker"] = None
                ax.plot(xs, ys, **style)
        ax.set_xlabel("updates")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_figures(report: Mapping[str, Any], view: ProtocolView, out: Path) -> list[Path]:
    runs = report["_summaries"]
    written = []
    for bench in view.benchmark_ids:
        if any(bench in p.scores for run in runs for p in run.points):
            path = out / f"heldout_{bench}.png"
            heldout_figure(runs, view, bench, report["groups"], path)
            written.append(path)
    records = report.get("_records", {})
    if records:
        path = out / "training.png"
        training_figure(runs, records, path)
        written.append(path)
    return written
