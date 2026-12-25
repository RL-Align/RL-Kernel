# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Figures of the pilot summary (needs matplotlib; called by ``pilot_summary``).

- ``pilot-heldout.png``: primary held-out score against updates and against wall-clock hours,
  one line per arm, the target as a dashed line, the sustained time-to-target point ringed;
- ``pilot-cost-to-target.png``: updates, hours and GPU-hours to the target per arm (small
  multiples, one scale each); arms that did not reach it are hatched to the end of their run;
- ``pilot-step-time.png``: steady-state step time vs B0 with its 95 % paired block-bootstrap
  interval and the share of updates the arm must save to break even on wall-clock.

Colours follow the categorical order of the dataviz reference palette (light): B0 blue, B1
orange, B2 aqua, B0+ yellow; every series is also labelled directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
MUTED = "#b9b8b1"
ARM_COLOR = {"B0": "#2a78d6", "B1": "#eb6834", "B2": "#1baf7a", "B0+": "#eda100"}
ARM_NAME = {"B0": "B0 native", "B0+": "B0+ native + TIS", "B1": "B1 strict", "B2": "B2 relaxed"}
ORDER = ("B0", "B0+", "B1", "B2")
WIDTH_IN, DPI = 12.3, 130


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
            "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
            "axes.titlesize": 12, "axes.titlelocation": "left", "axes.labelsize": 10.5,
            "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
            "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK_2,
            "ytick.color": INK_2, "text.color": INK, "legend.frameon": False, "font.size": 10.5,
        }
    )  # fmt: skip
    return plt


def _runs(summary: Mapping[str, Any]) -> list[Any]:
    used = {info["run_id"] for info in summary["arms"].values()}
    runs = [r for r in summary["_built"]["_summaries"] if r.run_id in used]
    return sorted(runs, key=lambda r: ORDER.index(r.arm) if r.arm in ORDER else 99)


def _note(fig: Any, text: str) -> None:
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=9, color=INK_2)


def _setup(summary: Mapping[str, Any]) -> str:
    setup = summary["setup"]
    hardware = "hardware not recorded"
    if setup["n_nodes"] is not None and setup["n_gpus_per_node"] is not None:
        hardware = f"{setup['n_nodes']} x {setup['n_gpus_per_node']} {setup['gpu'] or 'GPUs'}"
    return f"{setup['model']}, {hardware}"


def _source(summary: Mapping[str, Any]) -> str:
    return (
        f"Protocol {summary['protocol']}; {summary['mode']}, seed {summary['seed']}, "
        f"{summary['budget_updates']} updates per arm; {_setup(summary)}. "
        "One seed: selects arms to confirm, concludes nothing."
    )


def _spread(values: list[float], gap: float) -> list[float]:
    """Nudge label positions apart (sorted ascending) by at least ``gap``."""

    order = sorted(range(len(values)), key=lambda i: values[i])
    out = list(values)
    for prev, cur in zip(order, order[1:]):
        if out[cur] - out[prev] < gap:
            out[cur] = out[prev] + gap
    return out


def heldout_figure(summary: Mapping[str, Any], view: ProtocolView, path: Path) -> None:
    plt = _plt()
    bench = summary["primary"]
    target = summary["targets"].get(bench)
    runs = _runs(summary)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 5.0), sharey=True)
    axis_defs = (("updates", "updates (optimizer steps)"), ("hours", "wall-clock (h)"))
    for ax, (key, label) in zip(axes, axis_defs):
        ends: list[tuple[float, float, Any]] = []
        for run in runs:
            pts = [p for p in run.points if bench in p.scores and p.clock_s is not None]
            xs = [p.updates if key == "updates" else p.clock_s / 3600 for p in pts]
            ys = [p.scores[bench] for p in pts]
            if not xs:
                continue
            color = ARM_COLOR.get(run.arm, MUTED)
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4, zorder=3)
            hit = run.hit.get(bench)
            if hit:
                hx = hit["steps"] if key == "updates" else hit["hours"]
                hy = next(p.scores[bench] for p in pts if p.updates == hit["steps"])
                ax.plot([hx], [hy], marker="o", markersize=11, markerfacecolor="none",
                        markeredgecolor=INK, markeredgewidth=1.6, zorder=4)  # fmt: skip
            ends.append((xs[-1], ys[-1], run))
        if target is not None:
            ax.axhline(target, color=INK_2, linestyle="--", linewidth=1.1, zorder=2)
        low, high = ax.get_ylim()
        gap = 0.05 * (high - low)
        positions = _spread([y for _, y, _ in ends], gap)
        if positions:
            ax.set_ylim(low, max(high, max(positions) + gap))
        # Direct labels where every line ends at the same x (updates); the legend names the rest.
        for (x, _, run), y in zip(ends, positions if key == "updates" else []):
            hit = run.hit.get(bench)
            suffix = "" if hit else " (not reached)"
            ax.annotate(f"{ARM_NAME.get(run.arm, run.arm)}{suffix}", (x, y), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9.5, color=INK,
                        annotation_clip=False)  # fmt: skip
        ax.set_xlabel(label)
        right = max((x for x, _, _ in ends), default=1.0)
        ax.set_xlim(0, right * 1.22)
    axes[0].set_ylabel(f"{bench} avg@{view.benchmark(bench).samples_per_problem}")
    if target is not None:
        axes[0].annotate(f"target {target:.3f}", (0, target), xytext=(2, 4),
                         textcoords="offset points", fontsize=9, color=INK_2)  # fmt: skip
    axes[0].set_title(f"Held-out {bench}: ringed point = sustained time-to-target")
    handles = [plt.Line2D([], [], color=ARM_COLOR.get(r.arm, MUTED), linewidth=2,
                          label=ARM_NAME.get(r.arm, r.arm)) for r in runs]  # fmt: skip
    if len(handles) > 1:
        axes[1].legend(handles=handles, loc="lower right", fontsize=9)
    _note(fig, _source(summary))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _run_end(run: Any) -> dict[str, float | None]:
    last = max((p for p in run.points if p.clock_s is not None), key=lambda p: p.updates,
               default=None)  # fmt: skip
    if last is None:
        return {"steps": None, "hours": None, "gpu_hours": None}
    return {"steps": last.updates, "hours": last.clock_s / 3600, "gpu_hours": last.gpu_hours}


def cost_figure(summary: Mapping[str, Any], path: Path) -> None:
    plt = _plt()
    bench = summary["primary"]
    runs = _runs(summary)
    panels = (("steps", "updates to target"), ("hours", "hours to target"),
              ("gpu_hours", "GPU-hours to target"))  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 0.9 * max(len(runs), 2) + 2.2))
    labels = [ARM_NAME.get(r.arm, r.arm) for r in runs]
    for ax, (key, title) in zip(axes, panels):
        for i, run in enumerate(runs):
            hit = run.hit.get(bench)
            color = ARM_COLOR.get(run.arm, MUTED)
            if hit and hit.get(key) is not None:
                value = float(hit[key])
                ax.barh(i, value, height=0.56, color=color, zorder=2)
                text = {"steps": f"{value:.0f}", "hours": f"{value:.2f}"}.get(key, f"{value:.1f}")
            else:
                end = _run_end(run).get(key)
                value = float(end or 0.0)
                ax.barh(i, value, height=0.56, color="none", edgecolor=color, hatch="//",
                        linewidth=1.2, zorder=2)  # fmt: skip
                text = "not reached" + (f" (> {value:.0f})" if key == "steps" and end else "")
            ax.text(value, i, f"  {text}", va="center", fontsize=9.5, color=INK)
        ax.set_yticks(range(len(runs)), labels if ax is axes[0] else [""] * len(runs))
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=11)
        ax.margins(x=0.35)
    fig.suptitle(
        f"Cost to the sustained {bench} target (hatched: not reached by the end of the run)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    _note(fig, _source(summary) + f" GPU-hours = clock x {summary['setup']['n_gpus']} GPUs.")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def step_time_figure(summary: Mapping[str, Any], path: Path) -> None:
    plt = _plt()
    rows = [r for r in summary["rows"] if r["arm"] in ARM_COLOR]
    rows.sort(key=lambda r: ORDER.index(r["arm"]))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 0.8 * max(len(rows), 2) + 1.9))
    for i, row in enumerate(rows):
        ratio = 1.0 if row["arm"] == "B0" else row["step_time_vs_native"]
        color = ARM_COLOR[row["arm"]]
        if ratio is None:
            ax.text(1.0, i, "  no step-time data", va="center", fontsize=9.5, color=INK_2)
            continue
        ax.barh(i, ratio, height=0.56, color=color, zorder=2)
        ci = row.get("step_time_vs_native_ci95")
        if ci and ci[0] is not None:
            ax.errorbar(ratio, i, xerr=[[ratio - ci[0]], [ci[1] - ratio]], fmt="none",
                        ecolor=INK_2, elinewidth=1.3, capsize=4, zorder=3)  # fmt: skip
        text = f"{ratio:.2f}x"
        if row["arm"] != "B0" and ratio > 1:
            text += f"  (needs {1 - 1 / ratio:.0%} fewer updates to match B0 wall-clock)"
        x = ci[1] if ci and ci[1] is not None else ratio
        ax.text(x, i, f"  {text}", va="center", fontsize=9.5, color=INK)
    ax.axvline(1.0, color=INK_2, linewidth=1, zorder=1)
    ax.set_yticks(range(len(rows)), [ARM_NAME.get(r["arm"], r["arm"]) for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("steady-state time per update / B0")
    ax.margins(x=0.45)
    ax.set_title("Step time vs native (95 % paired block-bootstrap interval)")
    _note(fig, _source(summary))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def write_figures(summary: Mapping[str, Any], view: ProtocolView, out: Path) -> list[Path]:
    written: list[Path] = []
    jobs: Sequence[tuple[str, Any]] = (
        ("pilot-heldout.png", lambda p: heldout_figure(summary, view, p)),
        ("pilot-cost-to-target.png", lambda p: cost_figure(summary, p)),
        ("pilot-step-time.png", lambda p: step_time_figure(summary, p)),
    )
    for name, draw in jobs:
        draw(out / name)
        written.append(out / name)
    return written


__all__ = ["write_figures"]
