# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Figures of the cost-to-quality report (needs matplotlib; called by ``cost_quality``).

Per group (``<phase>_<mode>``):

- ``heldout_<bench>``: held-out score of every seed against updates, generated tokens,
  wall-clock and GPU-hours (protocol ``reporting.axes``), the mean over seeds on the updates
  axis, the target as a dashed line;
- ``reach_<bench>``: fraction of seeds that have confirmed the target (Kaplan-Meier) on the
  same four axes, censored seeds marked at their end;
- ``paired``: per-seed paired final-score difference and time-to-target ratio against native
  with the mean and its 95 % t interval, margin and ratio thresholds drawn; censored bounds
  drawn as arrowheads pointing to where the true value lies;
- ``breakdown``: steady-state step time split into rollout, recompute, train, weight update
  and other, per arm; ``staleness``: realized lag distribution per arm.

Arm colours: native is the neutral reference; the three other arms take the first three
slots of a categorical palette checked for colour-vision deficiency. Every figure has a
legend and direct labels, and every value is also in the report's CSV files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality_stats as S
from rl_engine.integrations.orchestrators.areal.experiments.outcome import report
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
)

ARM_COLORS = {"B0": "#595959", "B1": "#257de0", "B2": "#f47230", "B0+": "#00b894"}
OTHER_COLOR = "#8c8c8c"
TEXT = "#333333"
GRID = "#e6e6e6"
# One-hue ramp (light to dark) for ordered parts of a whole (breakdown, staleness).
RAMP = ("#0f4a96", "#2370cd", "#519ced", "#84b9f3", "#b6d5f8")
AXES = (
    ("steps", "updates (optimizer steps)", 1.0),
    ("tokens", "generated tokens (M)", 1e-6),
    ("hours", "wall-clock (h)", 1.0),
    ("gpu_hours", "GPU-hours", 1.0),
)


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": "#bfbfbf",
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    return plt


def _color(arm: Any) -> str:
    return ARM_COLORS.get(str(arm), OTHER_COLOR)


def _label(arm: Any) -> str:
    return report.MODE_LABELS.get(str(arm), str(arm))


def _point_x(point: report.Point, key: str) -> float | None:
    if key == "steps":
        return float(point.updates)
    if key == "tokens":
        return point.tokens
    if key == "hours":
        return None if point.clock_s is None else point.clock_s / 3600
    return point.gpu_hours


def _group_runs(runs: Sequence[Any], group: Mapping[str, Any]) -> list[Any]:
    return [
        r for r in runs if r.summary.phase == group["phase"] and r.summary.mode == group["mode"]
    ]


def _arms(group: Mapping[str, Any]) -> list[str]:
    return [row["arm"] for row in group["arms"]]


def _direct_labels(ax: Any, ends: Sequence[tuple[float, float, str]]) -> None:
    """Label line ends, nudged apart so labels never overlap."""

    if not ends:
        return
    low, high = ax.get_ylim()
    gap = 0.06 * (high - low)
    placed: list[float] = []
    for y, x, text in sorted(ends):
        y_text = max([y] + [p + gap for p in placed[-1:]])
        placed.append(y_text)
        ax.annotate(
            text,
            (x, y),
            xytext=(x, y_text),
            textcoords="data",
            fontsize=8,
            color=TEXT,
            va="center",
            ha="left",
            annotation_clip=False,
        )


def heldout_figure(group: Mapping[str, Any], runs: Sequence[Any], bench: str, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, len(AXES), figsize=(4.0 * len(AXES), 3.3), sharey=True)
    target = group["targets"].get(bench)
    for ax, (key, label, scale) in zip(axes, AXES):
        ends: list[tuple[float, float, str]] = []
        for arm in _arms(group):
            members = [r for r in runs if str(r.summary.arm) == arm]
            for run in members:
                pts = [
                    (_point_x(p, key), p.scores[bench])
                    for p in report.series(run.summary.points, bench, run.summary.steps_planned)
                ]
                pts = [(x * scale, 100 * y) for x, y in pts if x is not None]
                if pts:
                    ax.plot(*zip(*pts), color=_color(arm), linewidth=1.0, alpha=0.45)
            if key == "steps" and members:
                by_step: dict[int, list[float]] = {}
                for run in members:
                    for p in report.series(run.summary.points, bench, run.summary.steps_planned):
                        by_step.setdefault(p.updates, []).append(p.scores[bench])
                xs = sorted(s for s, v in by_step.items() if len(v) == len(members))
                if xs:
                    ys = [100 * sum(by_step[s]) / len(by_step[s]) for s in xs]
                    ax.plot(xs, ys, color=_color(arm), linewidth=2.0, label=_label(arm))
                    ends.append((ys[-1], xs[-1], _label(arm)))
        if target is not None:
            ax.axhline(100 * target, color="#7f7f7f", linestyle="--", linewidth=1.0)
        _direct_labels(ax, ends)
        ax.set_xlabel(label)
    axes[0].set_ylabel(f"{bench} score (points)")
    if target is not None:
        axes[-1].annotate(
            "target",
            (1.0, 100 * target),
            xycoords=("axes fraction", "data"),
            xytext=(2, 2),
            textcoords="offset points",
            fontsize=8,
            color=TEXT,
            ha="right",
        )
    axes[0].legend(loc="lower right", fontsize=8, title="mean over seeds; thin = seeds")
    fig.suptitle(f"{group['phase']} ({group['mode']}): held-out {bench}", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def reach_figure(group: Mapping[str, Any], runs: Sequence[Any], bench: str, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, len(AXES), figsize=(4.0 * len(AXES), 3.0), sharey=True)
    for ax, (key, label, scale) in zip(axes, AXES):
        for arm in _arms(group):
            items = [
                r.to_target[bench][key]
                for r in runs
                if str(r.summary.arm) == arm and bench in r.to_target
            ]
            if not items:
                continue
            curve = S.reach_curve(items)
            ends = [i.value * scale for i in items if not i.reached and i.value is not None]
            xs = [0.0] + [x * scale for x, _ in curve]
            ys = [0.0] + [100 * y for _, y in curve]
            right = max(xs + ends) if (xs + ends) else 0.0
            xs.append(right)
            ys.append(ys[-1])
            ax.step(
                xs,
                ys,
                where="post",
                color=_color(arm),
                linewidth=2.0,
                label=f"{_label(arm)} ({sum(i.reached for i in items)}/{len(items)})",
            )
            if ends:
                ax.plot(
                    ends,
                    [ys[-1]] * len(ends),
                    linestyle="none",
                    marker="|",
                    markersize=10,
                    color=_color(arm),
                )
        ax.set_xlabel(label)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("seeds at target (%)")
    axes[0].legend(loc="lower right", fontsize=8, title="| = censored at run end")
    fig.suptitle(f"{group['phase']} ({group['mode']}): sustained {bench} target", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def paired_figure(
    group: Mapping[str, Any], view: ProtocolView, rules: Mapping[str, Any], path: Path
) -> bool:
    cmps = [row["vs_native"] for row in group["arms"] if row.get("vs_native")]
    if not cmps:
        return False
    plt = _plt()
    bench = view.primary
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 0.9 + 0.75 * len(cmps)), sharey=True)
    for y, cmp in enumerate(cmps):
        color = _color(cmp["arm"])
        block = cmp["quality"][bench]["budget"]
        xs = [100 * p["diff"] for p in block["per_seed"] if p["diff"] is not None]
        left.plot(
            xs,
            [y] * len(xs),
            linestyle="none",
            marker="o",
            markersize=8,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=2,
        )
        if block["mean"] is not None:
            if block["ci95"]:
                low, high = (100 * v for v in block["ci95"])
                left.plot([low, high], [y - 0.22] * 2, color=TEXT, linewidth=2)
            left.plot([100 * block["mean"]], [y - 0.22], marker="D", markersize=7, color=TEXT)
        cost = cmp["cost"].get(bench, {}).get("hours")
        if cost:
            for p in cost["per_seed"]:
                if p["ratio"] is None:
                    continue
                marker = {">=": ">", "<=": "<"}.get(p["bound"] or "", "o")
                right.plot(
                    [p["ratio"]],
                    [y],
                    linestyle="none",
                    marker=marker,
                    markersize=8,
                    markerfacecolor=color,
                    markeredgecolor="white",
                    markeredgewidth=2,
                )
            if cost["mean"] is not None:
                if cost["ci95"]:
                    right.plot(cost["ci95"], [y - 0.22] * 2, color=TEXT, linewidth=2)
                right.plot([cost["mean"]], [y - 0.22], marker="D", markersize=7, color=TEXT)
    margin = view.margin(bench) or 0.0
    left.axvline(0, color="#7f7f7f", linewidth=1.0)
    left.axvline(-100 * margin, color="#7f7f7f", linestyle="--", linewidth=1.0)
    left.axvline(
        -100 * margin * rules["worst_seed_factor"], color="#bfbfbf", linestyle=":", linewidth=1.0
    )
    left.set_xlabel(f"{bench} final score − native (points); dashed = −margin")
    right.axvline(1.0, color="#7f7f7f", linewidth=1.0)
    right.axvline(rules["max_ratio"], color="#7f7f7f", linestyle="--", linewidth=1.0)
    right.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

    right.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]))
    right.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    right.xaxis.set_minor_locator(NullLocator())
    right.set_xlabel("time-to-target ÷ native (log); dashed = success threshold")
    left.set_yticks(range(len(cmps)))
    left.set_yticklabels([_label(c["arm"]) for c in cmps])
    left.invert_yaxis()
    fig.suptitle(
        f"{group['phase']} ({group['mode']}): paired by seed (dots), mean with 95 % t interval "
        "(diamond and bar); ▸/◂ = censored bound",
        color=TEXT,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def _stacked(
    group: Mapping[str, Any],
    parts: Sequence[tuple[str, str]],
    value: Any,
    xlabel: str,
    title: str,
    path: Path,
) -> bool:
    rows = [row for row in group["arms"] if any(value(row, key) for key, _ in parts)]
    if not rows:
        return False
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.55 * len(rows)))
    for y, row in enumerate(rows):
        left = 0.0
        for index, (key, label) in enumerate(parts):
            width = value(row, key) or 0.0
            if width <= 0:
                continue
            ax.barh(
                y,
                width,
                left=left,
                color=RAMP[index % len(RAMP)],
                edgecolor="white",
                linewidth=2,
                height=0.6,
                label=label if y == 0 else None,
            )
            left += width
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["label"] for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.3 if len(rows) < 3 else -0.18),
        ncol=len(parts),
        fontsize=8,
    )
    ax.set_title(title, color=TEXT, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def write_figures(built: Mapping[str, Any], view: ProtocolView, out: Path) -> list[Path]:
    from rl_engine.integrations.orchestrators.areal.experiments.outcome.cost_quality import (
        BREAKDOWN,
    )

    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for group in built["groups"]:
        tag = f"{group['phase']}_{group['mode']}"
        runs = _group_runs(built["_seed_runs"], group)
        for bench in view.scored_benchmarks:
            path = out / f"{tag}_heldout_{bench}.png"
            heldout_figure(group, runs, bench, path)
            written.append(path)
            if any(bench in r.to_target for r in runs):
                path = out / f"{tag}_reach_{bench}.png"
                reach_figure(group, runs, bench, path)
                written.append(path)
        path = out / f"{tag}_paired.png"
        if paired_figure(group, view, built["rules"], path):
            written.append(path)
        path = out / f"{tag}_breakdown.png"
        if _stacked(
            group,
            list(BREAKDOWN) + [("other", "other")],
            lambda row, key: row["breakdown"].get(key),
            "seconds per update (steady state)",
            f"{group['phase']} ({group['mode']}): step-time breakdown, mean over seeds",
            path,
        ):
            written.append(path)
        path = out / f"{tag}_staleness.png"
        if _stacked(
            group,
            [
                ("lag0_fraction", "lag 0"),
                ("lag1_fraction", "lag 1"),
                ("lag2plus_fraction", "lag 2+"),
            ],
            lambda row, key: (row["staleness"].get(key) or 0.0) * 100,
            "tokens (%)",
            f"{group['phase']} ({group['mode']}): realized staleness, mean over seeds",
            path,
        ):
            written.append(path)
    return written
