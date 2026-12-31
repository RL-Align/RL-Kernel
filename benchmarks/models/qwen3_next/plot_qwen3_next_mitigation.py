#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Charts of the multi-step mitigation comparison from its per-arm ``report.json`` files.

    python benchmarks/models/qwen3_next/plot_qwen3_next_mitigation.py --out <dir> \
        <arm report.json> [<arm report.json> ...]

Writes ``mitigation-gap.png`` (train-rollout gap per step), ``mitigation-training.png``
(reward, gradient norm, corrected-token fraction), ``mitigation-cost.png`` (median step time
by phase) and, when an R3 run is given, ``mitigation-r3.png`` (routing agreement).
"""

import argparse
import json
import math
from pathlib import Path

# Fixed categorical order (reference palette, light mode); colour follows the arm.
ARM_ORDER = ("s0", "s1_tis", "s2_icepop", "s3_r3", "s4_fp16", "strict")
COLORS = dict(zip(ARM_ORDER, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")))
LABELS = {
    "s0": "stock BF16",
    "s1_tis": "TIS",
    "s2_icepop": "IcePop",
    "s3_r3": "R3",
    "s4_fp16": "FP16",
    "strict": "strict",
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PHASES = (
    ("rollout_s", "rollout"),
    ("old_logprob_s", "old logprob"),
    ("train_s", "train"),
    ("sync_s", "weight sync"),
)


def load(paths):
    runs = []
    for path in paths:
        report = json.loads(Path(path).read_text())
        if report.get("scope") != "qwen3_next_mitigation":
            raise SystemExit(f"{path} is not a mitigation report")
        runs.append(report)
    runs.sort(key=lambda r: (ARM_ORDER.index(r["arm"]), r["seed"]))
    return runs


def name(run, runs):
    label = LABELS[run["arm"]]
    if sum(r["arm"] == run["arm"] for r in runs) > 1:
        label += f" (seed {run['seed']})"
    return label


def style(axis, title, ylabel):
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    axis.set_ylabel(ylabel, fontsize=9, color=MUTED)
    axis.set_xlabel("RL step", fontsize=9, color=MUTED)
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=8)


def rolling(values, window):
    out = []
    for index in range(len(values)):
        part = [v for v in values[max(0, index - window + 1) : index + 1] if v is not None]
        out.append(sum(part) / len(part) if part else None)
    return out


def series(axis, runs, value, *, log=False, window=1, label_ends=False):
    for run in runs:
        steps = [step["step"] for step in run["steps"]]
        values = [value(step) for step in run["steps"]]
        if window > 1:
            values = rolling(values, window)
        points = [
            (x, y)
            for x, y in zip(steps, values)
            if y is not None and math.isfinite(y) and (not log or y > 0)
        ]
        if not points:
            continue
        xs, ys = zip(*points)
        dashed = run["seed"] != min(r["seed"] for r in runs if r["arm"] == run["arm"])
        axis.plot(
            xs,
            ys,
            color=COLORS[run["arm"]],
            linewidth=2,
            linestyle="--" if dashed else "-",
            label=name(run, runs),
            marker="o" if len(xs) < 20 else None,
            markersize=4,
        )
        if label_ends:
            axis.annotate(
                name(run, runs),
                (xs[-1], ys[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=7,
                color=MUTED,
                va="center",
            )
    if log:
        axis.set_yscale("log")


def shared_legend(figure, axes):
    """One legend for every panel, below them (more series than can be direct-labeled).

    It collects every panel's series, so an arm drawn on one panel only (strict has no
    point on a log axis of a zero gap) is still named.
    """
    seen = {}
    for axis in axes:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            seen.setdefault(label, handle)
    order = [label for label in LABELS.values() if label in seen]
    order += [label for label in seen if label not in order]
    handles, labels = [seen[label] for label in order], order
    figure.legend(
        handles, labels, loc="outside lower center", ncol=len(labels), fontsize=8, frameon=False
    )


def correction_fraction(step):
    loss = step.get("vime_loss") or {}
    return loss.get("tis_clipfrac")


def plot_gap(runs, out, plt):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    series(axes[0], runs, lambda s: s["gap"]["abs_delta"]["mean"], log=True)
    style(axes[0], "Mean |Δ logprob| per token (trainer − rollout)", "nats (log scale)")
    series(axes[1], runs, lambda s: s["gap"]["bitwise_equal_fraction"])
    style(axes[1], "Tokens with bit-identical logprobs", "fraction")
    axes[1].set_ylim(-0.02, 1.02)
    series(axes[2], runs, lambda s: s["gap"]["abs_delta"]["p99"], log=True)
    style(axes[2], "p99 |Δ logprob| per token", "nats (log scale)")
    strict = [r for r in runs if r["arm"] == "strict"]
    if strict and all(s["gap"]["abs_delta"]["max"] == 0 for s in strict[0]["steps"]):
        for axis in (axes[0], axes[2]):
            axis.text(
                0.99,
                0.02,
                "strict: Δ = 0 on every token of every step (not drawn on a log axis)",
                transform=axis.transAxes,
                ha="right",
                fontsize=7,
                color=MUTED,
            )
    shared_legend(figure, axes)
    figure.savefig(out / "mitigation-gap.png", dpi=160)
    plt.close(figure)


def plot_training(runs, out, plt):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    series(axes[0], runs, lambda s: s["reward_mean"], window=10)
    style(axes[0], "Reward (rolling mean of 10 steps)", "fraction correct")
    series(axes[1], runs, lambda s: s["grad_norm"], log=True)
    style(axes[1], "Gradient norm before clipping", "L2 norm (log scale)")
    corrected = [r for r in runs if any(correction_fraction(s) is not None for s in r["steps"])]
    if corrected:
        series(axes[2], corrected, correction_fraction)
        style(axes[2], "Tokens clipped (TIS) or masked (IcePop)", "fraction of tokens")
    else:
        axes[2].set_visible(False)
    shared_legend(figure, axes)
    figure.savefig(out / "mitigation-training.png", dpi=160)
    plt.close(figure)


def median(values):
    values = sorted(v for v in values if v is not None)
    return values[len(values) // 2] if values else 0.0


def plot_cost(runs, out, plt):
    """Median phase times; strict gets its own panel (its step is ~45x a stock step)."""
    groups = [
        g
        for g in (
            [r for r in runs if r["arm"] != "strict"],
            [r for r in runs if r["arm"] == "strict"],
        )
        if g
    ]
    heights = [len(g) for g in groups]
    figure, axes = plt.subplots(
        len(groups),
        1,
        figsize=(9, 1.2 + 0.55 * len(runs)),
        constrained_layout=True,
        gridspec_kw={"height_ratios": heights},
        squeeze=False,
    )
    shades = ("#2a78d6", "#7fa9e3", "#b9cfee", "#52514e")  # one hue, light→dark + sync gray
    for axis, group in zip(axes[:, 0], groups):
        labels = [name(r, runs) for r in group]
        left = [0.0] * len(group)
        for (key, phase), shade in zip(PHASES, shades):
            widths = [median(s["timings"].get(key) for s in r["steps"]) for r in group]
            axis.barh(labels, widths, left=left, color=shade, label=phase, edgecolor="white")
            left = [a + b for a, b in zip(left, widths)]
        for row, total in enumerate(left):
            axis.text(total, row, f"  {total:.0f} s", va="center", fontsize=8, color=INK)
        axis.set_xlim(0, max(left) * 1.12)
        axis.invert_yaxis()
    style(axes[0, 0], "Median time per RL step by phase (separate time axes)", "")
    for axis in axes[1:, 0]:
        style(axis, "", "")
    for axis in axes[:, 0]:
        axis.set_xlabel("seconds", fontsize=9, color=MUTED)
    axes[0, 0].legend(fontsize=8, frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1, 1))
    figure.savefig(out / "mitigation-cost.png", dpi=160)
    plt.close(figure)


def plot_r3(runs, out, plt):
    r3 = [r for r in runs if r["arm"] == "s3_r3"]
    if not r3:
        return
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for run in r3:
        diag = [s for s in run["steps"] if s.get("r3_routing_agreement")]
        xs = [s["step"] for s in diag]
        axes[0].plot(
            xs,
            [s["r3_routing_agreement"]["identical_set_fraction"] for s in diag],
            color=COLORS["s3_r3"],
            marker="o",
            linewidth=2,
            label="identical top-10 set",
        )
        axes[0].plot(
            xs,
            [s["r3_routing_agreement"]["shared_expert_fraction"] for s in diag],
            color=COLORS["s0"],
            marker="o",
            linewidth=2,
            label="shared experts",
        )
        axes[1].plot(
            xs,
            [s["r3_no_replay_gap"]["abs_delta"]["mean"] for s in diag],
            color=COLORS["s0"],
            marker="o",
            linewidth=2,
            label="without replay",
        )
        axes[1].plot(
            xs,
            [s["gap"]["abs_delta"]["mean"] for s in diag],
            color=COLORS["s3_r3"],
            marker="o",
            linewidth=2,
            label="with replay (R3)",
        )
    style(axes[0], "Trainer routing vs rollout routing (per token, per layer)", "fraction")
    style(axes[1], "Mean |Δ logprob|, same tokens and weights", "nats (log scale)")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.legend(fontsize=8, frameon=False)
    figure.savefig(out / "mitigation-r3.png", dpi=160)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load(args.reports)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_gap(runs, args.out, plt)
    plot_training(runs, args.out, plt)
    plot_cost(runs, args.out, plt)
    plot_r3(runs, args.out, plt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
