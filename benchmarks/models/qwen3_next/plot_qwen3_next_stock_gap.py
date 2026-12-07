#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Render the Qwen3-Next stock train-rollout logprob gap as a PNG.

    python benchmarks/models/qwen3_next/plot_qwen3_next_stock_gap.py <dir>/report.json

writes ``figure.png`` next to the report, one column per workload:

- top: the mean |logprob(b) - logprob(a)| per response token of every pair, pooled over the
  workload's groups, with the run-to-run floor of the stock rollout (two runs of the same
  requests, over the tokens both sampled identically) for scale;
- bottom: the same mean by response position, for stock rollout against stock training and
  for vLLM's decode against its own prefill.

The numbers behind every bar and point are in the report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#2b2b29"
MUTED = "#6f6e69"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"
NEUTRAL = "#b9b8b3"
# The two pairs the report is about; checked with the dataviz palette validator (light).
HIGHLIGHT = {
    "rollout_vs_stock_trainer": "#eb6834",
    "rollout_decode_vs_prefill": "#2a78d6",
}
LABELS = {
    "rollout_repeat": "stock rollout, run to run",
    "rollout_decode_vs_prefill": "vLLM decode vs its own prefill",
    "rollout_vs_stock_trainer": "stock rollout vs stock training",
    "rollout_vs_strict": "stock rollout vs strict",
    "stock_trainer_vs_strict": "stock training vs strict",
}
BAR_ORDER = (
    "rollout_repeat",
    "rollout_decode_vs_prefill",
    "rollout_vs_stock_trainer",
    "rollout_vs_strict",
    "stock_trainer_vs_strict",
)


def repeat_floor(workload):
    """Token-weighted mean |delta| of the two stock rollouts over their common prefixes."""
    tokens = total = 0.0
    for group in workload["groups"].values():
        prefix = group["rollout_repeat"]["common_prefix"]
        tokens += prefix["tokens"]
        total += prefix["tokens"] * prefix["abs_delta"]["mean"]
    return total / tokens if tokens else float("nan")


def bar_values(workload):
    values = {"rollout_repeat": repeat_floor(workload)}
    for pair, metrics in workload["all"].items():
        values[pair] = metrics["abs_delta"]["mean"]
    return [(pair, values[pair]) for pair in BAR_ORDER if pair in values]


def style(axis):
    axis.set_facecolor(SURFACE)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=8)


def bars(axis, name, workload, tokens):
    rows = bar_values(workload)
    y = list(range(len(rows)))[::-1]
    values = [value for _, value in rows]
    colors = [HIGHLIGHT.get(pair, NEUTRAL) for pair, _ in rows]
    axis.barh(y, values, height=0.55, color=colors, edgecolor=SURFACE, linewidth=2)
    axis.set_yticks(y, [LABELS[pair] for pair, _ in rows], color=INK, fontsize=8)
    for row, value in zip(y, values):
        axis.text(value, row, f"  {value:.4f}", va="center", ha="left", fontsize=8, color=INK)
    axis.set_xlim(0, max(values) * 1.25)
    axis.xaxis.grid(True, color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.set_xlabel("mean |Δ logprob| per response token", color=MUTED, fontsize=8)
    axis.set_title(f"{name}: {tokens:,} response tokens", fontsize=10, color=INK, loc="left")
    style(axis)


def by_position(axis, workload):
    for pair, color in HIGHLIGHT.items():
        bins = workload["all"][pair]["by_position"]
        x = [item["start"] for item in bins]
        y = [item["abs_delta_mean"] for item in bins]
        axis.plot(
            x,
            y,
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            solid_capstyle="round",
            label=LABELS[pair],
        )
    axis.set_ylim(bottom=0)
    axis.yaxis.grid(True, color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.set_xlabel("response position (start of each 64-token bin)", color=MUTED, fontsize=8)
    axis.set_ylabel("mean |Δ logprob|", color=MUTED, fontsize=8)
    axis.set_title("by response position", fontsize=10, color=INK, loc="left")
    style(axis)


def render(report_path):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text())
    names = list(report["workloads"])
    figure, axes = plt.subplots(
        2,
        len(names),
        figsize=(6.2 * len(names), 7.0),
        squeeze=False,
        facecolor=SURFACE,
        gridspec_kw={"height_ratios": (1.0, 0.9)},
    )
    for column, name in enumerate(names):
        workload = report["workloads"][name]
        tokens = workload["all"]["rollout_vs_stock_trainer"]["tokens"]
        bars(axes[0][column], name, workload, tokens)
        by_position(axes[1][column], workload)
    handles, labels = axes[1][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    gpus = ", ".join(report["versions"].get("gpus", []))
    layout = report["settings"]["stock_vime_layout"]
    sampling = report["settings"]["sampling"]
    figure.suptitle(
        f"Qwen3-Next-80B-A3B train-rollout logprob gap on {gpus}, "
        f"commit {report['rl_kernel_commit'][:8]}\n"
        f"stock vLLM {report['versions']['vllm']} TP4 (temperature {sampling['temperature']}) "
        f"against stock VIME TP{layout['tp']}{' + SP' if layout['sp'] else ''} / "
        f"EP{layout['ep']} / DP{layout['dp']} and the certified strict path (TP4)",
        color=INK,
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.985))
    figure.subplots_adjust(top=0.86)
    output = report_path.with_name("figure.png")
    figure.savefig(output, dpi=150, facecolor=SURFACE)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(render(parser.parse_args().report))


if __name__ == "__main__":
    main()
