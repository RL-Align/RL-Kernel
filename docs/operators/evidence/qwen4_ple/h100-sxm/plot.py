# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Render the matched SXM measurements from the adjacent CSV."""

import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


def plot(phase, rows):
    tokens = sorted({int(r["tokens"]) for r in rows if r["phase"] == phase})
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [len(tokens) - 1, 1.6]}
    )
    fig.subplots_adjust(top=0.76, bottom=0.16, wspace=0.22, left=0.08, right=0.98)
    for ax, ts in zip(axes, [tokens[:-1], tokens[-1:]], strict=True):
        for j, (key, label, color) in enumerate(
            [
                ("native", "Native PyTorch", "#7752a5"),
                ("baseline", "Baseline CUDA", "#758393"),
                ("optimized", "Optimized CUDA", "#007865"),
            ]
        ):
            heights = []
            for t in ts:
                group = [
                    r
                    for r in rows
                    if r["phase"] == phase and int(r["tokens"]) == t and r["implementation"] == key
                ]
                seeds = sorted(int(r["seed"]) for r in group)
                if seeds != [92314, 92315, 92316]:
                    raise ValueError(
                        f"{phase} tokens={t} {key} expected unique seeds 92314-92316, got {seeds}"
                    )
                values = [float(r["median_wall_us"]) / 1000 for r in group]
                heights.append(statistics.median(values))
            ax.bar(
                [x + (j - 1) * 0.25 for x in range(len(ts))],
                heights,
                0.235,
                label=label,
                color=color,
            )
        ax.set_xticks(range(len(ts)), [f"{t:,}" for t in ts])
        ax.set_xlabel("Tokens")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Median wall time (ms)")
    fig.suptitle(
        f"H100 SXM  /  {phase.capitalize()} latency     ·     Lower is better", fontweight="bold"
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
    )
    fig.savefig(Path(__file__).with_name(phase + ".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    with Path(__file__).with_name("timings.csv").open() as f:
        data = list(csv.DictReader(f))
    for name in ("forward", "backward"):
        plot(name, data)
