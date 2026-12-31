# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts for RFC #1015 row 22 from the JSON of ``row22_int8_perf.py`` and ``row22_int8_gate.py``.

Usage: ``plot_row22.py --perf perf.json --gap avatar=gap.json editing=gap.json --out DIR``
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Title, output columns: the refiner runs QKV as a quarter of the columns on each of four ranks.
LAYERS = (
    ("QKV, 12288 columns", 12288),
    ("QKV refiner shard, 3072 columns", 3072),
    ("Projection, 4096 columns", 4096),
    ("MLP FC1, 21760 columns", 21760),
    ("MLP FC2, 4096 columns, K = 10880", 4096),
)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def speed(perf: dict, out: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.5), sharey=True, layout="constrained")
    for ax, (title, n) in zip(axes, LAYERS):
        width = 10880 if "FC2" in title else 4096
        cases = [c for c in perf["cases"] if c["n"] == n and c["k"] == width]
        cases.sort(key=lambda c: c["rows"])
        rows = [c["rows"] for c in cases]
        ax.axhline(1.0, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
        for arm, color, label in (
            ("bf16_linear", ORANGE, "PyTorch BF16 linear, same shape"),
            ("ours_linear", BLUE, "This PR, INT8"),
        ):
            base = [statistics.median(c["us"]["released_linear"]) for c in cases]
            mid = [statistics.median(c["us"][arm]) / b for c, b in zip(cases, base)]
            low = [m - min(c["us"][arm]) / b for c, b, m in zip(cases, base, mid)]
            high = [max(c["us"][arm]) / b - m for c, b, m in zip(cases, base, mid)]
            ax.errorbar(rows, mid, yerr=[low, high], color=color, lw=2, elinewidth=1, label=label)
            ax.plot(rows, mid, "o", ms=7, color=color, mec="white", mew=1.5, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.minorticks_off()
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Rows (tokens) per call")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("GPU time / released INT8")
    axes[0].annotate("Released INT8 = 1.0", (0.03, 1.02), xycoords=("axes fraction", "data"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside lower center", ncols=2)
    fig.suptitle("INT8 linear on one B200: time per call at the released shapes", x=0.01, ha="left")
    fig.savefig(out / "int8-speed.png", dpi=170)


def gap(reports: dict[str, dict], out: pathlib.Path) -> None:
    fig, axes = plt.subplots(
        1, len(reports), figsize=(11, 3.7), sharey=True, layout="constrained", width_ratios=[10, 6]
    )
    names = {"qkv": "QKV", "proj": "proj.", "fc1": "FC1", "fc2": "FC2"}
    streams = {"x": "video", "a": "audio", "c": "caption"}
    for ax, (model, report) in zip(axes, reports.items()):
        checks = [c for c in report["checks"] if "stream" in c]
        order = [f"{s}_{k}" for s in streams for k in names]
        order = [s for s in order if any(c["stream"] == s for c in checks)]
        for key, color, dx, label in (
            ("rel_l2", BLUE, -0.12, "INT8 layer against the BF16 layer"),
            ("bf16_rounding_rel_l2", ORANGE, 0.12, "BF16 layer against its exact result"),
        ):
            pts = [(order.index(c["stream"]) + dx, 100 * c[key]) for c in checks]
            ax.plot(*zip(*pts), "o", ms=7, color=color, mec="white", mew=1.0, label=label)
        ax.set_xticks(range(len(order)), [f"{streams[s[0]]}\n{names[s[2:]]}" for s in order])
        ax.tick_params(length=0)
        ax.set_ylim(0, 1.3)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{model.capitalize()}-Mini", fontsize=10, loc="left")
    axes[0].set_ylabel("Relative L2 difference, %")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.suptitle(
        "INT8 against BF16, one layer at a time, on the released rollout's activations",
        x=0.01,
        ha="left",
    )
    fig.savefig(out / "int8-gap.png", dpi=170)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--perf", required=True)
    ap.add_argument("--gap", nargs=2, required=True, help="NAME=gap.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    speed(json.loads(pathlib.Path(a.perf).read_text()), out)
    pairs = (item.split("=", 1) for item in a.gap)
    gap({name: json.loads(pathlib.Path(path).read_text()) for name, path in pairs}, out)


if __name__ == "__main__":
    main()
