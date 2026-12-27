# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts of the row 21 gate: speed against the released kernel, and the W4A8 / BF16 gap.

usage: python benchmarks/vidu_s3/plot_row21_w4a8.py --kernel k1.json k2.json \
           --released r1.json r2.json --out <dir>

* ``gpu-time.png``: median device time, whiskers from the fastest to the slowest call of all runs.
* ``gap-to-bf16.png``: normalized squared error of W4A8 against the BF16 weights, same input.
  This is a mismatch by construction; nothing in it is a pass.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS, RELEASE = "#257de0", "#f47230"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def style(ax, title: str, xlabel: str) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=SOFT)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=26)
    ax.set_xlabel(xlabel, fontsize=9, color=SOFT)


def merged(reports: list[dict], arm: str) -> dict[str, tuple[float, float, float]]:
    out = {}
    for name in reports[0]["spread_ms"]:
        op, label = name.split(" | ")
        if label == arm:
            rows = [r["spread_ms"][name] for r in reports]
            mid = statistics.median(r["median"] for r in rows)
            out[op] = (mid, min(r["min"] for r in rows), max(r["max"] for r in rows))
    return out


def gpu_time(kernel: list[dict], released: list[dict], path: pathlib.Path) -> None:
    ours, theirs = merged(kernel, "kernel"), merged(released, "release")
    ops = [op for op in theirs if op in ours and "routing" not in op]
    ops.sort(key=lambda op: (op.startswith("block1"), op))
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(ops) + 1.5), dpi=160)
    for y, op in enumerate(ops):
        for shift, row, color in ((-0.19, ours[op], OURS), (0.19, theirs[op], RELEASE)):
            mid, low, high = row
            ax.barh(y + shift, mid, height=0.34, color=color)
            ax.plot([low, high], [y + shift] * 2, color=INK, linewidth=1)
            ax.text(high + 0.015, y + shift, f"{mid:.3f}", va="center", fontsize=8, color=INK)
    names = [op.replace("self_attention.", "").replace(" ", "\n", 1) for op in ops]
    ax.set_yticks(range(len(ops)), names, color=INK)
    ax.invert_yaxis()
    style(ax, "GPU time per call, one rank of the released TP4 files (lower is better)", "ms")
    for label, color in (("This PR", OURS), ("Released kernel, own environment", RELEASE)):
        ax.barh(0, 0, color=color, label=label)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, frameon=False, fontsize=9,
              labelcolor=SOFT, borderaxespad=0.2)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)


def gap(report: dict, path: pathlib.Path) -> None:
    rows = {k: v["nmse"] for k, v in report["gap"].items() if ".lora" not in k}
    rows = dict(sorted(rows.items(), key=lambda kv: kv[1]))
    fig, ax = plt.subplots(figsize=(9, 0.27 * len(rows) + 1.4), dpi=160)
    ax.scatter(list(rows.values()), range(len(rows)), s=42, color=OURS, zorder=3)
    for y, value in enumerate(rows.values()):
        ax.text(value * 1.13, y, f"{value:.1e}", va="center", fontsize=8, color=INK)
    names = [k.replace("self_attention.", "").replace("linear_", "") for k in rows]
    ax.set_yticks(range(len(rows)), names, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(min(rows.values()) / 1.5, max(rows.values()) * 2)
    style(ax, "W4A8 output against BF16 weights, same input: not equal, by design",
          "normalized squared error (log scale)")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--kernel", nargs="+", required=True)
    ap.add_argument("--released", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kernel = [json.loads(pathlib.Path(p).read_text()) for p in a.kernel]
    released = [json.loads(pathlib.Path(p).read_text()) for p in a.released]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gpu_time(kernel, released, out / "gpu-time.png")
    if kernel[0]["gap"]:
        gap(kernel[0], out / "gap-to-bf16.png")


if __name__ == "__main__":
    main()
