# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts of the row 47 report.

usage: python benchmarks/vidu_s3/plot_row47_quant.py <report.json> --out <dir>

* ``drift.png``: free-running distance from the BF16 rollout, chunk by chunk;
* ``one_chunk.png``: the error of one chunk when every arm starts from the BF16 history;
* ``layers.png``: the error one block adds when it gets the BF16 rollout's input;
* ``training.png``: gradients and updates of one LoRA adapter on chunks from each rollout,
  for the regression on own chunks (the other loss is in the report).

Lines are medians over cases and seeds, bands their range.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from statistics import median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

QUANT, STRICT, CONTEXT = "#f47230", "#257de0", "#7a7a7a"
TEXT, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
MODELS = ("avatar-mini", "editing-mini", "avatar-pro", "editing-pro")


def _panels(n: int, height: float) -> tuple[Any, list[Any]]:
    cols = min(n, 2)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, height * rows), squeeze=False)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def _style(ax: Any, title: str, x: str, y: str, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=SOFT, labelsize=8)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel(x, fontsize=9, color=SOFT)
    ax.set_ylabel(y, fontsize=9, color=SOFT)


def _name(rep: dict[str, Any]) -> str:
    return f"{rep['model']} ({rep['backend'].upper()})"


def _band(ax: Any, table: dict[str, Any], first: int, color: str, label: str, **kw: Any) -> None:
    """Relative L2, drawn anew wherever the number of sessions behind it changes."""
    xs = [x for x in sorted(map(int, table)) if x >= first]
    for n in sorted({table[str(x)]["n"] for x in xs}, reverse=True):
        part = [x for x in xs if table[str(x)]["n"] == n]
        mid, low, high = (
            [math.sqrt(table[str(x)][k]) for x in part] for k in ("median", "min", "max")
        )
        ax.fill_between(part, low, high, color=color, alpha=0.16, linewidth=0)
        ax.plot(part, mid, color=color, linewidth=2, label=label, **kw)
        label = "_nolegend_"


def _legend(ax: Any, **kw: Any) -> None:
    ax.legend(fontsize=8, frameon=False, labelcolor=TEXT, **kw)


def lines(models: list[dict[str, Any]], mode: str, out: str) -> None:
    fig, axes = _panels(len(models), 3.1)
    for ax, rep in zip(axes, models, strict=True):
        first = 1 if rep["model"].startswith("avatar") else 0
        table = rep["chunk_nmse"]["512"]
        if mode == "free":
            _band(ax, rep["other_seed_nmse"]["512"], first, CONTEXT, "BF16, another seed", ls="--")
        _band(ax, table[f"quant.{mode}"], first, QUANT, f"{rep['backend'].upper()} rollout")
        _band(ax, table[f"strict.{mode}"], first, STRICT, "BF16, strict kernels (floor)")
        counts = {int(c): v["n"] for c, v in table[f"quant.{mode}"].items()}
        fewer = [c for c in sorted(counts) if counts[c] < counts[first]]
        if fewer and mode == "free":
            ax.axvline(fewer[0] - 0.5, color="#c2c2c2", linewidth=0.8, linestyle=":")
            ax.text(fewer[0], 0.01, "fewer sessions", fontsize=7, color=SOFT,
                    transform=ax.get_xaxis_transform())  # fmt: skip
        ax.set_ylim(bottom=0)
        _style(ax, _name(rep), "chunk", "relative L2 from the BF16 rollout")
        _legend(ax, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def layers(models: list[dict[str, Any]], out: str) -> None:
    fig, axes = _panels(len(models), 2.8)
    for ax, rep in zip(axes, models, strict=True):
        table = rep["layer_nmse"]
        _band(ax, table["quant.layer"], 0, QUANT, f"{rep['backend'].upper()}")
        _band(ax, table["strict.layer"], 0, STRICT, "BF16, strict kernels (floor)")
        ax.set_ylim(bottom=0)
        _style(ax, _name(rep), "block", "relative L2 of its video output")
        _legend(ax, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


ROWS = (
    ("strict", "strict-kernel rollout (floor)", STRICT),
    ("quant", "quantized rollout", QUANT),
    ("noise", "same chunks, other training noise", CONTEXT),
    ("seed", "BF16 rollout, another seed", CONTEXT),
)


def training(reports: dict[str, Any], loss: str, out: str) -> None:
    models = [m for m in MODELS if m in reports]
    fig, axes = plt.subplots(len(models), 2, figsize=(10.8, 2.2 * len(models)), squeeze=False)
    for (left, right), model in zip(axes, models, strict=True):
        arms = reports[model]["arms"]
        steps = max(int(k.split("/")[2]) for k in arms["quant"]["update"])
        for y, (arm, _, color) in enumerate(ROWS):
            rows = [r["cosine"] for r in arms[arm]["gradient"] if r["loss"] == loss]
            runs = [
                v["cosine"]
                for k, v in arms[arm]["update"].items()
                if k.startswith(f"{loss}/") and k.endswith(f"/{steps}")
            ]
            for ax, values in ((left, rows), (right, runs)):
                ax.scatter(values, [y] * len(values), s=26, color=color, alpha=0.45, linewidth=0)
                mid = median(values)
                ax.scatter([mid], [y], s=70, marker="D", color=color, edgecolor="white", lw=1.5)
                ax.annotate(f"{mid:.2f}", (mid, y), xytext=(0, 8), textcoords="offset points",
                            fontsize=8, color=TEXT, ha="center")  # fmt: skip
        for ax in (left, right):
            ax.set_ylim(len(ROWS) - 0.5, -0.8)
            ax.set_xlim(-1.05, 1.08)
        left.set_yticks(range(len(ROWS)), [label for _, label, _ in ROWS])
        right.set_yticks(range(len(ROWS)), [""] * len(ROWS))
        _style(left, f"{model}: LoRA gradient, one dot per chunk", "", "", "x")
        _style(right, f"LoRA update after {steps} steps, one dot per run", "", "", "x")
    for ax in axes[-1]:
        ax.set_xlabel("cosine with training on the BF16 rollout (diamond: median)", fontsize=9,
                      color=SOFT)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("report")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.report, encoding="utf-8") as f:
        rep = json.load(f)
    models = [rep["models"][m] for m in MODELS if m in rep["models"]]
    os.makedirs(a.out, exist_ok=True)
    lines(models, "free", os.path.join(a.out, "drift.png"))
    lines(models, "chunk", os.path.join(a.out, "one_chunk.png"))
    layers(models, os.path.join(a.out, "layers.png"))
    if rep["training"]:
        training(rep["training"], "flow", os.path.join(a.out, "training.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
