# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts of the row 55 strict gate, one panel per report.

usage: python benchmarks/vidu_s3/plot_row55_strict.py <strict_report.json> ... --out <dir>

* ``latency.png``: backbone time per chunk (slowest rank) in the last, warm run of each BF16 arm;
* ``operators.png``: milliseconds per chunk and operator family from the profile runs.
"""

from __future__ import annotations

import argparse
import json
import os
from statistics import median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NATIVE, STRICT = "#f47230", "#257de0"
TEXT, GRID = "#1f1f1f", "#d9d9d9"


def title(rep: dict[str, Any]) -> str:
    return f"{rep['config']['task']}-{rep['config']['variant']}".title()


def _panels(n: int, height: float) -> tuple[Any, list[Any]]:
    cols = min(n, 2)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, height * rows), squeeze=False)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def _style(ax: Any, axis: str) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def latency(reports: list[dict[str, Any]], out: str) -> None:
    fig, axes = _panels(len(reports), 3.2)
    for ax, rep in zip(axes, reports):
        rows = rep["latency_steady_seconds"]["backbone"]
        for name, color in (("native", NATIVE), ("strict", STRICT)):
            ys = [1e3 * s for s in rows[name]["per_chunk_seconds"]]
            label = f"{name}: median {median(ys):.0f} ms"
            ax.plot(range(rep["warmup_calls"], rep["warmup_calls"] + len(ys)), ys, color=color,
                    linewidth=2, label=label)  # fmt: skip
        ax.set_ylim(bottom=0)
        ax.set_title(title(rep), loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("chunk (warm run)", fontsize=9, color=TEXT)
        ax.set_ylabel("backbone ms per chunk\n(lower is better)", fontsize=9, color=TEXT)
        ax.legend(loc="best", fontsize=8, frameon=False, labelcolor=TEXT)
        _style(ax, "y")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def operators(reports: list[dict[str, Any]], out: str) -> None:
    reports = [r for r in reports if r["operator_split_ms"]]
    fig, axes = _panels(len(reports), 4.2)
    for ax, rep in zip(axes, reports):
        rows = sorted(rep["operator_split_ms"], key=lambda r: -r["native_ms"])
        for shift, name, color in ((-0.2, "native", NATIVE), (0.2, "strict", STRICT)):
            values = [r[f"{name}_ms"] for r in rows]
            ax.barh([i + shift for i in range(len(rows))], values, 0.36, color=color, label=name)
            for i, v in enumerate(values):
                ax.text(max(v, 0), i + shift, f" {v:.1f}", va="center", fontsize=7, color=TEXT)
        ax.set_yticks(range(len(rows)), [r["family"].replace("_", " ") for r in rows])
        ax.invert_yaxis()
        ax.set_title(title(rep), loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("ms per chunk, profile run (lower is better)", fontsize=9, color=TEXT)
        _style(ax, "x")
    for ax in axes:
        ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reports = []
    for path in a.reports:
        with open(path, encoding="utf-8") as f:
            reports.append(json.load(f))
    os.makedirs(a.out, exist_ok=True)
    latency(reports, os.path.join(a.out, "latency.png"))
    if any(r["operator_split_ms"] for r in reports):
        operators(reports, os.path.join(a.out, "operators.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
