# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Accuracy and performance charts from the Vidu S3 gate JSON files.

usage: python benchmarks/vidu_s3/plot_gates.py <dir with row*.json> --out <dir>

* ``accuracy.png``: relative L2 error vs fp64 of every gated accuracy check, ours vs
  eager PyTorch (bf16), one panel per gate (log scale; lower is better).
* ``performance.png``: every timing of every gate, one panel per gate; bars are
  colored by implementation (ours / ours ieee GEMM / eager PyTorch).

Only ``_gate.Gate`` reports are drawn; other ``row*.json`` files in the directory
are named and skipped. A chart with nothing to show is not written.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS, IEEE, EAGER = "#257de0", "#00b894", "#f47230"
TEXT, GRID = "#1f1f1f", "#d9d9d9"


def _impl(name: str) -> tuple[str, str]:
    """``(label without the impl token, impl)`` of a timing name.

    Names are split at dots and spaces. The GEMM of one of our own kernels (``tc``, ``tma``)
    stays in the label: it says which of them ran.
    """
    sep = " " if " " in name else "."
    parts = name.replace(" ", ".").split(".")
    impls = {"eager_cublas": "eager", "eager": "eager", "native": "eager", "ieee": "ieee"}
    for token, impl in impls.items():
        if token in parts:
            parts.remove(token)
            return sep.join(parts), impl
    if "strict" in parts:
        parts.remove("strict")
    return sep.join(parts), "ours"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=7)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _short(gate: str) -> str:
    return gate.replace("vidu_s3.", "")


def is_gate_report(rep: dict) -> bool:
    """True for a ``_gate.Gate`` report; other gate scripts write other schemas."""
    return (
        isinstance(rep, dict)
        and {"gate", "checks", "timings_ms"} <= rep.keys()
        and all({"kind", "gated"} <= c.keys() for c in rep["checks"])
    )


def accuracy(reports: list[dict], out: str) -> bool:
    panels = []
    for rep in reports:
        rows = [
            c
            for c in rep["checks"]
            if c["kind"] == "accuracy" and c["gated"] and "eager_rel_l2" in c
        ]
        if rows:
            panels.append((_short(rep["gate"]), rows))
    if not panels:
        return False
    heights = [max(1.2, 0.22 * len(rows) + 0.6) for _, rows in panels]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(8, sum(heights)), gridspec_kw={"height_ratios": heights}
    )
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (title, rows) in zip(axes, panels):
        y = range(len(rows))
        ax.barh([i - 0.2 for i in y], [r["rel_l2"] for r in rows], 0.38, color=OURS, label="ours")
        ax.barh(
            [i + 0.2 for i in y],
            [r["eager_rel_l2"] for r in rows],
            0.38,
            color=EAGER,
            label="eager PyTorch (bf16)",
        )
        ax.set_yticks(list(y), [r["name"] for r in rows])
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_title(title, loc="left", fontsize=9, color=TEXT)
        _style(ax)
    axes[0].legend(loc="lower right", fontsize=7, frameon=False)
    axes[-1].set_xlabel("relative L2 error vs fp64 (lower is better)", fontsize=8, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def performance(reports: list[dict], out: str) -> bool:
    panels = [(_short(r["gate"]), r["timings_ms"]) for r in reports if r["timings_ms"]]
    if not panels:
        return False
    heights = [max(1.0, 0.2 * len(t) + 0.6) for _, t in panels]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(8, sum(heights)), gridspec_kw={"height_ratios": heights}
    )
    axes = [axes] if len(panels) == 1 else list(axes)
    colors = {"ours": OURS, "ieee": IEEE, "eager": EAGER}
    labels = {"ours": "ours", "ieee": "ours, ieee GEMM", "eager": "eager PyTorch"}
    seen: set[str] = set()
    for ax, (title, timings) in zip(axes, panels):
        names = sorted(timings, key=lambda n: (_impl(n)[0], "oie".index(_impl(n)[1][0])))
        for i, name in enumerate(names):
            label, impl = _impl(name)
            ax.barh(
                i,
                timings[name],
                0.7,
                color=colors[impl],
                label=None if impl in seen else labels[impl],
            )
            seen.add(impl)
            ax.text(timings[name], i, f" {timings[name]:.3f}", va="center", fontsize=6, color=TEXT)
        ax.set_yticks(range(len(names)), [_impl(n)[0] for n in names])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=9, color=TEXT)
        _style(ax)
    fig.legend(loc="upper right", fontsize=7, frameon=False)
    axes[-1].set_xlabel("ms per call (CUDA events)", fontsize=8, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reports = []
    for path in sorted(glob.glob(os.path.join(a.results, "row*.json"))):
        with open(path, encoding="utf-8") as f:
            rep = json.load(f)
        if is_gate_report(rep):
            reports.append(rep)
        else:
            print(f"skipped {path}: not a Gate report")
    if not reports:
        raise SystemExit(f"no Gate report among row*.json in {a.results}")
    os.makedirs(a.out, exist_ok=True)
    for draw in (accuracy, performance):
        path = os.path.join(a.out, f"{draw.__name__}.png")
        print(f"wrote {path}" if draw(reports, path) else f"no {draw.__name__} data, no {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
