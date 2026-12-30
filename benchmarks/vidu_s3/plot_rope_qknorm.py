# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Accuracy and performance charts for RFC #1015 rows 09/10 from the gate/bench JSON.

usage: python benchmarks/vidu_s3/plot_rope_qknorm.py <results dir> <out dir>
Reads gate_row09.json, bench.json and prior_art.json; writes accuracy.png and
performance.png. Needs matplotlib only (no GPU).
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order (validated: CVD-adjacent >= 11.8, values are labelled on bars).
COLORS = {
    "ours (strict)": "#257de0",
    "released": "#f47230",
    "eager golden": "#00b894",
    "vLLM fused_qk_norm_rope": "#f2a600",
    "FlashInfer rmsnorm+rope": "#ee7fac",
}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _hbars(ax, labels, series, fmt, log=True):
    n = len(series)
    height = 0.8 / n
    for i, (name, values) in enumerate(series.items()):
        ys = [j + (i - (n - 1) / 2) * height for j in range(len(labels))]
        vals = [v if v is not None else 0 for v in values]
        color = COLORS[name.split(",")[0]]  # a series name may carry a note after a comma
        ax.barh(ys, vals, height=height * 0.9, color=color, label=name, edgecolor="white")
        for y, v in zip(ys, values):
            if v:
                ax.text(
                    v * (1.08 if log else 1.01), y, fmt(v), va="center", fontsize=6.5, color=INK
                )
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8, color=INK)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")


def accuracy(res: pathlib.Path, out: pathlib.Path) -> None:
    gate = json.loads((res / "gate_row09.json").read_text())
    prior = json.loads((res / "prior_art.json").read_text())
    rows = [c for c in gate["checks"] if c["kind"] == "relative"]
    labels = [c["check"].replace("bwd[", "").replace("]", "").replace("_vs_fp64", "") for c in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 7.5), gridspec_kw={"width_ratios": [1.4, 1]})
    _hbars(
        a,
        labels,
        {
            "ours (strict)": [c["rel_err"] for c in rows],
            "eager golden": [c["golden_rel_err"] for c in rows],
        },
        lambda v: f"{v:.1e}",
    )
    _style(a, "Backward: max|err| / max|ref| vs fp64 autograd (lower is better)")
    names = {
        "ours": "ours (strict)",
        "eager_golden": "eager golden",
        "vllm": "vLLM fused_qk_norm_rope",
        "flashinfer": "FlashInfer rmsnorm+rope",
    }
    chain = [r for r in prior["chain"] if "rel_err_vs_fp64" in r]
    fwd_labels, fwd_series = [], {}
    for variant in ("mini", "pro"):
        fwd_labels.append(f"forward {variant}")
        for key, name in names.items():
            hit = [r for r in chain if r["impl"] == key and r["variant"] == variant]
            fwd_series.setdefault(name, []).append(hit[0]["rel_err_vs_fp64"] if hit else None)
    _hbars(b, fwd_labels, fwd_series, lambda v: f"{v:.2e}", log=False)
    b.set_xlim(0, max(v for vals in fwd_series.values() for v in vals if v) * 1.3)
    _style(b, "Forward error vs fp64 (shape " + "x".join(map(str, prior["shape"])) + ")")
    notes = []
    for r in chain:
        if r["bitwise_vs_golden"] is None:  # the golden itself
            continue
        notes.append(
            f"{names[r['impl']]} [{r['variant']}]: bitwise vs golden={r['bitwise_vs_golden']}"
            f" ({r['mismatched']} diff), token-prefix BI={r['bi_token_prefix']},"
            f" head-subset BI={r['bi_head_subset']}"
        )
    b.text(0, -0.2, "\n".join(notes), transform=b.transAxes, fontsize=6.5, color=MUTED, va="top")
    a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2)
    b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2)
    fig.suptitle(
        f"Vidu S3 row 09 accuracy ({gate['device']}, torch {gate['torch']})",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=150, bbox_inches="tight")


def performance(res: pathlib.Path, out: pathlib.Path) -> None:
    bench = json.loads((res / "bench.json").read_text())
    prior = json.loads((res / "prior_art.json").read_text())
    rows = bench["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    tab = [r for r in rows if r["op"] == "video_table"]
    _hbars(
        axes[0],
        [f"{r['shape']} {r['mode']}" for r in tab],
        {
            "ours (strict)": [r["strict_us"] for r in tab],
            "released": [r.get("released_us") for r in tab],
            "eager golden": [r["golden_us"] for r in tab],
        },
        lambda v: f"{v:.0f}",
    )
    _style(axes[0], "Row 10: video phase table build, us")
    fused = [r for r in rows if r["op"] == "qk_norm_rope_identity"]
    labels = [f"{r['shape']} {r['variant']}" for r in fused]
    series = {
        "ours (strict)": [r["strict_fwd_us"] for r in fused],
        "released": [r.get("released_fwd_us") for r in fused],
        "eager golden": [r["golden_fwd_us"] for r in fused],
    }
    shape_name = "chunk_3x60x104"
    for key, name in (
        ("vllm", "vLLM fused_qk_norm_rope, with channel permutation"),
        ("flashinfer", "FlashInfer rmsnorm+rope, with channel permutation"),
    ):
        vals = []
        for r in fused:
            hit = [
                p
                for p in prior["chain"]
                if p.get("impl") == key and p.get("variant") == r["variant"] and "fwd_us" in p
            ]
            vals.append(hit[0]["fwd_us"] if hit and r["shape"] == shape_name else None)
        series[name] = vals
    _hbars(axes[1], labels, series, lambda v: f"{v:.0f}")
    _style(axes[1], "Row 09 forward (Q or K, 32 heads x 128), us")
    _hbars(
        axes[2],
        labels,
        {
            "ours (strict)": [r["strict_fwd_bwd_us"] for r in fused],
            "eager golden": [r["golden_fwd_bwd_us"] for r in fused],
        },
        lambda v: f"{v:.0f}",
    )
    _style(axes[2], "Row 09 forward + backward, us")
    for ax in axes:
        ax.legend(
            frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2
        )
    fig.suptitle(
        f"Vidu S3 rows 09/10 latency, median of CUDA events ({bench['device']})",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out / "performance.png", dpi=150, bbox_inches="tight")


def main() -> int:
    res, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    accuracy(res, out)
    performance(res, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
