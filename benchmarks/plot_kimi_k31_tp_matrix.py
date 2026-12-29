# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts for the Kimi-K3.1 TP matrix (RFC #924 item 31).

``python benchmarks/plot_kimi_k31_tp_matrix.py SUMMARY.json [MORE.json ...] OUT_DIR``

* ``tp-matrix-consistency.png``: does TP n reproduce TP1 of the same case?
  Strict cells are compared with strict TP1 replica 0 (every replica and
  repeat, worst shown); controls and prior-art cases with their own TP1.
* ``tp-matrix-latency.png``: forward seconds per TP, strict vs the native
  collective / GEMM negative controls (warm repeat, median over replicas).

Several summaries (e.g. the main matrix and a prior-art run) may be given; the
first one's strict cells are used.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette (light mode), fixed slot order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
MATCH, DRIFT = "#eef3ea", "#f6d5d5"
CASE_LABEL = {
    "strict": "strict (det_gemm K-tree + IPC fixed tree + global-tile logp)",
    "nc_nccl_reduce": "NC: NCCL all-reduce for row-parallel",
    "nc_cublas_gemm": "NC: cuBLAS GEMMs",
    "nc_rank_lse": "NC: per-rank LSE merge",
    "nc_fault_oproj": "NC: 1-bit fault in last rank's layer-1 o_proj shard",
    "nc_route_switch": "NC: canonical K chunking off (det_gemm route switch)",
    "pa_sglang_det_reduce": "prior art: SGLang deterministic 1-shot reduce order",
    "pa_vllm_bi_gemm": "prior art: vLLM batch-invariant GEMM + NCCL",
}
FIX_LABEL = {
    "k31_4layer_kda_dsa": "4L KDA+DSA",
    "k31_13layer_attnres_boundary": "13L AttnRes boundary",
    "reduced_4layer": "reduced 4L",
    "reduced_13layer": "reduced 13L",
}


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)


def _vs_own_tp1(cell: dict) -> dict | None:
    """The comparison that answers the placement question for this cell."""

    if cell["case"] == "strict":
        return cell
    if cell["tp"] == 1:
        return None  # the case's own reference
    return cell.get("vs_own_tp1")


def consistency(summary: dict, out: Path) -> None:
    cells = summary["cells"]
    fixtures = list(dict.fromkeys(c["fixture"] for c in cells))
    cases = [c for c in CASE_LABEL if any(x["case"] == c for x in cells)]
    tps = sorted({c["tp"] for c in cells})
    worst: dict[tuple, dict | None] = {}
    for c in cells:
        key = (c["case"], c["fixture"], c["tp"])
        cmp = _vs_own_tp1(c)
        prev = worst.get(key)
        if key not in worst or (
            cmp is not None
            and (
                prev is None
                or cmp["logp_mismatched_tokens"] > prev["logp_mismatched_tokens"]
                or (prev["bitwise_equal"] and not cmp["bitwise_equal"])
            )
        ):
            worst[key] = None if cmp is None else cmp | {"tokens": c["tokens"]}
    cols = [(f, t) for f in fixtures for t in tps]
    fig, ax = plt.subplots(figsize=(1.25 * len(cols) + 4.2, 0.62 * len(cases) + 1.6))
    fig.patch.set_facecolor(SURFACE)
    for i, case in enumerate(cases):
        for j, (fix, tp) in enumerate(cols):
            if (case, fix, tp) not in worst:
                continue
            c = worst[(case, fix, tp)]
            if c is None:
                ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=GRID, lw=0))
                ax.text(
                    j + 0.5, i + 0.5, "reference", ha="center", va="center", fontsize=8, color=TEXT2
                )
                continue
            bad = not c["bitwise_equal"]
            ax.add_patch(
                plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=DRIFT if bad else MATCH, lw=0)
            )
            label = f"{c['logp_mismatched_tokens']}/{c['tokens']}"
            if not bad:
                label = "0 bits" if c["logp_mismatched_tokens"] == 0 else label
            elif c["logp_mismatched_tokens"] == 0 and c.get("first_drift"):
                label = "logp equal\nboundary drift"
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(cases), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))])
    ax.set_xticklabels([f"{FIX_LABEL.get(f, f)}\nTP{t}" for f, t in cols], fontsize=8)
    ax.set_yticks([i + 0.5 for i in range(len(cases))])
    ax.set_yticklabels([CASE_LABEL[c] for c in cases], fontsize=8)
    ax.tick_params(length=0, colors=TEXT2)
    for side in ax.spines.values():
        side.set_visible(False)
    env = summary.get("environment", {})
    ax.set_title(
        "Kimi-K3.1 TP placement: selected-logp tokens that differ from the same case at TP1 "
        f"({env.get('gpu', '')}, {summary.get('nodes', 1)} node(s), worst replica)",
        fontsize=10,
        color=TEXT,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out / "tp-matrix-consistency.png", dpi=160)
    plt.close(fig)


def latency(summary: dict, out: Path) -> None:
    # Warm repeat only: the last repeat of every (cell, replica).
    last: dict[tuple, dict] = {}
    for t in summary["timings"]:
        key = (t["fixture"], t["case"], t["tp"], t["replica"])
        if key not in last or t["repeat"] > last[key]["repeat"]:
            last[key] = t
    by = defaultdict(list)
    for t in last.values():
        by[(t["fixture"], t["case"], t["tp"])].append(t["seconds"])
    fixtures = list(dict.fromkeys(k[0] for k in by))
    cases = [
        c for c in ("strict", "nc_nccl_reduce", "nc_cublas_gemm") if any(k[1] == c for k in by)
    ]
    tps = sorted({k[2] for k in by})
    fig, axes = plt.subplots(1, len(fixtures), figsize=(5.2 * len(fixtures), 3.6), squeeze=False)
    width = 0.8 / max(1, len(cases))
    for ax, fix in zip(axes[0], fixtures):
        _style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s, case in enumerate(cases):
            xs, ys = [], []
            for i, tp in enumerate(tps):
                vals = by.get((fix, case, tp))
                if vals:
                    xs.append(i + (s - (len(cases) - 1) / 2) * width)
                    ys.append(statistics.median(vals))
            ax.bar(xs, ys, width * 0.92, color=SERIES[s], label=CASE_LABEL[case].split(" (")[0])
        ax.set_xticks(range(len(tps)))
        ax.set_xticklabels([f"TP{t}" for t in tps])
        ax.set_ylabel("forward seconds (median over replicas)", color=TEXT2, fontsize=9)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.set_title(FIX_LABEL.get(fix, fix), fontsize=10, color=TEXT, loc="left")
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out / "tp-matrix-latency.png", dpi=160)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} SUMMARY.json [SUMMARY.json ...] OUT_DIR")
    *paths, out_dir = sys.argv[1:]
    summary = json.loads(Path(paths[0]).read_text())
    for extra in paths[1:]:
        more = json.loads(Path(extra).read_text())
        summary["cells"] += [c for c in more["cells"] if c["case"] != "strict"]
        summary["timings"] += [t for t in more["timings"] if t["case"] != "strict"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    consistency(summary, out)
    latency(summary, out)


if __name__ == "__main__":
    main()
