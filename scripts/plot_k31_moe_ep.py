# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts and a summary table from ``scripts/check_k31_moe_ep.py`` reports.

    python scripts/plot_k31_moe_ep.py <dir with ep*_report.json> <out dir>

Writes ``k31-ep-timing.png`` (median prefill stage times, slowest rank, per EP size),
``k31-ep-load.png`` (routed rows each rank computed in the prefill case) and
``k31-ep-controls.png`` (elements the non-strict combine orders changed), plus
``k31-ep-summary.json`` (one row per EP size and case).
"""

from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
STAGES = [
    ("router_latent", "router + latent down"),
    ("dispatch", "dispatch (all-to-all)"),
    ("experts", "experts"),
    ("return", "return (all-to-all)"),
    ("combine_up", "combine + latent up"),
    ("head", "selected logp"),
    ("backward", "backward"),
]


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _load(src: str) -> dict[int, dict]:
    out = {}
    for path in glob.glob(os.path.join(src, "ep*_report.json")):
        with open(path) as f:
            rep = json.load(f)
        out[int(rep["ep_size"])] = rep
    return dict(sorted(out.items()))


def summary(reports: dict[int, dict]) -> list[dict]:
    rows = []
    for ep, rep in reports.items():
        for name, case in rep["cases"].items():
            ctl = case.get("combine_order_controls", {})
            rows.append(
                {
                    "ep": ep,
                    "nodes": rep["env"]["nnodes"],
                    "case": name,
                    "global_tokens": case["global_tokens"],
                    "tokens_per_rank": case["tokens_per_rank"],
                    "vs_ep1_equal": {r["name"]: r["equal"] for r in case.get("vs_ep1", [])},
                    "vs_ep1_elements": {r["name"]: r["elements"] for r in case.get("vs_ep1", [])},
                    "trace_vs_ep1": case.get("trace_vs_ep1", {}).get("pass"),
                    "run_to_run": all(r["equal"] for r in case["run_to_run"]),
                    "r3_same_ep": all(r["equal"] for r in case["r3_replay_same_ep"]),
                    "r3_ep_to_ep1": all(r["equal"] for r in case.get("r3_replay_ep_to_ep1", [])),
                    "r3_perturbed_detected": case.get("r3_perturbed_replay", {}).get("detected"),
                    "controls_detected": {o: c["detected"] for o, c in ctl.items()},
                    "controls_fp32_changed": {
                        o: c["latent_combine_fp32"]["mismatched_elements"] for o, c in ctl.items()
                    },
                    "controls_out_changed": {
                        o: c["out"]["mismatched_elements"] for o, c in ctl.items()
                    },
                    "pass": case.get("pass"),
                }
            )
    return rows


def plot_timing(reports: dict[int, dict], path: str) -> None:
    eps = [ep for ep, r in reports.items() if "timing" in r["cases"].get("prefill", {})]
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(eps) + 1.6))
    for row, ep in enumerate(eps):
        per_rank = reports[ep]["cases"]["prefill"]["timing"]["per_rank"]
        left = 0.0
        for i, (key, _) in enumerate(STAGES):
            v = max(t["stage_ms_median"].get(key, 0.0) for t in per_rank)
            ax.barh(row, v, left=left, color=SERIES[i], height=0.6, edgecolor="white", lw=2)
            left += v
        wall = max(t["wall_ms_median"] for t in per_rank)
        ax.text(left + 0.3, row, f"{wall:.1f} ms wall", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(eps)), [f"EP{ep}" for ep in eps])
    ax.invert_yaxis()
    ax.set_xlabel("ms (median of the timed repeats, slowest rank per stage)", color=TEXT2)
    toks = reports[eps[0]]["cases"]["prefill"]["global_tokens"] if eps else 0
    ax.set_title(
        f"K3.1 latent-MoE layer, {toks} global tokens, forward + backward", color=TEXT, loc="left"
    )
    _style(ax)
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in range(len(STAGES))],
        [label for _, label in STAGES],
        ncol=4,
        fontsize=8,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, -0.22),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_load(reports: dict[int, dict], path: str) -> None:
    eps = [ep for ep in reports if ep >= 4]
    fig, axes = plt.subplots(1, len(eps), figsize=(3.2 * len(eps), 2.8), squeeze=False)
    for ax, ep in zip(axes[0], eps):
        pr = reports[ep]["cases"]["prefill"]["per_rank"]
        rows = [p["received_rows"] for p in pr]
        ax.bar(range(len(rows)), rows, color=SERIES[0], width=0.8)
        mean = sum(rows) / len(rows)
        ax.axhline(mean, color=TEXT2, lw=1, ls="--")
        ax.set_title(
            f"EP{ep}: max/mean {max(rows) / mean:.2f}", color=TEXT, fontsize=10, loc="left"
        )
        ax.set_xlabel("owner rank", color=TEXT2, fontsize=9)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("routed rows computed", color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_controls(reports: dict[int, dict], path: str) -> None:
    orders = ["expert_id_asc_fp32", "ep_rank_partials_fp32"]
    eps = list(reports)
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    w = 0.38
    for i, order in enumerate(orders):
        vals = [
            reports[ep]["cases"]["prefill"]["combine_order_controls"][order]["latent_combine_fp32"][
                "mismatched_elements"
            ]
            for ep in eps
        ]
        xs = [x + (i - 0.5) * w for x in range(len(eps))]
        ax.bar(xs, vals, width=w - 0.02, color=SERIES[i], label=order)
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{v}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(eps)), [f"EP{ep}" for ep in eps])
    toks = reports[eps[0]]["cases"]["prefill"]["global_tokens"] if eps else 0
    ax.set_ylabel(f"of {toks * 3584:,} FP32 latent elements", color=TEXT2)
    ax.set_title(
        "Non-strict combine orders (prefill): FP32 elements changed; all flagged by the trace",
        color=TEXT,
        loc="left",
        fontsize=10,
    )
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> int:
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    reports = _load(src)
    with open(os.path.join(dst, "k31-ep-summary.json"), "w") as f:
        json.dump(summary(reports), f, indent=1)
    plot_timing(reports, os.path.join(dst, "k31-ep-timing.png"))
    plot_load(reports, os.path.join(dst, "k31-ep-load.png"))
    plot_controls(reports, os.path.join(dst, "k31-ep-controls.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
