# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts for the Kimi-K3.1 single-node to multi-node matrix (RFC #924 item 37).

``python benchmarks/plot_kimi_k31_multinode_matrix.py OUT_DIR SUMMARY.json [SUMMARY.json ...]``

* ``multinode-consistency.png``: one panel per node count; one row per layout x
  placement, one column per fixture. A cell reads ``0 bits`` when every DP replica
  (and repeat) equals the single-node reference in logp, LSE and every op-boundary
  fingerprint, otherwise the mismatched logp tokens and the first drifting op.
  Row labels name the groups that cross nodes.
* ``multinode-controls.png``: the negative controls, each with the op and owner
  (node, logical rank) the first drift was localized to.
* ``multinode-latency.png``: forward seconds of the strict 13-layer cells (median
  replica, includes boundary fingerprinting: not a performance benchmark).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
MATCH, DRIFT, NEUTRAL = "#eef3ea", "#f6d5d5", "#f2f2f2"
FIX_LABEL = {
    "k31_4layer_kda_dsa_moe": "4L KDA+DSA+MoE",
    "k31_13layer_attnres_boundary_moe": "13L AttnRes boundary+MoE",
    "k31_4layer_kda_dsa": "4L KDA+DSA (SP set)",
    "k31_13layer_attnres_boundary": "13L AttnRes boundary (SP set)",
    "reduced_4layer_moe": "reduced 4L",
    "reduced_13layer_moe": "reduced 13L",
}


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)


def _row_label(c: dict) -> str:
    inter = [k.upper() for k, v in (c.get("info") or {}).get("inter_node", {}).items() if v]
    label = f"{c['layout_name']}  {c['placement']}"
    if c.get("case") == "item35_tp1_reference":
        label += "  (item 35 TP1 chain)"
    if inter:
        label += "  [" + "+".join(inter) + " across nodes]"
    return label


def _cell_text(c: dict) -> tuple[str, str]:
    if c["status"] != "ran":
        code = (c.get("errors") or [{}])[0].get("code", c["status"])
        return f"{c['status']}: {code}", NEUTRAL
    if c.get("bitwise_equal_all"):
        n = len(c.get("replicas", []))
        return f"0 bits ({n} run{'s' if n != 1 else ''})", MATCH
    d = c.get("first_drift") or {}
    return f"{c.get('max_logp_mismatch')} tok, {d.get('op', '?')}"[:48], DRIFT


def consistency(summaries: list[dict], out: Path) -> None:
    panels = []
    for s in summaries:
        # SP cells (item 35 chain, SP fixture set) after the composite-chain cells.
        rows = sorted(
            (c for c in s["cells"] if c["strict"]), key=lambda c: c.get("chain") == "item35"
        )
        fixtures = list(dict.fromkeys(c["fixture"] for c in rows))
        labels = list(dict.fromkeys(_row_label(c) for c in rows))
        panels.append((s, rows, fixtures, labels))
    row_in, head_in = 0.27, 0.75  # inches per row, per panel header
    heights = [row_in * len(p[3]) + head_in for p in panels]
    total = sum(heights) + 0.2
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(13, total), gridspec_kw={"height_ratios": heights}
    )
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (s, rows, fixtures, labels) in zip(axes, panels):
        ax.set_xlim(0, len(fixtures))
        ax.set_ylim(len(labels), 0)
        ax.axis("off")
        for c in rows:
            y = labels.index(_row_label(c))
            x = fixtures.index(c["fixture"])
            text, color = _cell_text(c)
            ax.add_patch(plt.Rectangle((x + 0.01, y + 0.06), 0.98, 0.88, color=color, lw=0))
            ax.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=7.5, color=TEXT)
        for y, label in enumerate(labels):
            ax.text(-0.02, y + 0.5, label, ha="right", va="center", fontsize=7.5, color=TEXT)
        for x, f in enumerate(fixtures):
            ax.text(x + 0.5, -0.25, FIX_LABEL.get(f, f), ha="center", va="bottom", fontsize=9,
                    color=TEXT2)  # fmt: skip
        ok = all(c.get("bitwise_equal_all") for c in rows if c["status"] == "ran")
        env = s.get("environment", {})
        gpu = str(env.get("gpu", "GPU")).removeprefix("NVIDIA ")
        per_node = env.get("local_world_size", s["world_size"] // max(s["nodes"], 1))
        ax.set_title(
            f"{s['nodes']} node(s) x {per_node} {gpu} = {s['world_size']} ranks: "
            f"{sum(c['status'] == 'ran' for c in rows)} strict cells vs the single-node "
            f"reference, all bitwise equal: {ok}",
            loc="left", fontsize=10, color=TEXT, pad=24,
        )  # fmt: skip
    mean_h = total / len(panels)
    fig.subplots_adjust(left=0.36, right=0.99, top=1 - head_in / total, bottom=0.1 / total,
                        hspace=head_in / mean_h)  # fmt: skip
    fig.savefig(out / "multinode-consistency.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def controls(summaries: list[dict], out: Path) -> None:
    rows = []
    for s in summaries:
        for c in s["cells"]:
            if c["strict"]:
                continue
            d = c.get("first_drift") or {}
            owner = d.get("owner") or {}
            if c["status"] == "rejected":
                verdict = "rejected before any data moved: " + c["errors"][0]["code"]
            elif c.get("bitwise_equal_all"):
                verdict = "NOT DETECTED"
            else:
                verdict = (
                    f"detected: {c.get('max_logp_mismatch')} logp tokens; first drift layer "
                    f"{d.get('layer')} {d.get('op')}; owner node {owner.get('node')}, logical "
                    f"rank {owner.get('logical_rank')} (pp{owner.get('pp')} cp{owner.get('cp')} "
                    f"tp{owner.get('tp')})"
                )
            rows.append((f"{s['nodes']}N  {c['case']}  {c['layout_name']}  {c['placement']}",
                         verdict, verdict.startswith(("detected", "rejected"))))  # fmt: skip
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(13, 0.34 * len(rows) + 0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows), 0)
    ax.axis("off")
    for y, (label, verdict, good) in enumerate(rows):
        ax.add_patch(plt.Rectangle((0.0, y + 0.08), 1.0, 0.84, color=MATCH if good else DRIFT,
                                   lw=0))  # fmt: skip
        ax.text(0.005, y + 0.5, label, va="center", fontsize=8, color=TEXT)
        ax.text(0.36, y + 0.5, verdict, va="center", fontsize=8, color=TEXT)
    ax.set_title("Negative controls: each must be detected (bits drift) or rejected",
                 loc="left", fontsize=10, color=TEXT)  # fmt: skip
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02)
    fig.savefig(out / "multinode-controls.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def latency(summaries: list[dict], out: Path) -> None:
    panels = []
    for s in summaries:
        rows = [c for c in s["cells"] if c["strict"] and c["status"] == "ran"
                and "13layer" in c["fixture"] and "seconds_median" in c]  # fmt: skip
        if rows:
            panels.append((s, rows))
    if not panels:
        return
    tall = max(len(rows) for _, rows in panels)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.4 * len(panels), 0.2 * tall + 1.4), squeeze=False
    )
    for ax, (s, rows) in zip(axes[0], panels):
        labels = [
            f"{c['layout_name']} {c['placement']}"
            + ("" if c["fixture"].endswith("_moe") else " [SP set]")
            + (" item35 TP1" if c.get("case") == "item35_tp1_reference" else "")
            for c in rows
        ]
        vals = [c["seconds_median"] for c in rows]
        ax.barh(range(len(rows)), vals, color=SERIES[0], height=0.6)
        ax.set_yticks(range(len(rows)), labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("forward seconds (median replica)", color=TEXT2, fontsize=8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _style(ax)
        ax.set_title(f"13-layer strict cells, {s['nodes']} node(s)", loc="left", fontsize=10,
                     color=TEXT)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "multinode-latency.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str]) -> None:
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    summaries = [json.loads(Path(p).read_text()) for p in argv[2:]]
    summaries.sort(key=lambda s: s["world_size"])
    consistency(summaries, out)
    controls(summaries, out)
    latency(summaries, out)


if __name__ == "__main__":
    main(sys.argv)
