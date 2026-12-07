# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts for the Kimi-K3.1 sequence-parallel matrix (RFC #924 item 35).

``python benchmarks/plot_kimi_k31_sp_matrix.py SUMMARY.json [MORE.json ...] OUT_DIR``

* ``sp-matrix-consistency.png``: strict layouts (TP n with and without SP, PP x TP-SP,
  EP = SP) against the family's TP1 non-SP reference; worst replica and repeat per cell.
* ``sp-matrix-controls.png``: negative controls and prior-art reduce-scatters, with the
  first drifted boundary and the SP rank that owns the first drifted row.
* ``sp-matrix-latency-memory.png``: forward seconds and peak memory per rank, TP vs TP + SP.

Several summaries (one node, two nodes) may be given; cells keep their node count.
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

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
MATCH, DRIFT = "#eef3ea", "#f6d5d5"
FIX_LABEL = {
    "k31_4layer_kda_dsa": "4L KDA+DSA",
    "k31_13layer_attnres_boundary": "13L AttnRes boundary",
}
CASE_LABEL = {
    "nc_rs_rotated": "NC: reduce-scatter tree rotated to the receiving rank",
    "nc_residual_fused": "NC: residual folded into the first tree leaf",
    "nc_norm_split": "NC: RMSNorm sum of squares split by SP size",
    "nc_rank_lse": "NC: per-rank LSE merge in the logp",
    "nc_fault_rs_row": "NC: 1-bit fault, one reduce-scatter row (last rank)",
    "pa_nccl_rs": "prior art: NCCL reduce_scatter_tensor (Megatron-Core SP call)",
    "pa_975_fp32_tree": "prior art: #975 det_fixed_order_reduce (FP32 tree)",
}


def _layout(c: dict) -> str:
    fam = "EP=SP " if c["family"] == "ep" else ""
    if c["tp"] == 1:
        return f"{fam}TP1 reference"
    sp = "+SP" if c["sp"] else " (no SP)"
    pp = ""
    if c["pp"] > 1:
        pp = (
            f"PP{c['pp']}" + (" block-aligned" if c["pp_policy"] == "block_aligned" else "") + " x "
        )
    nodes = f"  [{len(c['nodes'])} nodes]" if len(c["nodes"]) > 1 else ""
    return f"{fam}{pp}TP{c['tp']}{sp}{nodes}"


def _worst(cells: list[dict]) -> dict[tuple, dict]:
    worst: dict[tuple, dict] = {}
    for c in cells:
        key = (_layout(c), c["fixture"])
        prev = worst.get(key)
        if (
            prev is None
            or (prev["bitwise_equal"] and not c["bitwise_equal"])
            or c["logp_mismatched_tokens"] > prev["logp_mismatched_tokens"]
        ):
            worst[key] = c | {"n": (prev or {}).get("n", 0) + 1}
        else:
            prev["n"] += 1
    return worst


def _grid(ax, rows, cols, cell_text, title) -> None:
    """``cell_text(i, j) -> (text, ok)`` or None; ``ok`` None = neutral (reference)."""
    for i in range(len(rows)):
        for j in range(len(cols)):
            got = cell_text(i, j)
            if got is None:
                continue
            text, ok = got
            colour = GRID if ok is None else (MATCH if ok else DRIFT)
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=colour, lw=0))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=7.5, color=TEXT)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))])
    ax.set_xticklabels(cols, fontsize=8)
    ax.set_yticks([i + 0.5 for i in range(len(rows))])
    ax.set_yticklabels(rows, fontsize=8)
    ax.tick_params(length=0, colors=TEXT2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")


def consistency(cells: list[dict], env: dict, out: Path) -> None:
    strict = [c for c in cells if c["case"] == "strict"]
    worst = _worst(strict)
    order = {}
    for c in strict:
        order[_layout(c)] = (
            c["family"] == "ep",
            len(c["nodes"]),
            c["pp"] > 1,
            c["pp"],
            c["tp"],
            c["sp"],
            c["pp_policy"],
        )
    rows = sorted(order, key=order.get)
    fixtures = list(dict.fromkeys(c["fixture"] for c in strict))

    def text(i, j):
        c = worst.get((rows[i], fixtures[j]))
        if c is None:
            return None
        if c["tp"] == 1 and not c["sp"]:
            return (
                f"reference\n{c['n']} runs, 0 bits" if c["bitwise_equal"] else "ref drift",
                None if c["bitwise_equal"] else False,
            )
        if c["bitwise_equal"]:
            return f"0 bits ({c['n']} runs)", True
        return f"{c['logp_mismatched_tokens']}/{c['tokens']} tokens", False

    fig, ax = plt.subplots(figsize=(3.0 * len(fixtures) + 3.4, 0.42 * len(rows) + 1.4))
    fig.patch.set_facecolor(SURFACE)
    _grid(
        ax,
        rows,
        [FIX_LABEL.get(f, f) for f in fixtures],
        text,
        f"Kimi-K3.1 SP: strict cells vs the TP1 non-SP reference ({env.get('gpu', '')}, "
        "logp + LSE + every boundary, worst run)",
    )
    fig.tight_layout()
    fig.savefig(out / "sp-matrix-consistency.png", dpi=160)
    plt.close(fig)


def controls(cells: list[dict], out: Path) -> None:
    nc = [c for c in cells if c["case"] != "strict"]
    if not nc:
        return
    cases = [k for k in CASE_LABEL if any(c["case"] == k for c in nc)]
    fix_order = list(FIX_LABEL)
    cols = sorted(
        {(c["fixture"], c["tp"]) for c in nc}, key=lambda k: (fix_order.index(k[0]), k[1])
    )
    by = {(c["case"], c["fixture"], c["tp"]): c for c in nc}

    def text(i, j):
        c = by.get((cases[i], *cols[j]))
        if c is None:
            return None
        d = c["first_drift"]
        if c["bitwise_equal"]:
            note = "2 operands commute" if c["tp"] == 2 else "not caught"
            return f"0 bits ({note})", None
        where = f"L{d['layer']} {d['op']}"
        if "owner_sp_rank" in d:
            where += f"\nrow {d['first_row']} -> sp_rank {d['owner_sp_rank']}"
        elif "owner_tp_rank" in d:
            where += f"\nchunk {d['first_chunk']} -> tp_rank {d['owner_tp_rank']}"
        logp = f"{c['logp_mismatched_tokens']}/{c['tokens']} logp tokens"
        if c["logp_mismatched_tokens"] == 0:
            logp = "logp equal, boundary caught"
        return f"{logp}\n{where}", False

    labels = [f"{FIX_LABEL.get(f, f)}\nSP{t}" for f, t in cols]
    fig, ax = plt.subplots(figsize=(2.6 * len(cols) + 3.8, 0.85 * len(cases) + 1.4))
    fig.patch.set_facecolor(SURFACE)
    _grid(
        ax,
        [CASE_LABEL[c] for c in cases],
        labels,
        text,
        "Kimi-K3.1 SP controls vs the TP1 reference: first drifted boundary and its SP owner",
    )
    fig.tight_layout()
    fig.savefig(out / "sp-matrix-controls.png", dpi=160)
    plt.close(fig)


def latency_memory(cells: list[dict], out: Path) -> None:
    core = [
        c
        for c in cells
        if c["case"] == "strict" and c["family"] == "core" and c["pp"] == 1 and len(c["nodes"]) == 1
    ]
    warm: dict[tuple, list] = defaultdict(list)
    mem: dict[tuple, list] = defaultdict(list)
    for c in core:
        key = (c["fixture"], c["tp"], c["sp"])
        if c["repeat"] > 0 or c["tp"] == 1:
            warm[key].append(c["seconds"])
        mem[key].append(c["peak_gib_max_rank"])
    fixtures = list(dict.fromkeys(c["fixture"] for c in core))
    tps = sorted({c["tp"] for c in core})
    fig, axes = plt.subplots(2, len(fixtures), figsize=(5.2 * len(fixtures), 6.4), squeeze=False)
    for col, fix in enumerate(fixtures):
        for row, (data, ylabel) in enumerate(
            ((warm, "forward seconds (warm, median)"), (mem, "peak GiB per rank (max)"))
        ):
            ax = axes[row][col]
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for s, sp in enumerate((False, True)):
                xs, ys = [], []
                for i, tp in enumerate(tps):
                    vals = data.get((fix, tp, sp)) or (
                        data.get((fix, tp, False)) if tp == 1 else None
                    )
                    if vals and not (tp == 1 and sp):
                        xs.append(i + (s - 0.5) * 0.38)
                        ys.append(statistics.median(vals) if row == 0 else max(vals))
                ax.bar(xs, ys, 0.36, color=SERIES[s], label="TP + SP" if sp else "TP (no SP)")
            ax.set_xticks(range(len(tps)))
            ax.set_xticklabels([f"TP{t}" for t in tps])
            ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
            ax.tick_params(colors=TEXT2, labelsize=9)
            if row == 0:
                ax.set_title(FIX_LABEL.get(fix, fix), fontsize=10, color=TEXT, loc="left")
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out / "sp-matrix-latency-memory.png", dpi=160)
    plt.close(fig)


def main() -> None:
    *paths, out_dir = sys.argv[1:]
    summaries = [json.loads(Path(p).read_text()) for p in paths]
    cells = [c for s in summaries for c in s["cells"]]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    consistency(cells, summaries[0].get("environment", {}), out)
    controls(cells, out)
    latency_memory(cells, out)


if __name__ == "__main__":
    main()
