# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Charts of the Vidu S3 ablation reports (rows 48-50).

usage: python benchmarks/vidu_s3/plot_ablations.py <dir with row48/49/50.json> --out <dir>

* ``row48_routing.png``: top-k set-flip rate of recompute vs replay against injected logit
  noise and against an expert-bias update (synthetic and real block-1 inputs);
* ``row49_kv_window.png``: final-latent drift from the released 4 / 19 setting over
  sink x cache (Avatar Pro), and drift of the kv_mode arms;
* ``row50_chunk_steps.png``: latent drift of each step table from the released 3-step table
  and from the 8-step table, and drift of each chunk length from chunk 3.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS, IEEE, EAGER = "#257de0", "#00b894", "#f47230"
TEXT, GRID = "#1f1f1f", "#d9d9d9"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _load(d: str, row: int) -> dict:
    with open(os.path.join(d, f"row{row}.json"), encoding="utf-8") as f:
        return json.load(f)["results"]


def row48(res: dict, out: str) -> None:
    arms = [a for a in ("synthetic", "real_block1") if isinstance(res[a], dict)]
    fig, axes = plt.subplots(len(arms), 2, figsize=(9, 3.4 * len(arms)), squeeze=False)
    for r, arm in enumerate(arms):
        for c, fam in enumerate(("logit_noise", "bias_update")):
            ax = axes[r][c]
            levels = sorted(res[arm][fam], key=float)
            x = [float(k) for k in levels]
            for arm_name, color in (("recompute", EAGER), ("replay", OURS)):
                ax.plot(
                    x,
                    [res[arm][fam][k][arm_name]["rows_set_flip"] for k in levels],
                    marker="o",
                    color=color,
                    label=arm_name,
                )
            ax.set_xscale("log")
            ax.set_xlabel("noise sigma (logit)" if c == 0 else "bias update delta")
            ax.set_ylabel("rows with top-k set flip")
            ax.set_title(f"{arm}: {fam}", fontsize=9, color=TEXT)
            _style(ax)
            ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "row48_routing.png"), dpi=160)
    plt.close(fig)


def row49(res: dict, out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    grid = res["avatar"]["avatar-pro"]["sink_window_grid"]
    ax = axes[0]
    for sink, color in ((1, EAGER), (4, OURS), (7, IEEE)):
        pts = [
            (int(k.split("cache=")[1]), v["final_latent_rel_l2"])
            for k, v in grid.items()
            if k.startswith(f"sink={sink},")
        ]
        ax.plot(*zip(*sorted(pts)), marker="o", color=color, label=f"sink {sink}")
    ax.set_xlabel("cache frames")
    ax.set_ylabel("final-chunk latent rel. L2 vs 4 / 19")
    ax.set_title("Avatar Pro tiny: sink x cache", fontsize=9, color=TEXT)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax = axes[1]
    modes = res["avatar"]["avatar-pro"]["kv_mode"]
    names = list(modes)
    vals = [modes[k]["vs_same_geometry_released_rule"]["final_latent_rel_l2"] for k in names]
    ax.barh([n.replace("sink=4,", "") for n in names], vals, color=OURS)
    ax.set_xlabel("final latent rel. L2 vs released rule (same geometry)")
    ax.set_title("kv_mode (Avatar Pro tiny)", fontsize=9, color=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "row49_kv_window.png"), dpi=160)
    plt.close(fig)


def row50(res: dict, out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    steps = res["step_table"]["avatar-pro"]
    ax = axes[0]
    names = list(steps)
    xs = range(len(names))
    ax.bar(
        [i - 0.2 for i in xs],
        [steps[n]["latent_rel_l2_vs_released_table"]["mean"] for n in names],
        width=0.4,
        color=OURS,
        label="vs released 3-step",
    )
    ax.bar(
        [i + 0.2 for i in xs],
        [steps[n]["latent_rel_l2_vs_uniform_8"]["mean"] for n in names],
        width=0.4,
        color=EAGER,
        label="vs uniform 8-step",
    )
    ax.set_xticks(list(xs), names, rotation=30, ha="right")
    ax.set_ylabel("mean latent rel. L2")
    ax.set_title("step table (Avatar Pro tiny)", fontsize=9, color=TEXT)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax = axes[1]
    chunks = res["chunk_length"]["avatar-pro"]
    ax.bar(list(chunks), [v["latent_rel_l2_vs_chunk3"] for v in chunks.values()], color=OURS)
    ax.set_ylabel("body latent rel. L2 vs chunk 3")
    ax.set_title("chunk length (sink, cache scaled)", fontsize=9, color=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "row50_chunk_steps.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    row48(_load(a.dir, 48), a.out)
    row49(_load(a.dir, 49), a.out)
    row50(_load(a.dir, 50), a.out)


if __name__ == "__main__":
    main()
