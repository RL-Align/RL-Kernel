# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 54: charts from ``<run>/row54/report.json`` files.

Two PNGs:

* ``row54_logp_per_step.png``: per rollout step, the trainer's independent same-version
  recompute vs the rollout's selected-token logprob (mean |delta| and the fraction of
  tokens whose FP32 bits differ), one panel per layout, strict and native arms; a last
  panel shows the negative controls, with the lagged steps shaded (they are lag, not
  kernel mismatch, and the report keeps them out of the kernel totals);
* ``row54_weight_checksum.png``: per step and run, whether the adapter the rollout ranks
  installed is the one the trainer streamed (SHA-256 per tensor, all ranks), and per
  update the number of LoRA elements the #979 shard audit saw change.

Usage::

    python scripts/kimi_k31_multiupdate_charts.py --out <dir> \\
        "4L 1 node|strict=<run>" "4L 1 node|native=<run>" "controls|stale_adapter=<run>" ...

The text before ``|`` is the panel, after it the series (``strict``, ``native`` or a
control name).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = {  # fixed categorical order (reference palette): entity -> slot
    "strict": "#257de0",
    "native": "#f47230",
    "stale_adapter": "#00b894",
    "skip_sync": "#f2a600",
}
STATUS = {"match": "#0aac23", "lag": "#dc3c3d", "skipped": "#fbb315", "n/a": "#efefef"}
STATUS_TEXT = {"match": "#ffffff", "lag": "#ffffff", "skipped": "#0b0b0b", "n/a": INK2}
LABEL = {
    "strict": "strict (items 39 + 40)",
    "native": "native Miles / SGLang",
    "stale_adapter": "control: stale adapter",
    "skip_sync": "control: skipped sync",
}


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def load(specs: list[str]) -> list[dict]:
    out = []
    for spec in specs:
        key, path = spec.split("=", 1)
        panel, series = key.split("|", 1)
        rep = json.loads((Path(path) / "row54" / "report.json").read_text())
        out.append({"panel": panel, "series": series, "report": rep})
    return out


def logp_chart(runs: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    panels = list(dict.fromkeys(r["panel"] for r in runs))
    fig, axes = plt.subplots(
        2, len(panels), figsize=(max(6.4, 3.8 * len(panels)), 6.6), squeeze=False
    )
    for j, panel in enumerate(panels):
        group = [r for r in runs if r["panel"] == panel]
        shaded = False
        for i, metric in enumerate(("mean_abs_diff", "mismatch_pct")):
            ax = axes[i][j]
            _style(ax)
            lagged: set[int] = set()
            for r in group:
                steps = r["report"]["steps"]
                xs = [s["step"] for s in steps]
                if metric == "mean_abs_diff":
                    ys = [s["mean_abs_diff"] or 0.0 for s in steps]
                else:
                    ys = [
                        100.0 * s["mismatched_tokens"] / s["tokens"] if s["tokens"] else 0.0
                        for s in steps
                    ]
                # native is drawn under strict with larger hollow squares, so the two stay
                # visible where they coincide (e.g. both at 100 % of tokens differing)
                native = r["series"] == "native"
                ax.plot(xs, ys, color=SERIES[r["series"]], linewidth=3 if native else 2,
                        marker="s" if native else "o", markersize=7 if native else 4,
                        markerfacecolor="white" if native else SERIES[r["series"]],
                        label=LABEL[r["series"]], zorder=2 if native else 3)  # fmt: skip
                lagged |= {s["step"] for s in steps if s["lag_or_stale"]}
            for k in sorted(lagged):
                ax.axvspan(k - 0.45, k + 0.45, color="#efefef", zorder=1, linewidth=0)
            shaded = shaded or bool(lagged)
            # headroom above the top value, so a line at the maximum is not cut by the frame
            ax.set_ylim(0, 105.0 if i == 1 else 1.15 * max(ax.get_ylim()[1], 1e-9))
            ax.set_xlabel("rollout step", fontsize=8, color=INK2)
            if j == 0:
                label = (
                    "mean |logp trainer - rollout|" if i == 0 else "tokens, FP32 bits differ (%)"
                )
                ax.set_ylabel(label, fontsize=8, color=INK2)
            if i == 0:
                ax.set_title(panel, fontsize=9, color=INK, loc="left")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        h, lab = axes[0][j].get_legend_handles_labels()
        if shaded:
            h.append(Patch(color="#efefef"))
            lab.append("shaded: lagged step (not kernel mismatch)")
        axes[1][j].legend(
            h, lab, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.2)
        )
    fig.suptitle(
        "Row 54: selected-token logprob per step\n"
        "trainer's same-version recompute vs rollout",
        fontsize=10, color=INK, x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _cell(step: dict) -> str:
    # a skipped sync streams nothing (no trainer digest) while the rollout serves an older
    # version, so the version lag is checked before the missing digest
    if step["version_lag"] and step["version_lag"] > 0:
        return "skipped"
    if step["trainer_policy_digest"] is None:
        return "n/a"
    if step["same_policy"] and step["rollout_ranks_agree"]:
        return "match"
    return "lag"


def checksum_chart(runs: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = [f"{r['panel']} - {LABEL[r['series']]}" for r in runs]
    width = max(len(r["report"]["steps"]) for r in runs)
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(max(10.5, 0.55 * width + 4.5), 0.42 * len(rows) + 4.2),
        gridspec_kw={"height_ratios": [0.42 * len(rows) + 0.6, 2.4]},
    )  # fmt: skip
    for y, r in enumerate(runs):
        for s in r["report"]["steps"]:
            st = _cell(s)
            ax.add_patch(
                plt.Rectangle(
                    (s["step"] + 0.04, y + 0.06), 0.92, 0.88, color=STATUS[st], linewidth=0
                )
            )
            mark = {"match": "=", "lag": "x", "skipped": "~", "n/a": ""}[st]
            ranks = s.get("rollout_ranks") or 0
            text = f"{mark}{ranks}" if mark else ""
            ax.text(s["step"] + 0.5, y + 0.5, text, ha="center", va="center",
                    fontsize=7, color=STATUS_TEXT[st])  # fmt: skip
    ax.set_xlim(0, width)
    ax.set_ylim(len(rows), 0)
    ax.set_yticks([i + 0.5 for i in range(len(rows))], rows, fontsize=7, color=INK)
    ax.set_xticks(
        [k + 0.5 for k in range(width)], [str(k) for k in range(width)], fontsize=7, color=INK2
    )
    ax.set_xlabel("rollout step (= weight sync index)", fontsize=8, color=INK2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(
        "Adapter digest: rollout-installed vs trainer-streamed "
        "(SHA-256 per tensor; number = SGLang ranks)",
        fontsize=9, color=INK, loc="left",
    )  # fmt: skip
    ax.legend(
        handles=[
            Patch(color=STATUS["match"], label="= same adapter on every rank"),
            Patch(color=STATUS["lag"], label="x rollout holds an older adapter"),
            Patch(color=STATUS["skipped"], label="~ sync skipped, older version served"),
        ],
        fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0),
    )  # fmt: skip

    _style(bx)
    sel = [r for r in runs if r["series"] in ("strict", "native")]
    hatches = {
        p: h for p, h in zip(dict.fromkeys(r["panel"] for r in sel), ("", "////", "...", "xx"))
    }
    n = max(len(sel), 1)
    w = 0.8 / n
    for i, r in enumerate(sel):
        ups = r["report"]["updates"]
        xs = [u["update"] + 1 - 0.4 + w * (i + 0.5) for u in ups]
        ys = [
            (
                100.0 * (u["lora_changed_elements"] or 0) / u["lora_elements"]
                if u.get("lora_elements")
                else 0.0
            )
            for u in ups
        ]
        color = SERIES[r["series"]]
        bx.bar(xs, ys, width=w * 0.9, color=color, label=f"{r['panel']} - {LABEL[r['series']]}",
               hatch=hatches[r["panel"]], edgecolor="#ffffff", linewidth=0.5)  # fmt: skip
    bx.set_ylim(0, 100)
    bx.set_xlabel("weight sync after update k (k = 1, 2, ...)", fontsize=8, color=INK2)
    bx.set_ylabel("LoRA elements changed (%, #979 audit)", fontsize=8, color=INK2)
    bx.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    bx.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    base_ok = all(u["base_unchanged"] for r in sel for u in r["report"]["updates"])
    bx.set_title(
        "Per update: share of LoRA elements the #979 shard audit saw change; frozen base digest "
        + ("unchanged in every update" if base_ok else "CHANGED in some update"),
        fontsize=9, color=INK, loc="left",
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", help='"panel|series=<run dir>"')
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    runs = load(a.runs)
    logp_chart(runs, a.out / "row54_logp_per_step.png")
    checksum_chart(runs, a.out / "row54_weight_checksum.png")
    print(a.out / "row54_logp_per_step.png", a.out / "row54_weight_checksum.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
