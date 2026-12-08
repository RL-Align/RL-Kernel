#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Summarize and plot the Qwen3-Next strict-path ablation matrix.

    python benchmarks/models/qwen3_next/plot_qwen3_next_ablation.py --out <dir> \\
        --ablation <job out>/ablation [...] --bench <bench dir>/report.json [...]

``--ablation`` directories hold one ``<row>/ablation-result.json`` per row (the l2-matrix
runs); ``--bench`` reports come from ``qwen3_next_ablation_bench.py`` (GSM8K and/or timing;
a later report replaces earlier values of the same row and measurement). Writes:

- ``summary.json`` and ``summary.md``: one line per row with the first drift on the l2
  matrix, the l2 cells still raw-bit equal, the GSM8K rollout-vs-replay gap and the time
  relative to A0 (the same job's A0 for timing);
- ``ablation-drift.png``: per row, the relative L2 of each layer's output between rollout
  and replay on the profile cell (small multiples, log scale);
- ``ablation-cost.png``: per row, the GSM8K |delta logprob| p99 beside the long-rollout,
  replay (forward-only) and training forward+backward time relative to A0 (separate panels,
  one scale each).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.models.qwen3_next.ablation_bench_cases import ROW_NAMES  # noqa: E402
from rl_engine.models.qwen3_next import qwen3_next_ablation as ablation  # noqa: E402

INK = "#2b2b29"
MUTED = "#6f6e69"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
BAR = "#2a78d6"
EXACT = "#9c9b96"
TRAIN_KEY = "train_forward_backward_s/p512-b4-r512"
ROLLOUT_KEY = "rollout_total_s/p512-b64-r512"
REPLAY_KEY = "replay_s/long/p512-b16-r512"


def title(row):
    return "strict (certified)" if row == "A0" else ablation.ROWS[row].title


def load(ablation_dirs, bench_reports):
    l2, bench = {}, {}
    for directory in ablation_dirs:
        for path in sorted(Path(directory).glob("*/ablation-result.json")):
            result = json.loads(path.read_text())
            l2[result["row"]] = result
    for path in bench_reports:
        report = json.loads(Path(path).read_text())
        for row, values in report["results"].items():
            entry = bench.setdefault(row, {"gsm8k": {}, "timing": {}, "timing_vs_strict": {}})
            entry["gsm8k"].update(values["gsm8k"])
            entry["timing"].update(values["timing"])
            entry["timing_vs_strict"].update(values["timing_vs_strict"])
    return l2, bench


def summary_rows(l2, bench):
    rows = []
    for row in sorted(set(l2) | set(bench) | {"A0"}, key=ROW_NAMES.index):
        result, measured = l2.get(row), bench.get(row, {})
        gap = measured.get("gsm8k", {}).get("rollout_vs_replay")
        line = {
            "row": row,
            "title": title(row),
            "family": "-" if row == "A0" else ablation.ROWS[row].family,
        }
        if row == "A0":
            line.update(l2_cells_equal="16/16 (l2 stage)", first_drift=None)
        elif result is not None:
            summary = result["summary"]
            line.update(
                l2_cells_equal=(f"{summary['cells_logprobs_bitwise_equal']}/{summary['cells']}"),
                first_drift=summary["first_drift"],
                l2_max_abs_logprob=summary["max_abs_logprob_delta"],
            )
        if gap is not None:
            line.update(
                gsm8k_bitwise_fraction=gap["bitwise_equal_fraction"],
                gsm8k_abs_delta=gap["abs_delta"],
                gsm8k_kl_k3=gap["kl_k3"],
                gsm8k_sequence_log_ratio_p99=gap["sequence_log_ratio_abs"]["p99"],
            )
        line["time_vs_strict"] = measured.get("timing_vs_strict", {})
        rows.append(line)
    return rows


def _fmt(value, digits=2):
    if value is None:
        return "-"
    if value == 0:
        return "0"
    if abs(value) < 1e-2:
        return f"{value:.1e}"
    return f"{value:.{digits}f}"


def drift_text(drift):
    if drift is None:
        return "none (raw-bit equal)"
    if drift.get("layer") is None:
        return f"logprob only ({drift['case']})"
    return f"L{drift['layer']} {drift['node']} ({drift['family']}, {drift['case']})"


def markdown(rows):
    head = (
        "| Row | Strict component replaced | l2 cells equal | First drift (l2 matrix) | "
        "GSM8K equal | GSM8K mean / p99 / max abs delta | rollout b64 | replay b16 | "
        "train fwd+bwd |\n"
        "|---|---|---:|---|---:|---|---:|---:|---:|\n"
    )
    lines = []
    for line in rows:
        delta = line.get("gsm8k_abs_delta")
        times = line["time_vs_strict"]
        template = (
            "| {row} | {title} | {cells} | {drift} | {equal} | {delta} | {rollout} | {replay} "
            "| {train} |"
        )
        lines.append(
            template.format(
                row=line["row"],
                title=line["title"],
                cells=line.get("l2_cells_equal", "-"),
                drift=drift_text(line.get("first_drift")) if line["row"] != "A0" else "-",
                equal=(
                    f"{line['gsm8k_bitwise_fraction']:.1%}"
                    if "gsm8k_bitwise_fraction" in line
                    else "-"
                ),
                delta=(
                    " / ".join(_fmt(delta[k], 3) for k in ("mean", "p99", "max")) if delta else "-"
                ),
                rollout=f"{times[ROLLOUT_KEY]:.2f}x" if ROLLOUT_KEY in times else "-",
                replay=f"{times[REPLAY_KEY]:.2f}x" if REPLAY_KEY in times else "-",
                train=f"{times[TRAIN_KEY]:.2f}x" if TRAIN_KEY in times else "-",
            )
        )
    return head + "\n".join(lines) + "\n"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_drift(l2, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [row for row in ROW_NAMES if row in l2 and "profile" in l2[row]]
    if not rows:
        return False
    columns = 4
    lines = (len(rows) + columns - 1) // columns
    fig, axes = plt.subplots(
        lines,
        columns,
        figsize=(3.4 * columns, 2.4 * lines),
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor=SURFACE,
    )
    floor = 1e-7
    for ax in axes.flat[len(rows) :]:
        ax.set_visible(False)
    for ax, row in zip(axes.flat, rows):
        _style(ax)
        layers = l2[row]["profile"]["layers"]
        values = [max(item.get("output", {}).get("relative_l2", 0.0), floor) for item in layers]
        ax.plot(range(48), values, color=BAR, linewidth=2)
        ax.set_yscale("log")
        ax.set_ylim(floor / 2, 1)
        ax.set_title(f"{row}: {title(row)}", fontsize=9, color=INK, loc="left")
        if all(value <= floor for value in values):
            ax.text(24, 1e-4, "raw-bit equal", ha="center", color=MUTED, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("decoder layer", color=MUTED, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("layer output rel. L2", color=MUTED, fontsize=8)
    case = next(iter(l2.values()))["profile"]["case"]
    fig.suptitle(
        f"Rollout vs replay drift per layer, one strict component replaced ({case}; "
        f"zero drawn at {floor:g})",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return True


def plot_cost(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [line for line in rows if "gsm8k_abs_delta" in line or line["time_vs_strict"]]
    if not shown:
        return False
    labels = [f"{line['row']} {line['title']}" for line in shown][::-1]
    shown = shown[::-1]
    fig, axes = plt.subplots(
        1, 4, figsize=(19, 0.42 * len(shown) + 1.6), sharey=True, facecolor=SURFACE
    )
    panels = (
        (
            "GSM8K rollout vs replay: p99 |delta logprob|",
            lambda row: row.get("gsm8k_abs_delta", {}).get("p99"),
            True,
        ),
        (
            "Long rollout (p512 b64) time / A0",
            lambda row: row["time_vs_strict"].get(ROLLOUT_KEY),
            False,
        ),
        (
            "Replay forward (p512+512 b16) time / A0",
            lambda row: row["time_vs_strict"].get(REPLAY_KEY),
            False,
        ),
        (
            "Training fwd+bwd (p512+512 b4) time / A0",
            lambda row: row["time_vs_strict"].get(TRAIN_KEY),
            False,
        ),
    )
    positions = range(len(shown))
    for ax, (name, value_of, log) in zip(axes, panels):
        _style(ax)
        # A0 is the timing reference: its ratio is 1 by definition (drawn gray).
        values = [1.0 if line["row"] == "A0" and not log else value_of(line) for line in shown]
        for y, value, line in zip(positions, values, shown):
            if value is None:
                ax.text(
                    0.02,
                    y,
                    "not measured",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=MUTED,
                    fontsize=7,
                )
            elif log and value == 0:
                ax.text(
                    0.02,
                    y,
                    "raw-bit equal",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=MUTED,
                    fontsize=7,
                )
            else:
                ax.barh(y, value, height=0.6, color=BAR if line["row"] != "A0" else EXACT)
        if log:
            ax.set_xscale("log")
        else:
            ax.axvline(1.0, color=MUTED, linewidth=1, linestyle="--")
        ax.set_title(name, fontsize=9, color=INK, loc="left")
    axes[0].set_yticks(list(positions))
    axes[0].set_yticklabels(labels, fontsize=8, color=INK)
    fig.suptitle("What each strict component buys (drift) and costs (time)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ablation", type=Path, nargs="*", default=[])
    parser.add_argument("--bench", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    l2, bench = load(args.ablation, args.bench)
    rows = summary_rows(l2, bench)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2))
    (args.out / "summary.md").write_text(markdown(rows))
    plot_drift(l2, args.out / "ablation-drift.png")
    plot_cost(rows, args.out / "ablation-cost.png")
    print(markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
