# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Family-coverage chart and tables from ``qwen3_5_moe_sglang_rollout.py run`` results.

``python tools/validation/models/plot_qwen3_5_moe_sglang_rollout.py --out DIR LABEL=RUN_DIR ...``
writes ``coverage.png`` (one row per numerical family, one column per run: what ran there),
``coverage.md`` (the same grid as a table) and ``runs.md`` (one row per run: readback, call
counts, shadow comparison, captured logprobs).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from rl_engine.integrations.engines.rollout.sglang.qwen3_5_moe import FAMILIES

RL_KERNEL, NATIVE, REFUSED, ABSENT = "RL-Kernel", "native", "refused", "-"
COLORS = {RL_KERNEL: "#2a78d6", REFUSED: "#eb6834", NATIVE: "#e4e3df", ABSENT: "#fcfcfb"}
INK, MUTED = "#0b0b0b", "#52514e"


def _rank0(run: dict[str, Any]) -> dict[str, Any]:
    ranks = run.get("ranks") or {}
    return ranks.get("rank0") or next(iter(ranks.values()), {})


def coverage(run: dict[str, Any]) -> dict[str, str]:
    """What ran (or would have run) for each family in one run."""

    report = _rank0(run)
    refused = report.get("refused")
    if refused:
        listed = set(re.findall(r"(\w+) \(Task", refused))
        if not listed <= set(FAMILIES):
            raise ValueError(f"refusal names an unknown operator family: {refused!r}")
        if not listed:
            # Refused before any family was considered (an untested SGLang source, a bad
            # configuration): nothing of RL-Kernel ran.
            listed = set(FAMILIES)
        out = {}
        for name in FAMILIES:
            if name == "tp_reduction" and run.get("tp", 1) == 1:
                out[name] = ABSENT
            else:
                out[name] = REFUSED if name in listed else RL_KERNEL
        return out
    families = report.get("families", {})
    return {
        name: (
            ABSENT
            if name not in families
            else RL_KERNEL if families[name]["status"] == "bound" else NATIVE
        )
        for name in FAMILIES
    }


def run_row(label: str, run: dict[str, Any]) -> dict[str, Any]:
    report = _rank0(run)
    checks = run.get("checks", {})
    shadow = next(iter(report.get("shadow", {}).values()), {})
    capture = checks.get("capture_vs_sglang", {})
    return {
        "run": label,
        "mode": run.get("mode"),
        "tp": run.get("tp"),
        "pass": checks.get("pass"),
        "refused": bool(report.get("refused")),
        "forwards": report.get("forwards"),
        "sites": len(report.get("sites", [])),
        "readback": "clean" if report and not report.get("readback") else report.get("readback"),
        "shadow_q_k_gate": (
            "/".join(
                f"{shadow[k]['bitwise_equal']}/{shadow[k]['calls']}" for k in ("q", "k", "gate")
            )
            if shadow
            else None
        ),
        "capture_rows": checks.get("capture_rows"),
        "capture_eq_sglang": (
            f"{capture.get('bitwise_equal')}/{capture.get('rows')}" if capture.get("rows") else None
        ),
        "capture_max_abs_diff": capture.get("max_abs_diff"),
        "capture_tp_ranks_identical": checks.get("capture_identical_across_ranks"),
        "batch_vs_single": checks.get("batch_vs_single"),
    }


def plot(grid: dict[str, dict[str, str]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    runs = list(grid)
    families = list(FAMILIES)
    fig, ax = plt.subplots(figsize=(1.45 * len(runs) + 2.6, 0.34 * len(families) + 1.3))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for j, run in enumerate(runs):
        for i, family in enumerate(families):
            state = grid[run][family]
            ax.add_patch(
                Rectangle(
                    (j + 0.04, i + 0.06),
                    0.92,
                    0.88,
                    facecolor=COLORS[state],
                    edgecolor="#fcfcfb",
                    linewidth=2,
                )
            )
            ink = "#ffffff" if state in (RL_KERNEL, REFUSED) else MUTED
            ax.text(j + 0.5, i + 0.5, state, ha="center", va="center", fontsize=7.5, color=ink)
    ax.set_xlim(0, len(runs))
    ax.set_ylim(len(families), 0)
    ax.set_xticks([j + 0.5 for j in range(len(runs))])
    ax.set_xticklabels(runs, fontsize=8, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(families))])
    ax.set_yticklabels(
        [f"{f} (T{','.join(str(t) for t in FAMILIES[f].tasks)})" for f in families],
        fontsize=8,
        color=INK,
    )
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(
        "Qwen3.6 on SGLang: what runs per numerical family (B200, 4-layer slice); "
        "strict columns refused at install, blue = family with an RL-Kernel operator",
        fontsize=9.5,
        color=INK,
        pad=28,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("runs", nargs="+", help="LABEL=RUN_DIR (a directory with run.json)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for item in args.runs:
        label, directory = item.split("=", 1)
        runs[label] = json.loads((Path(directory) / "run.json").read_text())
    grid = {label: coverage(run) for label, run in runs.items()}
    plot(grid, out / "coverage.png")
    lines = ["| Family | Tasks | " + " | ".join(grid) + " |"]
    lines.append("| --- | --- | " + " | ".join("---" for _ in grid) + " |")
    for name, family in FAMILIES.items():
        tasks = ", ".join(str(t) for t in family.tasks)
        cells = " | ".join(grid[label][name] for label in grid)
        lines.append(f"| `{name}` | {tasks} | {cells} |")
    (out / "coverage.md").write_text("\n".join(lines) + "\n")
    rows = [run_row(label, run) for label, run in runs.items()]
    (out / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    keys = list(rows[0])
    table = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for row in rows:
        table.append("| " + " | ".join(str(row[k]) for k in keys) + " |")
    (out / "runs.md").write_text("\n".join(table) + "\n")
    print((out / "coverage.md").read_text())
    print((out / "runs.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
