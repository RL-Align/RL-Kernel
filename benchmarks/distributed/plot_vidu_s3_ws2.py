"""Charts for the Vidu S3 WS2 PRs (RFC #1015 rows 34-36), from the gate JSON.

Usage::

    python benchmarks/distributed/plot_vidu_s3_ws2.py \
        --fwd ws2.json --grad ws2-grad.json --out-dir charts/

``--fwd`` is a ``vidu_s3_ws2_matrix.py`` run with layers 0 and 1; ``--grad``
is a run with ``--layers 1 --golden`` (gradient cells). One file may serve
both; without ``--grad`` only the TP charts are drawn. Times are the slowest
rank of each cell. A chart that says "bitwise" is only drawn when the cells
are equal on every rank; a missing cell is an error.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES_1 = "#257de0"  # strict / EP
SERIES_2 = "#f47230"  # released / TP-sliced
SIZES = (1, 2, 4, 8)


def _rows(cell: dict[str, Any]) -> list[dict[str, Any]]:
    rows = cell.get("rows", [])
    return ast.literal_eval(rows) if isinstance(rows, str) else rows


def load(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text())
    slowest: dict[tuple[str, int], float] = defaultdict(float)
    first: dict[tuple[str, int], dict[str, Any]] = {}
    equal: dict[tuple[str, int], bool] = {}
    for cell in doc["cells"]:
        key = (cell["cell"], cell.get("layer", -1))
        if "ms" in cell:
            slowest[key] = max(slowest[key], float(cell["ms"]))
        if key not in first or "skipped" in cell:  # one skipped rank marks the cell
            first[key] = cell
        equal[key] = equal.get(key, True) and cell.get("equal") is True
    return {"doc": doc, "ms": dict(slowest), "cell": first, "equal": equal}


def require_bitwise(run: dict[str, Any], keys: list[tuple[str, int]]) -> None:
    """Refuse to draw a "bitwise" chart from cells that differ (or are skipped) on any rank."""
    bad = [key for key in keys if not run["equal"][key]]
    if bad:
        raise ValueError(f"cells not bitwise equal on every rank: {bad}")


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig: Any, title: str, subtitle: str) -> None:
    fig.text(0.02, 0.97, title, fontsize=12, weight="bold", color=TEXT, va="top")
    fig.text(0.02, 0.91, subtitle, fontsize=9, color=TEXT_2, va="top")


def _bars(
    ax: Any, xs: list[int], series: list[tuple[str, str, list[float], str]], fmt: str
) -> None:
    """``series``: (label, color, values, text over a zero bar)."""
    width = 0.36
    for i, (label, color, values, zero) in enumerate(series):
        offs = [x + (i - (len(series) - 1) / 2) * (width + 0.02) for x in range(len(xs))]
        ax.bar(offs, values, width, color=color, label=label, edgecolor="white", linewidth=1)
        for x, v in zip(offs, values):
            text = fmt.format(v) if v else zero
            ax.annotate(
                text,
                (x, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=TEXT,
            )
    ax.set_xticks(range(len(xs)), [f"TP{x}" for x in xs])


def accuracy_tp(fwd: dict[str, Any], out: Path) -> None:
    """Share of a_proj outputs that differ from TP1: released recipe vs strict."""
    xs = [2, 4, 8]
    require_bitwise(fwd, [(f"{c}-tp{n}", 1) for c in ("block", "strict-row") for n in xs])
    released, strict = [], [0.0] * len(xs)  # zero: every rank's cell is bitwise equal
    for n in xs:
        row = _rows(fwd["cell"][(f"released-row-tp{n}", 1)])[0]
        released.append(100.0 * row.get("mismatch", 0) / row.get("numel", 1))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    fig.subplots_adjust(top=0.78, left=0.1, right=0.97, bottom=0.12)
    _bars(
        ax,
        xs,
        [
            ("Released recipe (BF16 partial + NCCL sum)", SERIES_2, released, "0"),
            ("Strict 8-unit tree", SERIES_1, strict, "0 (bitwise)"),
        ],
        "{:.0f}%",
    )
    ax.set_ylabel("Outputs that differ from TP1 (%)", fontsize=9, color=TEXT_2)
    ax.set_ylim(0, max(75.0, 1.25 * max(released)))
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    _title(
        fig,
        "Row-parallel a_proj: outputs that change with TP size",
        "Layer 1, 102,400 outputs, 8x B200. Strict: 0 at every TP size (bitwise).",
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def latency_tp(fwd: dict[str, Any], out: Path) -> None:
    """Block time vs TP size, dense layer 0 and MoE layer 1 (one panel each)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    fig.subplots_adjust(top=0.74, left=0.08, right=0.98, bottom=0.12, wspace=0.28)
    for ax, layer, name in zip(
        axes, (0, 1), ("Layer 0 (dense)", "Layer 1 (MoE, TP-sliced experts)")
    ):
        values = [fwd["ms"][(f"block-tp{n}", layer)] for n in SIZES]
        ax.plot(range(len(SIZES)), values, color=SERIES_1, linewidth=2, marker="o", markersize=6)
        for x, v in enumerate(values):
            ax.annotate(
                f"{v:.1f}",
                (x, v),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=TEXT,
            )
        ax.set_xticks(range(len(SIZES)), [f"TP{n}" for n in SIZES])
        ax.set_xlim(-0.3, len(SIZES) - 0.7)
        ax.set_ylim(0, max(values) * 1.2)
        ax.set_title(name, fontsize=10, color=TEXT, loc="left")
        ax.set_ylabel("ms per block call", fontsize=9, color=TEXT_2)
        _style(ax)
    _title(
        fig,
        "Strict TP block: time per call",
        "Slowest rank, 8x B200. Validation timings: the FP32-output GEMM runs SIMT FMA,"
        " not tensor cores.",
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def grad_error(grad: dict[str, Any], out: Path) -> None:
    """Strict backward vs torch autograd of the golden MoE (relative L2)."""
    rows = {r["name"]: r for r in _rows(grad["cell"][("strict-grad-vs-autograd", 1)])}
    names = ["x", "fc1", "fc2", "proj", "gate"]
    values = [rows[f"rel_{n}"]["rel"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    fig.subplots_adjust(top=0.78, left=0.12, right=0.97, bottom=0.12)
    ax.bar(range(len(names)), values, 0.5, color=SERIES_1, edgecolor="white", linewidth=1)
    for x, v in enumerate(values):
        ax.annotate(
            f"{v:.1e}",
            (x, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=TEXT,
        )
    bf16 = 2.0**-8
    ax.axhline(bf16, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(
        len(names) - 0.5,
        bf16,
        "BF16 unit roundoff 2^-8",
        ha="right",
        va="bottom",
        fontsize=8,
        color=TEXT_2,
        backgroundcolor="white",
    )
    ax.set_xticks(range(len(names)), [f"grad {n}" for n in names])
    ax.set_ylabel("Relative L2 error", fontsize=9, color=TEXT_2)
    ax.set_ylim(0, 1.18 * max(bf16, *values))
    _style(ax)
    _title(
        fig,
        "Strict MoE backward vs torch autograd",
        "Full-size MoE layer (256 experts, top-8), 198 tokens, B200. Lower is closer.",
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def latency_ep(fwd: dict[str, Any], grad: dict[str, Any], out: Path) -> None:
    """EP vs TP-sliced experts: block forward and MoE forward+backward."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    fig.subplots_adjust(top=0.72, left=0.08, right=0.98, bottom=0.12, wspace=0.28)
    panels = (
        ("Block forward (MoE layer)", fwd, "block-tp{}", "block-tp{}-ep"),
        ("MoE forward + backward", grad, "moe-grad-tp{}", "moe-grad-ep{}"),
    )
    for ax, (name, src, tp_key, ep_key) in zip(axes, panels):
        require_bitwise(src, [(key.format(n), 1) for key in (tp_key, ep_key) for n in SIZES])
        tp = [src["ms"][(tp_key.format(n), 1)] for n in SIZES]
        ep = [src["ms"][(ep_key.format(n), 1)] for n in SIZES]
        for label, color, values in (
            ("TP-sliced experts", SERIES_2, tp),
            ("EP (whole experts)", SERIES_1, ep),
        ):
            ax.plot(
                range(len(SIZES)),
                values,
                color=color,
                linewidth=2,
                marker="o",
                markersize=6,
                label=label,
            )
            ax.text(
                len(SIZES) - 1 + 0.08,
                values[-1],
                f"{values[-1]:.1f}",
                va="center",
                fontsize=8,
                color=TEXT,
            )
        ax.set_xticks(range(len(SIZES)), [str(n) for n in SIZES])
        ax.set_xlim(-0.2, len(SIZES) - 0.55)
        ax.set_xlabel("GPUs (TP or EP size)", fontsize=9, color=TEXT_2)
        ax.set_ylim(0, max(tp + ep) * 1.12)
        ax.set_title(name, fontsize=10, color=TEXT, loc="left")
        ax.set_ylabel("ms per call", fontsize=9, color=TEXT_2)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    _title(
        fig,
        "EP vs TP-sliced experts: same bits, time per call",
        "Slowest rank, 8x B200. Outputs and every gradient are bitwise equal to TP1"
        " in both layouts.",
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fwd", type=Path, required=True)
    parser.add_argument("--grad", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    fwd = load(args.fwd)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    accuracy_tp(fwd, args.out_dir / "ws2_tp_accuracy.png")
    latency_tp(fwd, args.out_dir / "ws2_tp_latency.png")
    if args.grad is None:
        return
    grad = load(args.grad)
    autograd = grad["cell"][("strict-grad-vs-autograd", 1)]
    if "skipped" in autograd:
        print(f"no ws2_grad_error.png: that cell was skipped ({autograd['skipped']})")
    else:
        grad_error(grad, args.out_dir / "ws2_grad_error.png")
    latency_ep(fwd, grad, args.out_dir / "ws2_ep_latency.png")


if __name__ == "__main__":
    main()
