"""Charts for the Vidu S3 joint attention prior-art survey (RFC #1015 rows 11/12).

Reads the JSON written by ``joint_attention_prior_art.py`` and renders three PNGs:

* ``bi_matrix.png``: per implementation, how many of the surveyed cases pass each
  batch-invariance check bitwise (repeat forward / backward, batch slot, query rows).
* ``latency.png``: median forward and forward+backward time, Pro video at two grids.
* ``accuracy.png``: max abs error of the output and dQ against a float64 reference.

Usage::

    python benchmarks/vidu_s3/plot_joint_attention.py --prior-art prior_art.json --out-dir charts/
"""

from __future__ import annotations

import argparse
import json
import os
import textwrap
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# Reference palette (light surface): ours = categorical slot 1, PyTorch golden = slot 2,
# every other implementation recedes to gray. Status colours only in the verdict matrix.
OURS, GOLDEN, OTHER = "#257de0", "#f47230", "#8c8c8c"
GOOD, CRITICAL, NA_FILL = "#0aac23", "#dc3c3d", "#efefef"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

LABELS = {
    "fa4_joint": "FA4 CuTe, 1-CTA forward (ours)",
    "fa4_default": "FA4 CuTe, default schedule",
    "sdpa_flash": "PyTorch SDPA, flash",
    "sdpa_efficient": "PyTorch SDPA, mem-efficient",
    "sdpa_cudnn": "PyTorch SDPA, cuDNN",
    "te_fused": "Transformer Engine, fused",
    "te_fused_fwd": "Transformer Engine, fused (forward only)",
    "flashinfer_single": "FlashInfer, single prefill",
    "flashinfer_ragged": "FlashInfer, ragged batch",
    "flashinfer_ragged_nosplit": "FlashInfer, ragged, no split-KV",
    "golden_eager": "PyTorch golden (eager fp32)",
    "main_triton_det": "RL-Kernel Triton deterministic (#147)",
}
CHECKS = [
    ("repeat_fwd", "Repeat\nforward"),
    ("repeat_bwd", "Repeat\nbackward"),
    ("batch", "Batch slot\n(B2, B4)"),
    ("rows", "Query rows\n(prefix of Lq)"),
]


def colour(arm: str) -> str:
    return OURS if arm == "fa4_joint" else GOLDEN if arm == "golden_eager" else OTHER


def style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.grid(axis="x", which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_passes(row: dict, key: str) -> bool | None:
    if "error" in row or key not in row:
        return None
    val = row[key]
    return all(val.values()) if isinstance(val, dict) else bool(val)


def cell_text(rows: list[dict], key: str) -> tuple[bool | None, str]:
    """``(passed, text)`` for one arm and check; a case that raised is a case not passed."""
    errors = sum("error" in r for r in rows)
    if rows and errors == len(rows):
        return None, "error"
    verdicts = [v for v in (check_passes(r, key) for r in rows) if v is not None]
    if not verdicts:
        return None, "n/a"
    passed = all(verdicts) and not errors
    text = f"{'✓' if passed else '✗'} {sum(verdicts)}/{len(verdicts) + errors}"
    return passed, text + (f" ({errors} error)" if errors else "")


def arm_order(rows: list[dict], case: str, hw: int) -> list[str]:
    seen = list(dict.fromkeys(r["arm"] for r in rows))
    fwd = {
        r["arm"]: r.get("fwd_ms", float("inf")) for r in rows if r["case"] == case and r["hw"] == hw
    }
    rest = sorted((a for a in seen if a != "fa4_joint"), key=lambda a: fwd.get(a, float("inf")))
    return (["fa4_joint"] if "fa4_joint" in seen else []) + rest


def bitwise_all(rows: list[dict]) -> dict[str, bool]:
    out: dict[str, bool] = defaultdict(lambda: True)
    for r in rows:
        out[r["arm"]] = out[r["arm"]] and bool(r.get("bitwise_all", False))
    return dict(out)


def plot_matrix(rows: list[dict], arms: list[str], meta: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(arms) + 1.9))
    for i, arm in enumerate(arms):
        mine = [r for r in rows if r["arm"] == arm]
        for j, (key, _) in enumerate(CHECKS):
            passed, text = cell_text(mine, key)
            fill = NA_FILL if passed is None else GOOD if passed else CRITICAL
            ink = INK_2 if passed is None else "#ffffff"
            ax.add_patch(Rectangle((j + 0.03, i + 0.06), 0.94, 0.88, color=fill, lw=0))
            ax.text(
                j + 0.5,
                i + 0.5,
                text,
                ha="center",
                va="center",
                color=ink,
                fontsize=9,
                fontweight="bold",
            )
    ax.set_xlim(0, len(CHECKS))
    ax.set_ylim(len(arms), 0)
    ax.set_xticks([j + 0.5 for j in range(len(CHECKS))], [c[1] for c in CHECKS])
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(arms))], [LABELS.get(a, a) for a in arms])
    for lab, arm in zip(ax.get_yticklabels(), arms):
        lab.set_color(INK if arm == "fa4_joint" else INK_2)
        lab.set_fontweight("bold" if arm == "fa4_joint" else "normal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors=INK_2)
    fig.suptitle(
        "Bitwise batch-invariance checks passed, per implementation",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
        fontweight="bold",
    )
    foot = textwrap.fill(f"Cells: cases passing / cases run; error = the arm raised. {meta}", 150)
    fig.text(0.01, 0.005, foot, fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def dot_panels(rows, arms, panels, xlabel, title, meta, path, bi, log=True, unit=1.0) -> None:
    """panels: list of (title, case, hw, metric). One dot per arm; values are divided by unit."""
    have = {r["arm"] for r in rows for p in panels if r.get(p[3]) is not None}
    arms = [a for a in arms if a in have]
    ncols = 2
    nrows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(11, 0.34 * len(arms) * nrows + 1.8), sharey=True, squeeze=False
    )
    for ax, (ptitle, case, hw, metric) in zip(axes.flat, panels):
        style(ax)
        by_arm = {r["arm"]: r for r in rows if r["case"] == case and r["hw"] == hw}
        shape: dict = next(iter(by_arm.values()), {})
        for i, arm in enumerate(arms):
            val = by_arm.get(arm, {}).get(metric)
            if val is not None:
                val = val / unit
            if val is None:
                ax.text(
                    0.01,
                    i,
                    "  n/a",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="left",
                    fontsize=8,
                    color=INK_2,
                )
                continue
            c = colour(arm)
            ax.plot(
                [val],
                [i],
                "o",
                ms=8,
                mec=c,
                mew=2,
                mfc=c if bi.get(arm, False) else "white",
                zorder=3,
            )
            if arm in ("fa4_joint", "golden_eager"):
                ax.annotate(
                    f"{val:.3g}",
                    (val, i),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=INK,
                )
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_xlim(left=0)
        ax.set_title(
            f"{ptitle}, {shape.get('q_len', '?')} × {shape.get('kv_len', '?')}",
            loc="left",
            fontsize=10,
            color=INK,
        )
        ax.set_xlabel(xlabel, fontsize=9, color=INK_2)
        ax.margins(x=0.15)
        if not log:
            ax.set_xlim(left=0)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    axes[0][0].set_yticks(range(len(arms)), [LABELS.get(a, a) for a in arms])
    axes[0][0].set_ylim(len(arms) - 0.5, -0.5)
    for row_axes in axes:
        for lab, arm in zip(row_axes[0].get_yticklabels(), arms):
            lab.set_color(INK if arm == "fa4_joint" else INK_2)
            lab.set_fontweight("bold" if arm == "fa4_joint" else "normal")
    handles = [
        Line2D([], [], ls="", marker="o", ms=8, color=OURS, label="Ours (strict FA4)"),
        Line2D([], [], ls="", marker="o", ms=8, color=GOLDEN, label="PyTorch golden"),
        Line2D([], [], ls="", marker="o", ms=8, color=OTHER, label="Prior art"),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=8,
            mfc="white",
            mec=INK_2,
            mew=2,
            label="Hollow: fails a bitwise check",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        ncol=4,
        frameon=False,
        fontsize=9,
        labelcolor=INK_2,
        bbox_to_anchor=(1.0, 0.995),
    )
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.text(0.01, 0.005, textwrap.fill(meta, 170), fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior-art", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--case", default="pro_video")
    ap.add_argument("--grids", default="48,330")
    args = ap.parse_args()
    data = load(args.prior_art)
    rows = data["results"]
    grids = [int(x) for x in args.grids.split(",")]
    arms = arm_order(rows, args.case, grids[-1])
    bi = bitwise_all(rows)
    vers = ", ".join(f"{k} {v}" for k, v in sorted(data.get("versions", {}).items()) if v)
    cases = sorted({(r["case"], r["hw"]) for r in rows})
    meta = (
        f"{data['device']}, torch {data['torch']}, cuDNN {data.get('torch_cudnn')}, {vers}. "
        f"BF16, 32 heads, head_dim 128, non-causal. {len(cases)} cases."
    )
    os.makedirs(args.out_dir, exist_ok=True)
    plot_matrix(rows, arms, meta, os.path.join(args.out_dir, "bi_matrix.png"))
    name = args.case.replace("_", " ").capitalize()
    lat = [
        (f"{name} hw={hw}, {what}", args.case, hw, key)
        for hw in grids
        for what, key in (("forward", "fwd_ms"), ("fwd+bwd", "fwd_bwd_ms"))
    ]
    dot_panels(
        rows,
        arms,
        lat,
        "median ms (log)",
        "Joint attention latency",
        meta,
        os.path.join(args.out_dir, "latency.png"),
        bi,
    )
    acc = [
        (f"{name} hw={hw}, {what}", args.case, hw, key)
        for hw in grids
        for what, key in (("output", "out_max_abs_err"), ("dQ", "dq_max_abs_err"))
    ]
    dot_panels(
        rows,
        arms,
        acc,
        "max abs error vs float64 (×10⁻⁴)",
        "Joint attention accuracy",
        meta,
        os.path.join(args.out_dir, "accuracy.png"),
        bi,
        log=False,
        unit=1e-4,
    )
    print("wrote", sorted(os.listdir(args.out_dir)))


if __name__ == "__main__":
    main()
