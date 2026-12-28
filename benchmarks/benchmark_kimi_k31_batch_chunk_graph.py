# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 batch / chunk / CUDA-graph regression matrix + comparator benchmark (RFC #924 item 30).

Part A runs the full (op x V1..V8) regression matrix plus negative controls and informational cells
from ``rl_engine.validation.k31_regression.batch_chunk_graph``.
Part B benchmarks ``bitwise_row_diff`` (``impl="cuda"`` vs ``impl="torch"`` golden, plus
``torch.equal`` as a non-localizing reference) across dtypes, shapes and identical/divergent
inputs, and computes H20 roofline points.
Part C writes JSON artifacts, ``summary.md`` and PNG plots unde
``docs/assets/validation/kimi-k31-batch-chunk-graph/``.

Run on an SM90 GPU from the repo root::

    PYTHONPATH=. python benchmarks/benchmark_kimi_k31_batch_chunk_graph.py [--quick]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton.testing  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.ops.validation.bitwise_row_diff import bitwise_row_diff  # noqa: E402
from rl_engine.validation.k31_regression.batch_chunk_graph import OP_NAMES, run_matrix  # noqa: E402
from rl_engine.validation.k31_regression.core import VARIANT_TITLES, VARIANTS  # noqa: E402

DEV = "cuda"
OUT_DIR = "docs/assets/validation/kimi-k31-batch-chunk-graph"


def bench_ms(fn) -> float:
    return float(triton.testing.do_bench(fn, warmup=10, rep=40, return_mode="median"))


# --------------------------------------------------------------------------- Part A: matrix


def run_part_a(quick: bool) -> dict:
    size = "small" if quick else "k31"
    report = run_matrix(size=size, controls=True, impl="cuda")
    data = report.to_dict()
    n_bw = sum(1 for c in data["strict_cells"] if c["status"] == "bitwise")
    n_na = sum(1 for c in data["strict_cells"] if c["status"] == "n/a")
    n_bad = sum(1 for c in data["strict_cells"] if not c["ok"])
    n_ctrl_ok = sum(1 for c in data["negative_controls"] if c["ok"])
    print(
        f"[matrix] size={size}: strict bitwise={n_bw}, n/a={n_na}, failed={n_bad}; "
        f"controls detected={n_ctrl_ok}/{len(data['negative_controls'])}",
        flush=True,
    )
    return data


def plot_matrix(matrix: dict, path: Path) -> None:
    fig = plt.figure(figsize=(15, 11.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.34, top=0.92)

    # Panel 1: op x variant grid
    ax = fig.add_subplot(gs[0])
    by_op: dict[str, dict[str, dict]] = {}
    for c in matrix["strict_cells"]:
        by_op.setdefault(c["op"], {})[c["variant"]] = c
    ops = [op for op in OP_NAMES if op in by_op]
    nrows, ncols = len(ops), len(VARIANTS)
    code_map = {"bitwise": 0, "n/a": 1, "drift": 2, "error": 3}
    colors = {0: "#cfe8e8", 1: "#eceef0", 2: "#f5c2c2", 3: "#e58c8c"}
    ax.set_xlim(0, ncols)
    ax.set_ylim(0, nrows)
    ax.invert_yaxis()
    for i, op in enumerate(ops):
        for j, v in enumerate(VARIANTS):
            c = by_op[op][v]
            st = c["status"]
            rect = plt.Rectangle(
                (j, i), 1, 1, facecolor=colors[code_map[st]], edgecolor="#ffffff", linewidth=1.8
            )
            ax.add_patch(rect)
            if st == "bitwise":
                els = c["n_elements"]
                el_s = f"{els / 1e6:.1f}M" if els >= 1e6 else f"{els / 1e3:.0f}K"
                label = f"bitwise 0\n({el_s} el)"
                fg = "#0b4f54"
            elif st == "n/a":
                label = "n/a"
                fg = "#666b70"
            elif st == "drift":
                label = f"DRIFT\n{c['n_diff']} el"
                fg = "#8f1d1d"
            else:
                label = "ERROR"
                fg = "#700000"
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=8, color=fg)
    ax.set_xticks(np.arange(ncols) + 0.5)
    ax.set_xticklabels([f"{v.split('_')[0]}\n{VARIANT_TITLES[v]}" for v in VARIANTS], fontsize=8.5)
    ax.set_yticks(np.arange(nrows) + 0.5)
    ax.set_yticklabels(ops, fontsize=9)
    ax.tick_params(length=0)
    ax.set_title(
        f"Strict op × variant regression matrix ({matrix['size']} size; "
        f"all strict cells bitwise: {matrix['all_strict_cells_bitwise']})",
        fontsize=10.5,
        pad=10,
    )

    # Panel 2: negative controls (must detect)
    ax2 = fig.add_subplot(gs[1])
    ctrls = matrix["negative_controls"]
    labels = [f"{c['op']}\n({c['variant'].split('_')[0]})" for c in ctrls]
    fracs = [100.0 * c["n_diff"] / max(c["n_elements"], 1) for c in ctrls]
    xs = np.arange(len(ctrls))
    bars = ax2.bar(
        xs,
        [max(f, 1e-4) for f in fracs],
        color=["#d1495b" if c["ok"] else "#999999" for c in ctrls],
        width=0.62,
    )
    ax2.set_yscale("log")
    ax2.set_ylim(1e-4, 4e3)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("bit-differing elements (%)")
    ax2.set_title(
        "Negative controls (known non-strict ops; every control must be flagged as divergent)",
        fontsize=10.5,
    )
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    for bar, c, f in zip(bars, ctrls, fracs, strict=True):
        fd = c["first_divergence"]
        fd_s = f"1st ({fd['row']},{fd['col']})" if fd else "none"
        tag = f"{f:.3g}%\n{c['n_diff']:,} el\n{fd_s}"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15,
            tag,
            ha="center",
            va="bottom",
            fontsize=7.3,
        )

    fig.suptitle(
        f"Kimi-K3.1 batch / chunk / CUDA-graph regression (RFC #924 item 30), {matrix['device']}",
        fontsize=11.5,
        y=0.97,
    )
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Part B: perf


def _make_pair(rows: int, cols: int, dtype: torch.dtype, diff_frac: float):
    g = torch.Generator(device=DEV).manual_seed(17)
    if dtype.is_floating_point:
        a = torch.randn(rows, cols, generator=g, device=DEV).to(dtype)
    else:
        a = torch.randint(-100000, 100000, (rows, cols), generator=g, device=DEV, dtype=dtype)
    b = a.clone()
    if diff_frac > 0:
        stride = max(1, int(round(1.0 / diff_frac)))
        if dtype.is_floating_point:
            w = torch.int32 if dtype.itemsize == 4 else torch.int16
            flat = b.view(-1).view(w)
            flat[::stride] = flat[::stride] ^ 1
        else:
            b.view(-1)[::stride] += 1
    return a, b


def run_part_b(quick: bool) -> tuple[dict, list[RooflinePoint]]:
    shapes = (
        [
            ("64x1024", 64, 1024, torch.float32),
            ("4096x7168", 4096, 7168, torch.bfloat16),
            ("4096x7168", 4096, 7168, torch.float32),
            ("16384x7168", 16384, 7168, torch.bfloat16),
        ]
        if quick
        else [
            ("64x1024", 64, 1024, torch.float32),
            ("1024x7168", 1024, 7168, torch.bfloat16),
            ("4096x7168", 4096, 7168, torch.bfloat16),
            ("4096x7168", 4096, 7168, torch.float32),
            ("16384x7168", 16384, 7168, torch.bfloat16),
            ("16384x7168", 16384, 7168, torch.float32),
            ("1024x65536", 1024, 65536, torch.float32),
            ("16x16777216", 16, 1 << 24, torch.float32),
            ("16384x2048", 16384, 2048, torch.int32),
        ]
    )
    rows_out = []
    roof_pts: list[RooflinePoint] = []
    for name, r, c, dt in shapes:
        dt_name = str(dt).split(".")[-1]
        for mode, frac in (("identical", 0.0), ("diff_0.1pct", 0.001)):
            a, b = _make_pair(r, c, dt, frac)
            numel = r * c
            nbytes = 2 * numel * dt.itemsize + 3 * r * 8 + 24
            t_cuda = bench_ms(lambda a=a, b=b: bitwise_row_diff(a, b, impl="cuda"))
            t_eq = bench_ms(lambda a=a, b=b: torch.equal(a, b))
            # Skip torch golden on 1 GiB (4B-element int64 temp exceeds HBM easily)
            if numel <= 128_000_000:
                t_gold = bench_ms(lambda a=a, b=b: bitwise_row_diff(a, b, impl="torch"))
            else:
                t_gold = None
            bw_cuda = nbytes / (t_cuda / 1e3) / 1e9
            bw_eq = (2 * numel * dt.itemsize) / (t_eq / 1e3) / 1e9
            row = {
                "shape": name,
                "rows": r,
                "cols": c,
                "dtype": dt_name,
                "mode": mode,
                "bytes": nbytes,
                "cuda_ms": t_cuda,
                "golden_ms": t_gold,
                "torch_equal_ms": t_eq,
                "speedup_vs_golden": (t_gold / t_cuda) if t_gold is not None else None,
                "cuda_gb_s": bw_cuda,
                "torch_equal_gb_s": bw_eq,
            }
            rows_out.append(row)
            # Representative roofline points: memory-bound XOR + ULP scan
            if (name, dt_name) in (
                ("4096x7168", "bfloat16"),
                ("16384x7168", "bfloat16"),
                ("16384x7168", "float32"),
                ("1024x65536", "float32"),
                ("16x16777216", "float32"),
            ):
                ops_per_el = 2.0 if mode == "identical" else 4.0
                roof_pts.append(
                    RooflinePoint(
                        label=f"diff {name} {dt_name} ({'eq' if mode == 'identical' else 'diff'})",
                        flops=ops_per_el * numel,
                        bytes=float(nbytes),
                        seconds=t_cuda / 1e3,
                        compute_roof="FP32 (CUDA cores)",
                    )
                )
            if (name, dt_name, mode) == ("16384x7168", "float32", "identical") and t_gold:
                roof_pts.append(
                    RooflinePoint(
                        label="torch golden 16384x7168 fp32",
                        flops=2.0 * numel,
                        bytes=float(nbytes),
                        seconds=t_gold / 1e3,
                        compute_roof="FP32 (CUDA cores)",
                    )
                )
            del a, b
        torch.cuda.empty_cache()
    print(f"[perf] measured {len(rows_out)} comparator cases", flush=True)
    return {"device": torch.cuda.get_device_name(), "cases": rows_out}, roof_pts


def plot_perf(perf: dict, measured_bw_gb_s: float, datasheet_bw_gb_s: float, path: Path) -> None:
    ident = [r for r in perf["cases"] if r["mode"] == "identical"]
    diff = [r for r in perf["cases"] if r["mode"] != "identical"]
    labels = [f"{r['shape']}\n{r['dtype']}" for r in ident]
    xs = np.arange(len(ident))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4))
    ax1.bar(
        xs - w,
        [r["cuda_ms"] for r in ident],
        w,
        label="bitwise_row_diff CUDA (eq)",
        color="#00798c",
    )
    ax1.bar(
        xs,
        [r["cuda_ms"] for r in diff],
        w,
        label="bitwise_row_diff CUDA (0.1% diff)",
        color="#30638e",
    )
    ax1.bar(
        xs + w,
        [r["golden_ms"] or 0.0 for r in ident],
        w,
        label="PyTorch golden (OOM skipped if 0)",
        color="#d1495b",
        alpha=0.8,
    )
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax1.set_ylabel("median latency (ms)")
    ax1.set_title("bitwise_row_diff latency: CUDA kernel vs PyTorch golden")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(fontsize=8)

    ax2.bar(
        xs - w, [r["cuda_gb_s"] / 1e3 for r in ident], w, label="CUDA (identical)", color="#00798c"
    )
    ax2.bar(xs, [r["cuda_gb_s"] / 1e3 for r in diff], w, label="CUDA (0.1% diff)", color="#30638e")
    ax2.bar(
        xs + w,
        [r["torch_equal_gb_s"] / 1e3 for r in ident],
        w,
        label="torch.equal (bool only)",
        color="#edae49",
    )
    ax2.axhline(
        datasheet_bw_gb_s / 1e3,
        color="#222222",
        linestyle="--",
        linewidth=1.1,
        label=f"HBM datasheet ({datasheet_bw_gb_s / 1e3:.2f} TB/s)",
    )
    ax2.axhline(
        measured_bw_gb_s / 1e3,
        color="#555555",
        linestyle=":",
        linewidth=1.2,
        label=f"measured copy ({measured_bw_gb_s / 1e3:.2f} TB/s)",
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax2.set_ylabel("achieved HBM bandwidth (TB/s)")
    ax2.set_title("Achieved memory bandwidth (compulsory read + write)")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(fontsize=7.5, loc="upper left")

    fig.suptitle(
        f"bitwise_row_diff (bitwise-row-diff-v1) performance on {perf['device']}",
        fontsize=11.5,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Part C: summary


def write_summary(
    out_dir: Path, matrix: dict, perf: dict, roof_rows: list[dict], measured_bw: float
) -> None:
    lines = [
        f"### Kimi-K3.1 batch / chunk / CUDA-graph regression "
        f"(RFC #924 item 30, {matrix['device']})",
        "",
        f"Size: `{matrix['size']}`. "
        f"All strict cells bitwise: **{matrix['all_strict_cells_bitwise']}**. "
        f"All negative controls detected: **{matrix['all_controls_detected']}**.",
        "",
        "#### Strict matrix (op × V1..V8)",
        "",
        "| op | " + " | ".join(v.split("_")[0] for v in VARIANTS) + " |",
        "|---" * (len(VARIANTS) + 1) + "|",
    ]
    by_op: dict[str, dict[str, dict]] = {}
    for c in matrix["strict_cells"]:
        by_op.setdefault(c["op"], {})[c["variant"]] = c
    for op in OP_NAMES:
        if op not in by_op:
            continue
        cells = []
        for v in VARIANTS:
            c = by_op[op][v]
            st = c["status"]
            cells.append(
                "bitwise 0"
                if st == "bitwise"
                else ("n/a" if st == "n/a" else f"{st}({c['n_diff']})")
            )
        lines.append(f"| `{op}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "#### Negative controls (must diverge)",
        "",
        "| control | variant | status | differing elements | fraction "
        "| max_ulp | max_abs | first divergence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in matrix["negative_controls"]:
        frac = c["n_diff"] / max(c["n_elements"], 1)
        fd = c["first_divergence"]
        fd_s = f"{fd['tensor']} ({fd['row']}, {fd['col']})" if fd else "-"
        ulp_s = "NaN" if c["max_ulp_is_nan_sentinel"] else str(c["max_ulp"])
        lines.append(
            f"| {c['op']} | `{c['variant']}` | {c['status']} "
            f"| {c['n_diff']:,} / {c['n_elements']:,} "
            f"| {frac:.3e} | {ulp_s} | {c['max_abs']:.3g} | {fd_s} |"
        )

    lines += [
        "",
        "#### Informational cells (not claimed)",
        "",
        "| cell | variant | status | differing elements | fraction | max_abs | note |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in matrix["informational"]:
        frac = c["n_diff"] / max(c["n_elements"], 1)
        lines.append(
            f"| {c['op']} | `{c['variant']}` | {c['status']} "
            f"| {c['n_diff']:,} / {c['n_elements']:,} "
            f"| {frac:.3e} | {c['max_abs']:.3g} | {c['note']} |"
        )

    lines += [
        "",
        "#### `bitwise_row_diff` CUDA vs PyTorch golden vs `torch.equal` (ms)",
        "",
        "| shape | dtype | mode | CUDA (ms) | golden (ms) | speedup "
        "| `torch.equal` (ms) | CUDA TB/s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in perf["cases"]:
        g_s = f"{r['golden_ms']:.3f}" if r["golden_ms"] is not None else "OOM/skip"
        sp_s = f"{r['speedup_vs_golden']:.1f}×" if r["speedup_vs_golden"] is not None else "-"
        lines.append(
            f"| `{r['shape']}` | `{r['dtype']}` | {r['mode']} | {r['cuda_ms']:.4f} "
            f"| {g_s} | {sp_s} | {r['torch_equal_ms']:.4f} | {r['cuda_gb_s'] / 1e3:.2f} |"
        )

    lines += [
        "",
        f"#### Roofline (measured copy bandwidth: {measured_bw / 1e12:.2f} TB/s)",
        "",
        *roofline_markdown(roof_rows),
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix = run_part_a(args.quick)
    (out_dir / "matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    plot_matrix(matrix, out_dir / "bcg-matrix.png")

    perf, roof_pts = run_part_b(args.quick)
    (out_dir / "perf.json").write_text(json.dumps(perf, indent=2), encoding="utf-8")

    roofs = device_roofs()
    measured_bw = measured_copy_bandwidth()
    r_rows = roofline_rows(roof_pts, roofs, measured_bw)
    (out_dir / "roofline.json").write_text(
        json.dumps(
            {
                "device": roofs.name,
                "datasheet_hbm_tb_s": roofs.hbm_bytes_per_s / 1e12,
                "measured_copy_tb_s": measured_bw / 1e12,
                "points": r_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_perf(perf, measured_bw / 1e9, roofs.hbm_bytes_per_s / 1e9, out_dir / "bcg-perf.png")
    plot_roofline(
        roof_pts,
        out_dir / "bcg-roofline.png",
        roofs=roofs,
        measured_bw=measured_bw,
        title=f"bitwise_row_diff roofline ({roofs.name})",
        compute_roofs=("FP32 (CUDA cores)",),
    )
    write_summary(out_dir, matrix, perf, r_rows, measured_bw)
    print(f"[done] assets written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
