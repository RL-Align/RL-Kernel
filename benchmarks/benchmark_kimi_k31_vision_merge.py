# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 vision soft-token merge benchmark and consistency report (RFC #924 item 59).

Part A runs the train/rollout alignment rows. Part B times the deterministic row-gather
kernel against the torch goldens (``masked_scatter``, ``index_copy``, cat+index_select) for the
forward and the backward over T and the image fraction. Part C writes PNG plots,
``results.json`` and ``summary.md`` under ``docs/assets/validation/kimi-k31-vision-merge/``.

Run on a CUDA GPU from the repo root::

    PYTHONPATH=. python benchmarks/benchmark_kimi_k31_vision_merge.py [--quick]

The vision features are synthetic (the MoonViT encoder is item 58); the merge cost does not
depend on their values.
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
from rl_engine.backends.extension import _C  # noqa: E402
from rl_engine.ops.multimodal.k31_vision_merge import (  # noqa: E402
    inverse_maps,
    merge_rows_backward_golden,
    merge_rows_golden,
    validate_src_map,
)
from rl_engine.validation.k31_vision.merge_alignment import run_alignment  # noqa: E402

OUT_DIR = "docs/assets/validation/kimi-k31-vision-merge"
H = 7168
DEV = "cuda"
ROW_BYTES = H * 2


def bench_ms(fn, warmup: int = 10, rep: int = 40) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median"))


def build_case(T: int, frac: float, seed: int = 0, run: int = 256):
    """Packed layout: identity on text, images as runs of ``run`` soft tokens."""
    g = torch.Generator().manual_seed(seed)
    n_img = int(T * frac)
    is_img = torch.zeros(T, dtype=torch.bool)
    if n_img:
        n_runs = max(1, n_img // run)
        starts = torch.randperm(max(1, (T - run) // run), generator=g)[:n_runs] * run
        for s in starts.tolist():
            is_img[s : s + run] = True
    F = int(is_img.sum())
    src = torch.arange(T, dtype=torch.int32)
    src[is_img] = T + torch.arange(F, dtype=torch.int32)
    text = torch.randn(T, H, generator=g).to(torch.bfloat16).to(DEV)
    feats = torch.randn(F, H, generator=g).to(torch.bfloat16).to(DEV)
    return text, feats, src.to(DEV), is_img.to(DEV), F


def run_perf(quick: bool):
    Ts = (4096, 16384) if quick else (4096, 16384, 65536)
    fracs = (0.0, 0.25, 0.5, 0.9)
    rows = []
    for T in Ts:
        for frac in fracs:
            text, feats, src, is_img, F = build_case(T, frac)
            mask = is_img[:, None]
            idx = is_img.nonzero().flatten()
            inv_t, inv_f = inverse_maps(src, T, F)
            go = torch.randn(T, H, device=DEV).to(torch.bfloat16)

            def k_fwd():
                return _C.k31_vision_merge_forward(text, feats, src)

            def k_fwd_val():
                validate_src_map(src, T, F)
                return _C.k31_vision_merge_forward(text, feats, src)

            def ms_fwd():
                return text.masked_scatter(mask, feats)

            def ic_fwd():
                o = text.clone()
                o.index_copy_(0, idx, feats)
                return o

            def gold_fwd():
                return merge_rows_golden(text, feats, src)

            def k_bwd():
                return _C.k31_vision_merge_backward(go, inv_t, inv_f)

            def k_bwd_inv():
                a, b = inverse_maps(src, T, F)
                return _C.k31_vision_merge_backward(go, a, b)

            def ms_bwd():
                t = text.clone().requires_grad_(True)
                f = feats.clone().requires_grad_(True)
                t.masked_scatter(mask, f).backward(go)
                return t.grad, f.grad

            def gold_bwd():
                return merge_rows_backward_golden(go, src, T, F)

            # correctness gate before timing
            ref = k_fwd()
            assert torch.equal(ref, ms_fwd()) and torch.equal(ref, ic_fwd())
            assert torch.equal(ref, gold_fwd())
            kb, gb = k_bwd(), gold_bwd()
            assert torch.equal(kb[0], gb[0]) and torch.equal(kb[1], gb[1])
            r = {"T": T, "image_frac": frac, "soft_tokens": F}
            for name, fn in (
                ("kernel_fwd", k_fwd),
                ("kernel_fwd_with_validate", k_fwd_val),
                ("masked_scatter_fwd", ms_fwd),
                ("index_copy_fwd", ic_fwd),
                ("golden_fwd", gold_fwd),
                ("kernel_bwd", k_bwd),
                ("kernel_bwd_with_inverse", k_bwd_inv),
                ("masked_scatter_bwd", ms_bwd),
                ("golden_bwd", gold_bwd),
            ):
                r[name + "_ms"] = bench_ms(fn)
            r["fwd_bytes"] = 2 * T * ROW_BYTES  # read T (text or feature) rows + write T rows
            r["bwd_bytes"] = (
                2 * T + F
            ) * ROW_BYTES  # read T rows; write T text-grad rows + F feature-grad rows
            rows.append(r)
            print(
                f"T={T} frac={frac}: fwd {r['kernel_fwd_ms']:.3f} ms vs masked_scatter "
                f"{r['masked_scatter_fwd_ms']:.3f}; bwd {r['kernel_bwd_ms']:.3f} vs "
                f"{r['masked_scatter_bwd_ms']:.3f}",
                flush=True,
            )
    return rows


def plot_perf(rows, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    Ts = sorted({r["T"] for r in rows})
    cols = plt.get_cmap("tab10")
    for ci, (phase, series) in enumerate(
        (
            (
                "fwd",
                (
                    ("kernel_fwd", "kernel"),
                    ("masked_scatter_fwd", "torch masked_scatter"),
                    ("index_copy_fwd", "torch clone+index_copy"),
                    ("golden_fwd", "torch golden (cat+index_select)"),
                ),
            ),
            (
                "bwd",
                (
                    ("kernel_bwd", "kernel (inverse map given)"),
                    ("kernel_bwd_with_inverse", "kernel + inverse-map build"),
                    ("masked_scatter_bwd", "torch masked_scatter autograd"),
                    ("golden_bwd", "torch golden"),
                ),
            ),
        )
    ):
        ax = axes[0, ci]
        T = Ts[-1]
        sel = sorted((r for r in rows if r["T"] == T), key=lambda r: r["image_frac"])
        for i, (key, lab) in enumerate(series):
            ax.plot(
                [r["image_frac"] for r in sel],
                [r[key + "_ms"] for r in sel],
                "o-",
                color=cols(i),
                label=lab,
            )
        ax.set_title(f"{phase}: time vs image fraction (T={T}, H={H})")
        ax.set_xlabel("image fraction of T")
        ax.set_ylabel("ms")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax = axes[1, ci]
        frac = 0.5
        sel = sorted((r for r in rows if r["image_frac"] == frac), key=lambda r: r["T"])
        for i, (key, lab) in enumerate(series):
            ax.plot(
                [r["T"] for r in sel], [r[key + "_ms"] for r in sel], "o-", color=cols(i), label=lab
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"{phase}: time vs T (image fraction {frac})")
        ax.set_xlabel("T (tokens)")
        ax.set_ylabel("ms")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_consistency(align, path):
    rows = align["rows"]
    checks = sorted({c for r in rows for c in r["checks"]})
    mat = np.full((len(rows), len(checks)), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(checks):
            if c in r["checks"]:
                mat[i, j] = 1.0 if r["checks"][c] else 0.0
    fig, ax = plt.subplots(figsize=(1.4 * len(checks) + 3, 0.6 * len(rows) + 2.5))
    cmap = matplotlib.colors.ListedColormap(["#d62728", "#2ca02c"])
    ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(checks)):
            if not np.isnan(mat[i, j]):
                ax.text(
                    j,
                    i,
                    "ok" if mat[i, j] else "FAIL",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )
    ax.set_xticks(range(len(checks)))
    ax.set_xticklabels(checks, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['id']} {r['label']} ({r['category']})" for r in rows], fontsize=8)
    ax.set_title(
        "Vision merge rows x checks (green: bitwise-equal baseline/controls; for A1-A4 green = "
        "defect detected)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    align = run_alignment(DEV)
    for r in align["rows"]:
        print(r["id"], r["passed"], r["checks"])
    perf = run_perf(args.quick)

    # Roofline: a copy has no FLOPs; one "op" is one 2-byte element moved (convention).
    pts = []
    for r in perf:
        if r["T"] != max(x["T"] for x in perf) or r["image_frac"] not in (0.0, 0.5, 0.9):
            continue
        for ph in ("fwd", "bwd"):
            elems = r[f"{ph}_bytes"] / 2.0
            pts.append(
                RooflinePoint(
                    f"{ph} T={r['T']} img={r['image_frac']}",
                    elems,
                    r[f"{ph}_bytes"],
                    r[f"kernel_{ph}_ms"] * 1e-3,
                )
            )
    plot_roofline(
        pts,
        out / "vision-merge-roofline.png",
        roofs=roofs,
        measured_bw=bw,
        title=f"K3.1 vision merge on {roofs.name} (1 op = one element moved)",
    )
    rrows = roofline_rows(pts, roofs, bw)
    plot_perf(perf, out / "vision-merge-perf.png")
    plot_consistency(align, out / "vision-merge-consistency.png")

    results = {
        "device": torch.cuda.get_device_name(),
        "hidden": H,
        "measured_copy_bw_gbs": bw / 1e9,
        "hbm_peak_gbs": roofs.hbm_bytes_per_s / 1e9,
        "alignment": align,
        "perf": perf,
        "roofline": rrows,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))

    md = [
        "# Kimi-K3.1 vision soft-token merge (RFC #924 item 59)",
        "",
        f"Device: {torch.cuda.get_device_name()}; H={H}, BF16; features are synthetic "
        "(MoonViT encoder = item 58, not implemented). "
        "Contract: docs/contracts/vision_merge_mask.md.",
        "",
        "## Consistency rows",
        "",
        "| row | label | expectation | result | checks |",
        "|---|---|---|---|---|",
    ]
    for r in align["rows"]:
        md.append(
            f"| {r['id']} | {r['label']} | {r['expected']} | {'PASS' if r['passed'] else 'FAIL'} "
            f"| {', '.join(k for k, v in r['checks'].items() if v)} |"
        )
    md += [
        "",
        "## Performance (median ms, byte-equal outputs asserted before timing)",
        "",
        "| T | image frac | soft tokens | kernel fwd | masked_scatter fwd | index_copy fwd | "
        "kernel bwd | kernel bwd + inverse | masked_scatter bwd | fwd speedup vs masked_scatter | "
        "bwd speedup |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in perf:
        md.append(
            f"| {r['T']} | {r['image_frac']} | {r['soft_tokens']} | {r['kernel_fwd_ms']:.3f} "
            f"| {r['masked_scatter_fwd_ms']:.3f} | {r['index_copy_fwd_ms']:.3f} "
            f"| {r['kernel_bwd_ms']:.3f} | {r['kernel_bwd_with_inverse_ms']:.3f} "
            f"| {r['masked_scatter_bwd_ms']:.3f} "
            f"| {r['masked_scatter_fwd_ms'] / r['kernel_fwd_ms']:.2f}x "
            f"| {r['masked_scatter_bwd_ms'] / r['kernel_bwd_ms']:.2f}x |"
        )
    md += [
        "",
        "## Roofline",
        "",
        f"Datasheet HBM {roofs.hbm_bytes_per_s / 1e12:.2f} TB/s; measured device copy "
        f"{bw / 1e12:.2f} TB/s. Traffic model: forward reads T rows and writes T rows "
        "(2 T row-bytes); "
        "backward reads T rows and writes T text-grad rows plus F feature-grad rows "
        "((2 T + F) row-bytes), row = 14336 B. "
        "The kernel is memory bound; 'FLOP' is one element moved.",
        "",
        *roofline_markdown(rrows),
        "",
    ]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
