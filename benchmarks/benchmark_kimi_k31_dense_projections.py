# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 dense projections: train/rollout consistency, fused-vs-split, accuracy, performance.

RFC #924 work item 09 (``deterministic_dense_projections``).

Arms, all fed the same BF16 inputs for every K3.1 projection shape:

* ``native``: ``F.linear`` with the default cuBLAS heuristics (the NeMo trainer and the SGLang
  rollout both run this; SGLang additionally fuses q/k/v/g, gate/up and q_a+kv_a).
* ``tree``: ``det-gemm-tree-bf16-v1`` (SM90 TMA kernel or scalar kernel, chosen per shape).
* ``nosplitk``: ``det-gemm-nosplitk-bf16`` (cuBLASLt, SM90 + startup contract only).

Part A per shape: decode (one row per call) vs prefill (all rows) for the forward and the input
gradient, fused rollout GEMM vs split trainer GEMMs, relative L2 error against FP64, ablations.
Part B: latency and TFLOP/s against the row count, roofline. Part C: JSON, summary.md and PNGs;
``--plot-only`` redraws them from the JSON without a GPU.

Run from the repo root: ``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_dense_projections.py``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.dense_projections import (
    K31_CHECKPOINT,
    k31_pinned_config,
    kimi_k31_dense_projection_contract,
)

DEV = "cuda"
ROWS = 1024
DECODE_ROWS = 48  # rows recomputed one at a time
M_SWEEP = (1, 16, 128, 1024, 4096)
SLOW_ITERS = 3  # timed samples for scalar-route cells (20 elsewhere); one warm-up call everywhere
COLORS = {"native": "#d1495b", "tree": "#00798c", "nosplitk": "#edae49"}
LABELS = {
    "native": "native cuBLAS (F.linear)",
    "tree": "det-gemm-tree (SM90 / scalar)",
    "nosplitk": "det-gemm-nosplitk (cuBLASLt)",
}


def contract():
    return kimi_k31_dense_projection_contract(k31_pinned_config())


CUBLAS_ENV_KEYS = ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")


def cublas_env() -> dict:
    """The cuBLAS env of this process; the nosplitk contract changes F.linear's heuristics too."""
    return {k: os.environ[k] for k in CUBLAS_ENV_KEYS if k in os.environ}


def nosplitk_ready() -> bool:
    return (
        torch.cuda.get_device_capability()[0] == 9
        and os.getenv("CUBLAS_WORKSPACE_CONFIG", "") == ":16:8"
        and os.getenv("CUBLASLT_WORKSPACE_SIZE", "") == "1"
    )


def arms() -> list[str]:
    return ["native", "tree"] + (["nosplitk"] if nosplitk_ready() else [])


def run(arm, x, w, *, grad=False, dy=None):
    """Forward (and optionally dx) of ``x @ w.T`` under one arm."""
    from rl_engine.ops.gemm.k31_projection import _run

    # Only clone when a gradient is needed, so timed forwards measure the GEMM alone.
    xg = x.clone().requires_grad_() if grad else x
    if arm == "native":
        y = F.linear(xg, w)
    else:
        y = _run(xg, w, arm, allow_scalar=True)
    if not grad:
        return y.detach(), None
    (dx,) = torch.autograd.grad(y, xg, dy)
    return y.detach(), dx


# --------------------------------------------------------------------------- helpers


def _ordered(t):
    b = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(b < 0, -(b & 0x7FFF), b)


def diff_stats(a, b):
    d = (_ordered(a) - _ordered(b)).abs()
    rows = (d.view(-1, a.shape[-1]) > 0).any(-1)
    return {
        "elem_pct": 100.0 * float((d > 0).float().mean()),
        "row_pct": 100.0 * float(rows.float().mean()),
        "max_ulp": int(d.max()) if d.numel() else 0,
    }


def rand(rows, cols, seed, scale=1.0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(rows, cols, device=DEV, generator=gen) * scale).to(torch.bfloat16)


def weight(out_f, in_f, seed):
    return rand(out_f, in_f, seed, in_f**-0.5)


_L2 = None


def _flush():
    global _L2
    if _L2 is None:
        l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or (128 << 20)
        _L2 = torch.empty(2 * l2 // 4, dtype=torch.int32, device=DEV)
    _L2.zero_()


def bench_ms(fn, iters=20, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        _flush()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def copy_bandwidth_gbs(nbytes=1 << 30):
    src = torch.empty(nbytes // 2, dtype=torch.bfloat16, device=DEV)
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        dst.copy_(src)
    e.record()
    torch.cuda.synchronize()
    return 2 * nbytes * 10 / (s.elapsed_time(e) * 1e-3) / 1e9


def read_bandwidth_gbs(nbytes=1 << 30):
    """Read-only bandwidth (a GEMM mostly reads); ``amax`` reads every byte and writes one."""
    src = torch.randn(nbytes // 2, device=DEV).to(torch.bfloat16)
    ms = bench_ms(lambda: torch.amax(src), iters=10)
    return nbytes / (ms * 1e-3) / 1e9


def bf16_roof_tflops(perf) -> float:
    """Compute roof: the calibration GEMM or the best native cell, whichever is higher.

    A single square GEMM does not always reach the clock/tile sweet spot some K3.1 shapes hit,
    so a roof taken from it alone can sit below measured points.
    """
    # Only the native cuBLAS cells: the det-GEMM arms under evaluation never set their own roof.
    best = max((r["native_tflops"] for r in perf["rows"] if "native_tflops" in r), default=0.0)
    return max(perf["bf16_tflops"], best)


def bf16_tflops(n=8192):
    a, b = rand(n, n, 1), rand(n, n, 2)
    ms = bench_ms(lambda: a @ b, iters=10)
    return 2 * n**3 / (ms * 1e-3) / 1e12


# --------------------------------------------------------------------------- part A


def run_consistency(rows):
    from rl_engine.ops.gemm.k31_projection import projection_provenance

    c = contract()
    out = {
        "device": torch.cuda.get_device_name(),
        "rows": rows,
        "arms": arms(),
        "cublas_env": cublas_env(),
        "shapes": {},
    }
    for (out_f, in_f), names in sorted(c.shape_families().items()):
        w = weight(out_f, in_f, out_f + in_f)
        x, dy = rand(rows, in_f, 1), rand(rows, out_f, 2)
        x64 = x[:64].double()
        ref = x64 @ w.double().t()
        entry = {
            "families": list(names),
            "routes": projection_provenance(out_f, in_f, profile="tree")["routes"],
        }
        for arm in arms():
            y, dx = run(arm, x, w, grad=True, dy=dy)
            ys, dxs = [], []
            for i in range(DECODE_ROWS):
                yi, dxi = run(arm, x[i : i + 1], w, grad=True, dy=dy[i : i + 1])
                ys.append(yi)
                dxs.append(dxi)
            y7, _ = run(arm, x[:7], w)
            entry[arm] = {
                "decode_vs_prefill_y": diff_stats(torch.cat(ys), y[:DECODE_ROWS]),
                "decode_vs_prefill_dx": diff_stats(torch.cat(dxs), dx[:DECODE_ROWS]),
                "batch7_vs_prefill_y": diff_stats(y7, y[:7]),
                "rel_l2_vs_fp64": float((y[:64].double() - ref).norm() / ref.norm()),
                "ulp_vs_fp64": diff_stats(y[:64], ref.to(torch.bfloat16)),
            }
        out["shapes"][f"{out_f}x{in_f}"] = entry
        del w, x, dy
        torch.cuda.empty_cache()
    out["fused"] = {}
    for name, fz in sorted(c.fused.items()):
        parts = [c.families[p] for p in fz.parts]
        ws = [weight(*p.shape, 10 + i) for i, p in enumerate(parts)]
        x = rand(rows, fz.in_features, 3)
        wf = torch.cat(ws)
        entry = {"parts": list(fz.parts), "shape": [fz.out_features, fz.in_features]}
        for arm in arms():
            fused, _ = run(arm, x, wf)
            split = torch.cat([run(arm, x, w_)[0] for w_ in ws], dim=-1)
            entry[arm] = diff_stats(fused, split)
        out["fused"][name] = entry
        del ws, wf, x
        torch.cuda.empty_cache()
    out["ablations"] = run_ablations(rows)
    return out


def _decode(arm, x, w):
    return torch.cat([run(arm, x[i : i + 1], w)[0] for i in range(DECODE_ROWS)])


def run_ablations(rows):
    """Each row changes exactly one factor and compares within one backend.

    ``B0`` is the backend baseline (strict tree vs native cuBLAS on the same batch), reported
    once; the ``A`` rows isolate row count, fusion, the tree route and split-K, so the backend
    difference never dominates them.
    """
    import os

    from rl_engine.backends.extension import _C

    x = rand(rows, 7168, 21)
    w = weight(12288, 7168, 22)
    res = {}
    # B0: backend only - tree vs native cuBLAS, same 1024-row batch.
    res["B0_backend_native_vs_tree"] = diff_stats(run("native", x, w)[0], run("tree", x, w)[0])
    # A1: row count only - native decode (1 row/call) vs native prefill.
    res["A1_native_decode_vs_prefill"] = diff_stats(
        _decode("native", x, w), run("native", x, w)[0][:DECODE_ROWS]
    )
    # A2: fusion only - native fused GEMM slice vs native split GEMMs.
    ws = [w, weight(12288, 7168, 23), weight(12288, 7168, 24), weight(12288, 7168, 25)]
    res["A2a_native_fused_qkvg_vs_split"] = diff_stats(
        run("native", x, torch.cat(ws))[0][:, :12288], run("native", x, w)[0]
    )
    qa, kva = weight(1536, 7168, 28), weight(576, 7168, 29)
    fused_qkv_a = run("native", x, torch.cat([qa, kva]))[0]
    res["A2b_native_fused_qkv_a_vs_split_q_a"] = diff_stats(
        fused_qkv_a[:, :1536], run("native", x, qa)[0]
    )
    res["A2c_native_fused_qkv_a_vs_split_kv_a"] = diff_stats(
        fused_qkv_a[:, 1536:], run("native", x, kva)[0]
    )
    # A3: tree route only - b_proj (N = 96, scalar) fused into a 64-aligned GEMM (SM90).
    b, pad = weight(96, 7168, 26), weight(32, 7168, 27)
    split = _C.det_gemm_fwd_rhs_transposed(x, b)
    fused = _C.det_gemm_fwd_rhs_transposed(x, torch.cat([b, pad]))[:, :96]
    res["A3_tree_route_change_b_proj"] = diff_stats(fused, split)
    # A4 (control, expected 0): tree split-K on vs off at decode.
    f = weight(128, 7168, 30)
    prev = os.environ.get("RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT")
    try:
        os.environ["RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT"] = "0"
        serial = _C.det_gemm_fwd_rhs_transposed(x[:1], f)
        os.environ["RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT"] = "4"
        split = _C.det_gemm_fwd_rhs_transposed(x[:1], f)
    finally:  # never leak the override into the perf part
        if prev is None:
            os.environ.pop("RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT", None)
        else:
            os.environ["RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT"] = prev
    res["A4_control_tree_split_k"] = diff_stats(split, serial)
    if nosplitk_ready():
        # A5: the nosplitk GEMM without the NOSPLITK_PAD_OUT padding on kda.b_proj, decode vs
        # prefill. The nosplitk arm *is* torch.mm under the cuBLASLt startup contract; configure
        # that contract here explicitly so the row does not depend on an earlier nosplitk call.
        from rl_engine.backends.cuda.gemm.det_gemm import _configure_cublaslt_nosplitk

        _configure_cublaslt_nosplitk(x)
        plain = torch.cat([torch.mm(x[i : i + 1], b.t()) for i in range(DECODE_ROWS)])
        res["A5_nosplitk_unpadded_b_proj_decode"] = diff_stats(
            plain, torch.mm(x, b.t())[:DECODE_ROWS]
        )
        res["B1_backend_nosplitk_vs_tree"] = diff_stats(
            run("nosplitk", x, w)[0], run("tree", x, w)[0]
        )
    return res


# --------------------------------------------------------------------------- part B


def run_perf(quick):
    from rl_engine.ops.gemm.k31_projection import projection_provenance

    c = contract()
    sweep = (1, 128, 1024) if quick else M_SWEEP
    perf = {
        "copy_gbs": copy_bandwidth_gbs(),
        "read_gbs": read_bandwidth_gbs(),
        "bf16_tflops": bf16_tflops(),
        "device": torch.cuda.get_device_name(),
        "cublas_env": cublas_env(),
        "rows": [],
    }
    for (out_f, in_f), names in sorted(c.shape_families().items()):
        w = weight(out_f, in_f, 1)
        routes = projection_provenance(out_f, in_f, profile="tree")["routes"]
        for m in sweep:
            x = rand(m, in_f, m)
            row = {"shape": f"{out_f}x{in_f}", "family": names[0], "m": m, "routes": routes}
            for arm in arms():
                slow = arm == "tree" and routes["fwd"] == "scalar"
                if slow and m > 128:
                    continue  # the scalar kernel is orders of magnitude slower
                # Scalar-route cells take 0.4-29 ms per call: fewer samples, recorded per cell
                # and marked in the summary, so those cells are not read as the 20-sample ones.
                # (These are the counts the committed perf.json was measured with.)
                iters, warmup = (SLOW_ITERS if slow else 20), 1
                ms = bench_ms(lambda a=arm, x=x, w=w: run(a, x, w), iters=iters, warmup=warmup)
                row[f"{arm}_ms"] = ms
                row[f"{arm}_iters"] = [warmup, iters]
                row[f"{arm}_tflops"] = 2 * m * out_f * in_f / (ms * 1e-3) / 1e12
            perf["rows"].append(row)
        del w
        torch.cuda.empty_cache()
    return perf


# --------------------------------------------------------------------------- part C


def _mark(row, arm):
    return "*" if row.get(f"{arm}_iters", [3, 20])[1] < 20 else ""


def _fmt(s):
    return f"{s['elem_pct']:.2f}% / {s['row_pct']:.1f}% / {s['max_ulp']}"


def write_summary(abl, perf, path):
    dev = (abl or perf or {}).get("device", "")
    lines = [
        f"### Kimi-K3.1 dense projections ({dev})",
        "",
        f"Checkpoint `{K31_CHECKPOINT}`.",
        "Cells: `element mismatch / row mismatch / max ulp` (BF16). Max ulp counts ordered BF16 "
        "steps, so it is large when a value near zero changes sign; read the percentages first.",
        "",
    ]
    for name, res in (("consistency", abl), ("perf", perf)):
        if res is None:
            continue
        env = res.get("cublas_env")
        if env is None:
            note = "cuBLAS env not recorded (run without the nosplitk arm)"
        elif env:
            note = (
                "native F.linear ran under "
                + ", ".join(f"`{k}={v}`" for k, v in env.items())
                + " (the nosplitk contract), not cuBLAS's default heuristics"
            )
        else:
            note = "native F.linear ran with cuBLAS's default configuration"
        lines += [f"{name}: {note}.", ""]
    if abl:
        a = abl["arms"]
        lines += [
            f"Decode (one row per call, {DECODE_ROWS} rows) vs prefill ({abl['rows']} rows), "
            "forward / input gradient:",
            "",
            "| shape (out x in) | families | tree route fwd/dx | "
            + " | ".join(LABELS[x] for x in a)
            + " |",
            "|---|---|---|" + "---|" * len(a),
        ]
        for shape, e in abl["shapes"].items():
            cells = " | ".join(
                f"{_fmt(e[x]['decode_vs_prefill_y'])}<br>{_fmt(e[x]['decode_vs_prefill_dx'])}"
                for x in a
            )
            lines.append(
                f"| {shape} | {', '.join(e['families'])} | {e['routes']['fwd']}/"
                f"{e['routes']['dx']} | {cells} |"
            )
        lines += [
            "",
            "Rollout fused GEMM sliced per part vs the trainer's split GEMMs:",
            "",
            "| fused projection | shape | " + " | ".join(LABELS[x] for x in a) + " |",
            "|---|---|" + "---|" * len(a),
        ]
        for name, e in abl["fused"].items():
            cells = " | ".join(_fmt(e[x]) for x in a)
            lines.append(f"| {name} | {e['shape'][0]}x{e['shape'][1]} | {cells} |")
        lines += [
            "",
            "Relative L2 error vs FP64 (64 rows):",
            "",
            "| shape | " + " | ".join(LABELS[x] for x in a) + " |",
            "|---|" + "---|" * len(a),
        ]
        for shape, e in abl["shapes"].items():
            lines.append(
                f"| {shape} | " + " | ".join(f"{e[x]['rel_l2_vs_fp64']:.2e}" for x in a) + " |"
            )
        lines += [
            "",
            "Ablations (`[12288, 7168]` unless named; B rows: backend baseline; A rows: one "
            "factor, same backend):",
            "",
        ]
        lines += ["| row | result |", "|---|---|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in abl["ablations"].items()]
    if perf:
        lines += [
            "",
            f"Performance (median of CUDA events, cold L2). Copy {perf['copy_gbs']:.0f} GB/s, "
            f"read {perf.get('read_gbs', 0):.0f} GB/s, "
            f"BF16 roof {bf16_roof_tflops(perf):.0f} TFLOP/s (max of an 8192^3 GEMM, "
            f"{perf['bf16_tflops']:.0f}, and the best native cell). ms (TFLOP/s); `-`: scalar "
            "route not timed above 128 rows. Median of 20 samples per cell (warm-up calls and "
            "samples of every cell in `perf.json` `<arm>_iters`); `*`: scalar-route cell with "
            "fewer samples, an order-of-magnitude figure, not comparable to the 20-sample cells.",
            "",
        ]
        a = [x for x in ("native", "tree", "nosplitk") if any(f"{x}_ms" in r for r in perf["rows"])]
        lines += [
            "| shape | M | tree route | " + " | ".join(LABELS[x] for x in a) + " |",
            "|---|---|---|" + "---|" * len(a),
        ]
        for r in perf["rows"]:
            cells = " | ".join(
                f"{r[f'{x}_ms']:.3f} ({r[f'{x}_tflops']:.1f}){_mark(r, x)}"
                if f"{x}_ms" in r
                else "-"
                for x in a
            )
            lines.append(f"| {r['shape']} | {r['m']} | {r['routes']['fwd']} | {cells} |")
    Path(path).write_text("\n".join(lines) + "\n")


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def plot_consistency(abl, path, plt):
    a = abl["arms"]
    shapes = list(abl["shapes"])
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    width = 0.8 / len(a)
    floor = 0.02

    def bars(ax, getter, groups, labels, ylabel, title):
        for k, arm in enumerate(a):
            xs = [j + (k - (len(a) - 1) / 2) * width for j in range(len(groups))]
            st = [getter(g, arm) for g in groups]
            vals = [s["row_pct"] for s in st]
            ax.bar(
                xs, [v if v else floor for v in vals], width, color=COLORS[arm], label=LABELS[arm]
            )
            for x, v in zip(xs, vals, strict=True):
                if not v:
                    ax.text(x, floor * 1.15, "0", ha="center", fontsize=6)
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.7, 300)
        ax.set_xticks(range(len(groups)), labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper right")

    lab = [f"{s}\n{abl['shapes'][s]['families'][0]}" for s in shapes]
    bars(
        axes[0][0],
        lambda s, arm: abl["shapes"][s][arm]["decode_vs_prefill_y"],
        shapes,
        lab,
        "rows differing (%)",
        "(a) forward: decode (1 row/call) vs prefill",
    )
    bars(
        axes[0][1],
        lambda s, arm: abl["shapes"][s][arm]["decode_vs_prefill_dx"],
        shapes,
        lab,
        "rows differing (%)",
        "(b) input gradient: decode vs prefill",
    )
    fused = list(abl["fused"])
    bars(
        axes[1][0],
        lambda f, arm: abl["fused"][f][arm],
        fused,
        fused,
        "rows differing (%)",
        "(c) rollout fused GEMM vs trainer split GEMMs",
    )
    ax = axes[1][1]
    for k, arm in enumerate(a):
        xs = [j + (k - (len(a) - 1) / 2) * width for j in range(len(shapes))]
        ax.bar(
            xs,
            [abl["shapes"][s][arm]["rel_l2_vs_fp64"] for s in shapes],
            width,
            color=COLORS[arm],
            label=LABELS[arm],
        )
    ax.set_yscale("log")
    ax.set_xticks(range(len(shapes)), shapes, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("relative L2 error vs FP64")
    ax.set_title("(d) accuracy", fontsize=10)
    ax.legend(fontsize=7)
    fig.suptitle(
        f"K3.1 dense projections ({abl['device']}, {abl['rows']} rows). "
        "Bars annotated 0 are exactly zero.",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_perf(perf, path, plt):
    shapes = list(dict.fromkeys(r["shape"] for r in perf["rows"]))
    cols = 6
    nrow = -(-len(shapes) // cols)
    fig, axes = plt.subplots(nrow, cols, figsize=(3.2 * cols, 2.8 * nrow), squeeze=False)
    for i, s in enumerate(shapes):
        ax = axes[i // cols][i % cols]
        rows = [r for r in perf["rows"] if r["shape"] == s]
        for arm in ("native", "tree", "nosplitk"):
            pts = [(r["m"], r[f"{arm}_tflops"]) for r in rows if f"{arm}_tflops" in r]
            if pts:
                ms_, tf_ = [p[0] for p in pts], [p[1] for p in pts]
                ax.plot(ms_, tf_, "o-", ms=3, color=COLORS[arm], label=LABELS[arm])
        ax.axhline(bf16_roof_tflops(perf), color="gray", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{s} ({rows[0]['family']}, {rows[0]['routes']['fwd']})", fontsize=7)
        ax.tick_params(labelsize=6)
    for j in range(len(shapes), nrow * cols):
        axes[j // cols][j % cols].axis("off")
    axes[0][0].legend(fontsize=6)
    fig.supxlabel("rows M")
    fig.supylabel("forward TFLOP/s")
    fig.suptitle(
        f"K3.1 dense projections forward throughput ({perf['device']}); dotted: measured dense "
        f"BF16 roof {bf16_roof_tflops(perf):.0f} TFLOP/s",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_roofline(perf, path, plt):
    mem_gbs = max(perf["copy_gbs"], perf.get("read_gbs", 0.0))
    bw = mem_gbs * 1e9
    peak = bf16_roof_tflops(perf) * 1e12
    fig, ax = plt.subplots(figsize=(9, 5.5))
    knee = peak / bw
    ax.plot([0.3, knee, 1e4], [bw * 0.3, peak, peak], "k--", lw=1)
    for r in perf["rows"]:
        out_f, in_f = map(int, r["shape"].split("x"))
        m = r["m"]
        intensity = 2 * m * out_f * in_f / (2 * (m * in_f + out_f * in_f + m * out_f))
        for arm in ("native", "tree", "nosplitk"):
            if f"{arm}_tflops" in r:
                ax.scatter(intensity, r[f"{arm}_tflops"] * 1e12, s=12, color=COLORS[arm], alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte of compulsory traffic)")
    ax.set_ylabel("achieved FLOP/s")
    handles = [
        plt.Line2D([], [], ls="", marker="o", color=COLORS[a], label=LABELS[a])
        for a in ("native", "tree", "nosplitk")
        if any(f"{a}_tflops" in r for r in perf["rows"])
    ]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title(
        f"K3.1 dense projections roofline ({perf['device']})\nroofs: memory {mem_gbs:.0f} GB/s "
        f"(max of copy and read), BF16 {bf16_roof_tflops(perf):.0f} TFLOP/s "
        "(max of calibration GEMM and best native cell)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_all(abl, perf, out):
    plt = _pyplot()
    if plt is None:
        return
    if abl:
        plot_consistency(abl, out / "dense-projections-consistency.png", plt)
    if perf:
        plot_perf(perf, out / "dense-projections-perf.png", plt)
        plot_roofline(perf, out / "dense-projections-roofline.png", plt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-dense-projections")
    ap.add_argument("--rows", type=int, default=ROWS)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-consistency", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if args.plot_only:
        abl_p, perf_p = out / "consistency.json", out / "perf.json"
        abl = json.loads(abl_p.read_text()) if abl_p.exists() else None
        perf = json.loads(perf_p.read_text()) if perf_p.exists() else None
        plot_all(abl, perf, out)
        write_summary(abl, perf, out / "summary.md")
        return
    out.mkdir(parents=True, exist_ok=True)
    abl = perf = None
    if not args.skip_consistency:
        abl = run_consistency(128 if args.quick else args.rows)
        (out / "consistency.json").write_text(json.dumps(abl, separators=(",", ":")) + "\n")
    if not args.skip_perf:
        perf = run_perf(args.quick)
        (out / "perf.json").write_text(json.dumps(perf, separators=(",", ":")) + "\n")
    plot_all(abl, perf, out)
    write_summary(abl, perf, out / "summary.md")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
