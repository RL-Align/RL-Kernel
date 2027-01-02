# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qualification + benchmark of the strict Vidu S3 QKV / output projection (#1015 item 08).

For every Vidu shape family (M x (N, K)) this measures

* latency of strict ``det_gemm`` vs cuBLAS (``F.linear``) and of the full QKV op (GEMM + head
  split into contiguous q/k/v) vs the eager upstream path (cuBLAS, ``unflatten``, ``unbind``,
  ``contiguous``);
* run-to-run determinism and batch invariance of both (row i computed alone / in a batch of 25 /
  in the full batch, at several positions);
* error vs the FP32 reference.

Writes ``perf.json``, ``summary.md``, ``qkv-perf.png``, ``qkv-consistency.png`` and
``qkv-roofline.png`` into ``--out-dir``. Run it under ``flock /root/autodl-tmp/work/gpu.lock``.
"""

# ruff: noqa: B023
from __future__ import annotations

import argparse
import json
import pathlib

import torch
import torch.nn.functional as F

from benchmarks.common.roofline import (
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.backends.extension import _C
from rl_engine.kernels.ops.cuda.matmul.deepgemm import require_deepgemm
from rl_engine.ops.gemm.vidu_qkv_projection import (
    _split_heads,
    vidu_qkv_backend_report,
    vidu_qkv_projection,
    vidu_qkv_projection_reference,
)

torch.backends.cuda.matmul.allow_tf32 = False
MS = (8, 25, 256, 1024, 3072, 4096, 8192)
# (label, N, K): full QKV, o-proj, Pro TP=4 QKV shard, Pro TP=4 row-parallel proj (K shard)
SHAPES = (
    ("qkv", 12288, 4096),
    ("proj", 4096, 4096),
    ("qkv_tp4", 3072, 4096),
    ("proj_tp4", 4096, 1024),
)
COLORS = {
    "det_gemm": "#009E73",
    "deepgemm": "#56B4E9",
    "cublas": "#0072B2",
    "det_op": "#CC79A7",
    "eager": "#E69F00",
}


def _time(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2] * 1e3  # us, median


def _eager_qkv(x, w, heads, head_dim):
    y = F.linear(x, w).unflatten(-1, (heads, 3, head_dim))
    q, k, v = y.unbind(-2)
    return q.contiguous(), k.contiguous(), v.contiguous()


def _det(x, w):
    return _C.det_gemm_fwd_rhs_transposed(x, w)


def _dg(x, w):
    y = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device="cuda")
    require_deepgemm()[0].bf16_gemm_nt(x, w, y)
    return y


def _rand(*shape, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(torch.bfloat16)


def _consistency(fn, x, w):
    """Determinism and batch invariance of ``fn(x, w)`` (rows of a [M,K] activation)."""
    full = fn(x, w)
    det = all(torch.equal(full, fn(x, w)) for _ in range(2))
    M = x.shape[0]
    bad, tot = 0, 0
    for count in (1, 25, 256):
        if count > M:
            continue
        for start in {0, max(0, M // 2 - count // 2), M - count}:
            part = fn(x[start : start + count].contiguous(), w)
            tot += count
            bad += int((part != full[start : start + count]).any(dim=1).sum())
    return det, bad, tot


def run(args):
    roofs = device_roofs()
    results = []
    for label, N, K in SHAPES:
        w = _rand(N, K, scale=K**-0.5)
        for M in MS:
            x = _rand(M, K)
            row = {"family": label, "M": M, "N": N, "K": K}
            row["det_us"] = _time(lambda: _det(x, w))
            row["dg_us"] = _time(lambda: _dg(x, w))
            row["cublas_us"] = _time(lambda: F.linear(x, w))
            ref = x.float() @ w.float().t()
            for name, fn in (("det", _det), ("dg", _dg), ("cublas", lambda a, b: F.linear(a, b))):
                out = fn(x, w).float()
                row[f"{name}_max_abs_err"] = float((out - ref).abs().max())
                row[f"{name}_rel_l2"] = float((out - ref).norm() / ref.norm())
                det_ok, bad, tot = _consistency(fn, x, w)
                row[f"{name}_deterministic"] = det_ok
                row[f"{name}_variant_rows"] = bad
                row[f"{name}_rows_checked"] = tot
            if label.startswith("qkv"):
                heads = N // 3 // 128
                row["op_us"] = _time(lambda: vidu_qkv_projection(x, w, heads=heads, head_dim=128))
                y = F.linear(x, w)
                row["split_us"] = _time(lambda: _split_heads(y, heads, 128))
                row["eager_us"] = _time(lambda: _eager_qkv(x, w, heads, 128))
            row["flops"] = 2.0 * M * N * K
            row["bytes"] = 2.0 * (M * K + N * K + M * N)
            results.append(row)
            print(row, flush=True)
    return roofs, results

STEP_MS = (25, 256, 3072, 8192)


def _time_step(fn, warmup=5, iters=20):
    return _time(fn, warmup=warmup, iters=iters)


def run_steps():
    """Full forward + backward of the qkv op (+ a dependent loss) vs eager torch autograd."""
    steps = []
    for M in STEP_MS:
        x0 = _rand(M, 4096)
        w0 = _rand(12288, 4096, scale=4096**-0.5)
        g = [_rand(M, 32, 128) for _ in range(3)]

        def strict():
            x = x0.clone().requires_grad_(True)
            w = w0.clone().requires_grad_(True)
            torch.autograd.backward(list(vidu_qkv_projection(x, w)), g)
            return x.grad, w.grad

        def eager():
            x = x0.clone().requires_grad_(True)
            w = w0.clone().requires_grad_(True)
            outs = [t.contiguous() for t in F.linear(x, w).unflatten(-1, (32, 3, 128)).unbind(-2)]
            torch.autograd.backward(outs, g)
            return x.grad, w.grad

        a1, a2 = strict(), strict()
        row = {
            "M": M,
            "strict_fwd_bwd_us": _time_step(strict),
            "eager_fwd_bwd_us": _time_step(eager),
            "strict_deterministic": all(torch.equal(p, q) for p, q in zip(a1, a2, strict=True)),
        }
        row["ratio"] = row["strict_fwd_bwd_us"] / row["eager_fwd_bwd_us"]
        steps.append(row)
        print(row, flush=True)
    return steps



def _plots(results, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = [f for f, _, _ in SHAPES]
    fig, axes = plt.subplots(1, len(fams), figsize=(5 * len(fams), 4.2))
    for ax, fam in zip(axes, fams, strict=True):
        rows = [r for r in results if r["family"] == fam]
        ax.plot(
            [r["M"] for r in rows],
            [r["det_us"] for r in rows],
            "o-",
            color=COLORS["det_gemm"],
            label="strict det_gemm",
        )
        ax.plot(
            [r["M"] for r in rows],
            [r["dg_us"] for r in rows],
            "D-",
            color=COLORS["deepgemm"],
            label="strict DeepGEMM bf16",
        )
        ax.plot(
            [r["M"] for r in rows],
            [r["cublas_us"] for r in rows],
            "s--",
            color=COLORS["cublas"],
            label="cuBLAS",
        )
        if fam.startswith("qkv"):
            ax.plot(
                [r["M"] for r in rows],
                [r["op_us"] for r in rows],
                "^-",
                color=COLORS["det_op"],
                label="strict QKV op (DeepGEMM+split)",
            )
            ax.plot(
                [r["M"] for r in rows],
                [r["eager_us"] for r in rows],
                "v--",
                color=COLORS["eager"],
                label="eager (cuBLAS+unbind+contiguous)",
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"{fam} (N={rows[0]['N']}, K={rows[0]['K']})")
        ax.set_xlabel("tokens M")
        ax.set_ylabel("median latency (us)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "qkv-perf.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = [f"{r['family']}\nM={r['M']}" for r in results]
    xs = range(len(results))
    ax.bar(
        [i - 0.3 for i in xs],
        [r["dg_variant_rows"] / max(r["dg_rows_checked"], 1) * 100 for r in results],
        0.3,
        color=COLORS["deepgemm"],
        label="strict DeepGEMM",
    )
    ax.bar(
        [i - 0.0 for i in xs],
        [r["det_variant_rows"] / max(r["det_rows_checked"], 1) * 100 for r in results],
        0.3,
        color=COLORS["det_gemm"],
        label="strict det_gemm",
    )
    ax.bar(
        [i + 0.3 for i in xs],
        [r["cublas_variant_rows"] / max(r["cublas_rows_checked"], 1) * 100 for r in results],
        0.3,
        color=COLORS["cublas"],
        label="cuBLAS",
    )
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=90, fontsize=5)
    ax.set_ylabel("% rows differing when recomputed in a smaller batch")
    ax.set_title("Batch invariance: rows (1/25/256-row batches, 3 positions) vs the full batch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "qkv-consistency.png", dpi=130)
    plt.close(fig)


def _plot_steps(steps, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    xs = range(len(steps))
    ax.bar([i - 0.2 for i in xs], [s["strict_fwd_bwd_us"] for s in steps], 0.4,
           color=COLORS["deepgemm"], label="strict op (DeepGEMM fwd/dX/dW + split)")
    ax.bar([i + 0.2 for i in xs], [s["eager_fwd_bwd_us"] for s in steps], 0.4,
           color=COLORS["eager"], label="eager torch autograd (cuBLAS)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"M={s['M']}" for s in steps])
    ax.set_yscale("log")
    ax.set_ylabel("median fwd+bwd latency (us)")
    ax.set_title("QKV projection step, N=12288, K=4096")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "qkv-step.png", dpi=130)
    plt.close(fig)


def _summary(roofs, results, bw, out_dir, steps):
    pts = []
    for r in results:
        if r["M"] in (25, 3072, 8192) and r["family"] in ("qkv", "proj"):
            for nm in ("det", "dg", "cublas"):
                pts.append(
                    RooflinePoint(
                        f"{nm} {r['family']} M={r['M']}",
                        r["flops"],
                        r["bytes"],
                        r[f"{nm}_us"] * 1e-6,
                        compute_roof="BF16 tensor",
                    )
                )
    plot_roofline(
        pts,
        out_dir / "qkv-roofline.png",
        roofs=roofs,
        measured_bw=bw,
        title="Vidu S3 QKV/proj GEMM roofline (H20, bf16)",
    )
    prov = vidu_qkv_backend_report()
    lines = [
        "# Vidu S3 QKV projection: strict DeepGEMM bf16 / det_gemm vs cuBLAS",
        "",
        f"Device: {roofs.name}. Times are medians (us). Strict backend provenance: {prov}. "
        "`viol` = checked rows (1/25/256-row batches at 3 positions) whose bits changed vs the full batch.",  # noqa: E501
        "",
        "| family | M | N | K | DeepGEMM us | det_gemm us | cuBLAS us | DG/cuBLAS | DG viol | det viol | cuBLAS viol | DG rel L2 | cuBLAS rel L2 |",  # noqa: E501
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['family']} | {r['M']} | {r['N']} | {r['K']} | {r['dg_us']:.1f} | {r['det_us']:.1f} "  # noqa: E501
            f"| {r['cublas_us']:.1f} | {r['dg_us'] / r['cublas_us']:.2f}x "
            f"| {r['dg_variant_rows']}/{r['dg_rows_checked']} | {r['det_variant_rows']}/{r['det_rows_checked']} "  # noqa: E501
            f"| {r['cublas_variant_rows']}/{r['cublas_rows_checked']} "
            f"| {r['dg_rel_l2']:.2e} | {r['cublas_rel_l2']:.2e} |"
        )
    lines += [
        "",
        "## QKV op (GEMM + split into contiguous q/k/v) vs eager upstream path",
        "",
        "| family | M | strict op us | of which split copy us | eager us | op/eager |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        if "op_us" in r:
            lines.append(
                f"| {r['family']} | {r['M']} | {r['op_us']:.1f} | {r['split_us']:.1f} | {r['eager_us']:.1f} | {r['op_us'] / r['eager_us']:.2f}x |"  # noqa: E501
            )
    lines += ["", "## Full fwd+bwd step (qkv) vs eager torch autograd", "",
              "| M | strict us | eager us | strict/eager | strict deterministic |", "|---|---|---|---|---|"]
    for s in steps:
        lines.append(f"| {s['M']} | {s['strict_fwd_bwd_us']:.1f} | {s['eager_fwd_bwd_us']:.1f} "
                     f"| {s['ratio']:.2f}x | {s['strict_deterministic']} |")
    lines += [
        "",
        "## Roofline (BF16 tensor roof)",
        "",
        *roofline_markdown(roofline_rows(pts, roofs, bw)),
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="docs/assets/validation/vidu-s3-qkv-projection")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    roofs, results = run(args)
    steps = run_steps()
    bw = measured_copy_bandwidth()
    (out_dir / "perf.json").write_text(
        json.dumps(
            {
                "device": roofs.name,
                "torch": torch.__version__,
                "measured_copy_bw": bw,
                "provenance": vidu_qkv_backend_report(),
                "results": results,
                "step_fwd_bwd": steps,
            },
            indent=1,
        )
    )
    _plots(results, out_dir)
    _plot_steps(steps, out_dir)
    _summary(roofs, results, bw, out_dir, steps)
    # reference sanity so a broken op cannot silently produce charts
    x, w = _rand(25, 4096), _rand(12288, 4096, scale=4096**-0.5)
    got = vidu_qkv_projection(x, w)
    ref = vidu_qkv_projection_reference(x, w)
    for g, r in zip(got, ref, strict=True):
        assert (g.float() - r).abs().max() < 0.2


if __name__ == "__main__":
    main()
