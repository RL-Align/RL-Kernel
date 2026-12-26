# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 benchmark & visualization charts for Kimi-K3.1 item 52 (ablation_parallel_batch).

Generates three charts under docs/assets/validation/kimi-k31-ablation-parallel-batch/:
  1. parablation-parity.png   -- Consistency / parity across P0, PC0-PC5, PA1-PA5
  2. parablation-perf.png     -- Kernel latency, effective HBM bandwidth & speedup vs PyTorch
  3. parablation-roofline.png -- NVIDIA H20 (SM90) Roofline diagram (OI vs GFLOP/s)
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_engine.validation.ablation.k31_parallel_batch import (  # noqa: E402
    SCHEDULE_FIXED_TREE,
    det_fixed_order_reduce,
    det_fixed_order_reduce_ref,
    pack_unpack_reorder,
    pack_unpack_reorder_ref,
    parallel_schedule_diff_ref,
    run_parallel_batch_ablation_suite,
)

# NVIDIA H20 96GB (SM90) hardware ceilings
H20_HBM_BW_GBS = 4000.0  # 4.0 TB/s HBM3
H20_FP32_TFLOPS = 44.0  # 44 TFLOP/s FP32 scalar/vector peak


def _bench_us(fn, *, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / float(iters)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    out_dir = Path("docs/assets/validation/kimi-k31-ablation-parallel-batch")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consistency / Parity Suite (FP32 shows all PA1-PA5 drift clearly; BF16 too)
    suite_bf16 = run_parallel_batch_ablation_suite(
        tokens=512, hidden=7168, dtype=torch.bfloat16, device="cuda"
    )
    suite_fp32 = run_parallel_batch_ablation_suite(
        tokens=512, hidden=7168, dtype=torch.float32, device="cuda"
    )

    print(f"=== Item 52 Consistency Suite on {gpu_name} ===")
    for rb, rf in zip(suite_bf16, suite_fp32):
        db = rb.diff
        df = rf.diff
        b_str = (
            f"bits={db.bitwise_mismatch_count}, max_abs={db.max_abs_diff:.3e}" if db else rb.status
        )
        f_str = (
            f"bits={df.bitwise_mismatch_count}, max_abs={df.max_abs_diff:.3e}" if df else rf.status
        )
        print(f"  {rb.row_id:4s} ({rb.expected:10s}): BF16=[{b_str}] | FP32=[{f_str}]")

    # 2. Performance & Roofline Benchmarks at Kimi-K3.1 hidden=7168
    perf_rows: list[dict[str, float | str]] = []

    def _record_bench(
        label: str,
        cuda_fn,
        eager_fn,
        total_bytes: int,
        total_flops: int,
    ) -> None:
        t_cuda = _bench_us(cuda_fn)
        t_eager = _bench_us(eager_fn)
        bw_tbs = (total_bytes / (t_cuda * 1e-6)) / 1e12
        gflops = (total_flops / (t_cuda * 1e-6)) / 1e9
        oi = total_flops / max(total_bytes, 1)
        roof_gflops = min(H20_HBM_BW_GBS * oi, H20_FP32_TFLOPS * 1e3)
        eff_pct = 100.0 * gflops / max(roof_gflops, 1e-9)
        speedup = t_eager / max(t_cuda, 1e-9)
        perf_rows.append(
            {
                "label": label,
                "cuda_us": t_cuda,
                "eager_us": t_eager,
                "speedup": speedup,
                "bw_tbs": bw_tbs,
                "oi": oi,
                "gflops": gflops,
                "eff_pct": eff_pct,
            }
        )
        print(
            f"  {label:28s}: CUDA={t_cuda:7.1f} us | Eager={t_eager:8.1f} us | "
            f"{speedup:6.2f}x | {bw_tbs:.2f} TB/s | OI={oi:.3f} | "
            f"{gflops:.1f} GF/s ({eff_pct:.1f}% roof)"
        )

    print(f"\n=== Item 52 Kernel Benchmarks on {gpu_name} ===")
    for ranks, tokens, tag in [
        (8, 2048, "Reduce TP8 (2048x7168)"),
        (16, 2048, "Reduce EP16 (2048x7168)"),
        (32, 1024, "Reduce EP32 (1024x7168)"),
    ]:
        p = torch.randn((ranks, tokens, 7168), device="cuda", dtype=torch.bfloat16)
        n = tokens * 7168
        # Read R*N*2 + write N*2 bytes; (R-1)*N FP32 adds + R*N unpack/pack (~R*N ops)
        b_cnt = (ranks + 1) * n * 2
        f_cnt = (ranks - 1) * n
        _record_bench(
            tag,
            lambda p=p: det_fixed_order_reduce(p, None, SCHEDULE_FIXED_TREE, use_cuda_kernel=True),
            lambda p=p: det_fixed_order_reduce_ref(p, None, SCHEDULE_FIXED_TREE),
            b_cnt,
            f_cnt,
        )

    # Pack/unpack/reorder benchmark (T=8192, H=7168, BF16)
    src = torch.randn((8192, 7168), device="cuda", dtype=torch.bfloat16)
    rmap = torch.randperm(8192, device="cuda", dtype=torch.int64)
    n_pack = 8192 * 7168
    _record_bench(
        "Pack/Reorder (8192x7168)",
        lambda: pack_unpack_reorder(src, rmap, use_cuda_kernel=True),
        lambda: pack_unpack_reorder_ref(src, rmap),
        2 * n_pack * 2 + 8192 * 8,
        n_pack,  # 1 copy/move op per element for roofline placement
    )

    # Schedule diff clean fast-path (T=8192, H=7168, BF16) -- measure pure GPU kernel time
    from rl_engine import _C as c_ext

    a = torch.randn((8192, 7168), device="cuda", dtype=torch.bfloat16)
    b_clean = a.clone()
    _record_bench(
        "ScheduleDiff Clean (8192x7168)",
        lambda: c_ext.k31_parallel_schedule_diff(a, b_clean),
        lambda: parallel_schedule_diff_ref(a, b_clean),
        2 * n_pack * 2,
        n_pack,  # 1 XOR/compare op per element
    )

    # Schedule diff with drift (T=8192, H=7168, BF16)
    b_drift = a.clone()
    b_drift[:, ::16] = (b_drift[:, ::16].float() + 0.125).to(torch.bfloat16)
    _record_bench(
        "ScheduleDiff Drift (8192x7168)",
        lambda: c_ext.k31_parallel_schedule_diff(a, b_drift),
        lambda: parallel_schedule_diff_ref(a, b_drift),
        2 * n_pack * 2,
        2 * n_pack,
    )

    # ------------------------------------------------------------------
    # Chart 1: Consistency / Parity (parablation-parity.png)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    plot_rows_b = [r for r in suite_bf16 if r.diff is not None]
    plot_rows_f = [r for r in suite_fp32 if r.diff is not None]
    labels = [r.row_id for r in plot_rows_b]
    x = np.arange(len(labels))

    b_bits = [r.diff.bitwise_mismatch_count for r in plot_rows_b]
    f_bits = [r.diff.bitwise_mismatch_count for r in plot_rows_f]
    b_abs = [r.diff.max_abs_diff for r in plot_rows_b]
    f_abs = [r.diff.max_abs_diff for r in plot_rows_f]

    w = 0.38
    ax1.bar(x - w / 2, b_bits, w, label="BF16 mismatch elems", color="#2563EB")
    ax1.bar(x + w / 2, f_bits, w, label="FP32 mismatch elems", color="#EA580C")
    ax1.set_yscale("symlog", linthresh=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Bitwise Mismatched Elements (symlog)")
    ax1.set_title("Bitwise Mismatch Count: P0/PC0-PC5 (0-bit) vs PA1-PA5")
    ax1.axvline(6.5, color="#6B7280", linestyle="--", linewidth=1.1)
    ax1.set_ylim(0, max(max(f_bits), 1e6) * 18.0)
    ax1.text(
        3.0,
        2.5e3,
        "Strict Controls\n(0 bit diff)",
        ha="center",
        color="#15803D",
        fontweight="bold",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ECFDF5", "edgecolor": "#10B981"},
    )
    ax1.text(
        9.0,
        max(f_bits) * 4.5,
        "Diagnostic Probes\n(Schedule Drift)",
        ha="center",
        color="#B91C1C",
        fontweight="bold",
        fontsize=9.0,
    )
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.bar(x - w / 2, b_abs, w, label="BF16 max |diff|", color="#0D9488")
    ax2.bar(x + w / 2, f_abs, w, label="FP32 max |diff|", color="#7C3AED")
    ax2.set_yscale("symlog", linthresh=1e-7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Max Absolute Diff (symlog)")
    ax2.set_title("Numeric Drift Magnitude (PA6 Comparability Gate Rejected)")
    ax2.axvline(6.5, color="#6B7280", linestyle="--", linewidth=1.1)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        f"Kimi-K3.1 Parallel & Batch Schedule Ablation Parity ({gpu_name}, T=512, H=7168)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "parablation-parity.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: Performance (parablation-perf.png)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    k_labels = [str(r["label"]) for r in perf_rows]
    y_pos = np.arange(len(k_labels))
    cuda_us = [float(r["cuda_us"]) for r in perf_rows]
    eager_us = [float(r["eager_us"]) for r in perf_rows]
    bw_tbs = [float(r["bw_tbs"]) for r in perf_rows]
    speedups = [float(r["speedup"]) for r in perf_rows]

    h = 0.36
    ax1.barh(y_pos - h / 2, eager_us, h, label="PyTorch Reference (us)", color="#94A3B8")
    ax1.barh(y_pos + h / 2, cuda_us, h, label="K3.1 CUDA Kernel (us)", color="#2563EB")
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(k_labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Latency (us, log scale -- lower is better)")
    ax1.set_title("CUDA Kernel vs PyTorch Reference Latency")
    for idx, (cu, sp) in enumerate(zip(cuda_us, speedups)):
        ax1.text(
            cu * 1.12,
            idx + h / 2,
            f"{cu:.1f} us ({sp:.1f}x)",
            va="center",
            fontsize=8.5,
            color="#1E3A8A",
            fontweight="bold",
        )
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    colors = ["#059669" if bw >= 2.8 else "#0284C7" for bw in bw_tbs]
    ax2.barh(y_pos, bw_tbs, 0.55, color=colors)
    ax2.axvline(
        4.0, color="#DC2626", linestyle="--", linewidth=1.4, label="H20 HBM3 Peak (4.0 TB/s)"
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(k_labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 5.15)
    ax2.set_xlabel("Achieved Effective Memory Bandwidth (TB/s)")
    ax2.set_title("H20 HBM3 Bandwidth Saturation (% of 4.0 TB/s Roof)")
    for idx, bw in enumerate(bw_tbs):
        ax2.text(
            bw + 0.06,
            idx,
            f"{bw:.2f} TB/s ({100.0 * bw / 4.0:.1f}%)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.3)

    fig.suptitle(
        f"Kimi-K3.1 Item 52 CUDA Kernel Performance on {gpu_name}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "parablation-perf.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 3: NVIDIA H20 SM90 Roofline (parablation-roofline.png)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=160)
    oi_grid = np.logspace(-2, 2.2, 400)
    mem_roof = H20_HBM_BW_GBS * oi_grid  # GFLOP/s = GB/s * (FLOP/B)
    fp32_roof = np.full_like(oi_grid, H20_FP32_TFLOPS * 1e3)
    combined_roof = np.minimum(mem_roof, fp32_roof)
    ridge_oi = (H20_FP32_TFLOPS * 1e3) / H20_HBM_BW_GBS

    ax.loglog(oi_grid, combined_roof, color="#111827", linewidth=2.4, label="H20 SM90 Roofline")
    ax.loglog(
        oi_grid,
        mem_roof,
        color="#DC2626",
        linestyle=":",
        linewidth=1.1,
        alpha=0.7,
        label="HBM3 Bandwidth Ceiling (4.0 TB/s)",
    )
    ax.axhline(
        H20_FP32_TFLOPS * 1e3,
        color="#2563EB",
        linestyle="--",
        linewidth=1.1,
        alpha=0.7,
        label="FP32 Compute Ceiling (44 TFLOP/s)",
    )
    ax.axvline(ridge_oi, color="#6B7280", linestyle="-.", linewidth=1.0, alpha=0.7)
    ax.text(
        ridge_oi * 1.12,
        1.4e4,
        f"Ridge Point\nOI = {ridge_oi:.1f} Ops/B",
        fontsize=8.8,
        color="#374151",
        fontweight="bold",
    )

    palette = ["#2563EB", "#059669", "#7C3AED", "#D97706", "#DC2626", "#0891B2"]
    offsets = [(-155, 42), (48, -42), (-30, 62), (-145, -36), (38, -28), (58, 12)]
    for idx, row in enumerate(perf_rows):
        oi_val = float(row["oi"])
        gf_val = float(row["gflops"])
        eff = float(row["eff_pct"])
        bw = float(row["bw_tbs"])
        lbl = str(row["label"])
        ax.scatter(
            [oi_val],
            [gf_val],
            s=95,
            color=palette[idx % len(palette)],
            edgecolors="#111827",
            linewidths=0.8,
            zorder=5,
        )
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            f"{lbl}\n{bw:.2f} TB/s ({eff:.1f}% roof)",
            xy=(oi_val, gf_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color=palette[idx % len(palette)],
            arrowprops={"arrowstyle": "->", "color": palette[idx % len(palette)], "lw": 0.9},
        )

    ax.set_xlim(0.05, 80.0)
    ax.set_ylim(100.0, 1.0e5)
    ax.set_xlabel("Operational Intensity (Ops / Byte)", fontsize=10.5)
    ax.set_ylabel("Achieved Throughput (GOps / s)", fontsize=10.5)
    ax.set_title(
        f"NVIDIA H20 (SM90) Roofline Analysis -- Kimi-K3.1 Item 52 CUDA Kernels ({gpu_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_dir / "parablation-roofline.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 3 charts under {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
