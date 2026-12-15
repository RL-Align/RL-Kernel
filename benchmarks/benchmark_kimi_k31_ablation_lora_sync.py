# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 validation & chart generator for K3.1 LoRA sync ablation (RFC #924 item 50)."""

from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_engine.validation.ablation.k31_lora_sync import (  # noqa: E402
    LoRASliceIntegrityError,
    delta_diff_stats,
    golden_pack_expert_slice,
    pack_expert_slice,
    run_lora_sync_ablation_matrix,
    unpack_verify_expert_slice,
)


def _bench_us(fn, *, warmup: int = 20, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1e3)
    return float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--charts-dir",
        type=pathlib.Path,
        default=pathlib.Path("docs/assets/validation/kimi-k31-ablation-lora-sync"),
    )
    args = parser.parse_args()
    args.charts_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    if "H20" not in gpu_name.split():
        raise RuntimeError("This benchmark uses H20-specific hardware ceilings")
    print(f"Running K3.1 LoRA sync ablation validation on {gpu_name}")

    # 1. Parity verification
    for shape in [(256, 256, 16), (3584, 3072, 16), (19, 13, 4)]:
        d_in, d_out, rank = shape
        a = torch.randn((8, rank, d_in), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((8, d_out, rank), device="cuda", dtype=torch.bfloat16)
        eids = torch.tensor([7, 1, 4, 0], dtype=torch.int32, device="cuda")
        pc, dc = pack_expert_slice(a, b, eids, seed=50)
        pg, dg = golden_pack_expert_slice(a, b, eids, seed=50)
        if not torch.equal(pc.cpu().view(torch.int16), pg.view(torch.int16)) or not torch.equal(
            dc.cpu(), dg
        ):
            raise RuntimeError("Pack/digest mismatch")
        restored_a, restored_b = torch.zeros_like(a), torch.zeros_like(b)
        unpack_verify_expert_slice(pc, dc, eids, restored_a, restored_b, seed=50)
        if not torch.equal(restored_a[eids], a[eids]) or not torch.equal(restored_b[eids], b[eids]):
            raise RuntimeError("Unpack mismatch")
        pc.view(torch.int16)[0, 0] ^= 1
        try:
            unpack_verify_expert_slice(pc, dc, eids, restored_a, restored_b, seed=50)
        except LoRASliceIntegrityError:
            pass
        else:
            raise RuntimeError("Single-bit corruption went undetected")

    # 2. Full 896-expert pre/post-update ablation matrix
    arms = run_lora_sync_ablation_matrix(
        num_tokens=32,
        num_experts=896,
        top_k=16,
        d_in=256,
        d_out=256,
        rank=16,
        chunk_size=128,
        num_updates=3,
    )
    strict = [arm for arm in arms if arm.arm_name.endswith("_same_version_strict")]
    if len(strict) != 4 or any(arm.bit_mismatches for arm in strict):
        raise RuntimeError("Strict pre/post-update parity failed")
    expected = {
        "post_update_stale_lag1": "sync_lag",
        "post_update_partial_expert_slice": "partial_slice_lag",
        "post_update_corrupted_slice": "slice_corruption",
        "post_update_kernel_mismatch_only": "kernel_mismatch",
        "post_update_combined_lag_and_kernel": "combined_lag_and_kernel",
    }
    causes = {arm.arm_name: arm.root_cause for arm in arms}
    if any(causes.get(name) != cause for name, cause in expected.items()):
        raise RuntimeError("Incorrect lag/kernel attribution")
    for arm in arms:
        print(
            f"[{arm.arm_name}] cause={arm.root_cause} bits={arm.bit_mismatches} "
            f"max={arm.max_abs_diff:.5f} lag={arm.lag_component_max_abs_diff:.5f} "
            f"kern={arm.kernel_component_max_abs_diff:.5f}"
        )

    # 3. H20 performance benchmarks at original K3.1 896-expert dimensions (R=16, 3584 <-> 3072)
    e_total, rank, d_in, d_out = 896, 16, 3584, 3072
    src_a = torch.randn((e_total, rank, d_in), device="cuda", dtype=torch.bfloat16)
    src_b = torch.randn((e_total, d_out, rank), device="cuda", dtype=torch.bfloat16)
    dst_a = torch.empty_like(src_a)
    dst_b = torch.empty_like(src_b)

    # Prime GPU clocks
    e_prime = torch.arange(128, dtype=torch.int32, device="cuda")
    for _ in range(25):
        p_tmp, d_tmp = pack_expert_slice(src_a, src_b, e_prime, seed=1)
        unpack_verify_expert_slice(p_tmp, d_tmp, e_prime, dst_a, dst_b, seed=1, fail_closed=False)
    torch.cuda.synchronize()
    del p_tmp, d_tmp

    slice_sizes = [64, 112, 224, 448, 896]
    pack_us, unpack_us, eager_pack_us = [], [], []
    pack_tbps, unpack_tbps = [], []
    bytes_per_expert = rank * (d_in + d_out) * 2  # read + write = 2x this

    for m in slice_sizes:
        eids = torch.arange(m, dtype=torch.int32, device="cuda")
        p_us = _bench_us(lambda e=eids: pack_expert_slice(src_a, src_b, e, seed=50))
        packed, digests = pack_expert_slice(src_a, src_b, eids, seed=50)
        u_us = _bench_us(
            lambda p=packed, d=digests, e=eids: unpack_verify_expert_slice(
                p, d, e, dst_a, dst_b, seed=50, fail_closed=False
            )
        )
        # PyTorch eager baseline (index_select + reshape + cat + sum checksum)
        e_l = eids.long()
        eg_us = _bench_us(
            lambda el=e_l: (
                torch.cat(
                    [src_a[el].reshape(el.shape[0], -1), src_b[el].reshape(el.shape[0], -1)], dim=1
                )
                .view(torch.int16)
                .to(torch.int64)
                .sum(dim=1)
            )
        )
        # Pack: 1x read + 1x write; Unpack: 2x read (verify+scatter) + 1x write
        total_rw_bytes = 2.0 * m * bytes_per_expert
        p_bw = (total_rw_bytes / (p_us * 1e-6)) / 1e12
        u_bw = (3.0 * m * bytes_per_expert / (u_us * 1e-6)) / 1e12
        pack_us.append(p_us)
        unpack_us.append(u_us)
        eager_pack_us.append(eg_us)
        pack_tbps.append(p_bw)
        unpack_tbps.append(u_bw)
        print(
            f"Slice M={m:3d} experts ({m * bytes_per_expert / 1e6:5.1f} MB): "
            f"pack={p_us:6.1f} us ({p_bw:.2f} TB/s), "
            f"unpack+verify={u_us:6.1f} us ({u_bw:.2f} TB/s), "
            f"eager={eg_us:6.1f} us ({eg_us / p_us:.2f}x)"
        )
        del packed, digests

    # Delta diff stats benchmark on [8192, 7168] BF16
    ta = torch.randn((8192, 7168), device="cuda", dtype=torch.bfloat16)
    tb = ta.clone()
    tb[:, ::32] += 1.0
    diff_us = _bench_us(lambda: delta_diff_stats(ta, tb))
    def eager_diff():
        diff = (ta.float() - tb.float()).abs()
        return (
            (ta.view(torch.int16) != tb.view(torch.int16)).sum(dim=-1),
            diff.max(dim=-1).values,
            diff.sum(dim=-1),
        )

    eager_diff_us = _bench_us(eager_diff)
    diff_tbps = ((2.0 * ta.numel() * 2) / (diff_us * 1e-6)) / 1e12
    print(
        f"DeltaDiff 8192x7168: CUDA={diff_us:.1f} us ({diff_tbps:.2f} TB/s) "
        f"vs PyTorch eager={eager_diff_us:.1f} us ({eager_diff_us / diff_us:.2f}x)"
    )

    # Chart 1: Ablation Attribution Matrix (Lag vs Kernel Mismatch Separation)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)
    show_arms = [
        ("Pre-upd\nStrict", "pre_update_same_version_strict"),
        ("Step 1\nStrict", "post_update_step1_same_version_strict"),
        ("Step 3\nStrict", "post_update_step3_same_version_strict"),
        ("Stale\nLag-1", "post_update_stale_lag1"),
        ("Stale\nLag-3", "post_update_stale_lag3"),
        ("Partial\n448/896", "post_update_partial_expert_slice"),
        ("Corrupt\nSlice", "post_update_corrupted_slice"),
        ("Kernel\nMismatch", "post_update_kernel_mismatch_only"),
        ("Lag +\nKernel", "post_update_combined_lag_and_kernel"),
    ]
    by_name = {a.arm_name: a for a in arms}
    labels = [s[0] for s in show_arms]
    lag_vals = [by_name[s[1]].lag_component_max_abs_diff for s in show_arms]
    kern_vals = [by_name[s[1]].kernel_component_max_abs_diff for s in show_arms]
    x = np.arange(len(show_arms))
    w = 0.36
    ax1.bar(x - w / 2, lag_vals, w, label="Sync Lag Component (max abs)", color="#d97706")
    ax1.bar(x + w / 2, kern_vals, w, label="Kernel Mismatch Component (max abs)", color="#7c3aed")
    ax1.set_yscale("symlog", linthresh=0.01)
    ax1.set_ylim(0.0, 25.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Max Abs Diff (symlog, linthresh=0.01)")
    ax1.set_title("Orthogonal Separation: Adapter Sync Lag vs Kernel Mismatch")
    ax1.legend(fontsize=8.2, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)
    for i, (lv, kv) in enumerate(zip(lag_vals, kern_vals, strict=True)):
        if lv > 0.0:
            ax1.text(
                i - w / 2, lv * 1.15, f"{lv:.2f}", ha="center", fontsize=6.8, fontweight="bold"
            )
        if kv > 0.0:
            ax1.text(
                i + w / 2, kv * 1.25, f"{kv:.3f}", ha="center", fontsize=6.8, fontweight="bold"
            )

    # Right subplot: Bitwise mismatch percentage across arms
    bit_pct = [
        100.0 * by_name[s[1]].bit_mismatches / by_name[s[1]].total_elements for s in show_arms
    ]
    bar_colors = ["#059669" if by_name[s[1]].bit_mismatches == 0 else "#dc2626" for s in show_arms]
    bars = ax2.bar(x, bit_pct, color=bar_colors, width=0.56)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylabel("Bitwise Mismatched Elements (%)")
    ax2.set_ylim(0, max(bit_pct) * 1.25 if max(bit_pct) > 0 else 100)
    ax2.set_title("Per-Arm Bitwise Mismatch Rate (0.0% = Strict Aligned)")
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, bit_pct, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 1.5,
            f"{v:.1f}%",
            ha="center",
            fontsize=7.6,
            fontweight="bold",
        )
    fig.suptitle(
        f"RFC #924 Item 50: 896-Expert LoRA Sync Ablation on {gpu_name}", fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(args.charts_dir / "lorasync-ablation.png")
    plt.close(fig)

    # Chart 2: Streamed 896-Expert Pack/Unpack+Verify Latency & Bandwidth
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=160)
    xs = np.arange(len(slice_sizes))
    w3 = 0.26
    ax1.bar(xs - w3, pack_us, w3, label="CUDA Fused Pack+Digest", color="#2563eb")
    ax1.bar(xs, unpack_us, w3, label="CUDA Verify+Unpack", color="#059669")
    ax1.bar(xs + w3, eager_pack_us, w3, label="PyTorch Eager Pack+Sum", color="#94a3b8")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(
        [f"M={m}\n({m * bytes_per_expert / 1e6:.0f} MB)" for m in slice_sizes], fontsize=8
    )
    ax1.set_ylabel("Latency (us)")
    ax1.set_title("896-Expert LoRA Slice Sync Latency (R=16, 3584<->3072)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    for i, (pu, eu) in enumerate(zip(pack_us, eager_pack_us, strict=True)):
        ax1.text(
            i - w3,
            pu + max(eager_pack_us) * 0.02,
            f"{eu / pu:.1f}x",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color="#1d4ed8",
        )

    bw_x = np.arange(len(slice_sizes) + 1)
    bw_labels = [f"M={m}" for m in slice_sizes] + ["Diff\n8192x7168"]
    ax2.bar(
        np.arange(len(slice_sizes)) - 0.18,
        pack_tbps,
        0.34,
        label="Fused Pack+Digest",
        color="#2563eb",
    )
    ax2.bar(
        np.arange(len(slice_sizes)) + 0.18,
        unpack_tbps,
        0.34,
        label="Verify+Unpack",
        color="#059669",
    )
    ax2.bar([len(slice_sizes)], [diff_tbps], 0.42, label="DeltaDiff Stats", color="#0891b2")
    ax2.axhline(
        4.0, color="#dc2626", linestyle="--", linewidth=1.3, label="H20 Peak HBM (4.0 TB/s)"
    )
    ax2.set_xticks(bw_x)
    ax2.set_xticklabels(bw_labels, fontsize=8.2)
    ax2.set_ylim(0, 4.5)
    ax2.set_ylabel("Effective HBM Bandwidth (TB/s)")
    ax2.set_title("Effective HBM Bandwidth vs H20 4.0 TB/s Roof")
    ax2.legend(fontsize=7.8, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)
    for i, pbw in enumerate(pack_tbps):
        ax2.text(i - 0.18, pbw + 0.08, f"{pbw:.2f}", ha="center", fontsize=7.6, fontweight="bold")
    ax2.text(
        len(slice_sizes),
        diff_tbps + 0.08,
        f"{diff_tbps:.2f}",
        ha="center",
        fontsize=7.8,
        fontweight="bold",
    )
    fig.suptitle(
        f"RFC #924 Item 50: Streamed LoRA Sync Kernel Performance on {gpu_name}",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(args.charts_dir / "lorasync-perf.png")
    plt.close(fig)

    # Chart 3: Parity & Fail-Closed Integrity Summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=160)
    checks = [
        "Pack+Digest\n3 Shapes",
        "Verify+Unpack\n0 Bit Diff",
        "1-Bit Corrupt\nFail-Closed",
        "Pre/Post-Upd\n4 Strict Steps",
        "Lag vs Kernel\nAttribution",
    ]
    bars = ax1.bar(checks, [1, 1, 1, 1, 1], color="#059669", width=0.55)
    for b in bars:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            0.5,
            "PASS",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, 1.25)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["FAIL", "PASS"])
    ax1.set_title("Bitwise Parity & Fail-Closed Integrity Verification")
    ax1.grid(axis="y", alpha=0.3)

    d_bars = ax2.bar(
        ["CUDA\nk31_lora_delta_diff", "PyTorch Eager\nDiff Stats"],
        [diff_us, eager_diff_us],
        color=["#0891b2", "#94a3b8"],
        width=0.45,
    )
    ax2.set_ylabel("Latency (us)")
    ax2.set_title(f"8192x7168 Diff Stats ({eager_diff_us / diff_us:.1f}x, {diff_tbps:.2f} TB/s)")
    ax2.set_ylim(0, max(eager_diff_us, diff_us) * 1.25)
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(d_bars, [diff_us, eager_diff_us], strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + max(eager_diff_us, diff_us) * 0.03,
            f"{v:.1f} us",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    fig.suptitle(f"RFC #924 Item 50: Parity & Verification on {gpu_name}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(args.charts_dir / "lorasync-parity.png")
    plt.close(fig)
    print("Saved charts to", args.charts_dir)


if __name__ == "__main__":
    main()
