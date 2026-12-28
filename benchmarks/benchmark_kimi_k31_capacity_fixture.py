# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 validation & chart generator for K3.1 capacity & fixtures (RFC #924 item 07)."""

from __future__ import annotations

import argparse
import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_engine.validation.k31_capacity_fixture import (  # noqa: E402
    build_4layer_kda_dsa_fixture,
    build_13layer_attnres_fixture,
    compute_checkpoint_footprint,
    default_hardware_matrix,
    fixture_checksum_u64,
    golden_checksum_u64,
    golden_synth_bf16,
    golden_synth_mxfp4,
    synth_bf16,
    synth_mxfp4,
    verify_fixture_checksums,
)


def _bench_cuda_us(fn, *, warmup: int = 25, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return float(np.median(times))


def _bench_cpu_us(fn, *, iters: int = 5) -> float:
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--charts-dir",
        type=pathlib.Path,
        default=pathlib.Path("docs/assets/validation/kimi-k31-capacity-fixture"),
    )
    args = parser.parse_args()
    args.charts_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running K3.1 capacity & fixture validation on {gpu_name}")

    # Prime GPU clocks
    prime = synth_bf16(4096, 7168, 1)
    for _ in range(30):
        _ = fixture_checksum_u64(prime, 1)
    torch.cuda.synchronize()
    del prime

    # 1. Parity matrix
    bf16_widths = [1, 7, 16, 257, 3584, 7168]
    bf16_pass = 0
    for w in bf16_widths:
        actual = synth_bf16(16, w, 12345, row_offset=3, col_offset=5)
        g = golden_synth_bf16(16, w, 12345, row_offset=3, col_offset=5)
        assert torch.equal(actual.cpu().view(torch.int16), g.view(torch.int16))
        bf16_pass += 1

    mxfp4_widths = [32, 64, 512, 3072, 3584]
    mxfp4_pass = 0
    for w in mxfp4_widths:
        cc, sc = synth_mxfp4(16, w, 54321, row_offset=7, col_offset=32)
        cg, sg = golden_synth_mxfp4(16, w, 54321, row_offset=7, col_offset=32)
        assert torch.equal(cc.cpu(), cg) and torch.equal(sc.cpu(), sg)
        mxfp4_pass += 1

    chk_widths = [1, 15, 16, 17, 513, 14336]
    chk_pass = 0
    for wb in chk_widths:
        raw = torch.randint(0, 256, (8, wb), dtype=torch.uint8)
        assert torch.equal(fixture_checksum_u64(raw.cuda(), 99).cpu(), golden_checksum_u64(raw, 99))
        chk_pass += 1

    b4 = build_4layer_kda_dsa_fixture(active_expert_slice=4)
    c4 = verify_fixture_checksums(b4)
    b13 = build_13layer_attnres_fixture(active_expert_slice=2)
    c13 = verify_fixture_checksums(b13)
    print(
        f"Parity: BF16 {bf16_pass}/{len(bf16_widths)}, MXFP4 {mxfp4_pass}/{len(mxfp4_widths)}, "
        f"Checksum {chk_pass}/{len(chk_widths)}, 4L ({c4}), 13L ({c13}) -> 0 bit diff"
    )
    del b4, b13
    torch.cuda.empty_cache()

    # 2. Performance benchmarks on K3.1 original tensor shapes
    bf16_shapes = [
        ("Dense MLP\n33792x7168", 33792, 7168),
        ("KDA q_proj\n12288x7168", 12288, 7168),
        ("Latent Down\n3584x7168", 3584, 7168),
        ("Act T=8192\n8192x7168", 8192, 7168),
    ]
    bf16_cuda_us, bf16_base_us, bf16_tbps = [], [], []
    for label, r, c in bf16_shapes:
        us = _bench_cuda_us(lambda rr=r, cc=c: synth_bf16(rr, cc, 42))
        gen = torch.Generator(device="cuda").manual_seed(42)
        base_us = _bench_cuda_us(
            lambda rr=r, cc=c, g=gen: torch.empty(
                (rr, cc), dtype=torch.bfloat16, device="cuda"
            ).uniform_(-0.02, 0.02, generator=g)
        )
        nbytes = r * c * 2
        tbps = (nbytes / (us * 1e-6)) / 1e12
        bf16_cuda_us.append(us)
        bf16_base_us.append(base_us)
        bf16_tbps.append(tbps)
        print(
            f"BF16 synth {label.replace(chr(10), ' ')}: CUDA={us:.1f} us "
            f"({tbps:.2f} TB/s) vs PyTorch uniform={base_us:.1f} us ({base_us / us:.2f}x)"
        )

    mxfp4_shapes = [
        ("16 Experts\n49152x3584", 16 * 3072, 3584),
        ("32 Experts\n98304x3584", 32 * 3072, 3584),
        ("64 Experts\n196608x3584", 64 * 3072, 3584),
    ]
    mx_cuda_us, mx_tbps = [], []
    for label, r, c in mxfp4_shapes:
        us = _bench_cuda_us(lambda rr=r, cc=c: synth_mxfp4(rr, cc, 77))
        nbytes = r * (c // 2 + c // 32)
        tbps = (nbytes / (us * 1e-6)) / 1e12
        mx_cuda_us.append(us)
        mx_tbps.append(tbps)
        print(f"MXFP4 synth {label.replace(chr(10), ' ')}: CUDA={us:.1f} us ({tbps:.2f} TB/s)")

    # Time checksum and D2H separately; they perform different work.
    chk_tensor = synth_bf16(8192, 7168, 99)
    chk_cuda_us = _bench_cuda_us(lambda: fixture_checksum_u64(chk_tensor, 99))
    chk_bytes = chk_tensor.numel() * chk_tensor.element_size()
    chk_tbps = (chk_bytes / (chk_cuda_us * 1e-6)) / 1e12

    host = torch.empty_like(chk_tensor, device="cpu", pin_memory=True)
    host.copy_(chk_tensor)
    d2h_us = _bench_cpu_us(lambda: host.copy_(chk_tensor), iters=3)
    print(
        f"Checksum 8192x7168: CUDA={chk_cuda_us:.1f} us ({chk_tbps:.2f} TB/s) "
        f"D2H transfer only={d2h_us:.1f} us"
    )

    # 3. Chart 1: Parity & Fixture Integrity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)
    cats = [
        "BF16 Synth\n(6 widths)",
        "MXFP4 Synth\n(5 widths)",
        "Row Checksum\n(6 widths)",
        "4L KDA+DSA\nFixture",
        "13L AttnRes\nFixture",
    ]
    counts = [bf16_pass, mxfp4_pass, chk_pass, c4, c13]
    colors = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706"]
    bars = ax1.bar(cats, counts, color=colors, width=0.58)
    for b, count in zip(bars, counts, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            count + max(counts) * 0.03,
            f"{count}/{count}\n0 bit diff",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(counts) * 1.25)
    ax1.set_ylabel("Verified Cases / Tensors")
    ax1.set_title("Kimi-K3.1 Fixture Synthesis & Integrity (0 Bit Diff)")
    ax1.grid(axis="y", alpha=0.3)

    # Right subplot: Independent latencies (log scale)
    m_labels = ["CUDA\nk31_fixture_checksum", "D2H only"]
    m_vals = [chk_cuda_us, d2h_us]
    b2 = ax2.bar(m_labels, m_vals, color=["#059669", "#94a3b8"], width=0.45)
    ax2.set_yscale("log")
    ax2.set_ylim(min(m_vals) / 2, max(m_vals) * 4.0)
    ax2.set_ylabel("Latency (us, log scale)")
    ax2.set_title("8192x7168 BF16 independent operation latency")
    for b, v in zip(b2, m_vals, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v * 1.25,
            f"{v:,.1f} us",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(f"RFC #924 Item 07: Parity & Verification on {gpu_name}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(args.charts_dir / "capfix-parity.png")
    plt.close(fig)

    # 4. Chart 2: Synthesis Bandwidth vs H20 Roofline
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)
    x = np.arange(len(bf16_shapes))
    bar_width = 0.36
    ax1.bar(
        x - bar_width / 2,
        bf16_cuda_us,
        bar_width,
        label="CUDA k31_fixture_synth_bf16",
        color="#2563eb",
    )
    ax1.bar(
        x + bar_width / 2,
        bf16_base_us,
        bar_width,
        label="PyTorch uniform_ (non-shard-inv)",
        color="#94a3b8",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in bf16_shapes], fontsize=8.5)
    ax1.set_ylabel("Latency (us)")
    ax1.set_title("BF16 Fixture Synthesis Latency on Original K3.1 Shapes")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)
    for i, (cu, bu) in enumerate(zip(bf16_cuda_us, bf16_base_us, strict=True)):
        ax1.text(
            i - bar_width / 2,
            cu + max(bf16_base_us) * 0.02,
            f"{cu:.0f}us",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
        ax1.text(
            i + bar_width / 2,
            bu + max(bf16_base_us) * 0.02,
            f"{bu:.0f}us",
            ha="center",
            fontsize=8,
        )

    bw_labels = (
        [s[0].split("\n")[0] for s in bf16_shapes]
        + [s[0].split("\n")[0] for s in mxfp4_shapes]
        + ["Checksum\n8192x7168"]
    )
    bw_vals = bf16_tbps + mx_tbps + [chk_tbps]
    bw_colors = ["#2563eb"] * len(bf16_shapes) + ["#0891b2"] * len(mxfp4_shapes) + ["#059669"]
    xb = np.arange(len(bw_labels))
    bars = ax2.bar(xb, bw_vals, color=bw_colors, width=0.58)
    ax2.axhline(
        4.0, color="#dc2626", linestyle="--", linewidth=1.3, label="H20 Peak HBM (4.0 TB/s)"
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bw_labels, rotation=22, ha="right", fontsize=8)
    ax2.set_ylim(0, 4.5)
    ax2.set_ylabel("Effective HBM Bandwidth (TB/s)")
    ax2.set_title("Effective HBM Bandwidth vs H20 4.0 TB/s Roof")
    ax2.legend(fontsize=8.5, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, bw_vals, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 0.08,
            f"{v:.2f}",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    fig.suptitle(
        f"RFC #924 Item 07: GPU Fixture Synthesis & Checksum on {gpu_name}", fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(args.charts_dir / "capfix-perf.png")
    plt.close(fig)

    # 5. Chart 3: 1.56 TB Checkpoint Breakdown & Cluster HBM Capacity Matrix
    fp = compute_checkpoint_footprint(include_vision=True)
    plans = default_hardware_matrix()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)

    comp_labels = [
        "MXFP4 Routed\nExperts (92L)",
        "BF16 Shared\n+ Latent + Dense",
        "BF16 KDA+DSA\nAttention (93L)",
        "BF16 Embed\n+ LM Head",
        "MoonViT-V2\n+ Norms",
    ]
    comp_gb = [
        fp.total_mxfp4_bytes / 1e9,
        (fp.bf16_shared_expert_bytes + fp.bf16_latent_router_bytes + fp.bf16_dense_mlp_bytes) / 1e9,
        (fp.bf16_kda_attn_bytes + fp.bf16_dsa_attn_bytes) / 1e9,
        fp.bf16_embedding_lmhead_bytes / 1e9,
        (fp.bf16_vision_bytes + fp.bf16_norm_attnres_bytes) / 1e9,
    ]
    b_fp = ax1.bar(
        comp_labels,
        comp_gb,
        color=["#2563eb", "#0891b2", "#7c3aed", "#d97706", "#059669"],
        width=0.55,
    )
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 4500)
    ax1.set_ylabel("Checkpoint Footprint (GB, log scale)")
    ax1.set_title(f"Kimi-K3.1-Pro Checkpoint Breakdown (Total {fp.total_tb_decimal:.2f} TB)")
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(b_fp, comp_gb, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v * 1.25,
            f"{v:.1f} GB",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
        )

    p_names = [p.topology.name.replace(" (", "\n(") for p in plans]
    xp = np.arange(len(plans))
    base_m = np.array([p.per_gpu_base_mxfp4_gib + p.per_gpu_base_bf16_gib for p in plans])
    lora_m = np.array(
        [
            p.per_gpu_lora_weights_gib + p.per_gpu_lora_grads_gib + p.per_gpu_optimizer_hbm_gib
            for p in plans
        ]
    )
    cache_act = np.array([p.per_gpu_hybrid_cache_gib + p.per_gpu_activations_gib for p in plans])
    caps = np.array([p.topology.hbm_per_gpu_gib for p in plans])

    ax2.bar(xp, base_m, width=0.52, label="Frozen Base (MXFP4+BF16)", color="#2563eb")
    ax2.bar(xp, lora_m, bottom=base_m, width=0.52, label="LoRA + Grads + Opt", color="#7c3aed")
    ax2.bar(
        xp,
        cache_act,
        bottom=base_m + lora_m,
        width=0.52,
        label="KDA+DSA Cache + Act",
        color="#059669",
    )
    ax2.scatter(
        xp,
        caps,
        color="#dc2626",
        marker="_",
        s=340,
        linewidths=2.6,
        zorder=5,
        label="GPU HBM Limit",
    )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_names, fontsize=7.5, rotation=16, ha="right")
    ax2.set_ylabel("Per-GPU HBM (GiB)")
    ax2.set_title("Per-GPU HBM Plan Across Single-H20 Fixtures & Full 93L Clusters")
    ax2.set_ylim(0, 320)
    ax2.legend(fontsize=7.8, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)
    for i, (tot, cap) in enumerate(zip(base_m + lora_m + cache_act, caps, strict=True)):
        ax2.text(
            i,
            max(tot, cap) + 6,
            f"{tot:.0f}/{cap:.0f}G",
            ha="center",
            fontsize=7.6,
            fontweight="bold",
        )

    fig.suptitle(
        "RFC #924 Item 07: 1.56 TB Capacity Plan & Cluster Feasibility Matrix", fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(args.charts_dir / "capfix-capacity.png")
    plt.close(fig)
    print("Saved charts to", args.charts_dir)


if __name__ == "__main__":
    main()
