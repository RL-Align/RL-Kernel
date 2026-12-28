# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 benchmark & visualization charts for Kimi-K3.1 item 36 (distributed_ownership_trace).

Generates three charts under docs/assets/validation/kimi-k31-distributed-ownership-trace/:
  1. disttrace-parity.png   -- Consistency: provenance detection matrix & 0-bit EP parity
  2. disttrace-perf.png     -- Performance: latency, bandwidth TB/s & speedup vs CPU/PyTorch
  3. disttrace-roofline.png -- NVIDIA H20 (SM90) Roofline diagram (OI vs GOps/s)
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_engine.validation.distributed.k31_ownership_trace import (  # noqa: E402
    K31_NUM_ROUTED_EXPERTS,
    DistributedOwnershipError,
    DistributedOwnershipTracer,
    K31ParallelTopology,
    compare_distributed_traces,
    ep_token_ownership_map,
    ep_token_ownership_map_ref,
    rank_slice_provenance_hash_ref,
    has_cuda_kernels,
)

H20_HBM_BW_GBS = 4000.0
H20_FP32_TFLOPS = 44.0


def _bench_us(fn, *, warmup: int = 15, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e)) * 1000.0 / float(iters)


def _cpu_wall_us(fn, *, iters: int = 5) -> float:
    import time

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / float(iters)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    if "H20" not in gpu_name.split() or not has_cuda_kernels():
        raise RuntimeError("H20 and native CUDA audit kernels required")
    out_dir = Path("docs/assets/validation/kimi-k31-distributed-ownership-trace")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consistency & Fail-Closed Provenance Detection Matrix
    topo_strict = K31ParallelTopology(
        world_size=32,
        dp_size=1,
        tp_size=8,
        pp_size=2,
        ep_size=32,
        cp_size=2,
        sequence_parallel=True,
        mode="strict",
    )
    topo_audit = K31ParallelTopology(
        world_size=32,
        dp_size=1,
        tp_size=8,
        pp_size=2,
        ep_size=32,
        cp_size=2,
        sequence_parallel=True,
        mode="audit",
    )
    torch.manual_seed(36)
    x = torch.randn((512, 7168), device="cuda", dtype=torch.bfloat16)

    cases: list[tuple[str, int, str]] = (
        []
    )  # (label, status_code: 0=aligned, 1=caught_drift/fail, note)

    t_ref = DistributedOwnershipTracer(topo_strict, global_rank=3)
    t_ref.record(
        step=0,
        layer_id=4,
        op_name="dsa_attn",
        tensor=x,
        comm_order="fixed_tree_fp32_rank_asc",
        kernel_id="rlk_k31_dsa",
        fallback_used=False,
    )

    # Case 1: Aligned strict replay
    t_ok = DistributedOwnershipTracer(topo_strict, global_rank=3)
    t_ok.record(
        step=0,
        layer_id=4,
        op_name="dsa_attn",
        tensor=x.clone(),
        comm_order="fixed_tree_fp32_rank_asc",
        kernel_id="rlk_k31_dsa",
        fallback_used=False,
    )
    c_ok = compare_distributed_traces(t_ref.events, t_ok.events)
    cases.append(("Aligned\nStrict Replay", 0 if c_ok["aligned"] else 1, "PASS: 0-bit match"))

    # Case 2: EP32 Ownership Map vs Ref
    topk = torch.randint(0, K31_NUM_ROUTED_EXPERTS, (2048, 16), device="cuda", dtype=torch.int32)
    ep_g = ep_token_ownership_map(topk, K31_NUM_ROUTED_EXPERTS, 32, use_cuda_kernel=True)
    ep_r = ep_token_ownership_map_ref(topk, K31_NUM_ROUTED_EXPERTS, 32)
    ep_exact = (
        torch.equal(ep_g.owner_ranks, ep_r.owner_ranks)
        and torch.equal(ep_g.rank_counts, ep_r.rank_counts)
        and ep_g.rank_digests_u64 == ep_r.rank_digests_u64
    )
    cases.append(("EP32 896-Exp\nOwnership Map", 0 if ep_exact else 1, "PASS: 0-bit match"))

    # Case 3: Single-bit flip detected by slice hash
    x_flip = x.clone()
    raw = x_flip.view(torch.uint8).reshape(-1)
    raw[7777] = raw[7777] ^ 0x01
    t_flip = DistributedOwnershipTracer(topo_strict, global_rank=3)
    t_flip.record(
        step=0,
        layer_id=4,
        op_name="dsa_attn",
        tensor=x_flip,
        comm_order="fixed_tree_fp32_rank_asc",
        kernel_id="rlk_k31_dsa",
        fallback_used=False,
    )
    c_flip = compare_distributed_traces(t_ref.events, t_flip.events)
    cases.append(
        ("1-Bit Flip\nin Tensor Shard", 0 if not c_flip["aligned"] else 1, c_flip["mismatch_kind"])
    )

    # Case 4: Silent rank swap
    t_swap = DistributedOwnershipTracer(topo_strict, global_rank=4)
    t_swap.record(
        step=0,
        layer_id=4,
        op_name="dsa_attn",
        tensor=x.clone(),
        comm_order="fixed_tree_fp32_rank_asc",
        kernel_id="rlk_k31_dsa",
        fallback_used=False,
    )
    c_swap = compare_distributed_traces(t_ref.events, t_swap.events)
    cases.append(
        ("Silent Rank\nOwnership Drift", 0 if not c_swap["aligned"] else 1, c_swap["mismatch_kind"])
    )

    # Case 5: Comm order drift (audit)
    t_comm = DistributedOwnershipTracer(topo_audit, global_rank=3)
    t_comm.record(
        step=0,
        layer_id=4,
        op_name="dsa_attn",
        tensor=x.clone(),
        comm_order="nccl_ring_nondet",
        kernel_id="rlk_k31_dsa",
        fallback_used=False,
    )
    c_comm = compare_distributed_traces(t_ref.events, t_comm.events)
    cases.append(
        ("Non-Canonical\nComm Order", 0 if not c_comm["aligned"] else 1, c_comm["mismatch_kind"])
    )

    # Case 6: Fallback kernel rejected fail-closed in strict mode
    fb_rejected = False
    try:
        t_ref.record(
            step=0,
            layer_id=4,
            op_name="dsa_attn",
            tensor=x,
            comm_order="fixed_tree_fp32_rank_asc",
            kernel_id="torch_fallback",
            fallback_used=True,
        )
    except DistributedOwnershipError:
        fb_rejected = True
    cases.append(("Strict Mode\nFallback Gate", 0 if fb_rejected else 1, "fail_closed_rejected"))

    # Case 7: Out-of-range expert ID rejected fail-closed
    bad_topk = topk.clone()
    bad_topk[0, 0] = 896
    bad_rejected = False
    try:
        ep_token_ownership_map(bad_topk, K31_NUM_ROUTED_EXPERTS, 32, fail_on_invalid=True)
    except DistributedOwnershipError:
        bad_rejected = True
    cases.append(("Out-of-Range\nExpert ID Gate", 0 if bad_rejected else 1, "fail_closed_rejected"))

    print(f"=== Item 36 Consistency & Fail-Closed Matrix on {gpu_name} ===")
    if any(code for _, code, _ in cases):
        raise RuntimeError(f"Gate failures: {[lbl for lbl, code, _ in cases if code]}")
    for lbl, _, note in cases:
        print(f"  {lbl.replace(chr(10), ' '):30s} -> {note}")

    # 2. Performance & Roofline Benchmarks
    perf_rows: list[dict[str, float | str]] = []
    print(f"\n=== Item 36 Kernel Benchmarks on {gpu_name} ===")

    def _rec(label: str, cuda_fn, base_us: float, total_bytes: int, total_ops: int) -> None:
        t_c = _bench_us(cuda_fn)
        bw = (total_bytes / (t_c * 1e-6)) / 1e12
        gops = (total_ops / (t_c * 1e-6)) / 1e9
        oi = total_ops / max(total_bytes, 1)
        roof = min(H20_HBM_BW_GBS * oi, H20_FP32_TFLOPS * 1e3)
        eff = 100.0 * gops / max(roof, 1e-9)
        sp = base_us / max(t_c, 1e-9)
        perf_rows.append(
            {
                "label": label,
                "cuda_us": t_c,
                "base_us": base_us,
                "speedup": sp,
                "bw_tbs": bw,
                "oi": oi,
                "gops": gops,
                "eff_pct": eff,
            }
        )
        print(
            f"  {label:30s}: CUDA={t_c:7.1f} us | Base={base_us:9.1f} us | "
            f"{sp:7.1f}x | {bw:.2f} TB/s | OI={oi:.3f} | {gops:.1f} GOps/s ({eff:.1f}% roof)"
        )

    from rl_engine import _C as c_ext

    # Slice provenance hash across Kimi-K3.1 shard sizes (BF16 & FP32) -- pure GPU kernel timing
    for rows, cols, dtype, tag in [
        (4096, 7168, torch.bfloat16, "SliceHash BF16 (4096x7168)"),
        (8192, 7168, torch.bfloat16, "SliceHash BF16 (8192x7168)"),
        (8192, 7168, torch.float32, "SliceHash FP32 (8192x7168)"),
        (16384, 7168, torch.bfloat16, "SliceHash BF16 (16384x7168)"),
    ]:
        t = torch.randn((rows, cols), device="cuda", dtype=dtype)
        b_tot = t.numel() * t.element_size()
        # Ops: 128-bit xor/rotl/add + non-finite check (~0.5 op/byte)
        ops_tot = b_tot // 2
        base_us = _cpu_wall_us(lambda t=t: rank_slice_provenance_hash_ref(t, 123), iters=3)
        _rec(
            tag,
            lambda t=t: c_ext.k31_rank_slice_provenance_hash(t, 123),
            base_us,
            b_tot,
            ops_tot,
        )

    # EP 896-expert ownership map across token counts (T=16384 & T=65536, K=16)
    for tokens, ep_w, tag in [
        (16384, 32, "EP32 Map (16384x16)"),
        (65536, 32, "EP32 Map (65536x16)"),
    ]:
        ids = torch.randint(
            0, K31_NUM_ROUTED_EXPERTS, (tokens, 16), device="cuda", dtype=torch.int32
        )
        elems = tokens * 16
        # Read int32 (4B) + write owner int32 (4B) + write local int32 (4B) = 12B/elem
        b_tot = elems * 12
        # Div/mod + SplitMix64 (~12 ops per routing slot)
        ops_tot = elems * 12

        # GPU PyTorch eager baseline (owners + local + bincount, without per-rank digest)
        def _pt_ep_base(ids=ids, ep_w=ep_w):
            per = K31_NUM_ROUTED_EXPERTS // ep_w
            owners = torch.div(ids, per, rounding_mode="floor")
            local = ids - owners * per
            counts = torch.bincount(owners.reshape(-1), minlength=ep_w)
            return owners, local, counts

        base_us = _bench_us(_pt_ep_base, warmup=10, iters=50)
        _rec(
            tag,
            lambda ids=ids, ep_w=ep_w: c_ext.k31_ep_token_ownership_map(
                ids, K31_NUM_ROUTED_EXPERTS, ep_w
            ),
            base_us,
            b_tot,
            ops_tot,
        )

    # ------------------------------------------------------------------
    # Chart 1: Consistency & Fail-Closed Provenance (disttrace-parity.png)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.0, 4.8), dpi=160)
    positions = np.arange(len(cases))
    bar_vals = [1.0] * len(cases)
    bar_colors = ["#059669" if c[1] == 0 else "#D97706" for c in cases]
    ax.bar(positions, bar_vals, width=0.58, color=bar_colors, edgecolor="#111827", linewidth=0.9)
    ax.set_xticks(positions)
    ax.set_xticklabels([c[0] for c in cases], fontsize=9)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([])
    for idx, (_, code, note) in enumerate(cases):
        tag_txt = "VERIFIED" if code == 0 else "FAILED"
        ax.text(
            idx,
            0.52,
            tag_txt,
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
        ax.text(
            idx,
            1.05,
            note,
            ha="center",
            va="bottom",
            color="#1F2937",
            fontsize=7.3,
            fontweight="bold",
        )
    ax.set_title(
        f"Kimi-K3.1 Distributed Ownership Trace: Strict Parity & Fail-Closed Gates ({gpu_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "disttrace-parity.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: Performance (disttrace-perf.png)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    k_labels = [str(r["label"]) for r in perf_rows]
    y = np.arange(len(k_labels))
    cu_us = [float(r["cuda_us"]) for r in perf_rows]
    ba_us = [float(r["base_us"]) for r in perf_rows]
    bw_tbs = [float(r["bw_tbs"]) for r in perf_rows]
    sps = [float(r["speedup"]) for r in perf_rows]

    h = 0.36
    ax1.barh(y - h / 2, ba_us, h, label="D2H+SHA256 / eager without digest", color="#94A3B8")
    ax1.barh(y + h / 2, cu_us, h, label="K3.1 CUDA Kernel (us)", color="#2563EB")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(k_labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Latency (us, log scale -- lower is better)")
    ax1.set_title("CUDA Kernel vs Baseline Latency")
    for idx, (c_val, sp) in enumerate(zip(cu_us, sps, strict=True)):
        ax1.text(
            c_val * 1.15,
            idx + h / 2,
            f"{c_val:.1f} us ({sp:,.1f}x)",
            va="center",
            fontsize=8.5,
            color="#1E3A8A",
            fontweight="bold",
        )
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.3)

    colors = ["#059669" if b >= 2.5 else "#0284C7" for b in bw_tbs]
    ax2.barh(y, bw_tbs, 0.55, color=colors)
    ax2.axvline(
        4.0, color="#DC2626", linestyle="--", linewidth=1.4, label="H20 HBM3 Peak (4.0 TB/s)"
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(k_labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 4.55)
    ax2.set_xlabel("Achieved Effective Memory Bandwidth (TB/s)")
    ax2.set_title("H20 HBM3 Bandwidth Saturation")
    for idx, b in enumerate(bw_tbs):
        ax2.text(
            b + 0.06,
            idx,
            f"{b:.2f} TB/s ({100.0 * b / 4.0:.1f}%)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        f"Kimi-K3.1 Item 36 Distributed Ownership Trace CUDA Performance ({gpu_name})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "disttrace-perf.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 3: NVIDIA H20 SM90 Roofline (disttrace-roofline.png)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=160)
    oi_grid = np.logspace(-1.5, 2.2, 400)
    mem_roof = H20_HBM_BW_GBS * oi_grid
    fp32_roof = np.full_like(oi_grid, H20_FP32_TFLOPS * 1e3)
    combined = np.minimum(mem_roof, fp32_roof)
    ridge_oi = (H20_FP32_TFLOPS * 1e3) / H20_HBM_BW_GBS

    ax.loglog(oi_grid, combined, color="#111827", linewidth=2.4, label="H20 SM90 Roofline")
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
        label="Scalar / Int32 Peak (44 TOps/s)",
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

    palette = ["#2563EB", "#059669", "#7C3AED", "#0891B2", "#D97706", "#DC2626"]
    offsets = [(-150, -34), (42, -8), (32, 34), (-165, 36), (22, -12), (24, -24)]
    for idx, row in enumerate(perf_rows):
        oi_v = float(row["oi"])
        g_v = float(row["gops"])
        eff = float(row["eff_pct"])
        bw = float(row["bw_tbs"])
        lbl = str(row["label"])
        ax.scatter(
            [oi_v],
            [g_v],
            s=95,
            color=palette[idx % len(palette)],
            edgecolors="#111827",
            linewidths=0.8,
            zorder=5,
        )
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            f"{lbl}\n{bw:.2f} TB/s ({eff:.1f}% roof)",
            xy=(oi_v, g_v),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color=palette[idx % len(palette)],
            arrowprops={"arrowstyle": "->", "color": palette[idx % len(palette)], "lw": 0.9},
        )

    ax.set_xlim(0.08, 80.0)
    ax.set_ylim(100.0, 1.0e5)
    ax.set_xlabel("Operational Intensity (Ops / Byte)", fontsize=10.5)
    ax.set_ylabel("Achieved Throughput (GOps / s)", fontsize=10.5)
    ax.set_title(
        f"NVIDIA H20 (SM90) Roofline Analysis -- Kimi-K3.1 Item 36 CUDA Kernels ({gpu_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_dir / "disttrace-roofline.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 3 charts under {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
