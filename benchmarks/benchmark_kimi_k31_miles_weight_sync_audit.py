# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 benchmark & visualization charts for Kimi-K3.1 item 41 (miles_weight_sync_audit).

Generates three charts under docs/assets/validation/kimi-k31-miles-weight-sync-audit/:
  1. milessync-parity.png   -- Consistency: multi-step AdamW refresh & fail-closed gate matrix
  2. milessync-perf.png     -- Performance: latency, bandwidth TB/s & speedup vs PyTorch/CPU
  3. milessync-roofline.png -- NVIDIA H20 (SM90) Roofline diagram (OI vs GOps/s)
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_engine.integrations.miles.k31_weight_sync_audit import (  # noqa: E402
    MilesK31WeightSyncAuditor,
    MilesWeightSyncAuditError,
    audit_adapter_shard_ref,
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


def _wall_us(fn, *, iters: int = 3) -> float:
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
    out_dir = Path("docs/assets/validation/kimi-k31-miles-weight-sync-audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consistency & Fail-Closed Audit Matrix
    torch.manual_seed(41)
    ep_world = 8
    per = 896 // ep_world
    auditor = MilesK31WeightSyncAuditor(ep_world=ep_world, num_experts=896, strict=True)
    base_w = torch.randint(0, 256, (16, 1024, 512), device="cuda", dtype=torch.uint8)
    auditor.register_frozen_base_weight("layers.4.mlp.experts.w1.weight_packed", base_w)

    pname = "layers.4.mlp.experts.lora_A.weight"
    t_params = [
        torch.nn.Parameter(torch.randn((per, 16, 256), device="cuda", dtype=torch.float32) * 0.02)
        for _ in range(ep_world)
    ]
    r_shards = [p.detach().to(torch.bfloat16).clone() for p in t_params]
    opt = torch.optim.AdamW(t_params, lr=1e-2)

    gate_cases: list[tuple[str, int, str]] = []

    # v0 pre-update
    for r in range(ep_world):
        cur = t_params[r].detach().to(torch.bfloat16).contiguous()
        auditor.audit_trainer_pre_send(
            policy_version=0, optimizer_step=0, ep_rank=r, param_name=pname, cur_shard=cur
        )
        r_shards[r].copy_(cur)
        auditor.audit_rollout_post_receive(
            policy_version=0, ep_rank=r, param_name=pname, received_shard=r_shards[r]
        )
    s0 = auditor.verify_complete_ep_refresh(policy_version=0, param_name=pname)
    gate_cases.append(("Pre-Update\nv0 Sync", 0 if s0["complete"] else 1, "PASS: 896/896 exact"))

    # v1..v3 real AdamW steps
    for step in (1, 2, 3):
        prev = [p.detach().to(torch.bfloat16).clone() for p in t_params]
        opt.zero_grad()
        torch.stack([(p * p).sum() for p in t_params]).sum().backward()
        opt.step()
        delta_ok = True
        for r in range(ep_world):
            cur = t_params[r].detach().to(torch.bfloat16).contiguous()
            rt = auditor.audit_trainer_pre_send(
                policy_version=step,
                optimizer_step=step,
                ep_rank=r,
                param_name=pname,
                cur_shard=cur,
                prev_shard=prev[r],
                expect_update_delta=True,
            )
            old_r = r_shards[r].clone()
            r_shards[r].copy_(cur)
            rr = auditor.audit_rollout_post_receive(
                policy_version=step,
                ep_rank=r,
                param_name=pname,
                received_shard=r_shards[r],
                prev_rollout_shard=old_r,
            )
            delta_ok = delta_ok and (rr.telemetry.digest_u64 == rt.telemetry.digest_u64)
        ss = auditor.verify_complete_ep_refresh(policy_version=step, param_name=pname)
        if step == 3:
            gate_cases.append(
                (
                    "AdamW v1-v3\nRefresh",
                    0 if (delta_ok and ss["complete"]) else 1,
                    "PASS: 3 steps exact",
                )
            )

    base_ok = auditor.verify_frozen_base_weight("layers.4.mlp.experts.w1.weight_packed", base_w)
    gate_cases.append(("Frozen MXFP4\nBase Guard", 0 if base_ok else 1, "PASS: 0-bit unchanged"))

    # Fail-closed negative probes
    def _caught(fn) -> bool:
        try:
            fn()
            return False
        except MilesWeightSyncAuditError:
            return True

    same = t_params[0].detach().to(torch.bfloat16).contiguous()
    gate_cases.append(
        (
            "Base Key in\nAdapter Sync",
            (
                0
                if _caught(
                    lambda: auditor.audit_trainer_pre_send(
                        policy_version=4,
                        optimizer_step=4,
                        ep_rank=0,
                        param_name="layers.4.mlp.experts.w1.weight_packed",
                        cur_shard=base_w,
                    )
                )
                else 1
            ),
            "rejected_non_adapter",
        )
    )
    gate_cases.append(
        (
            "Stale Adapter\n(0 Delta)",
            (
                0
                if _caught(
                    lambda: auditor.audit_trainer_pre_send(
                        policy_version=4,
                        optimizer_step=4,
                        ep_rank=0,
                        param_name=pname,
                        cur_shard=same,
                        prev_shard=same.clone(),
                        expect_update_delta=True,
                    )
                )
                else 1
            ),
            "rejected_stale_sync",
        )
    )

    fresh = (same.float() + 0.05).to(torch.bfloat16).contiguous()
    auditor.audit_trainer_pre_send(
        policy_version=4,
        optimizer_step=4,
        ep_rank=0,
        param_name=pname,
        cur_shard=fresh,
        prev_shard=same,
        expect_update_delta=True,
    )
    corrupt = fresh.clone()
    corrupt.view(torch.uint8).reshape(-1)[33] ^= 0x01
    gate_cases.append(
        (
            "1-Bit Wire\nCorruption",
            (
                0
                if _caught(
                    lambda: auditor.audit_rollout_post_receive(
                        policy_version=4,
                        ep_rank=0,
                        param_name=pname,
                        received_shard=corrupt,
                    )
                )
                else 1
            ),
            "checksum_mismatch",
        )
    )
    auditor.audit_rollout_post_receive(
        policy_version=4, ep_rank=0, param_name=pname, received_shard=fresh
    )
    gate_cases.append(
        (
            "Partial EP\nShard Lag",
            (
                0
                if _caught(
                    lambda: auditor.verify_complete_ep_refresh(policy_version=4, param_name=pname)
                )
                else 1
            ),
            "partial_ep_lag",
        )
    )

    print(f"=== Item 41 Miles Weight Sync Audit Matrix on {gpu_name} ===")
    if any(code for _, code, _ in gate_cases):
        raise RuntimeError(f"Gate failures: {[lbl for lbl, code, _ in gate_cases if code]}")
    for lbl, _, note in gate_cases:
        print(f"  {lbl.replace(chr(10), ' '):28s} -> {note}")

    # 2. Performance & Roofline Benchmarks (Pure GPU kernel timing)
    from rl_engine import _C as c_ext

    perf_rows: list[dict[str, float | str]] = []
    print(f"\n=== Item 41 Kernel Benchmarks on {gpu_name} ===")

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

    # Full 896-expert LoRA shard (r=32, H=3584, BF16 -> 205.5 MB per tensor)
    lora_cur = torch.randn((896, 32, 3584), device="cuda", dtype=torch.bfloat16)
    lora_same = lora_cur.clone()
    lora_upd = (lora_cur.float() + 0.01).to(torch.bfloat16).contiguous()
    sz_lora = lora_cur.numel() * 2

    # (a) Adapter Audit single-stream (no prev)
    b_single = _wall_us(lambda: audit_adapter_shard_ref(lora_cur, None, 11))
    _rec(
        "AdapterAudit Hash (896x32x3584)",
        lambda: c_ext.k31_miles_adapter_shard_audit(lora_cur, None, 11),
        b_single,
        sz_lora,
        sz_lora // 2,
    )

    # (b) Adapter Audit dual-stream identical fast-path (cur == prev)
    def _pt_delta_only(a=lora_cur, b=lora_same):
        d = (a.float() - b.float()).abs()
        return d.max(), (d * d).sum()

    b_dual_same = _bench_us(_pt_delta_only, warmup=10, iters=40)
    _rec(
        "AdapterAudit Same (2x205MB)",
        lambda: c_ext.k31_miles_adapter_shard_audit(lora_cur, lora_same, 11),
        b_dual_same,
        2 * sz_lora,
        sz_lora // 2,
    )

    # (c) Adapter Audit dual-stream post-AdamW update (all elements updated)
    b_dual_upd = _bench_us(lambda: _pt_delta_only(lora_upd, lora_cur), warmup=10, iters=40)
    _rec(
        "AdapterAudit Delta (2x205MB)",
        lambda: c_ext.k31_miles_adapter_shard_audit(lora_upd, lora_cur, 11),
        b_dual_upd,
        2 * sz_lora,
        sz_lora * 2,
    )

    # (d) Frozen MXFP4 Base Weight Guard (EP32 shard: 28 experts x 3072 x 3584 / 2 = 154.1 MB)
    mxfp4_ep32 = torch.randint(0, 256, (28, 3072, 1792), device="cuda", dtype=torch.uint8)
    sz_mx = mxfp4_ep32.numel()
    b_mx = _wall_us(lambda: audit_adapter_shard_ref(mxfp4_ep32, None, 99))
    _rec(
        "FreezeGuard MXFP4 (154MB)",
        lambda: c_ext.k31_miles_base_weight_freeze_guard(mxfp4_ep32, 99),
        b_mx,
        sz_mx,
        sz_mx // 2,
    )

    # (e) Frozen BF16 Attention Base Guard (33792x7168 BF16 = 484.4 MB)
    bf16_base = torch.randn((33792, 7168), device="cuda", dtype=torch.bfloat16)
    sz_bf = bf16_base.numel() * 2
    b_bf = _wall_us(lambda: audit_adapter_shard_ref(bf16_base, None, 77), iters=2)
    _rec(
        "FreezeGuard BF16 (484MB)",
        lambda: c_ext.k31_miles_base_weight_freeze_guard(bf16_base, 77),
        b_bf,
        sz_bf,
        sz_bf // 2,
    )

    # ------------------------------------------------------------------
    # Chart 1: Consistency & Fail-Closed Audit (milessync-parity.png)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=160)
    x = np.arange(len(gate_cases))
    colors = ["#059669" if c[1] == 0 else "#D97706" for c in gate_cases]
    ax.bar(x, [1.0] * len(gate_cases), width=0.58, color=colors, edgecolor="#111827", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in gate_cases], fontsize=8.8)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([])
    for idx, (_, code, note) in enumerate(gate_cases):
        tag_txt = "VERIFIED" if code == 0 else "FAILED"
        ax.text(
            idx,
            0.52,
            tag_txt,
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.2,
        )
        ax.text(
            idx,
            1.05,
            note,
            ha="center",
            va="bottom",
            color="#1F2937",
            fontsize=7.6,
            fontweight="bold",
        )
    ax.set_title(
        f"Kimi-K3.1 Miles Adapter-Only Weight Sync Audit Gates ({gpu_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "milessync-parity.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: Performance (milessync-perf.png)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    k_labels = [str(r["label"]) for r in perf_rows]
    y = np.arange(len(k_labels))
    cu_us = [float(r["cuda_us"]) for r in perf_rows]
    ba_us = [float(r["base_us"]) for r in perf_rows]
    bw_tbs = [float(r["bw_tbs"]) for r in perf_rows]
    sps = [float(r["speedup"]) for r in perf_rows]

    h = 0.36
    ax1.barh(y - h / 2, ba_us, h, label="D2H+SHA256 / delta only", color="#94A3B8")
    ax1.barh(y + h / 2, cu_us, h, label="K3.1 Audit CUDA Kernel (us)", color="#2563EB")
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
    ax1.legend(loc="lower right", fontsize=8.2)

    cols = ["#059669" if b >= 2.5 else "#0284C7" for b in bw_tbs]
    ax2.barh(y, bw_tbs, 0.55, color=cols)
    ax2.axvline(
        4.0, color="#DC2626", linestyle="--", linewidth=1.4, label="H20 HBM3 Peak (4.0 TB/s)"
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(k_labels))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 5.15)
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
    ax2.legend(loc="lower right", fontsize=8.3)

    fig.suptitle(
        f"Kimi-K3.1 Item 41 Miles Weight Sync Audit CUDA Performance ({gpu_name})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "milessync-perf.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 3: NVIDIA H20 SM90 Roofline (milessync-roofline.png)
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
        label="FP32 / Int32 Peak (44 TOps/s)",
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

    palette = ["#2563EB", "#059669", "#DC2626", "#7C3AED", "#D97706"]
    offsets = [(-175, -38), (38, -26), (26, 18), (44, -18), (-175, 38)]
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
    ax.set_ylim(200.0, 1.0e5)
    ax.set_xlabel("Operational Intensity (Ops / Byte)", fontsize=10.5)
    ax.set_ylabel("Achieved Throughput (GOps / s)", fontsize=10.5)
    ax.set_title(
        f"NVIDIA H20 (SM90) Roofline Analysis -- Kimi-K3.1 Item 41 CUDA Kernels ({gpu_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_dir / "milessync-roofline.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 3 charts under {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
