# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 validation & chart generator for K3.1 DSA sparse backward (RFC #924 item 18)."""

from __future__ import annotations

import argparse
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_engine.ops.attention.k31_dsa_sparse_bwd import (  # noqa: E402
    golden_dsa_sparse_bwd,
    golden_dsa_sparse_fwd_recompute,
    k31_dsa_sparse_bwd,
    k31_dsa_sparse_fwd_recompute,
)


def _bench_us(fn, *, warmup: int = 15, iters: int = 50) -> float:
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


def _eager_sparse_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: torch.Tensor,
    dy: torch.Tensor,
    gate: torch.Tensor,
    scale: float,
) -> None:
    qf = q.detach().requires_grad_(True)
    kf = k.detach().requires_grad_(True)
    vf = v.detach().requires_grad_(True)
    gf = gate.detach().requires_grad_(True)
    h_num = qf.shape[1]
    h_kv = kf.shape[1]
    heads_per_kv = h_num // h_kv
    k_exp = kf.repeat_interleave(heads_per_kv, dim=1)
    v_exp = vf.repeat_interleave(heads_per_kv, dim=1)
    idx_l = topk_idx.long()
    ks = k_exp[idx_l]
    vs = v_exp[idx_l]
    scores = torch.einsum("thd,tkhd->thk", qf.float(), ks.float()) * scale
    probs = torch.softmax(scores, dim=-1)
    o = torch.einsum("thk,tkhd->thd", probs, vs.float())
    y = (o * torch.sigmoid(gf.float())).to(torch.bfloat16)
    y.backward(dy)


def _cuda_step(q, k, v, idx, dy, gate, scale):
    _, pre_o, lse = k31_dsa_sparse_fwd_recompute(q, k, v, idx, scale=scale, gate=gate)
    return k31_dsa_sparse_bwd(q, k, v, idx, pre_o, lse, dy, scale=scale, gate=gate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--charts-dir",
        type=pathlib.Path,
        default=pathlib.Path("docs/assets/validation/kimi-k31-dsa-sparse-bwd"),
    )
    args = parser.parse_args()
    args.charts_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running K3.1 DSA sparse backward validation on {gpu_name}")

    # 1. Parity matrix (CUDA vs golden 0-bit diff + multi-run determinism)
    parity_cases = [
        ("Expanded MLA\n192/128\nGated", 8, 24, 4, 4, 192, 128, 12, True),
        ("Absorbed MLA\n576/512\nH_kv=1", 6, 16, 4, 1, 576, 512, 10, True),
        ("GQA Masked\n128/128\n-1 slots", 7, 20, 8, 2, 128, 128, 16, False),
        ("Unaligned\n73/55\nGated", 5, 13, 4, 2, 73, 55, 8, True),
    ]
    bit_diffs = []
    for name, t, s_kv, h, h_kv, dqk, dv, ks, gated in parity_cases:
        g = torch.Generator(device="cuda").manual_seed(dqk * 17 + t)
        q = torch.randn((t, h, dqk), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
        k = torch.randn((s_kv, h_kv, dqk), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
        v = torch.randn((s_kv, h_kv, dv), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
        dy = torch.randn((t, h, dv), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
        gate = (
            torch.randn((t, h, dv), generator=g, device="cuda", dtype=torch.bfloat16)
            if gated
            else None
        )
        idx = torch.randint(0, s_kv, (t, ks), device="cuda", dtype=torch.int32)
        if not gated:
            idx[0, :] = -1
        scale = 1.0 / math.sqrt(dqk)
        yc, pc, lc = k31_dsa_sparse_fwd_recompute(q, k, v, idx, scale=scale, gate=gate)
        yg, pg, lg = golden_dsa_sparse_fwd_recompute(q, k, v, idx, scale=scale, gate=gate)
        dqc, dkc, dvc, dgc = k31_dsa_sparse_bwd(q, k, v, idx, pc, lc, dy, scale=scale, gate=gate)
        dqg, dkg, dvg, dgg = golden_dsa_sparse_bwd(q, k, v, idx, pg, lg, dy, scale=scale, gate=gate)
        diffs = (
            int((yc.view(torch.int16) != yg.view(torch.int16)).sum().item())
            + int((dqc.view(torch.int16) != dqg.view(torch.int16)).sum().item())
            + int((dkc.view(torch.int16) != dkg.view(torch.int16)).sum().item())
            + int((dvc.view(torch.int16) != dvg.view(torch.int16)).sum().item())
        )
        if gated:
            assert dgc is not None and dgg is not None
            diffs += int((dgc.view(torch.int16) != dgg.view(torch.int16)).sum().item())
        assert diffs == 0, f"Bit diff on {name}: {diffs}"
        bit_diffs.append(diffs)

    # 2. Determinism check at K=2048, S_kv=2560 (>2048 valid keys) across 10 repeats
    t_det, s_det, h_det, hkv_det, dqk_det, dv_det, k_det = 32, 2560, 16, 1, 192, 128, 2048
    g = torch.Generator(device="cuda").manual_seed(92418)
    qd = (
        torch.randn((t_det, h_det, dqk_det), generator=g, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    kd = (
        torch.randn((s_det, hkv_det, dqk_det), generator=g, device="cuda", dtype=torch.bfloat16)
        * 0.1
    )
    vd = (
        torch.randn((s_det, hkv_det, dv_det), generator=g, device="cuda", dtype=torch.bfloat16)
        * 0.1
    )
    gd = torch.randn((t_det, h_det, dv_det), generator=g, device="cuda", dtype=torch.bfloat16)
    dyd = (
        torch.randn((t_det, h_det, dv_det), generator=g, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    idxd = torch.randint(0, s_det, (t_det, k_det), device="cuda", dtype=torch.int32)
    sc_det = 1.0 / math.sqrt(dqk_det)
    _, pre_d, lse_d = k31_dsa_sparse_fwd_recompute(qd, kd, vd, idxd, scale=sc_det, gate=gd)
    base_bwd = k31_dsa_sparse_bwd(qd, kd, vd, idxd, pre_d, lse_d, dyd, scale=sc_det, gate=gd)
    for _ in range(10):
        cur = k31_dsa_sparse_bwd(qd, kd, vd, idxd, pre_d, lse_d, dyd, scale=sc_det, gate=gd)
        for a, b in zip(base_bwd, cur, strict=True):
            assert a is not None and b is not None
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    print("All parity & 10-run K=2048 S_kv=2560 determinism checks: 0 bit diff")

    # 3. Performance sweep (K3.1 Gated MLA D_qk=192, D_v=128, H=96, H_kv=1 or H_kv=96)
    configs = [
        ("T=16, K=512\nH=96, H_kv=1", 16, 2560, 96, 1, 192, 128, 512),
        ("T=32, K=1024\nH=96, H_kv=1", 32, 2560, 96, 1, 192, 128, 1024),
        ("T=32, K=2048\nH=96, H_kv=1", 32, 2560, 96, 1, 192, 128, 2048),
        ("T=64, K=2048\nH=96, H_kv=1", 64, 4096, 96, 1, 192, 128, 2048),
        ("T=32, K=2048\nH=96, H_kv=16", 32, 2560, 96, 16, 192, 128, 2048),
    ]
    step_us_list = []
    fwd_us_list, bwd_us_list, eager_us_list, bw_tbps_list = [], [], [], []
    for label, t, s_kv, h, h_kv, dqk, dv, ks in configs:
        q = torch.randn((t, h, dqk), device="cuda", dtype=torch.bfloat16) * 0.1
        k = torch.randn((s_kv, h_kv, dqk), device="cuda", dtype=torch.bfloat16) * 0.1
        v = torch.randn((s_kv, h_kv, dv), device="cuda", dtype=torch.bfloat16) * 0.1
        gate = torch.randn((t, h, dv), device="cuda", dtype=torch.bfloat16)
        dy = torch.randn((t, h, dv), device="cuda", dtype=torch.bfloat16) * 0.1
        idx = torch.randint(0, s_kv, (t, ks), device="cuda", dtype=torch.int32)
        sc = 1.0 / math.sqrt(dqk)

        fwd_us = _bench_us(
            lambda qq=q, kk=k, vv=v, ii=idx, gg=gate, ss=sc: k31_dsa_sparse_fwd_recompute(
                qq, kk, vv, ii, scale=ss, gate=gg
            )
        )
        _, pre_o, lse = k31_dsa_sparse_fwd_recompute(q, k, v, idx, scale=sc, gate=gate)
        bwd_us = _bench_us(
            lambda qq=q, kk=k, vv=v, ii=idx, po=pre_o, ls=lse, d=dy, gg=gate, ss=sc: (
                k31_dsa_sparse_bwd(qq, kk, vv, ii, po, ls, d, scale=ss, gate=gg)
            )
        )
        step_us = _bench_us(
            lambda qq=q, kk=k, vv=v, ii=idx, d=dy, gg=gate, ss=sc: _cuda_step(
                qq, kk, vv, ii, d, gg, ss
            ),
            warmup=5,
            iters=15,
        )
        step_us_list.append(step_us)
        # Eager baseline (only compare on configs that fit comfortably without OOM)
        try:
            eager_us = _bench_us(
                lambda qq=q, kk=k, vv=v, ii=idx, d=dy, gg=gate, ss=sc: _eager_sparse_bwd(
                    qq, kk, vv, ii, d, gg, ss
                ),
                warmup=5,
                iters=15,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            eager_us = float("nan")

        # Approximate logical sparse attention bytes touched in backward (Q,K,V,dO,P,dS)
        logical_bytes = (
            t * h * ks * (dqk + dv) * 2  # K,V reads in dQ stage + Q,dO reads in dKV stage
            + t * h * ks * 8 * 2  # P,dS FP32 write + read
        )
        tbps = (logical_bytes / (bwd_us * 1e-6)) / 1e12
        fwd_us_list.append(fwd_us)
        bwd_us_list.append(bwd_us)
        eager_us_list.append(eager_us)
        bw_tbps_list.append(tbps)
        sp = eager_us / step_us if np.isfinite(eager_us) else float("nan")
        print(
            f"{label.replace(chr(10), ' ')}: fwd={fwd_us:.1f} us, bwd={bwd_us:.1f} us, "
            f"cuda_step={step_us:.1f} us, eager_step={eager_us:.1f} us ({sp:.2f}x), "
            f"logical_bw={tbps:.2f} TB/s"
        )
        del q, k, v, gate, dy, idx, pre_o, lse
        torch.cuda.empty_cache()

    # Chart 1: Parity & Zero-Atomic Determinism
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=160)
    p_names = [c[0] for c in parity_cases] + ["10x Repeat\nK=2048\nS_kv=2560"]
    y_pass = [1] * len(p_names)
    bars = ax1.bar(p_names, y_pass, color="#059669", width=0.52)
    ax1.tick_params(axis="x", labelsize=8.0)
    for b in bars:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            0.5,
            "PASS\n0 bit diff",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, 1.25)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["FAIL", "PASS"])
    ax1.set_title("Bitwise Parity (CUDA vs FP32 Golden & 10-Run Repeat)")
    ax1.grid(axis="y", alpha=0.3)

    # Right subplot: Forward Recompute vs Zero-Atomic Backward latency split
    xc = np.arange(len(configs))
    w = 0.36
    ax2.bar(
        xc - w / 2,
        [u / 1e3 for u in fwd_us_list],
        w,
        label="Deterministic Fwd Recompute",
        color="#2563eb",
    )
    ax2.bar(
        xc + w / 2,
        [u / 1e3 for u in bwd_us_list],
        w,
        label="Zero-Atomic CSR Backward",
        color="#7c3aed",
    )
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in configs], fontsize=7.8)
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("Kimi-K3.1 Gated DSA (H=96, D_qk=192, D_v=128) Fwd vs Bwd")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)
    for i, (fu, bu) in enumerate(zip(fwd_us_list, bwd_us_list, strict=True)):
        ax2.text(i - w / 2, fu / 1e3 + 0.05, f"{fu / 1e3:.2f}", ha="center", fontsize=7.8)
        ax2.text(
            i + w / 2,
            bu / 1e3 + 0.05,
            f"{bu / 1e3:.2f}",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
        )
    fig.suptitle(
        f"RFC #924 Item 18: Deterministic DSA Sparse Backward on {gpu_name}", fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(args.charts_dir / "dsabwd-parity.png")
    plt.close(fig)

    # Chart 2: Speedup vs PyTorch Eager Sparse Autograd
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)
    valid_idx = [i for i, eu in enumerate(eager_us_list) if np.isfinite(eu)]
    xv = np.arange(len(valid_idx))
    cuda_ms = [step_us_list[i] / 1e3 for i in valid_idx]
    eager_ms = [eager_us_list[i] / 1e3 for i in valid_idx]
    speedups = [eager_us_list[i] / step_us_list[i] for i in valid_idx]

    ax1.bar(xv - w / 2, cuda_ms, w, label="CUDA DSA Fwd+Bwd", color="#059669")
    ax1.bar(xv + w / 2, eager_ms, w, label="PyTorch Eager Sparse Autograd", color="#94a3b8")
    ax1.set_yscale("log")
    ax1.set_xticks(xv)
    ax1.set_xticklabels([configs[i][0] for i in valid_idx], fontsize=8)
    ax1.set_ylabel("Fwd+Bwd Latency (ms, log scale)")
    ax1.set_title("Deterministic CUDA Fwd+Bwd vs PyTorch Eager Autograd")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)
    for i, (cm, em) in enumerate(zip(cuda_ms, eager_ms, strict=True)):
        ax1.text(i - w / 2, cm * 1.18, f"{cm:.2f}ms", ha="center", fontsize=7.8, fontweight="bold")
        ax1.text(i + w / 2, em * 1.18, f"{em:.1f}ms", ha="center", fontsize=7.8)

    b_sp = ax2.bar(xv, speedups, color="#2563eb", width=0.52)
    ax2.set_xticks(xv)
    ax2.set_xticklabels([configs[i][0] for i in valid_idx], fontsize=8)
    ax2.set_ylabel("Speedup over PyTorch Eager (x)")
    ax2.set_title("Zero-Atomic DSA Fwd+Bwd Speedup (K3.1 H=96)")
    ax2.set_ylim(0, max(speedups) * 1.25 if speedups else 10)
    ax2.grid(axis="y", alpha=0.3)
    for b, sp in zip(b_sp, speedups, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            sp + max(speedups) * 0.03,
            f"{sp:.1f}x",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
        )
    fig.suptitle(
        f"RFC #924 Item 18: DSA Sparse Backward Performance on {gpu_name}", fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(args.charts_dir / "dsabwd-perf.png")
    plt.close(fig)

    # Chart 3: Effective Logical Memory Throughput & Key-Count Scaling
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=160)
    labels_all = [c[0] for c in configs]
    bars = ax.bar(np.arange(len(configs)), bw_tbps_list, color="#0891b2", width=0.55)
    ax.set_xticks(np.arange(len(configs)))
    ax.set_xticklabels(labels_all, fontsize=8.5)
    ax.set_ylabel("Effective Sparse Gather/Scatter Throughput (TB/s)")
    ax.set_title(f"Kimi-K3.1 Zero-Atomic DSA Sparse Backward Logical Throughput ({gpu_name})")
    ax.set_ylim(0, max(bw_tbps_list) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    for b, bw in zip(bars, bw_tbps_list, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            bw + max(bw_tbps_list) * 0.03,
            f"{bw:.2f} TB/s",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(args.charts_dir / "dsabwd-scaling.png")
    plt.close(fig)
    print("Saved charts to", args.charts_dir)


if __name__ == "__main__":
    main()
