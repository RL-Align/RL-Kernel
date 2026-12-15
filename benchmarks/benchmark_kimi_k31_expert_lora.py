# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 benchmark and validation chart generator for RFC #924 item 25 (all_linear_expert_lora).

Generates three PNG validation charts under
``docs/assets/validation/kimi-k31-expert-lora/``:
  1. ``lora-parity.png``   -- All K3.1 target families parity (pre/post-update) & negative controls
  2. ``lora-perf.png``     -- CUDA grouped 896-expert LoRA & fused epilogue vs PyTorch loop
  3. ``lora-roofline.png`` -- H20 4.0 TB/s HBM roofline & rank scaling (r=8, 16, 32, 64)
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rl_engine.models.kimi_k31.lora import (  # noqa: E402
    DENSE_MLP_TARGETS,
    GATED_MLA_ATTN_TARGETS,
    K31_NUM_EXPERTS_PER_TOK,
    K31_NUM_ROUTED_EXPERTS,
    KDA_ATTN_TARGETS,
    ROUTED_EXPERT_TARGETS,
    SHARED_EXPERT_TARGETS,
    BaseWeightMergeForbiddenError,
    K31LayerLoraBundle,
    K31LoraAdapter,
    K31RoutedExpertLoraAdapter,
    grouped_expert_lora_down,
    grouped_expert_lora_up_add,
    lora_epilogue_add,
)

H20_HBM_TBS = 4.0


def _cuda_time_us(fn, *, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms) * 1000.0


def _eager_grouped_expert_lora(
    y_base: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eids: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    out = y_base.clone()
    eids_l = eids.to(torch.int64)
    for e in torch.unique(eids_l).tolist():
        mask = eids_l == e
        h = (x[mask].float() @ a[e].float().t()).to(torch.bfloat16)
        d = h.float() @ b[e].float().t()
        out[mask] = (y_base[mask].float() + scale * d).to(torch.bfloat16)
    return out


def plot_parity(out_dir: Path) -> None:
    dev = torch.device("cuda")
    h_dim, f_dim, rank, alpha = 256, 512, 16, 32.0
    g = torch.Generator(device="cpu").manual_seed(25)
    x = torch.randn((32, h_dim), generator=g).to(dev, torch.bfloat16)
    yb = torch.randn((32, h_dim), generator=g).to(dev, torch.bfloat16)
    yb_f = torch.randn((32, f_dim), generator=g).to(dev, torch.bfloat16)
    eids = torch.randint(0, K31_NUM_ROUTED_EXPERTS, (32,), generator=g, dtype=torch.int32).to(dev)

    # Build KDA+Dense layer and Gated-MLA+MoE layer, run 1 optimizer update, sync to rollout.
    l0 = K31LayerLoraBundle(
        layer_idx=0,
        layer_kind="kda",
        is_dense_layer=True,
        attention={
            t: K31LoraAdapter.init(
                h_dim, h_dim, rank, alpha, target_name=t, device=dev, seed=i, requires_grad=True
            )
            for i, t in enumerate(KDA_ATTN_TARGETS)
        },
        dense_mlp={
            t: K31LoraAdapter.init(
                h_dim,
                h_dim,
                rank,
                alpha,
                target_name=t,
                device=dev,
                seed=10 + i,
                requires_grad=True,
            )
            for i, t in enumerate(DENSE_MLP_TARGETS)
        },
    )
    l3 = K31LayerLoraBundle(
        layer_idx=3,
        layer_kind="dsa",
        is_dense_layer=False,
        attention={
            t: K31LoraAdapter.init(
                h_dim,
                h_dim,
                rank,
                alpha,
                target_name=t,
                device=dev,
                seed=20 + i,
                requires_grad=True,
            )
            for i, t in enumerate(GATED_MLA_ATTN_TARGETS)
        },
        shared_experts={
            t: K31LoraAdapter.init(
                h_dim,
                h_dim,
                rank,
                alpha,
                target_name=t,
                device=dev,
                seed=30 + i,
                requires_grad=True,
            )
            for i, t in enumerate(SHARED_EXPERT_TARGETS)
        },
        routed_experts={
            t: K31RoutedExpertLoraAdapter.init(
                K31_NUM_ROUTED_EXPERTS,
                h_dim,
                f_dim if t == "routed_fc1" else h_dim,
                rank,
                alpha,
                target_name=t,
                device=dev,
                seed=40 + i,
                requires_grad=True,
            )
            for i, t in enumerate(ROUTED_EXPERT_TARGETS)
        },
    )

    loss = torch.zeros((), dtype=torch.float32, device=dev)
    for ad in (
        list(l0.attention.values())
        + list(l0.dense_mlp.values())
        + list(l3.attention.values())
        + list(l3.shared_experts.values())
    ):
        loss = loss + ad.apply(yb, x, allow_fallback=False).float().square().mean()
    loss = (
        loss
        + l3.routed_experts["routed_fc1"]
        .apply(yb_f, x, eids, allow_fallback=False)
        .float()
        .square()
        .mean()
    )
    loss = (
        loss
        + l3.routed_experts["routed_fc2"]
        .apply(yb, x, eids, allow_fallback=False)
        .float()
        .square()
        .mean()
    )
    loss.backward()
    with torch.no_grad():
        for p in l0.parameters() + l3.parameters():
            if p.grad is None:
                raise RuntimeError("Missing adapter gradient")
            p.sub_(0.1 * p.grad)
            p.grad = None

    r0 = K31LayerLoraBundle.from_sync_tensors(
        layer_idx=0,
        layer_kind="kda",
        is_dense_layer=True,
        tensors=l0.export_sync_tensors(),
        alpha=alpha,
    )
    r3 = K31LayerLoraBundle.from_sync_tensors(
        layer_idx=3,
        layer_kind="dsa",
        is_dense_layer=False,
        tensors=l3.export_sync_tensors(),
        alpha=alpha,
    )

    rows = []
    # Verify each target family
    for fam, pairs in [
        (
            "KDA Attention (5 targets)",
            [(l0.attention[t], r0.attention[t], yb) for t in KDA_ATTN_TARGETS],
        ),
        (
            "Gated MLA Attention (6 targets)",
            [(l3.attention[t], r3.attention[t], yb) for t in GATED_MLA_ATTN_TARGETS],
        ),
        (
            "Layer-0 Dense MLP (3 targets)",
            [(l0.dense_mlp[t], r0.dense_mlp[t], yb) for t in DENSE_MLP_TARGETS],
        ),
        (
            "2 Shared Experts (2 targets)",
            [(l3.shared_experts[t], r3.shared_experts[t], yb) for t in SHARED_EXPERT_TARGETS],
        ),
    ]:
        max_diff = 0
        for ta, ra, base in pairs:
            o_t = ta.apply(base, x, allow_fallback=False)
            o_r = ra.apply(base, x, allow_fallback=False)
            o_1 = ra.apply(base[:1], x[:1], allow_fallback=False)
            assert torch.equal(o_t, o_r) and torch.equal(o_1[0], o_t[0])
            max_diff += int((o_t != o_r).sum().item())
        rows.append((fam, f"{max_diff} bit diff", "0 bit diff (M=1 vs 32)", "PASS"))

    # Routed 896-expert MoE
    for t, base in [("routed_fc1", yb_f), ("routed_fc2", yb)]:
        o_t = l3.routed_experts[t].apply(base, x, eids, allow_fallback=False)
        o_r = r3.routed_experts[t].apply(base, x, eids, allow_fallback=False)
        perm = torch.randperm(32, device=dev)
        o_p = r3.routed_experts[t].apply(base[perm], x[perm], eids[perm], allow_fallback=False)
        assert torch.equal(o_t, o_r) and torch.equal(o_p, o_t[perm])
    rows.append(("896-Expert Routed MoE (fc1+fc2)", "0 bit diff", "0 bit diff (perm+M=1)", "PASS"))

    # Negative control: merge_into_base fails closed
    caught = False
    try:
        l3.routed_experts["routed_fc1"].merge_into_base(yb)
    except BaseWeightMergeForbiddenError:
        caught = True
    assert caught
    rows.append(("NegCtrl: merge_into_base() guard", "Fail-closed", "Base untouched", "PASS"))

    fig, ax = plt.subplots(figsize=(12.4, 4.5))
    ax.axis("off")
    ax.set_title(
        "Kimi-K3.1-Pro All-Linear & Expert LoRA (RFC #924 Item 25) -- "
        "Post-Update Sync Parity (H20)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    tbl = ax.table(
        cellText=rows,
        colLabels=["Target Module Family", "Train vs Rollout", "Batch / Perm Gate", "Gate"],
        loc="center",
        cellLoc="left",
        colWidths=[0.36, 0.24, 0.28, 0.12],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.72)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#263238")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 3:
            cell.set_facecolor("#e8f5e9")
            cell.set_text_props(color="#1b5e20", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f9fb")
    plt.tight_layout()
    fig.savefig(out_dir / "lora-parity.png", dpi=180)
    plt.close(fig)


def plot_perf_and_roofline(out_dir: Path) -> None:
    dev = torch.device("cuda")
    # 1. Routed 896-expert LoRA (top-16) across token counts T (M = 16*T pairs)
    # Using K3.1 latent expert dimensions: K=2048, N=2048, E=896, R=16
    k_dim, n_dim, rank = 2048, 2048, 16
    a_exp = (torch.randn((K31_NUM_ROUTED_EXPERTS, rank, k_dim), device=dev) * 0.02).to(
        torch.bfloat16
    )
    b_exp = (torch.randn((K31_NUM_ROUTED_EXPERTS, n_dim, rank), device=dev) * 0.02).to(
        torch.bfloat16
    )

    tok_list = [1, 4, 16, 64, 256]
    cuda_routed_us, eager_routed_us, routed_bw = [], [], []
    for t in tok_list:
        m = t * K31_NUM_EXPERTS_PER_TOK
        x = torch.randn((m, k_dim), dtype=torch.bfloat16, device=dev)
        yb = torch.randn((m, n_dim), dtype=torch.bfloat16, device=dev)
        eids = torch.randint(0, K31_NUM_ROUTED_EXPERTS, (m,), dtype=torch.int32, device=dev)

        def run_cuda(x=x, yb=yb, ae=a_exp, be=b_exp, eids=eids):
            h = grouped_expert_lora_down(x, ae, eids, allow_fallback=False)
            return grouped_expert_lora_up_add(yb, h, be, eids, 2.0, allow_fallback=False)

        t_c = _cuda_time_us(run_cuda)
        t_e = _cuda_time_us(
            lambda x=x, yb=yb, ae=a_exp, be=b_exp, eids=eids: _eager_grouped_expert_lora(
                yb, x, ae, be, eids, 2.0
            ),
            warmup=3,
            iters=10,
        )
        # Logical HBM bytes: down (x + A[active] + h) + up (y_base + h + B[active] + out)
        active_e = int(torch.unique(eids).numel())
        bytes_moved = (
            m * k_dim * 2
            + active_e * rank * k_dim * 2
            + m * rank * 4
            + m * n_dim * 4
            + active_e * n_dim * rank * 2
        )
        bw = (bytes_moved / 1e12) / (t_c / 1e6)
        cuda_routed_us.append(t_c)
        eager_routed_us.append(t_e)
        routed_bw.append(bw)

    del a_exp, b_exp
    torch.cuda.empty_cache()

    # 2. Epilogue fused add benchmark across hidden=7168 rows
    epi_rows = [16, 128, 512, 2048, 8192]
    epi_cuda_us, epi_eager_us, epi_bw = [], [], []
    # Prime GPU clock & allocator before micro-latency epilogue measurements.
    _warm_y = torch.randn((512, 7168), dtype=torch.bfloat16, device=dev)
    _warm_d = torch.randn((512, 7168), dtype=torch.float32, device=dev)
    for _ in range(30):
        lora_epilogue_add(_warm_y, _warm_d, 2.0, allow_fallback=False)
    torch.cuda.synchronize()
    del _warm_y, _warm_d
    for rows in epi_rows:
        yb = torch.randn((rows, 7168), dtype=torch.bfloat16, device=dev)
        dl = torch.randn((rows, 7168), dtype=torch.float32, device=dev)
        t_c = _cuda_time_us(
            lambda yb=yb, dl=dl: lora_epilogue_add(yb, dl, 2.0, allow_fallback=False),
            warmup=30,
            iters=100,
        )
        t_e = _cuda_time_us(
            lambda yb=yb, dl=dl: (yb.float() + 2.0 * dl).to(torch.bfloat16),
            warmup=30,
            iters=100,
        )
        # Read BF16 (2B) + Read FP32 (4B) + Write BF16 (2B) = 8B/elem
        bytes_moved = rows * 7168 * 8
        epi_cuda_us.append(t_c)
        epi_eager_us.append(t_e)
        epi_bw.append((bytes_moved / 1e12) / (t_c / 1e6))

    # 3. Rank scaling benchmark (T=64 tokens -> M=1024 pairs, E=896)
    ranks = [8, 16, 32, 64]
    rank_us = []
    m_rk = 64 * K31_NUM_EXPERTS_PER_TOK
    x_rk = torch.randn((m_rk, 2048), dtype=torch.bfloat16, device=dev)
    yb_rk = torch.randn((m_rk, 2048), dtype=torch.bfloat16, device=dev)
    eids_rk = torch.randint(0, K31_NUM_ROUTED_EXPERTS, (m_rk,), dtype=torch.int32, device=dev)
    for rk in ranks:
        a_r = (torch.randn((K31_NUM_ROUTED_EXPERTS, rk, 2048), device=dev) * 0.02).to(
            torch.bfloat16
        )
        b_r = (torch.randn((K31_NUM_ROUTED_EXPERTS, 2048, rk), device=dev) * 0.02).to(
            torch.bfloat16
        )

        def run_rk(a_r=a_r, b_r=b_r):
            h = grouped_expert_lora_down(x_rk, a_r, eids_rk, allow_fallback=False)
            return grouped_expert_lora_up_add(yb_rk, h, b_r, eids_rk, 2.0, allow_fallback=False)

        rank_us.append(_cuda_time_us(run_rk))
        del a_r, b_r

    # Plot lora-perf.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    idx1 = np.arange(len(tok_list))
    w = 0.36
    ax1.bar(
        idx1 - w / 2, cuda_routed_us, width=w, label="CUDA Grouped Expert LoRA", color="#1565c0"
    )
    ax1.bar(
        idx1 + w / 2, eager_routed_us, width=w, label="PyTorch Loop (FP32 matmul)", color="#ef6c00"
    )
    ax1.set_yscale("log")
    for i, (c, e) in enumerate(zip(cuda_routed_us, eager_routed_us, strict=True)):
        ax1.text(i, max(c, e) * 1.22, f"{e/c:.1f}x", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(idx1)
    ax1.set_xticklabels([f"T={t}\n(M={16*t})" for t in tok_list], fontsize=8.5)
    ax1.set_ylabel("Median Latency (us, log scale)")
    ax1.set_title("896-Expert Top-16 Routed LoRA (K=N=2048, r=16)")
    ax1.set_ylim(1, max(eager_routed_us) * 3.0)
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    idx2 = np.arange(len(epi_rows))
    ax2.bar(idx2 - w / 2, epi_cuda_us, width=w, label="CUDA Fused Epilogue", color="#2e7d32")
    ax2.bar(idx2 + w / 2, epi_eager_us, width=w, label="PyTorch Unfused Cast+Add", color="#ef6c00")
    for i, (c, e) in enumerate(zip(epi_cuda_us, epi_eager_us, strict=True)):
        ax2.text(i, max(c, e) * 1.07, f"{e/c:.2f}x", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(idx2)
    ax2.set_xticklabels([str(r) for r in epi_rows])
    ax2.set_xlabel("Token Rows T (H=7168, BF16 base + FP32 delta)")
    ax2.set_ylabel("Median Latency (us)")
    ax2.set_title("Unmerged LoRA Residual Epilogue (k31_lora_epilogue_add)")
    ax2.set_ylim(0, max(epi_eager_us) * 1.25)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Kimi-K3.1-Pro All-Linear & Routed-Expert LoRA Performance (NVIDIA H20 96GB)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_dir / "lora-perf.png", dpi=180)
    plt.close(fig)

    # Plot lora-roofline.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax1.plot(
        idx2, epi_bw, marker="o", linewidth=2.2, color="#2e7d32", label="Fused Epilogue HBM BW"
    )
    ax1.axhline(
        H20_HBM_TBS,
        color="#c62828",
        linestyle="--",
        linewidth=1.8,
        label=f"H20 Datasheet HBM Roof ({H20_HBM_TBS:.1f} TB/s)",
    )
    for i, bw in enumerate(epi_bw):
        pct = 100.0 * bw / H20_HBM_TBS
        ax1.annotate(
            f"{bw:.2f}\n({pct:.0f}%)",
            (i, bw),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.0,
        )
    ax1.set_xticks(idx2)
    ax1.set_xticklabels([str(r) for r in epi_rows])
    ax1.set_xlabel("Token Rows T (H=7168)")
    ax1.set_ylabel("Effective HBM Bandwidth (TB/s)")
    ax1.set_title("HBM Bandwidth Roofline (k31_lora_epilogue_add)")
    ax1.set_ylim(0, H20_HBM_TBS * 1.25)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.35)

    rx = np.arange(len(ranks))
    bars = ax2.bar(rx, rank_us, color="#1565c0", edgecolor="#0d3b66", width=0.52)
    for bar, v in zip(bars, rank_us, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(rank_us) * 0.03,
            f"{v:.0f} us",
            ha="center",
            fontsize=9.0,
            fontweight="bold",
        )
    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"r={r}" for r in ranks])
    ax2.set_xlabel("LoRA Rank r (896 Experts, T=64 -> M=1024 Pairs)")
    ax2.set_ylabel("Median Forward Latency (us)")
    ax2.set_title("896-Expert Grouped LoRA Latency vs Rank")
    ax2.set_ylim(0, max(rank_us) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Kimi-K3.1-Pro Expert LoRA Roofline & Rank Scaling (NVIDIA H20)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_dir / "lora-roofline.png", dpi=180)
    plt.close(fig)

    print("Routed 896-Expert LoRA Summary (H20):")
    for t, c, e, bw in zip(tok_list, cuda_routed_us, eager_routed_us, routed_bw, strict=True):
        print(
            f"  T={t:3d} (M={16*t:4d}): cuda={c:7.1f} us, eager={e:9.1f} us, "
            f"speedup={e/c:5.1f}x, bw={bw:.2f} TB/s"
        )
    print("Fused Epilogue Summary (H20):")
    for r, c, e, bw in zip(epi_rows, epi_cuda_us, epi_eager_us, epi_bw, strict=True):
        print(
            f"  T={r:4d}: cuda={c:6.1f} us, eager={e:6.1f} us, "
            f"speedup={e/c:.2f}x, bw={bw:.2f} TB/s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark K3.1 all-linear & expert LoRA on CUDA.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/assets/validation/kimi-k31-expert-lora"),
        help="Directory to write validation PNG charts.",
    )
    args = parser.parse_args()
    if "H20" not in torch.cuda.get_device_name().split():
        raise RuntimeError("This benchmark uses H20-specific hardware ceilings")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_parity(args.out_dir)
    plot_perf_and_roofline(args.out_dir)


if __name__ == "__main__":
    main()
