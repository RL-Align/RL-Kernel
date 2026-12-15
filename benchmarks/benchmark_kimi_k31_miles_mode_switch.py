# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 benchmark & visualization charts for Kimi-K3.1 item 42 (miles_mode_switch).

Generates three charts under docs/assets/validation/kimi-k31-miles-mode-switch/:
  1. milesmode-parity.png   -- Consistency: OFF/AUDIT/STRICT gates & batch-invariance parity
  2. milesmode-perf.png     -- Performance: latency, bandwidth TB/s & speedup vs PyTorch
  3. milesmode-roofline.png -- NVIDIA H20 (SM90) Roofline diagram (OI vs GOps/s)
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from rl_engine.integrations.miles.k31_mode_switch import (  # noqa: E402
    MilesModeSwitchError,
    compare_independent_logprobs,
    compare_independent_logprobs_ref,
    has_cuda_kernels,
    independent_selected_logp,
    miles_k31_mode_context,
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


def _pytorch_selected_logp(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits.float(), dim=-1)
    return lp.gather(1, token_ids.unsqueeze(-1)).squeeze(-1)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    if "H20" not in gpu_name.split() or not has_cuda_kernels():
        raise RuntimeError("H20 and native CUDA audit kernels required")
    out_dir = Path("docs/assets/validation/kimi-k31-miles-mode-switch")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consistency & Mode Policy Matrix
    torch.manual_seed(42)
    # Separate projections model independent trainer and rollout forwards on a fixed fixture.
    hidden = torch.randn((64, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((128, 20480), device="cuda", dtype=torch.bfloat16)
    logits = hidden @ weight
    toks = torch.randint(0, 20480, (64,), device="cuda", dtype=torch.int64)
    rollout_lp, _ = independent_selected_logp(hidden @ weight, toks)

    cases: list[tuple[str, int, str]] = []

    # (1) Non-K3.1 passthrough
    with miles_k31_mode_context("strict", "Qwen/Qwen3-32B") as sw:
        p = sw.audit_step_logprobs(trainer_logits=logits, token_ids=toks, rollout_logp=rollout_lp)
        cases.append(("Non-K3.1\nPassthrough", 0 if p.passthrough else 1, "PASS: zero regression"))

    # (2) OFF/native mode
    with miles_k31_mode_context("off", "moonshotai/Kimi-K3.1-Pro") as sw:
        p = sw.audit_step_logprobs(trainer_logits=logits, token_ids=toks, rollout_logp=rollout_lp)
        cases.append(
            ("K3.1 Mode\nOFF / Native", 0 if p.passthrough else 1, "PASS: opt-in disabled")
        )

    # (3) STRICT aligned independent recompute
    with miles_k31_mode_context("strict", "moonshotai/Kimi-K3.1-Pro") as sw:
        p = sw.audit_step_logprobs(trainer_logits=logits, token_ids=toks, rollout_logp=rollout_lp)
        assert p.logp_audit is not None
        ok = p.strict_gate_passed and p.logp_audit["bitwise_mismatches"] == 0
        cases.append(("K3.1 STRICT\nAligned Logp", 0 if ok else 1, "PASS: 0-bit exact"))

    # (4) Batch-size & row-order invariance (B=1 vs B=64)
    lp1, _ = independent_selected_logp(logits[11:12].contiguous(), toks[11:12].contiguous())
    inv_ok = torch.equal(lp1.view(torch.int32), rollout_lp[11:12].view(torch.int32))
    cases.append(("B=1 vs B=64\nBatch Invar.", 0 if inv_ok else 1, "PASS: 0-bit invariant"))

    # (5) Aliased / reused rollout logp rejected fail-closed
    alias_caught = False
    try:
        compare_independent_logprobs(rollout_lp, rollout_lp, require_independent_storage=True)
    except MilesModeSwitchError:
        alias_caught = True
    cases.append(("Reused Logp\nAlias Gate", 0 if alias_caught else 1, "rejected_aliased_ptr"))

    # (6) STRICT rejects drifted logp
    drifted = rollout_lp.clone()
    drifted[17] += 2e-3
    drift_caught = False
    with miles_k31_mode_context("strict", "moonshotai/Kimi-K3.1-Pro") as sw:
        try:
            sw.audit_step_logprobs(trainer_logits=logits, token_ids=toks, rollout_logp=drifted)
        except MilesModeSwitchError:
            drift_caught = True
    cases.append(("STRICT Drift\nGate (2e-3)", 0 if drift_caught else 1, "rejected_logp_drift"))

    # (7) STRICT rejects fallback
    fb_caught = False
    with miles_k31_mode_context("strict", "moonshotai/Kimi-K3.1-Pro") as sw:
        try:
            sw.record_fallback("dsa_attn", "eager_fallback")
        except MilesModeSwitchError:
            fb_caught = True
    cases.append(("STRICT Mode\nFallback Gate", 0 if fb_caught else 1, "rejected_fallback"))

    print(f"=== Item 42 Miles Mode Switch Matrix on {gpu_name} ===")
    if any(code for _, code, _ in cases):
        raise RuntimeError(f"mode gate failures: {[lbl for lbl, code, _ in cases if code]}")
    for lbl, _, note in cases:
        print(f"  {lbl.replace(chr(10), ' '):26s} -> {note}")

    # 2. Performance & Roofline Benchmarks (Pure GPU kernel timing)
    from rl_engine import _C as c_ext

    perf_rows: list[dict[str, float | str]] = []
    print(f"\n=== Item 42 Kernel Benchmarks on {gpu_name} ===")

    def _rec(label: str, cuda_fn, base_fn, total_bytes: int, total_ops: int) -> None:
        t_c = _bench_us(cuda_fn)
        t_b = _bench_us(base_fn)
        bw = (total_bytes / (t_c * 1e-6)) / 1e12
        gops = (total_ops / (t_c * 1e-6)) / 1e9
        oi = total_ops / max(total_bytes, 1)
        roof = min(H20_HBM_BW_GBS * oi, H20_FP32_TFLOPS * 1e3)
        eff = 100.0 * gops / max(roof, 1e-9)
        sp = t_b / max(t_c, 1e-9)
        perf_rows.append(
            {
                "label": label,
                "cuda_us": t_c,
                "base_us": t_b,
                "speedup": sp,
                "bw_tbs": bw,
                "oi": oi,
                "gops": gops,
                "eff_pct": eff,
            }
        )
        print(
            f"  {label:30s}: CUDA={t_c:7.1f} us | Base={t_b:8.1f} us | "
            f"{sp:6.2f}x | {bw:.2f} TB/s | OI={oi:.3f} | {gops:.1f} GOps/s ({eff:.1f}% roof)"
        )

    # Kimi-K3.1 exact vocab = 163840 across TP8 (20480), TP4 (40960), TP2 (81920), TP1 (163840)
    for tokens, vocab, tag in [
        (512, 20480, "IndepLogp TP8 (512x20480)"),
        (512, 40960, "IndepLogp TP4 (512x40960)"),
        (256, 81920, "IndepLogp TP2 (256x81920)"),
        (256, 163840, "IndepLogp TP1 (256x163840)"),
    ]:
        lg = torch.randn((tokens, vocab), device="cuda", dtype=torch.bfloat16)
        tk = torch.randint(0, vocab, (tokens,), device="cuda", dtype=torch.int64)
        n = tokens * vocab
        # Single-pass read of BF16 logits (2B) + tiny outputs
        b_tot = n * 2 + tokens * 16
        # ~4 FLOPs per logit (max + sub + exp + add)
        ops_tot = 4 * n
        _rec(
            tag,
            lambda lg=lg, tk=tk: c_ext.k31_miles_independent_selected_logp(lg, tk),
            lambda lg=lg, tk=tk: _pytorch_selected_logp(lg, tk),
            b_tot,
            ops_tot,
        )

    # Logp audit comparator (T = 4,194,304 tokens ~ 37.7 MB, realistic large rollout audit)
    t_big = 4 * 1024 * 1024
    lp_a = -torch.rand((t_big,), device="cuda", dtype=torch.float32) * 4.0
    lp_b = lp_a.clone()
    mask_big = torch.ones((t_big,), device="cuda", dtype=torch.uint8)
    _rec(
        "LogpAuditCmp (T=4M)",
        lambda: c_ext.k31_miles_logp_audit_compare(lp_a, lp_b, mask_big),
        lambda: compare_independent_logprobs_ref(lp_a, lp_b, mask_big.bool()),
        t_big * 9,
        t_big * 4,
    )

    # ------------------------------------------------------------------
    # Chart 1: Consistency & Mode Gates (milesmode-parity.png)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=160)
    x = np.arange(len(cases))
    colors = ["#059669" if c[1] == 0 else "#D97706" for c in cases]
    ax.bar(x, [1.0] * len(cases), width=0.58, color=colors, edgecolor="#111827", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cases], fontsize=8.8)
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
        f"Kimi-K3.1 Miles Mode Switch (Off / Audit / Strict) & Independent Logp Gates ({gpu_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "milesmode-parity.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: Performance (milesmode-perf.png)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    k_labels = [str(r["label"]) for r in perf_rows]
    y = np.arange(len(k_labels))
    cu_us = [float(r["cuda_us"]) for r in perf_rows]
    ba_us = [float(r["base_us"]) for r in perf_rows]
    bw_tbs = [float(r["bw_tbs"]) for r in perf_rows]
    sps = [float(r["speedup"]) for r in perf_rows]

    h = 0.36
    ax1.barh(y - h / 2, ba_us, h, label="FP32 log_softmax / eager compare", color="#94A3B8")
    ax1.barh(y + h / 2, cu_us, h, label="K3.1 Single-Pass CUDA (us)", color="#2563EB")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(k_labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Latency (us, log scale -- lower is better)")
    ax1.set_title("CUDA Kernel vs PyTorch Latency")
    for idx, (c_val, sp) in enumerate(zip(cu_us, sps, strict=True)):
        ax1.text(
            c_val * 1.15,
            idx + h / 2,
            f"{c_val:.1f} us ({sp:.1f}x)",
            va="center",
            fontsize=8.5,
            color="#1E3A8A",
            fontweight="bold",
        )
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.3)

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
        f"Kimi-K3.1 Item 42 Miles Mode Switch & Independent Logp CUDA Performance ({gpu_name})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "milesmode-perf.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 3: NVIDIA H20 SM90 Roofline (milesmode-roofline.png)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=160)
    oi_grid = np.logspace(-1.2, 2.2, 400)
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

    palette = ["#2563EB", "#059669", "#7C3AED", "#D97706", "#DC2626"]
    offsets = [(-175, 42), (38, 22), (38, -14), (-175, -36), (24, -18)]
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

    ax.set_xlim(0.1, 80.0)
    ax.set_ylim(20.0, 1.0e5)
    ax.set_xlabel("Operational Intensity (Ops / Byte)", fontsize=10.5)
    ax.set_ylabel("Achieved Throughput (GOps / s)", fontsize=10.5)
    ax.set_title(
        f"NVIDIA H20 (SM90) Roofline Analysis -- Kimi-K3.1 Item 42 CUDA Kernels ({gpu_name})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_dir / "milesmode-roofline.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 3 charts under {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
