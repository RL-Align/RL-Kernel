# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 benchmark and validation chart generator for RFC #924 item 06 (k31_operator_trace).

Generates three publication-grade PNG charts under
``docs/assets/validation/kimi-k31-operator-trace/``:
  1. ``trace-parity.png``   -- 93-layer K3.1 train-vs-rollout group parity + 8 negative controls
  2. ``trace-perf.png``     -- CUDA k31_row_fingerprint vs D2H+SHA-256 latency & speedup
  3. ``trace-roofline.png`` -- H20 4.0 TB/s HBM roofline & 93-layer trace overhead
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import time
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rl_engine.ops.validation.k31_row_fingerprint import k31_row_fingerprint  # noqa: E402
from rl_engine.runtime.k31_trace import (  # noqa: E402
    K31_HIDDEN_SIZE,
    CacheProvenance,
    K31OperatorTracer,
    QuantProvenance,
    StrictFallbackViolationError,
    compare_k31_traces,
    default_k31_layer_schedule,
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


def _cpu_sha256_rows_us(x_cuda: torch.Tensor, *, warmup: int = 2, iters: int = 8) -> float:
    def _run():
        arr = x_cuda.cpu().view(torch.uint8).numpy()
        return [hashlib.sha256(arr[i].tobytes()).digest()[:8] for i in range(arr.shape[0])]

    for _ in range(warmup):
        _run()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _run()
        times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


def _build_93_layer_run(role: str, seed: int, inject: str | None = None, strict: bool = True):
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(seed)
    sched = default_k31_layer_schedule()
    tracer = K31OperatorTracer(
        role=role,  # type: ignore[arg-type]
        policy_version="policy-v1",
        strict_mode=strict,
        per_token=True,
        require_cuda_fingerprint=True,
        layer_schedule=sched,
    )
    tokens, hidden = 32, 256
    emb = torch.randn((tokens, hidden), generator=g).to(device=dev, dtype=torch.bfloat16)
    tracer.record(
        layer_idx=-1,
        op_group="embedding",
        op_name="token_embedding",
        tensor=emb,
        impl_id="rlk.cuda.embedding_sm90",
        numeric_profile="k31-embed-v1",
    )
    q_mxfp4 = QuantProvenance(
        weight_dtype="mxfp4",
        activation_dtype="mxfp8",
        accum_dtype="fp32",
        epilogue_dtype="bf16",
        scale_format="ue8m0",
        group_size=32,
        dequant_order="block32_e4m3_fp32",
    )
    for idx, kind in enumerate(sched):
        t = torch.randn((tokens, hidden), generator=g).to(device=dev, dtype=torch.bfloat16)
        impl = "rlk.cuda.kda_strict_scan" if kind == "kda" else "rlk.cuda.gated_dsa_sparse_mla"
        split = "token_serial_fp32" if kind == "kda" else "fixed_kv_order_fp32"
        cache = CacheProvenance(
            cache_kind="kda_recurrent" if kind == "kda" else "dsa_fp8_index_latent_kv",
            layout="slot_major_fp32" if kind == "kda" else "paged_block64_fp8",
            hit_status="hit" if idx % 2 == 0 else "miss",
            prefix_hit_tokens=16 if idx % 2 == 0 else 0,
            total_seq_tokens=tokens,
            num_slots=tokens,
            state_digest=f"{idx:016x}",
        )
        if inject == "impl_id" and idx == 11:
            impl = "native.fla.chunk_kda"
        req_impl = impl
        fb_reason = ""
        if inject == "fallback_strict" and idx == 5:
            impl = "torch.eager.fallback"
            fb_reason = "unsupported_shape"
        if inject == "fallback_audit" and idx == 5:
            impl = "torch.eager.fallback"
            fb_reason = "unsupported_shape"
        if inject == "split_order" and idx == 15:
            split = "native_non_det"
        if inject == "cache_state" and idx == 19:
            cache = CacheProvenance(
                cache_kind=cache.cache_kind,
                layout=cache.layout,
                hit_status="miss",
                prefix_hit_tokens=0,
                total_seq_tokens=tokens,
                num_slots=tokens,
                state_digest="badcafe000000001",
            )
        if inject == "bit_drift" and idx == 23:
            b = t.view(torch.int16).clone()
            b[13, 7] ^= 1
            t = b.view(torch.bfloat16)
        tracer.record(
            layer_idx=idx,
            op_group="attention",
            op_name=f"{kind}_attention",
            tensor=t,
            impl_id=impl,
            requested_impl=req_impl,
            fallback_reason=fb_reason,
            numeric_profile=f"k31-{kind}-v1",
            split_order=split,
            cache=cache,
        )
        if kind == "dsa":
            ids = torch.randint(0, 4096, (tokens, 64), generator=g, dtype=torch.int32).to(dev)
            if inject == "dsa_keys" and idx == 7:
                ids = ids.clone()
                ids[4, 2] = (ids[4, 2] + 1) % 4096
            tracer.record_dsa_topk(
                layer_idx=idx,
                selected_indices=ids,
                impl_id="rlk.cuda.stable_topk_2048",
                cache=cache,
                universe_size=4096,
                top_k=64,
            )
        if idx == 0:
            d0 = torch.randn((tokens, hidden), generator=g).to(device=dev, dtype=torch.bfloat16)
            tracer.record(
                layer_idx=idx,
                op_group="dense_mlp",
                op_name="layer0_dense_mlp",
                tensor=d0,
                impl_id="rlk.cuda.det_gemm_bf16",
                numeric_profile="k31-dense-mlp-v1",
            )
        else:
            eids = torch.randint(0, 896, (tokens, 16), generator=g, dtype=torch.int32).to(dev)
            ew = torch.rand((tokens, 16), generator=g, dtype=torch.float32).to(dev)
            if inject == "moe_routing" and idx == 31:
                eids = eids.clone()
                eids[6, 0] = (eids[6, 0] + 1) % 896
            tracer.record_moe_routing(
                layer_idx=idx,
                expert_ids=eids,
                expert_weights=ew,
                impl_id="rlk.cuda.k31_router_top16",
            )
            mout = torch.randn((tokens, hidden), generator=g).to(device=dev, dtype=torch.bfloat16)
            qp = q_mxfp4
            if inject == "quant" and idx == 12:
                qp = QuantProvenance(weight_dtype="bf16", activation_dtype="bf16")
            tracer.record(
                layer_idx=idx,
                op_group="moe_mlp",
                op_name="mxfp4_routed_moe_combine",
                tensor=mout,
                impl_id="rlk.cuda.mxfp4_grouped_moe",
                numeric_profile="k31-mxfp4-moe-v1",
                split_order="fixed_slot_0_to_15",
                quant=qp,
            )
        if (idx + 1) % 12 == 0:
            ar = torch.randn((tokens, hidden), generator=g).to(device=dev, dtype=torch.bfloat16)
            tracer.record(
                layer_idx=idx,
                op_group="attnres",
                op_name="attnres_block12_mix",
                tensor=ar,
                impl_id="rlk.cuda.attnres_strict",
                numeric_profile="k31-attnres-v1",
            )
    logp = torch.randn((tokens,), generator=g, dtype=torch.float32).to(dev)
    tracer.record(
        layer_idx=-1,
        op_group="lm_head_logp",
        op_name="selected_token_logp",
        tensor=logp,
        impl_id="rlk.cuda.fused_linear_logp_sm90",
        numeric_profile="k31-logp-v1",
    )
    return tracer


def plot_parity_and_controls(out_dir: Path) -> None:
    train_t = _build_93_layer_run("train", seed=7)
    roll_t = _build_93_layer_run("rollout", seed=7)
    clean_rep = compare_k31_traces(train_t, roll_t)
    assert clean_rep.identical

    controls = [
        ("C1: Strict fallback guard", "fallback_strict", True),
        ("C2: Audit fallback flag", "fallback_audit", False),
        ("C3: Impl ID mismatch", "impl_id", True),
        ("C4: Quant contract drift", "quant", True),
        ("C5: Split-order mismatch", "split_order", True),
        ("C6: Cache state mismatch", "cache_state", True),
        ("C7: DSA top-2048 drift", "dsa_keys", True),
        ("C8: MoE top-16 drift", "moe_routing", True),
        ("C9: 1-ULP bit drift", "bit_drift", True),
    ]
    ctrl_rows = []
    for label, key, strict in controls:
        if key == "fallback_strict":
            caught = False
            try:
                _build_93_layer_run("rollout", seed=7, inject=key, strict=True)
            except StrictFallbackViolationError:
                caught = True
            assert caught
            ctrl_rows.append((label, "L05", "fail_closed_exception", "PASS"))
        else:
            r = _build_93_layer_run("rollout", seed=7, inject=key, strict=strict)
            rep = compare_k31_traces(train_t, r)
            assert not rep.identical and rep.first_divergence is not None
            d = rep.first_divergence
            tok = f"tok={d.first_divergent_token}" if d.first_divergent_token >= 0 else "meta"
            ctrl_rows.append((label, f"L{d.layer_idx:02d} ({tok})", d.category, "PASS"))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )
    groups = list(clean_rep.group_summaries.keys())
    matched = [clean_rep.group_summaries[g].matched_events for g in groups]
    y = np.arange(len(groups))
    bars = ax1.barh(y, matched, color="#1f77b4", edgecolor="#0d3b66", height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(groups, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Matched Trace Boundaries (Train vs Rollout)")
    ax1.set_title(
        f"93-Layer K3.1 Strict Parity: {clean_rep.matched_events}/{clean_rep.total_events_compared}"
        " Bitwise Equal"
    )
    ax1.set_xlim(0, max(matched) * 1.25)
    for bar, val in zip(bars, matched):
        ax1.text(
            val + max(matched) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val}/{val} (0 drift)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1b5e20",
        )
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    ax2.axis("off")
    ax2.set_title("Negative Controls (9/9 Localized to Exact Layer & Token)", pad=10)
    col_labels = ["Negative Control", "Localized", "Root Cause", "Gate"]
    table = ax2.table(
        cellText=ctrl_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="left",
        colWidths=[0.33, 0.20, 0.36, 0.11],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.48)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#263238")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 3:
            cell.set_facecolor("#e8f5e9")
            cell.set_text_props(color="#1b5e20", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f9fb")

    fig.suptitle(
        "Kimi-K3.1-Pro Operator Trace (RFC #924 Item 06) -- "
        "Parity & Provenance Controls (NVIDIA H20)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_dir / "trace-parity.png", dpi=180)
    plt.close(fig)


def plot_perf_and_roofline(out_dir: Path) -> None:
    rows_list = [1, 16, 64, 256, 1024, 4096, 8192]
    hidden = K31_HIDDEN_SIZE  # 7168
    cuda_us: list[float] = []
    diff_us: list[float] = []
    sha_us: list[float] = []
    bw_tbs: list[float] = []

    for rows in rows_list:
        x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
        h_a = k31_row_fingerprint(x, allow_fallback=False)
        h_b = h_a.clone()

        from rl_engine import _C

        t_fp = _cuda_time_us(lambda x=x: k31_row_fingerprint(x, allow_fallback=False))
        t_df = _cuda_time_us(lambda a=h_a, b=h_b: _C.k31_row_fingerprint_diff(a, b))
        t_sha = _cpu_sha256_rows_us(x)

        bytes_moved = rows * hidden * 2 + rows * 8
        tb_s = (bytes_moved / 1e12) / (t_fp / 1e6)

        cuda_us.append(t_fp)
        diff_us.append(t_df)
        sha_us.append(t_sha)
        bw_tbs.append(tb_s)

    speedups = [s / c for s, c in zip(sha_us, cuda_us)]

    # 1. trace-perf.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    idx = np.arange(len(rows_list))
    w = 0.36
    ax1.bar(idx - w / 2, cuda_us, width=w, label="CUDA k31_row_fingerprint", color="#1565c0")
    ax1.bar(idx + w / 2, sha_us, width=w, label="D2H + CPU SHA-256 (per row)", color="#ef6c00")
    ax1.set_yscale("log")
    ax1.set_xticks(idx)
    ax1.set_xticklabels([str(r) for r in rows_list])
    ax1.set_xlabel(f"Token Rows T (BF16 hidden={hidden})")
    ax1.set_ylabel("Median Latency (us, log scale)")
    ax1.set_title("Per-Token Row Fingerprint Latency")
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.plot(idx, speedups, marker="o", linewidth=2.2, color="#2e7d32")
    ax2.fill_between(idx, speedups, alpha=0.14, color="#2e7d32")
    for x_i, sp in zip(idx, speedups):
        ax2.annotate(
            f"{sp:.0f}x",
            (x_i, sp),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.8,
            fontweight="bold",
        )
    ax2.set_xticks(idx)
    ax2.set_xticklabels([str(r) for r in rows_list])
    ax2.set_xlabel(f"Token Rows T (BF16 hidden={hidden})")
    ax2.set_ylabel("Speedup vs D2H + CPU SHA-256")
    ax2.set_title("GPU Fingerprint Speedup (Zero D2H Tensor Copy)")
    ax2.set_ylim(0, max(speedups) * 1.22)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "k31_row_fingerprint Performance on NVIDIA H20 96GB (SM90)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_dir / "trace-perf.png", dpi=180)
    plt.close(fig)

    # 2. trace-roofline.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax1.plot(idx, bw_tbs, marker="s", linewidth=2.2, color="#00838f", label="Measured HBM BW")
    ax1.axhline(
        H20_HBM_TBS,
        color="#c62828",
        linestyle="--",
        linewidth=1.8,
        label=f"H20 Datasheet HBM Roof ({H20_HBM_TBS:.1f} TB/s)",
    )
    for x_i, bw in zip(idx, bw_tbs):
        pct = 100.0 * bw / H20_HBM_TBS
        ax1.annotate(
            f"{bw:.2f}\n({pct:.0f}%)",
            (x_i, bw),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.0,
        )
    ax1.set_xticks(idx)
    ax1.set_xticklabels([str(r) for r in rows_list])
    ax1.set_xlabel(f"Token Rows T (BF16 hidden={hidden})")
    ax1.set_ylabel("Effective Bandwidth (TB/s)")
    ax1.set_title("HBM Bandwidth Roofline (k31_row_fingerprint)")
    ax1.set_ylim(0, H20_HBM_TBS * 1.25)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Estimated 93-layer trace cost (3 boundaries/layer = 279 full-hidden boundaries).
    full_93_ms = [c * 279.0 / 1000.0 for c in cuda_us]
    sha_93_ms = [s * 279.0 / 1000.0 for s in sha_us]
    ax2.plot(
        idx, full_93_ms, marker="o", linewidth=2.2, color="#1565c0", label="CUDA Trace (279 pts)"
    )
    ax2.plot(
        idx,
        sha_93_ms,
        marker="^",
        linewidth=2.0,
        linestyle="--",
        color="#ef6c00",
        label="D2H SHA-256",
    )
    ax2.set_yscale("log")
    ax2.set_xticks(idx)
    ax2.set_xticklabels([str(r) for r in rows_list])
    ax2.set_xlabel(f"Token Rows T (93 Layers x 3 Boundaries, H={hidden})")
    ax2.set_ylabel("Total 93-Layer Trace Time (ms, log)")
    ax2.set_title("Projected 93-Layer Per-Token Trace Overhead")
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Kimi-K3.1-Pro Operator Trace Roofline & 93-Layer Scaling (NVIDIA H20)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_dir / "trace-roofline.png", dpi=180)
    plt.close(fig)

    print("Summary (H20):")
    for r, c, d, s, sp, bw in zip(rows_list, cuda_us, diff_us, sha_us, speedups, bw_tbs):
        print(
            f"  T={r:4d}: cuda={c:7.1f} us, diff={d:5.1f} us, sha={s:9.1f} us, "
            f"speedup={sp:6.1f}x, bw={bw:.2f} TB/s ({100*bw/H20_HBM_TBS:.1f}% roof)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark K3.1 operator trace on CUDA.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/assets/validation/kimi-k31-operator-trace"),
        help="Directory to write validation PNG charts.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_parity_and_controls(args.out_dir)
    plot_perf_and_roofline(args.out_dir)


if __name__ == "__main__":
    main()
