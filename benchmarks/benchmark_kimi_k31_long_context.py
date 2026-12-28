# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 long-context / agentic extensions benchmark & gates (RFC #924 item 61).

Part A runs all five independent rollout-side gates (G1..G5) from
``rl_engine.ops.attention.long_context_gates`` up to 1M tokens.
Part B benchmarks ``stable_topk_merge_cuda`` and ``dsa_topk_select_chunked`` (materialized and
streaming) against one-shot ``stable_topk_per_row_cuda`` and the PyTorch golden, and computes
H20 roofline points.
Part C writes JSON artifacts, ``summary.md`` and PNG plots unde
``docs/assets/validation/kimi-k31-long-context/``.

Run on an SM90 GPU with DeepGEMM from the repo root::

    CUDA_HOME=/usr/local/cuda-12.8 PYTHONPATH=. python \
        benchmarks/benchmark_kimi_k31_long_context.py [--quick]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton.testing  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    DeviceRoofs,
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.kernels.ops.cuda.topk import stable_topk_merge_cuda  # noqa: E402
from rl_engine.kernels.ops.pytorch.topk import stable_topk_merge  # noqa: E402
from rl_engine.ops.attention.long_context_gates import (  # noqa: E402
    DEFAULT_G1_HISTORIES,
    GATES,
    GateConfig,
    gate_g1_sparse_keys,
    gate_g2_scale,
    gate_g3_trajectory,
    gate_g4_pd_handoff,
    gate_g5_speculative,
    memory_model,
    summarize,
)

DEV = "cuda"
TOPK = 2048
FP8_ROOF = 296e12  # H20 dense FP8 tensor peak (local extension, matching PR #961)
OUT_DIR = "docs/assets/validation/kimi-k31-long-context"


def bench_ms(fn, warmup: int = 5, rep: int = 20) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median"))


# --------------------------------------------------------------------------- Part A: G1-G5 gates


def run_gates(quick: bool) -> dict:
    cfg = GateConfig()
    if quick:
        g1 = gate_g1_sparse_keys(
            cfg, histories=(2048, 2049, 4096, 16384), rows=4, key_chunk=4096, require_1m=False
        )
        g2 = gate_g2_scale(
            cfg,
            contexts=(16384, 65536),
            q_chunk=128,
            key_chunk=16384,
            kda_prefill_tokens=4096,
            reps=3,
        )
        g3 = gate_g3_trajectory(
            cfg, segments=(("prefill", 2200), ("decode", 12), ("prefill", 400), ("decode", 12))
        )
        g4 = gate_g4_pd_handoff(cfg, prompt=2200, decode=12, handoffs=(1024, 1537))
        g5 = gate_g5_speculative(
            cfg, prefixes=(2046, 2300), draft_lengths=(1, 2, 4), continue_tokens=4
        )
    else:
        g1 = gate_g1_sparse_keys(
            cfg, histories=DEFAULT_G1_HISTORIES, rows=4, key_chunk=1 << 16, require_1m=True
        )
        g2 = gate_g2_scale(
            cfg, contexts=(16384, 131072, 1 << 20), q_chunk=256, key_chunk=1 << 18,
            kda_prefill_tokens=16384, reps=5,
        )  # fmt: skip
        g3 = gate_g3_trajectory(cfg)
        g4 = gate_g4_pd_handoff(cfg)
        g5 = gate_g5_speculative(cfg)

    report = {
        "device": torch.cuda.get_device_name(),
        "gpu_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "quick": quick,
        "G1": g1,
        "G2": g2,
        "G3": g3,
        "G4": g4,
        "G5": g5,
    }
    report["summary"] = summarize(report)
    for g in GATES:
        s = report["summary"][g]
        print(
            f"[gate {g}] pass={s['pass']} neg_detected={s['negative_control_detected']} "
            f"checks={s['checks']}",
            flush=True,
        )
    return report


def plot_gates(gates: dict, path: Path) -> None:
    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.34, top=0.92)

    # Panel 1: G1..G5 status table
    ax = fig.add_subplot(gs[0])
    ax.axis("off")
    titles = {
        "G1": ">2K sparse keys (2048..1M)",
        "G2": "16K / 128K / 1M scale & memory",
        "G3": "multi-turn tool trajectory",
        "G4": "P/D disaggregation handoff",
        "G5": "speculative verify & rollback",
    }
    rows_txt = []
    for g in GATES:
        rep = gates[g]
        n_ok = sum(1 for v in rep["checks"].values() if v)
        n_tot = len(rep["checks"])
        neg = rep["negative_control"]
        rows_txt.append(
            [
                f"{g}  {titles[g]}",
                "PASS" if rep["pass"] else "FAIL",
                f"{n_ok}/{n_tot} checks",
                f"{'DETECTED' if neg['detected'] else 'MISSED'}: {neg['name']}",
            ]
        )
    tbl = ax.table(
        cellText=rows_txt,
        colLabels=["Gate", "Verdict", "Strict checks", "Negative control"],
        loc="center",
        cellLoc="left",
        colWidths=[0.24, 0.07, 0.11, 0.58],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    tbl.scale(1, 2.6)
    for i, g in enumerate(GATES, start=1):
        ok = gates[g]["pass"]
        tbl[i, 1].set_facecolor("#cfe8e8" if ok else "#f5c2c2")
        tbl[i, 3].set_facecolor(
            "#cfe8e8" if gates[g]["negative_control"]["detected"] else "#f5c2c2"
        )
    ax.set_title(
        "Five independent rollout-side gates (no training claim at long context)",
        fontsize=10.5,
        pad=6,
    )

    # Panel 2: Explicit rollout memory model at 16K / 128K / 1M vs H20 96 GiB
    ax2 = fig.add_subplot(gs[1])
    ctxs = [16384, 131072, 1 << 20]
    labels = ["16K", "128K", "1M (1,048,576)"]
    models = [memory_model(c, q_chunk=256, key_chunk=1 << 18) for c in ctxs]
    kda_gib = [m["kda_state_total"] / 2**30 for m in models]
    idx_gib = [m["index_cache_total"] / 2**30 for m in models]
    one_gib = [m["score_tile_oneshot"] / 2**30 for m in models]
    str_gib = [m["score_tile_streaming"] / 2**30 for m in models]
    dense_oom = [65536 * c * 4 / 2**30 for c in ctxs]

    xs = np.arange(len(ctxs))
    w = 0.16
    ax2.bar(xs - 2 * w, kda_gib, w, label="KDA state (69L, O(1))", color="#00798c")
    ax2.bar(xs - w, idx_gib, w, label="DSA index cache (24L, FP8+scale)", color="#30638e")
    ax2.bar(xs, str_gib, w, label="Streaming score tile (Q=256, chunk=256K)", color="#66a182")
    ax2.bar(xs + w, one_gib, w, label="One-shot score tile (Q=256 x N)", color="#edae49")
    ax2.bar(
        xs + 2 * w,
        dense_oom,
        w,
        label="Dense score tile control (Q=64K x N)",
        color="#d1495b",
        alpha=0.85,
    )
    ax2.axhline(
        gates["gpu_gib"],
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label=f"GPU HBM ({gates['gpu_gib']:.1f} GiB)",
    )
    ax2.set_yscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Memory (GiB, log scale)")
    ax2.set_title(
        "Rollout memory model (per sequence, single GPU, no TP): bounded streaming vs dense OOM"
    )
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(fontsize=7.8, ncol=3, loc="upper left")

    fig.suptitle(
        f"Kimi-K3.1 long-context & agentic extensions (RFC #924 item 61), {gates['device']}",
        fontsize=11.5,
        y=0.97,
    )
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Part B: perf


def run_perf(gates: dict, quick: bool) -> tuple[dict, list[RooflinePoint]]:
    merge_cases = []
    roof_pts: list[RooflinePoint] = []
    shapes = (
        [(64, 8), (256, 16)] if quick else [(1, 16), (64, 16), (256, 16), (256, 64), (1024, 16)]
    )
    for r, n_lists in shapes:
        g = torch.Generator(device=DEV).manual_seed(13 + r + n_lists)
        raw_sc = torch.relu(torch.randn(r, n_lists, TOPK, generator=g, device=DEV) - 1.0)
        # Sort each candidate list descending to satisfy the kernel precondition
        cand_sc, order = torch.sort(raw_sc, dim=2, descending=True)
        base_idx = torch.arange(n_lists, device=DEV, dtype=torch.int32)[
            None, :, None
        ] * 65536 + order.to(torch.int32)
        cand_sc, cand_idx = cand_sc.contiguous(), base_idx.contiguous()
        t_cuda = bench_ms(lambda cs=cand_sc, ci=cand_idx: stable_topk_merge_cuda(cs, ci, TOPK))
        t_gold = bench_ms(
            lambda cs=cand_sc, ci=cand_idx: stable_topk_merge(cs, ci, TOPK), warmup=3, rep=10
        )
        # Compulsory bytes: read cand_sc (fp32) + cand_idx (int32), write out (int32)
        nbytes = r * n_lists * TOPK * 8 + r * TOPK * 4
        # Compare-exchange ops for bitonic merge: (n_lists - 1) * S * log2(S) / 2 * 2 ops
        est_ops = float(r * max(1, n_lists - 1) * TOPK * 11 * 2)
        merge_cases.append(
            {
                "rows": r,
                "lists": n_lists,
                "top_k": TOPK,
                "cuda_ms": t_cuda,
                "golden_ms": t_gold,
                "speedup": t_gold / t_cuda,
                "gb_s": nbytes / (t_cuda / 1e3) / 1e9,
            }
        )
        if (r, n_lists) in ((256, 16), (256, 64), (1024, 16)):
            roof_pts.append(
                RooflinePoint(
                    label=f"merge {r}x{n_lists}x2K",
                    flops=est_ops,
                    bytes=float(nbytes),
                    seconds=t_cuda / 1e3,
                    compute_roof="FP32 (CUDA cores)",
                )
            )
        if (r, n_lists) == (256, 16):
            roof_pts.append(
                RooflinePoint(
                    label="merge golden 256x16x2K",
                    flops=est_ops,
                    bytes=float(nbytes),
                    seconds=t_gold / 1e3,
                    compute_roof="FP32 (CUDA cores)",
                )
            )
        del raw_sc, cand_sc, cand_idx, orde
    torch.cuda.empty_cache()

    # Add G2 scale kernels to roofline (indexer decode/prefill & selection at 128K/1M)
    g2 = gates["G2"]
    q_chunk = g2["q_chunk"]
    for e in g2["contexts"]:
        n = e["context"]
        tag = f"{n // 1024}K" if n < (1 << 20) else "1M"
        # DeepGEMM FP8 indexer decode (1 query x N keys, 32 heads x 128 dim)
        idx_d_ms = e["indexer_decode"]["ms"]
        idx_d_flops = 2.0 * 1 * 32 * 128 * n
        idx_d_bytes = float(n * (128 + 4) + n * 4 + 32 * 128)
        roof_pts.append(
            RooflinePoint(
                label=f"idx_dec 1x{tag}",
                flops=idx_d_flops,
                bytes=idx_d_bytes,
                seconds=idx_d_ms / 1e3,
                compute_roof="FP8 (tensor)",
            )
        )
        # DeepGEMM FP8 indexer prefill (q_chunk queries x N keys)
        pre = e["prefill_chunk"]
        if "indexer_oneshot_ms" in pre:
            idx_p_flops = 2.0 * q_chunk * 32 * 128 * n
            idx_p_bytes = float(n * (128 + 4) + q_chunk * 32 * 128 + q_chunk * n * 4)
            roof_pts.append(
                RooflinePoint(
                    label=f"idx_pre {q_chunk}x{tag}",
                    flops=idx_p_flops,
                    bytes=idx_p_bytes,
                    seconds=pre["indexer_oneshot_ms"] / 1e3,
                    compute_roof="FP8 (tensor)",
                )
            )
        # Selection (one-shot vs chunked) on q_chunk x N
        if "select_oneshot_ms" in pre:
            sel_bytes = float(q_chunk * n * 4 + q_chunk * TOPK * 4)
            sel_ops = float(q_chunk * n * 8)  # 4-pass radix estimate
            roof_pts.append(
                RooflinePoint(
                    label=f"sel_1shot {q_chunk}x{tag}",
                    flops=sel_ops,
                    bytes=sel_bytes,
                    seconds=pre["select_oneshot_ms"] / 1e3,
                    compute_roof="FP32 (CUDA cores)",
                )
            )
            roof_pts.append(
                RooflinePoint(
                    label=f"sel_chunk {q_chunk}x{tag}",
                    flops=sel_ops,
                    bytes=sel_bytes,
                    seconds=pre["select_chunked_ms"] / 1e3,
                    compute_roof="FP32 (CUDA cores)",
                )
            )

    print(
        f"[perf] measured {len(merge_cases)} merge shapes + {len(roof_pts)} roofline points",
        flush=True,
    )
    return {
        "device": torch.cuda.get_device_name(),
        "merge": merge_cases,
        "g2_contexts": g2["contexts"],
        "kda": g2["kda"],
    }, roof_pts


def plot_perf(perf: dict, path: Path) -> None:
    ctxs = perf["g2_contexts"]
    labels = [f"{e['context'] // 1024}K" if e["context"] < (1 << 20) else "1M" for e in ctxs]
    xs = np.arange(len(ctxs))
    w = 0.24

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel 1: Prefill-chunk (Q=256) latency: one-shot (idx+sel) vs chunked vs streaming
    oneshot_tot = [
        (
            e["prefill_chunk"].get("indexer_oneshot_ms", 0)
            + e["prefill_chunk"].get("select_oneshot_ms", 0)
        )
        for e in ctxs
    ]
    streaming_ms = [e["prefill_chunk"]["streaming_ms"] for e in ctxs]
    dec_ms = [e["indexer_decode"]["ms"] + e["select_decode"]["oneshot_ms"] for e in ctxs]
    ax1.bar(xs - w, oneshot_tot, w, label="prefill one-shot (idx+sel)", color="#edae49")
    ax1.bar(xs, streaming_ms, w, label="prefill streaming (idx+chunked)", color="#00798c")
    ax1.bar(xs + w, dec_ms, w, label="decode Q=1 (idx+sel)", color="#30638e")
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("median latency (ms)")
    ax1.set_title(f"Selection + indexer latency (Q={ctxs[0]['prefill_chunk']['queries']})")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(fontsize=7.5)

    # Panel 2: Peak allocation MB for prefill chunk (one-shot vs streaming)
    peak_one = [
        e["prefill_chunk"].get("indexer_oneshot_peak_mb", 0)
        + e["prefill_chunk"].get("select_oneshot_peak_mb", 0)
        for e in ctxs
    ]
    peak_str = [e["prefill_chunk"]["streaming_peak_mb"] for e in ctxs]
    ax2.bar(xs - w / 2, peak_one, w, label="one-shot peak (MB)", color="#d1495b", alpha=0.85)
    ax2.bar(xs + w / 2, peak_str, w, label="streaming peak (MB)", color="#66a182")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("peak GPU allocation above base (MB)")
    ax2.set_title("Bounded streaming peak memory vs one-shot")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(fontsize=8)

    # Panel 3: stable_topk_merge CUDA vs PyTorch golden
    mc = perf["merge"]
    mlabs = [f"{m['rows']}x{m['lists']}" for m in mc]
    mxs = np.arange(len(mc))
    ax3.bar(
        mxs - 0.18,
        [m["cuda_ms"] for m in mc],
        0.36,
        label="stable_topk_merge CUDA",
        color="#00798c",
    )
    ax3.bar(
        mxs + 0.18,
        [m["golden_ms"] for m in mc],
        0.36,
        label="PyTorch golden",
        color="#d1495b",
        alpha=0.8,
    )
    ax3.set_yscale("log")
    ax3.set_xticks(mxs)
    ax3.set_xticklabels(mlabs, fontsize=8, rotation=15)
    ax3.set_ylabel("median latency (ms)")
    ax3.set_title("stable_topk_merge (K=2048): CUDA vs golden")
    ax3.grid(axis="y", alpha=0.25, linestyle="--")
    ax3.legend(fontsize=8)

    fig.suptitle(
        f"Kimi-K3.1 long-context performance & memory on {perf['device']}",
        fontsize=11.5,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Part C: summary


def write_summary(
    out_dir: Path, gates: dict, perf: dict, roof_rows: list[dict], measured_bw: float
) -> None:
    lines = [
        f"### Kimi-K3.1 long-context & agentic extensions (RFC #924 item 61, {gates['device']})",
        "",
        "Rollout-side only; nothing here certifies training at 16K–1M tokens.",
        "",
        "#### Gate summary (G1–G5)",
        "",
        "| Gate | Scope | Pass | Negative control detected | Negative control |",
        "|---|---|---|---|---|",
    ]
    scopes = {
        "G1": ">2K sparse keys (2048..1M), chunked & streaming vs one-shot",
        "G2": "16K / 128K / 1M feasibility, peak memory, explicit memory model",
        "G3": "Multi-turn tool trajectory, prefix-cache reuse vs full recompute",
        "G4": "P/D disaggregation handoff (host bytes & device stream)",
        "G5": "Speculative verify (k=1..8) vs sequential decode + rejection rollback",
    }
    for g in GATES:
        rep = gates[g]
        neg = rep["negative_control"]
        lines.append(
            f"| **{g}** | {scopes[g]} | {'PASS' if rep['pass'] else 'FAIL'} | "
            f"{'yes' if neg['detected'] else 'NO'} | {neg['name']} |"
        )

    lines += [
        "",
        "#### G2 scale measurements (one DSA layer + 96-head KDA layer)",
        "",
        "| context | idx dec (ms) | sel dec 1-shot / chunk (ms) "
        "| prefill Q=256 1-shot / stream (ms) | peak 1-shot / stream (MB) "
        "| index cache 24L (GiB) | KDA state 69L (GiB) | model decode tok (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in perf["g2_contexts"]:
        n = e["context"]
        tag = f"{n // 1024}K" if n < (1 << 20) else "1M"
        pre = e["prefill_chunk"]
        one_ms = (
            f"{pre['indexer_oneshot_ms'] + pre['select_oneshot_ms']:.2f}"
            if "indexer_oneshot_ms" in pre
            else "OOM"
        )
        one_pk = (
            f"{pre['indexer_oneshot_peak_mb'] + pre['select_oneshot_peak_mb']:.0f}"
            if "indexer_oneshot_peak_mb" in pre
            else "OOM"
        )
        lines.append(
            f"| {tag} | {e['indexer_decode']['ms']:.3f} | "
            f"{e['select_decode']['oneshot_ms']:.3f} / {e['select_decode']['chunked_ms']:.3f} | "
            f"{one_ms} / {pre['streaming_ms']:.2f} | "
            f"{one_pk} / {pre['streaming_peak_mb']:.0f} | "
            f"{e['model']['index_cache_total'] / 2**30:.2f} | "
            f"{e['model']['kda_state_total'] / 2**30:.2f} | "
            f"{e['decode_token_ms_model']:.2f} |"
        )

    kda = perf["kda"]
    lines += [
        "",
        f"KDA (96 heads, d=128): decode = {kda['decode_ms']:.4f} ms/layer, "
        f"prefill chunk ({kda['chunk_tokens']} tok) = {kda['chunk_ms']:.1f} ms "
        f"({kda['tokens_per_s']:.0f} tok/s), state = {kda['state_mb_per_layer']:.1f} MiB/layer.",
        "",
        "#### `stable_topk_merge` CUDA vs PyTorch golden (K = 2048)",
        "",
        "| rows × lists | CUDA (ms) | golden (ms) | speedup | CUDA GB/s |",
        "|---|---|---|---|---|",
    ]
    for m in perf["merge"]:
        lines.append(
            f"| {m['rows']} × {m['lists']} | {m['cuda_ms']:.4f} | {m['golden_ms']:.3f} | "
            f"{m['speedup']:.1f}× | {m['gb_s']:.1f} |"
        )

    lines += [
        "",
        f"#### Roofline (measured copy bandwidth: {measured_bw / 1e12:.2f} TB/s)",
        "",
        *roofline_markdown(roof_rows),
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gates = run_gates(args.quick)
    (out_dir / "gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
    plot_gates(gates, out_dir / "longctx-gates.png")

    perf, roof_pts = run_perf(gates, args.quick)
    (out_dir / "perf.json").write_text(json.dumps(perf, indent=2), encoding="utf-8")

    base_roofs = device_roofs()
    roofs = DeviceRoofs(
        name=base_roofs.name,
        hbm_bytes_per_s=base_roofs.hbm_bytes_per_s,
        compute_flops_per_s={**base_roofs.compute_flops_per_s, "FP8 (tensor)": FP8_ROOF},
    )
    measured_bw = measured_copy_bandwidth()
    r_rows = roofline_rows(roof_pts, roofs, measured_bw)
    (out_dir / "roofline.json").write_text(
        json.dumps(
            {
                "device": roofs.name,
                "datasheet_hbm_tb_s": roofs.hbm_bytes_per_s / 1e12,
                "measured_copy_tb_s": measured_bw / 1e12,
                "points": r_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_perf(perf, out_dir / "longctx-perf.png")
    plot_roofline(
        roof_pts,
        out_dir / "longctx-roofline.png",
        roofs=roofs,
        measured_bw=measured_bw,
        title=f"Long-context selection & indexer roofline ({roofs.name})",
        compute_roofs=("FP32 (CUDA cores)", "FP8 (tensor)"),
    )
    write_summary(out_dir, gates, perf, r_rows, measured_bw)
    print(f"[done] assets written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
