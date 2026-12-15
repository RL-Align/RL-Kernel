# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1-1214 CUDA multi-turn parallel-tool-call prefix-cache benchmark (#1125 Task 07).

Writes ``docs/assets/validation/dsv41-1214-prefix-cache/``:
``prefix-cache-consistency.png``, ``prefix-cache-perf.png``, ``prefix-cache-roofline.png``,
``results.json``, and ``summary.md``.

    PYTHONPATH=. python benchmarks/benchmark_dsv41_1214_prefix_cache.py
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.integrations.dsv41.decode_graphs import DecodeGraphs  # noqa: E402
from rl_engine.integrations.dsv41.engine_caches import (  # noqa: E402
    EngineLayer,
    PrefixCacheStore,
    ScratchStatePool,
    StepCaches,
    build_prefix_lookback,
    engram_windows,
)
from rl_engine.models.deepseek_v41 import Dsv41Config, toy_config  # noqa: E402
from rl_engine.models.deepseek_v41.attention import Dsv41Batch  # noqa: E402
from rl_engine.models.deepseek_v41.loader import load_model, random_checkpoint  # noqa: E402
from tests.models.deepseek_v41.test_dsv41_engine_caches import _Engine  # noqa: E402


def gpu_median_s(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for s, e in evs:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) for s, e in evs)[iters // 2] / 1e3


def _slice_rows(layers: list[EngineLayer], rows: list[int]) -> list[EngineLayer]:
    idx = torch.tensor(rows, dtype=torch.long, device="cuda")
    out = []
    for el in layers:
        pick = {
            k: getattr(el, k)[idx]
            for k in ("swa_table", "kv_table", "idx_k_table", "ring_blocks")
            if getattr(el, k) is not None
        }
        out.append(replace(el, **pick))
    return out


def _step(model, layers, req_rows, chunks, *, pool: ScratchStatePool | None = None):
    seq_lens = [start + int(tok.shape[0]) for tok, start, _ in chunks]
    query_lens = [int(tok.shape[0]) for tok, _, _ in chunks]
    step = StepCaches(
        model.config,
        _slice_rows(layers, req_rows),
        seq_lens,
        query_lens,
        scratch_pool=pool,
        all_rings_valid=True,
        validate_prefix_carry=True,
    )
    tok = torch.cat([t for t, _, _ in chunks])
    qsl = torch.tensor([0] + query_lens, dtype=torch.long, device="cuda").cumsum(0)
    look = torch.stack([lb for _, _, lb in chunks]).to(device="cuda", dtype=torch.long)
    win = engram_windows(tok, qsl, look, model.config.engram_max_ngram_size)
    batch = Dsv41Batch.from_lens(seq_lens, query_lens, model.config.sliding_window)
    h, streams = model.forward_batch(
        tok, batch, step.caches, engram_windows=win, return_streams=True
    )
    step.finish()
    return h, streams


def _compare(lp_a: torch.Tensor, lp_b: torch.Tensor, h_a: torch.Tensor, h_b: torch.Tensor):
    lp_diff = int((lp_a != lp_b).sum().item())
    lp_max = float((lp_a - lp_b).abs().max().item()) if lp_a.numel() else 0.0
    lp_mean = float((lp_a - lp_b).abs().mean().item()) if lp_a.numel() else 0.0
    h_diff = int((h_a.view(torch.int16) != h_b.view(torch.int16)).sum().item())
    return lp_diff, lp_max, lp_mean, h_diff


def run_consistency_suite(model) -> list[dict]:
    depth = model.config.engram_max_ngram_size - 1
    empty_lb = torch.full((depth,), -1, dtype=torch.long, device="cuda")
    rows: list[dict] = []

    def check_cut(row_id: str, prefix_len: int, suffix_len: int, seed: int, corrupt: str = ""):
        g = torch.Generator().manual_seed(seed)
        seq = torch.randint(0, 1024, (prefix_len + suffix_len,), generator=g).cuda()
        tgt = torch.randint(0, 1024, (prefix_len + suffix_len,), generator=g).cuda()

        eng_m = _Engine(model, 1, 1024, seed=seed + 1)
        h_m, _ = _step(model, eng_m.layers, [0], [(seq, 0, empty_lb)])
        lp_m, _ = model.selected_logprob(h_m, tgt)

        eng_h = _Engine(model, 2, 1024, seed=seed + 2)
        store = PrefixCacheStore(model.config)
        pool = ScratchStatePool()
        _step(model, eng_h.layers, [0], [(seq[:prefix_len], 0, empty_lb)], pool=pool)
        snap = store.capture(seq[:prefix_len], eng_h.layers, req_row=0)
        lb = store.restore(snap, eng_h.layers, target_row=1)

        if corrupt == "drop_ratio2_carry":
            rb1 = int(eng_h.layers[1].ring_blocks[1])
            eng_h.layers[1].ring[rb1, (prefix_len - 1) % eng_h.layers[1].ring.shape[1]].zero_()
        elif corrupt == "drop_engram_lookback":
            lb = torch.full_like(lb, -1)

        h_h, _ = _step(model, eng_h.layers, [1], [(seq[prefix_len:], prefix_len, lb)], pool=pool)
        lp_h, _ = model.selected_logprob(h_h, tgt[prefix_len:])
        lp_diff, lp_max, lp_mean, h_diff = _compare(lp_h, lp_m[prefix_len:], h_h, h_m[prefix_len:])
        expect = "drift" if corrupt else "bitwise"
        ok = (lp_diff > 0 or h_diff > 0) if corrupt else (lp_diff == 0 and h_diff == 0)
        rows.append(
            {
                "row": row_id,
                "expect": expect,
                "prefix_len": prefix_len,
                "suffix_tokens": suffix_len,
                "logprob_mismatches": lp_diff,
                "max_abs_diff": lp_max,
                "mean_abs_diff": lp_mean,
                "hidden_diff_cells": h_diff,
                "ok": ok,
            }
        )

    check_cut("A0_even_hit_P128", 128, 64, seed=10)
    check_cut("A0_odd_hit_P127", 127, 64, seed=20)
    check_cut("A0_odd_hit_P191", 191, 64, seed=30)
    check_cut("A0_engram_P3", 3, 64, seed=40)

    # Multi-turn parallel-tool-call + CoW branch + post-HIT decode CUDA graph
    g = torch.Generator().manual_seed(55)
    p_len, tr1_len, tr2_len, dec_len = 177, 37, 29, 8
    seq = torch.randint(0, 1024, (p_len + tr1_len + tr2_len + dec_len,), generator=g).cuda()
    tgt = torch.randint(0, 1024, (seq.shape[0],), generator=g).cuda()

    eng_m = _Engine(model, 1, 1024, seed=61)
    h_m, _ = _step(model, eng_m.layers, [0], [(seq, 0, empty_lb)])
    lp_m, _ = model.selected_logprob(h_m, tgt)

    eng_h = _Engine(model, 2, 1024, seed=62)
    store = PrefixCacheStore(model.config)
    pool = ScratchStatePool()
    _step(model, eng_h.layers, [0], [(seq[:p_len], 0, empty_lb)], pool=pool)
    snap = store.capture(seq[:p_len], eng_h.layers, req_row=0)
    lb1 = store.restore(snap, eng_h.layers, target_row=1)
    h1, _ = _step(model, eng_h.layers, [1], [(seq[p_len : p_len + tr1_len], p_len, lb1)], pool=pool)
    p2 = p_len + tr1_len
    lb2 = build_prefix_lookback(seq[:p2], depth, device="cuda")
    h2, _ = _step(model, eng_h.layers, [1], [(seq[p2 : p2 + tr2_len], p2, lb2)], pool=pool)
    h_mt = torch.cat([h1, h2])
    lp_mt, _ = model.selected_logprob(h_mt, tgt[p_len : p2 + tr2_len])
    lp_d, lp_mx, lp_mn, h_d = _compare(
        lp_mt, lp_m[p_len : p2 + tr2_len], h_mt, h_m[p_len : p2 + tr2_len]
    )
    rows.append(
        {
            "row": "A0_parallel_toolcall",
            "expect": "bitwise",
            "prefix_len": p_len,
            "suffix_tokens": tr1_len + tr2_len,
            "logprob_mismatches": lp_d,
            "max_abs_diff": lp_mx,
            "mean_abs_diff": lp_mn,
            "hidden_diff_cells": h_d,
            "ok": lp_d == 0 and h_d == 0,
        }
    )

    for layer in model.layers:
        layer.moe.check_finite = "defer"
    graphs = DecodeGraphs(model, max_model_len=1024, sizes=(1,))
    p_dec = p2 + tr2_len
    h_decs = []
    for k in range(dec_len):
        pos = p_dec + k
        ids_k = seq[pos : pos + 1]
        seq_k = torch.tensor([pos + 1], dtype=torch.int32, device="cuda")
        lb_k = build_prefix_lookback(seq[:pos], depth, device="cuda").unsqueeze(0)
        win_k = engram_windows(
            ids_k,
            torch.tensor([0, 1], dtype=torch.long, device="cuda"),
            lb_k,
            model.config.engram_max_ngram_size,
        )
        engram_r = model.engram_rows(win_k)
        h_decs.append(
            graphs.run(1, 1, ids_k, seq_k, _slice_rows(eng_h.layers, [1]), engram_r).clone()
        )
    h_g = torch.cat(h_decs)
    lp_g, _ = model.selected_logprob(h_g, tgt[p_dec : p_dec + dec_len])
    lp_d, lp_mx, lp_mn, h_d = _compare(lp_g, lp_m[p_dec:], h_g, h_m[p_dec:])
    rows.append(
        {
            "row": "A0_hit_decode_graph",
            "expect": "bitwise",
            "prefix_len": p_dec,
            "suffix_tokens": dec_len,
            "logprob_mismatches": lp_d,
            "max_abs_diff": lp_mx,
            "mean_abs_diff": lp_mn,
            "hidden_diff_cells": h_d,
            "ok": lp_d == 0 and h_d == 0,
        }
    )

    # Negative drift controls (#230)
    check_cut("A1_drop_r2_carry", 127, 64, seed=80, corrupt="drop_ratio2_carry")
    check_cut("A2_drop_engram_lb", 128, 64, seed=90, corrupt="drop_engram_lookback")
    assert all(r["ok"] for r in rows), f"consistency failure: {rows}"
    return rows


def estimate_step_flops_bytes(
    cfg: Dsv41Config, query_tokens: int, total_seq: int
) -> tuple[float, float]:
    """Approximate useful FLOPs and compulsory HBM bytes for 7-layer toy DSv4.1 step."""
    h = cfg.hidden_size
    n_layers = cfg.num_hidden_layers
    # Dense attention projections + MoE (top-6 routed + 1 shared)
    per_tok_dense_flops = 2.0 * (
        h * (cfg.q_lora_rank + cfg.head_dim)
        + cfg.q_lora_rank * (cfg.num_attention_heads * cfg.head_dim)
        + (cfg.num_attention_heads * cfg.head_dim) * cfg.o_lora_rank
        + (cfg.o_groups * cfg.o_lora_rank) * h
        + 3.0 * h * cfg.moe_intermediate_size * (1 + cfg.num_experts_per_tok)
    )
    attn_flops = 4.0 * cfg.num_attention_heads * cfg.head_dim * query_tokens * min(total_seq, 640)
    total_flops = n_layers * (query_tokens * per_tok_dense_flops + attn_flops)
    # Compulsory bytes: activations + active weights (BF16 dense + FP4 routed)
    dense_w_bytes = (
        n_layers
        * 2.0
        * (
            h * (cfg.q_lora_rank + cfg.head_dim)
            + cfg.q_lora_rank * cfg.num_attention_heads * cfg.head_dim
            + cfg.o_groups
            * cfg.o_lora_rank
            * (cfg.num_attention_heads * cfg.head_dim // cfg.o_groups)
            + h * cfg.o_groups * cfg.o_lora_rank
            + 3 * h * cfg.moe_intermediate_size
        )
    )
    active_experts = min(cfg.n_routed_experts, max(1, query_tokens * cfg.num_experts_per_tok))
    routed_w_bytes = n_layers * active_experts * 3 * h * cfg.moe_intermediate_size * 0.5
    act_bytes = n_layers * query_tokens * h * 2.0 * 12.0
    return total_flops, dense_w_bytes + routed_w_bytes + act_bytes


def run_perf_and_roofline(model) -> tuple[list[dict], dict, list[RooflinePoint]]:
    depth = model.config.engram_max_ngram_size - 1
    empty_lb = torch.full((depth,), -1, dtype=torch.long, device="cuda")
    suffix_len = 64
    prefix_lens = [255, 511, 1023, 2047]  # all odd to exercise ratio-2 open-pair carry!
    perf_rows: list[dict] = []
    roof_pts: list[RooflinePoint] = []
    pool = ScratchStatePool()

    for p_len in prefix_lens:
        total_len = p_len + suffix_len
        g = torch.Generator().manual_seed(1000 + p_len)
        seq = torch.randint(0, 1024, (total_len,), generator=g).cuda()

        eng_m = _Engine(model, 1, total_len + 64, seed=1)

        def _run_miss(layers=eng_m.layers, s=seq):
            _step(model, layers, [0], [(s, 0, empty_lb)], pool=pool)

        t_miss = gpu_median_s(_run_miss, iters=15, warmup=4)

        eng_h = _Engine(model, 2, total_len + 64, seed=2)
        store = PrefixCacheStore(model.config)
        _step(model, eng_h.layers, [0], [(seq[:p_len], 0, empty_lb)], pool=pool)
        snap = store.capture(seq[:p_len], eng_h.layers, req_row=0)
        lb = store.restore(snap, eng_h.layers, target_row=1)
        suffix = seq[p_len:]

        def _run_hit(st=store, sn=snap, layers=eng_h.layers, suf=suffix, pl=p_len, look=lb):
            st.restore(sn, layers, target_row=1)
            _step(model, layers, [1], [(suf, pl, look)], pool=pool)

        t_hit = gpu_median_s(_run_hit, iters=15, warmup=4)
        speedup = t_miss / t_hit
        perf_rows.append(
            {
                "prefix_len": p_len,
                "suffix_len": suffix_len,
                "total_len": total_len,
                "miss_ms": t_miss * 1e3,
                "hit_ms": t_hit * 1e3,
                "ttft_speedup": speedup,
                "miss_tok_s": total_len / t_miss,
                "hit_effective_tok_s": total_len / t_hit,
            }
        )
        fl_m, by_m = estimate_step_flops_bytes(model.config, total_len, total_len)
        fl_h, by_h = estimate_step_flops_bytes(model.config, suffix_len, total_len)
        roof_pts.append(
            RooflinePoint(f"MISS cold prefill T={total_len}", fl_m, by_m, t_miss, "BF16 tensor")
        )
        roof_pts.append(
            RooflinePoint(
                f"HIT suffix q={suffix_len} (P={p_len})", fl_h, by_h, t_hit, "BF16 tensor"
            )
        )

    # Decode CUDA graph vs eager decode after odd prefix-cache HIT (B=1, 8, 16)
    decode_rows = {}
    for bsz in (1, 8, 16):
        p_len = 511
        eng_d = _Engine(model, bsz, p_len + 64, seed=77)
        g = torch.Generator().manual_seed(88 + bsz)
        pref_seq = torch.randint(0, 1024, (p_len,), generator=g).cuda()
        _step(model, eng_d.layers, [0], [(pref_seq, 0, empty_lb)], pool=pool)
        d_store = PrefixCacheStore(model.config)
        d_snap = d_store.capture(pref_seq, eng_d.layers, req_row=0)
        for r in range(1, bsz):
            d_store.restore(d_snap, eng_d.layers, target_row=r)
        ids_step = torch.randint(0, 1024, (bsz,), generator=g).cuda()
        seq_step = torch.full((bsz,), p_len + 1, dtype=torch.int32, device="cuda")
        lb_step = d_snap.lookback_tail.unsqueeze(0).expand(bsz, -1).contiguous()
        win_step = engram_windows(
            ids_step,
            torch.arange(bsz + 1, dtype=torch.long, device="cuda"),
            lb_step,
            model.config.engram_max_ngram_size,
        )
        engram_r = model.engram_rows(win_step)
        graphs = DecodeGraphs(model, max_model_len=p_len + 64, sizes=(bsz,))

        def _run_eager(layers=eng_d.layers, b=bsz, ids=ids_step, pl=p_len, lbs=lb_step):
            _step(
                model,
                layers,
                list(range(b)),
                [(ids[r : r + 1], pl, lbs[r]) for r in range(b)],
                pool=pool,
            )

        t_eager = gpu_median_s(_run_eager, iters=15, warmup=3)
        # Warm capture + time replay
        graphs.run(bsz, bsz, ids_step, seq_step, eng_d.layers, engram_r)

        def _run_graph(
            gr=graphs, b=bsz, ids=ids_step, sq=seq_step, layers=eng_d.layers, er=engram_r
        ):
            gr.run(b, b, ids, sq, layers, er)

        t_graph = gpu_median_s(_run_graph, iters=30, warmup=5)
        decode_rows[f"B={bsz}"] = {
            "batch": bsz,
            "eager_ms": t_eager * 1e3,
            "graph_ms": t_graph * 1e3,
            "speedup": t_eager / t_graph,
            "graph_tok_s": bsz / t_graph,
        }
        fl_d, by_d = estimate_step_flops_bytes(model.config, bsz, p_len + 1)
        roof_pts.append(
            RooflinePoint(f"Post-HIT decode graph B={bsz}", fl_d, by_d, t_graph, "BF16 tensor")
        )
    return perf_rows, decode_rows, roof_pts


def chart_consistency(rows: list[dict], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=160)
    labels = [r["row"] for r in rows]
    diffs = [r["logprob_mismatches"] for r in rows]
    totals = [r["suffix_tokens"] for r in rows]
    cols = ["#188038" if r["expect"] == "bitwise" else "#D93025" for r in rows]
    x = np.arange(len(rows))
    ax.bar(x, [max(d, 0.25) for d in diffs], color=cols, edgecolor="#111827", linewidth=0.8)
    for i, (d, tot, r) in enumerate(zip(diffs, totals, rows, strict=True)):
        tag = f"{d}/{tot}\nmax={r['max_abs_diff']:.1e}" if d > 0 else f"0/{tot}\nmax=0.0"
        ax.text(i, max(d, 0.25) * 1.15, tag, ha="center", fontsize=8.0, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.15, max(max(diffs) * 4.5, 100))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Mismatched FP32 selected-token logprobs (log; 0 at 0.25)")
    ax.set_title(
        "DSv4.1-1214 Prefix-Cache Consistency (#1125 Task 07): "
        "Green = 0 Mismatch Required, Red = Drift Control Detected"
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def chart_perf(perf_rows: list[dict], decode_rows: dict, device_name: str, out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=160)
    x = np.arange(len(perf_rows))
    labels = [f"P={r['prefix_len']}\n(+{r['suffix_len']})" for r in perf_rows]
    miss_ms = [r["miss_ms"] for r in perf_rows]
    hit_ms = [r["hit_ms"] for r in perf_rows]

    ax1.bar(
        x - 0.19, miss_ms, 0.36, label="Cold-prefill MISS", color="#94A3B8", edgecolor="#111827"
    )
    ax1.bar(
        x + 0.19,
        hit_ms,
        0.36,
        label="Prefix-cache HIT (odd P carry)",
        color="#1A73E8",
        edgecolor="#111827",
    )
    for i, r in enumerate(perf_rows):
        ax1.text(
            i,
            max(r["miss_ms"], r["hit_ms"]) * 1.04,
            f"{r['ttft_speedup']:.2f}x",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, max(miss_ms) * 1.22)
    ax1.set_ylabel("Step latency / TTFT (ms, lower is better)")
    ax1.set_title(f"Multi-Turn Tool-Result TTFT: HIT vs MISS ({device_name})")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    d_keys = list(decode_rows.keys())
    xd = np.arange(len(d_keys))
    e_ms = [decode_rows[k]["eager_ms"] for k in d_keys]
    g_ms = [decode_rows[k]["graph_ms"] for k in d_keys]
    ax2.bar(
        xd - 0.19, e_ms, 0.36, label="Post-HIT eager decode", color="#F59E0B", edgecolor="#111827"
    )
    ax2.bar(
        xd + 0.19,
        g_ms,
        0.36,
        label="Post-HIT DecodeGraphs replay",
        color="#059669",
        edgecolor="#111827",
    )
    for i, k in enumerate(d_keys):
        sp = decode_rows[k]["speedup"]
        ax2.text(
            i,
            max(e_ms[i], g_ms[i]) * 1.04,
            f"{sp:.2f}x",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#065F46",
        )
    ax2.set_xticks(xd)
    ax2.set_xticklabels(d_keys, fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, max(e_ms) * 1.22)
    ax2.set_ylabel("Decode step latency (ms, lower is better)")
    ax2.set_title(f"Post-HIT Decode CUDA Graph Speedup ({device_name})")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1] / "docs/assets/validation/dsv41-1214-prefix-cache"
        ),
    )
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    cfg = Dsv41Config.from_dict({**toy_config(vocab_size=1024), "moe_intermediate_size": 256})
    ckpt = random_checkpoint(cfg, seed=0, device="cuda")
    model = load_model(ckpt, cfg, max_model_len=2560, token_map=list(range(1024)))

    consistency = run_consistency_suite(model)
    perf_rows, decode_rows, roof_pts = run_perf_and_roofline(model)

    chart_consistency(consistency, out_dir / "prefix-cache-consistency.png")
    chart_perf(perf_rows, decode_rows, roofs.name, out_dir / "prefix-cache-perf.png")
    plot_roofline(
        roof_pts,
        out_dir / "prefix-cache-roofline.png",
        roofs=roofs,
        measured_bw=bw,
        title=f"DSv4.1-1214 Prefix-Cache HIT/MISS & Decode Graphs on {roofs.name}",
    )
    rrows = roofline_rows(roof_pts, roofs, bw)

    results = {
        "task": "07_cuda_multiturn_prefix_cache",
        "device": roofs.name,
        "measured_copy_bw_gb_s": bw / 1e9,
        "scope_note": (
            "Single-GPU H20 SM90 qualification on full-topology 7-layer DSv4.1 model "
            "(WINDOW + FULL r2/Engram + REUSE r2 + FULL r1/L20-candidates + REUSE r1 + "
            "REINDEX r1 + REUSE r1). Full 40-layer EP4 qualification stays on 4xH200 gate #06."
        ),
        "consistency_rows": consistency,
        "prefill_hit_vs_miss": perf_rows,
        "post_hit_decode_graphs": decode_rows,
        "roofline": rrows,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# DSv4.1-1214 CUDA Multi-Turn Prefix-Cache Replay ({roofs.name}, #1125 Task 07)",
        "",
        f"> Scope: {results['scope_note']}",
        "",
        "## Consistency Gate (#230)",
        "",
        "| row | expect | prefix P | suffix tokens | FP32 logprob mismatches "
        "| max abs diff | mean abs diff | hidden diff cells | ok |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in consistency:
        lines.append(
            f"| `{r['row']}` | {r['expect']} | {r['prefix_len']} | {r['suffix_tokens']} "
            f"| **{r['logprob_mismatches']}** | {r['max_abs_diff']:.3e} | {r['mean_abs_diff']:.3e} "
            f"| {r['hidden_diff_cells']} | {r['ok']} |"
        )
    lines += [
        "",
        "## Prefix-Cache HIT vs Cold-Prefill MISS (Odd Prefix Cuts, Ratio-2 Carry Active)",
        "",
        "| prefix P | suffix q | MISS ms | HIT ms | TTFT speedup | HIT eff. tok/s |",
        "|---|---|---|---|---|---|",
    ]
    for r in perf_rows:
        lines.append(
            f"| {r['prefix_len']} | {r['suffix_len']} | {r['miss_ms']:.2f} "
            f"| {r['hit_ms']:.2f} | **{r['ttft_speedup']:.2f}x** | {r['hit_effective_tok_s']:.0f} |"
        )
    lines += [
        "",
        "## Post-HIT Decode CUDA Graphs vs Eager",
        "",
        "| batch | eager ms | DecodeGraphs ms | speedup | graph tok/s |",
        "|---|---|---|---|---|",
    ]
    for k, d in decode_rows.items():
        lines.append(
            f"| {k} | {d['eager_ms']:.2f} | {d['graph_ms']:.2f} "
            f"| **{d['speedup']:.2f}x** | {d['graph_tok_s']:.0f} |"
        )
    lines += ["", f"Measured H20 copy bandwidth: {bw / 1e9:.0f} GB/s.", "", "## Roofline", ""]
    lines += roofline_markdown(rrows)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Task 07 assets under {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
