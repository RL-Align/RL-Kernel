# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""H20 benchmark and validation chart generator for RFC #924 item 19 (hybrid_state_cache).

Generates three PNG validation charts under
``docs/assets/validation/kimi-k31-hybrid-cache/``:
  1. ``hcache-parity.png``   -- Prefill/decode, chunked prefill, cache-hit/miss, placement parity
  2. ``hcache-perf.png``     -- CUDA vs PyTorch eager latency & speedup for KDA + DSA cache ops
  3. ``hcache-roofline.png`` -- H20 4.0 TB/s HBM roofline & 93-layer 4K..1M memory footprint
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

from rl_engine.ops.attention.k31_hybrid_cache import (  # noqa: E402
    HybridCacheContractError,
    K31HybridCacheConfig,
    K31HybridStateCache,
    dsa_cache_gather,
    dsa_cache_scatter,
    dsa_cached_sparse_step_exact,
    kda_chunk_recurrence_exact,
    kda_state_gather,
    kda_state_scatter,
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


def _run_parity_checks() -> list[tuple[str, str, str, str]]:
    dev = torch.device("cuda")
    cfg = K31HybridCacheConfig(
        layer_schedule=("kda", "kda", "kda", "dsa"),
        kda_num_heads=4,
        kda_head_dim_k=16,
        kda_head_dim_v=16,
        kda_conv_width=4,
        max_kda_slots=16,
        dsa_latent_dim=64,
        dsa_index_heads=8,
        dsa_index_head_dim=16,
        block_size=16,
        max_dsa_pages=32,
    )
    cache = K31HybridStateCache(cfg, device=dev, require_cuda_kernels=True)
    seq_len = 64
    g = torch.Generator(device="cpu").manual_seed(2026)
    h, dk, dv, w = cfg.kda_num_heads, cfg.kda_head_dim_k, cfg.kda_head_dim_v, cfg.kda_conv_width
    q_kda = (torch.randn((1, seq_len, h, dk), generator=g) * 0.2).to(dev, torch.bfloat16)
    k_kda = (torch.randn((1, seq_len, h, dk), generator=g) * 0.2).to(dev, torch.bfloat16)
    v_kda = (torch.randn((1, seq_len, h, dv), generator=g) * 0.2).to(dev, torch.bfloat16)
    decay = torch.sigmoid(torch.randn((1, seq_len, h), generator=g)).to(dev)
    beta = (torch.sigmoid(torch.randn((1, seq_len, h), generator=g)) * 0.2).to(dev)
    conv_w = (torch.randn((h, w, dk), generator=g) * 0.2).to(dev)
    dq_i = torch.randn((seq_len, cfg.dsa_index_heads, cfg.dsa_index_head_dim), generator=g).to(
        dev, torch.bfloat16
    )
    dq_l = torch.randn((seq_len, cfg.dsa_latent_dim), generator=g).to(dev, torch.bfloat16)
    dkv = torch.randn((seq_len, cfg.dsa_latent_dim), generator=g).to(dev, torch.bfloat16)
    dik = torch.randn(
        (seq_len, cfg.dsa_index_heads, cfg.dsa_index_head_dim), generator=g
    ).to(dev, torch.float8_e4m3fn).view(torch.uint8)
    dis = (torch.rand((seq_len, cfg.dsa_index_heads), generator=g) + 0.1).to(dev)

    def run(handle, chunks, start_pos=0):
        slot_t = torch.tensor([handle.kda_slot], dtype=torch.int64, device=dev)
        k_outs, d_outs, i_outs = [], [], []
        pos = start_pos
        for cs in chunks:
            end = pos + cs
            rec, conv = cache.read_kda_state(0, slot_t)
            ko, rec, conv = kda_chunk_recurrence_exact(
                q_kda[:, pos:end],
                k_kda[:, pos:end],
                v_kda[:, pos:end],
                decay[:, pos:end],
                beta[:, pos:end],
                conv_w,
                rec,
                conv,
            )
            cache.write_kda_state(0, rec, conv, slot_t)
            k_outs.append(ko)
            cache.ensure_capacity(handle, end)
            wslots = torch.tensor(
                handle.token_slots(pos, cs, cfg.block_size), dtype=torch.int64, device=dev
            )
            cache.write_dsa_tokens(3, dkv[pos:end], dik[pos:end], dis[pos:end], wslots)
            handle.seq_len = end
            hslots = torch.tensor(
                handle.token_slots(0, end, cfg.block_size), dtype=torch.int64, device=dev
            )
            hkv, hik, his = cache.read_dsa_tokens(3, hslots)
            do, ids = dsa_cached_sparse_step_exact(
                dq_i[pos:end],
                dq_l[pos:end],
                hkv,
                hik,
                his,
                top_k=32,
                causal_lengths=list(range(pos + 1, end + 1)),
            )
            d_outs.append(do)
            i_outs.append(ids)
            pos = end
        return torch.cat(k_outs, dim=1), torch.cat(d_outs, dim=0), torch.cat(i_outs, dim=0)

    h_full = cache.allocate_sequence(initial_tokens=seq_len, explicit_kda_slot=0)
    k_ref, d_ref, i_ref = run(h_full, [seq_len])

    rows: list[tuple[str, str, str, str]] = []

    # 1. Prefill(40) -> Decode(24x1)
    h_pd = cache.allocate_sequence(initial_tokens=40, explicit_kda_slot=2)
    k_pd, d_pd, i_pd = run(h_pd, [40] + [1] * 24)
    assert torch.equal(k_ref, k_pd) and torch.equal(d_ref, d_pd) and torch.equal(i_ref, i_pd)
    rows.append(("Prefill(40) + Decode(24x1)", "0 bit diff", "0 bit diff", "PASS"))

    # 2. Uniform Chunked Prefill (4x16)
    h_c1 = cache.allocate_sequence(initial_tokens=16, explicit_kda_slot=3)
    k_c1, d_c1, i_c1 = run(h_c1, [16, 16, 16, 16])
    assert torch.equal(k_ref, k_c1) and torch.equal(d_ref, d_c1) and torch.equal(i_ref, i_c1)
    rows.append(("Chunked Prefill [16,16,16,16]", "0 bit diff", "0 bit diff", "PASS"))

    # 3. Irregular Chunked Prefill [7, 19, 13, 25]
    h_c2 = cache.allocate_sequence(initial_tokens=7, explicit_kda_slot=4)
    k_c2, d_c2, i_c2 = run(h_c2, [7, 19, 13, 25])
    assert torch.equal(k_ref, k_c2) and torch.equal(d_ref, d_c2) and torch.equal(i_ref, i_c2)
    rows.append(("Irregular Chunks [7,19,13,25]", "0 bit diff", "0 bit diff", "PASS"))

    # 4. Prefix Cache-Hit vs Cold Miss + Scrambled Physical Pages
    h_pref = cache.allocate_sequence(
        initial_tokens=37, explicit_kda_slot=11, explicit_pages=[29, 25, 21]
    )
    run(h_pref, [37])
    h_hit = cache.fork_prefix_snapshot(
        h_pref, prefix_tokens=37, explicit_kda_slot=8, explicit_pages=[28, 24, 20]
    )
    k_hit, d_hit, i_hit = run(h_hit, [15] + [1] * 12, start_pos=37)
    assert (
        torch.equal(k_ref[:, 37:], k_hit)
        and torch.equal(d_ref[37:], d_hit)
        and torch.equal(i_ref[37:], i_hit)
    )
    rows.append(("Prefix Hit vs Miss (scrambled pages)", "0 bit diff", "0 bit diff", "PASS"))

    # 5. Negative control: wrong layer kind fails closed
    caught = False
    try:
        cache.read_kda_state(3, torch.tensor([0], dtype=torch.int64, device=dev))
    except HybridCacheContractError:
        caught = True
    assert caught
    rows.append(("NegCtrl: KDA op on DSA layer", "Fail-closed", "Error raised", "PASS"))

    # 6. Negative control: zeroed conv state at handoff detected
    h_bad = cache.allocate_sequence(initial_tokens=32, explicit_kda_slot=13)
    run(h_bad, [32])
    rec, conv = cache.read_kda_state(0, torch.tensor([h_bad.kda_slot], device=dev))
    cache.write_kda_state(
        0, rec, torch.zeros_like(conv), torch.tensor([h_bad.kda_slot], device=dev)
    )
    k_bad, _, _ = run(h_bad, [1] * 32, start_pos=32)
    diff_bits = int((k_ref[:, 32:] != k_bad).sum().item())
    assert diff_bits > 0
    rows.append(
        ("NegCtrl: dropped KDA conv handoff", f"{diff_bits} elems drift", "Detected", "PASS")
    )

    return rows


def plot_parity(out_dir: Path) -> None:
    rows = _run_parity_checks()
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.axis("off")
    ax.set_title(
        "Kimi-K3.1-Pro Hybrid State Cache (RFC #924 Item 19) -- "
        "Bitwise Parity & Controls (NVIDIA H20)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    cols = ["Contract / Scenario", "KDA State + Out", "DSA Paged + Top-K", "Gate"]
    tbl = ax.table(
        cellText=rows,
        colLabels=cols,
        loc="center",
        cellLoc="left",
        colWidths=[0.38, 0.24, 0.26, 0.12],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.75)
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
    fig.savefig(out_dir / "hcache-parity.png", dpi=180)
    plt.close(fig)


def plot_perf_and_roofline(out_dir: Path) -> None:
    # 1. KDA state scatter/gather benchmark (K3.1 geometry: H=32, Dk=128, Dv=128, W=4)
    kda_batches = [1, 4, 16, 32, 64]
    pool_r = torch.zeros((64, 32, 128, 128), dtype=torch.float32, device="cuda")
    pool_c = torch.zeros((64, 32, 4, 128), dtype=torch.float32, device="cuda")

    kda_cuda_us, kda_eager_us, kda_bw = [], [], []
    for b in kda_batches:
        sr = torch.randn((b, 32, 128, 128), dtype=torch.float32, device="cuda")
        sc = torch.randn((b, 32, 4, 128), dtype=torch.float32, device="cuda")
        slots = torch.randperm(64, device="cuda")[:b].to(torch.int64)
        or_buf = torch.empty_like(sr)
        oc_buf = torch.empty_like(sc)

        def roundtrip_kda_state(sr=sr, sc=sc, pr=pool_r, pc=pool_c, sl=slots, ob=or_buf, oc=oc_buf):
            kda_state_scatter(sr, sc, pr, pc, sl, allow_fallback=False)
            kda_state_gather(pr, pc, sl, ob, oc, allow_fallback=False)

        t_c = _cuda_time_us(roundtrip_kda_state)

        def eager_kda(sr=sr, sc=sc, pr=pool_r, pc=pool_c, sl=slots, ob=or_buf, oc=oc_buf):
            # randperm produces only valid slots. Reuse the CUDA path's output buffers.
            pr.index_copy_(0, sl, sr)
            pc.index_copy_(0, sl, sc)
            torch.index_select(pr, 0, sl, out=ob)
            torch.index_select(pc, 0, sl, out=oc)

        t_e = _cuda_time_us(eager_kda)
        # Scatter (R+W) + Gather (R+W) = 4x payload bytes
        payload = b * (32 * 128 * 128 * 4 + 32 * 4 * 128 * 4)
        bw = (4.0 * payload / 1e12) / (t_c / 1e6)
        kda_cuda_us.append(t_c)
        kda_eager_us.append(t_e)
        kda_bw.append(bw)

    del pool_r, pool_c
    torch.cuda.empty_cache()

    # 2. DSA paged scatter/gather benchmark across token counts (D_kv=576, H_idx=32, D_idx=128)
    dsa_tokens = [64, 256, 1024, 4096, 8192]
    pages, block_size = 160, 64  # 10240 slots
    pkv = torch.zeros((pages, block_size, 576), dtype=torch.bfloat16, device="cuda")
    pik = torch.zeros((pages, block_size, 32, 128), dtype=torch.uint8, device="cuda")
    pis = torch.zeros((pages, block_size, 32), dtype=torch.float32, device="cuda")

    dsa_cuda_us, dsa_eager_us, dsa_bw = [], [], []
    for tok in dsa_tokens:
        skv = torch.randn((tok, 576), dtype=torch.bfloat16, device="cuda")
        sik = torch.randint(0, 256, (tok, 32, 128), dtype=torch.uint8, device="cuda")
        sis = torch.rand((tok, 32), dtype=torch.float32, device="cuda")
        slots = torch.randperm(pages * block_size, device="cuda")[:tok].to(torch.int64)
        okv = torch.empty_like(skv)
        oik = torch.empty_like(sik)
        ois = torch.empty_like(sis)

        def roundtrip_dsa_cache(skv=skv, sik=sik, sis=sis, sl=slots, okv=okv, oik=oik, ois=ois):
            dsa_cache_scatter(skv, sik, sis, pkv, pik, pis, sl, allow_fallback=False)
            dsa_cache_gather(pkv, pik, pis, sl, okv, oik, ois, allow_fallback=False)

        t_c = _cuda_time_us(roundtrip_dsa_cache)

        def eager_dsa(skv=skv, sik=sik, sis=sis, sl=slots, okv=okv, oik=oik, ois=ois):
            flat_kv = pkv.view(-1, 576)
            flat_ik = pik.view(-1, 32, 128)
            flat_is = pis.view(-1, 32)
            flat_kv.index_copy_(0, sl, skv)
            flat_ik.index_copy_(0, sl, sik)
            flat_is.index_copy_(0, sl, sis)
            torch.index_select(flat_kv, 0, sl, out=okv)
            torch.index_select(flat_ik, 0, sl, out=oik)
            torch.index_select(flat_is, 0, sl, out=ois)

        t_e = _cuda_time_us(eager_dsa)
        payload = tok * (576 * 2 + 32 * 128 * 1 + 32 * 4)
        bw = (4.0 * payload / 1e12) / (t_c / 1e6)
        dsa_cuda_us.append(t_c)
        dsa_eager_us.append(t_e)
        dsa_bw.append(bw)

    # Plot hcache-perf.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    idx1 = np.arange(len(kda_batches))
    w = 0.36
    ax1.bar(idx1 - w / 2, kda_cuda_us, width=w, label="CUDA k31_kda_state (S+G)", color="#1565c0")
    ax1.bar(idx1 + w / 2, kda_eager_us, width=w, label="PyTorch Eager Indexing", color="#ef6c00")
    for i, (c, e) in enumerate(zip(kda_cuda_us, kda_eager_us, strict=True)):
        ax1.text(i, max(c, e) * 1.08, f"{e/c:.2f}x", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(idx1)
    ax1.set_xticklabels([str(b) for b in kda_batches])
    ax1.set_xlabel("Active Sequences B (H=32, Dk=128, Dv=128, W=4)")
    ax1.set_ylabel("Median Scatter + Gather Latency (us)")
    ax1.set_title("KDA State Pool Scatter + Gather")
    ax1.set_ylim(0, max(kda_eager_us) * 1.25)
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    idx2 = np.arange(len(dsa_tokens))
    ax2.bar(idx2 - w / 2, dsa_cuda_us, width=w, label="CUDA k31_dsa_cache (S+G)", color="#2e7d32")
    ax2.bar(idx2 + w / 2, dsa_eager_us, width=w, label="PyTorch Eager Indexing", color="#ef6c00")
    for i, (c, e) in enumerate(zip(dsa_cuda_us, dsa_eager_us, strict=True)):
        ax2.text(i, max(c, e) * 1.08, f"{e/c:.2f}x", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(idx2)
    ax2.set_xticklabels([str(t) for t in dsa_tokens])
    ax2.set_xlabel("Tokens T (Latent KV 576 BF16 + 32x128 FP8 Index)")
    ax2.set_ylabel("Median Scatter + Gather Latency (us)")
    ax2.set_title("Gated DSA Paged Cache Scatter + Gather")
    ax2.set_ylim(0, max(dsa_eager_us) * 1.25)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Kimi-K3.1-Pro Hybrid Cache CUDA Kernels on NVIDIA H20 96GB (SM90)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_dir / "hcache-perf.png", dpi=180)
    plt.close(fig)

    # Plot hcache-roofline.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax1.plot(idx1, kda_bw, marker="o", linewidth=2.2, color="#1565c0", label="KDA State (S+G)")
    ax1.plot(idx2, dsa_bw, marker="s", linewidth=2.2, color="#2e7d32", label="DSA Paged (S+G)")
    ax1.axhline(
        H20_HBM_TBS,
        color="#c62828",
        linestyle="--",
        linewidth=1.8,
        label=f"H20 Datasheet HBM Roof ({H20_HBM_TBS:.1f} TB/s)",
    )
    for i, bw in enumerate(kda_bw):
        ax1.annotate(
            f"{bw:.2f}",
            (i, bw),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.0,
            color="#1565c0",
        )
    for i, bw in enumerate(dsa_bw):
        offset_y = 8 if i == 0 else -14
        ax1.annotate(
            f"{bw:.2f}",
            (i, bw),
            textcoords="offset points",
            xytext=(0, offset_y),
            ha="center",
            fontsize=8.0,
            color="#2e7d32",
        )
    ax1.set_xticks(idx1)
    ax1.set_xticklabels(
        [f"B={b}\nT={t}" for b, t in zip(kda_batches, dsa_tokens, strict=True)], fontsize=8.5
    )
    ax1.set_ylabel("Effective HBM Bandwidth (TB/s)")
    ax1.set_title("HBM Bandwidth Roofline (128-bit Vectorized Copy)")
    ax1.set_ylim(0, H20_HBM_TBS * 1.22)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # 93-layer memory footprint from 4K to 1M tokens
    full_cfg = K31HybridCacheConfig()
    ctx_lens = [4096, 16384, 65536, 131072, 262144, 1048576]
    ctx_labels = ["4K", "16K", "64K", "128K", "256K", "1M"]
    kda_gb = [full_cfg.estimate_bytes_for_sequence(L)["kda_bytes"] / 1e9 for L in ctx_lens]
    dsa_gb = [full_cfg.estimate_bytes_for_sequence(L)["dsa_bytes"] / 1e9 for L in ctx_lens]
    cx = np.arange(len(ctx_lens))
    bw_bar = 0.38
    ax2.bar(
        cx - bw_bar / 2, kda_gb, width=bw_bar, label="69 KDA Layers (O(1) State)", color="#1565c0"
    )
    ax2.bar(
        cx + bw_bar / 2,
        dsa_gb,
        width=bw_bar,
        label="24 Gated DSA Layers (Paged O(L))",
        color="#2e7d32",
    )
    ax2.set_yscale("log")
    ax2.set_ylim(0.05, 300.0)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(ctx_labels)
    ax2.set_xlabel("Context Length (1 Sequence, Full 93-Layer K3.1)")
    ax2.set_ylabel("Cache Footprint per Sequence (GB, log)")
    ax2.set_title("93-Layer Hybrid Cache Footprint (4K to 1M Context)")
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Kimi-K3.1-Pro Hybrid State Cache Roofline & Memory Scaling (NVIDIA H20)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_dir / "hcache-roofline.png", dpi=180)
    plt.close(fig)

    print("KDA Summary (H20):")
    for b, c, e, bw in zip(kda_batches, kda_cuda_us, kda_eager_us, kda_bw, strict=True):
        print(
            f"  B={b:2d}: cuda={c:7.1f} us, eager={e:7.1f} us, "
            f"speedup={e/c:.2f}x, bw={bw:.2f} TB/s"
        )
    print("DSA Summary (H20):")
    for t, c, e, bw in zip(dsa_tokens, dsa_cuda_us, dsa_eager_us, dsa_bw, strict=True):
        print(
            f"  T={t:4d}: cuda={c:7.1f} us, eager={e:7.1f} us, "
            f"speedup={e/c:.2f}x, bw={bw:.2f} TB/s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark K3.1 hybrid state cache on CUDA.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/assets/validation/kimi-k31-hybrid-cache"),
        help="Directory to write validation PNG charts.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_parity(args.out_dir)
    plot_perf_and_roofline(args.out_dir)


if __name__ == "__main__":
    main()
