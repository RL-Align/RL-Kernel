# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 reduced four-layer chain (RFC #924 item 27): consistency, performance, roofline.

* consistency: the #230 matrix (A0, C0-C2, B0-B2, A1-A5, HF) on real checkpoint tensors plus a
  first-drift heatmap (layer x op, coloured by drift magnitude);
* perf: per-op time of the strict train prefill, tokens/s of train prefill, rollout chunked
  prefill, rollout decode and train fwd+bwd, strict vs the HF transcription reference, and the CUDA
  short-conv kernel vs the torch stand-in inside the chain;
* roofline: the main chain operators and the new short-conv kernel against the H20 peaks.

Run from the repo root on the H20 (strict det-GEMM environment):
``CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 PYTHONPATH=. python
benchmarks/benchmark_kimi_k31_four_layer_chain.py``. Needs the real-tensor cache
(``K31_TEXT4L_CACHE``). Output: ``docs/assets/validation/kimi-k31-four-layer-chain/``.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv as cuda_conv  # noqa: E402
from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv_fused  # noqa: E402
from rl_engine.validation.k31_chain import weights as W  # noqa: E402
from rl_engine.validation.k31_chain.chain import (  # noqa: E402
    ABLATIONS,
    HFOps,
    K31Chain,
    StrictOps,
    build_fixture,
)
from rl_engine.validation.k31_chain.config import DEFAULT_LENGTHS, DEFAULT_SEED, DIMS  # noqa: E402
from rl_engine.validation.k31_chain.matrix import Matrix  # noqa: E402

OUT = Path("docs/assets/validation/kimi-k31-four-layer-chain")
BF = torch.bfloat16
DEV = "cuda"
ABL_KEYS = ("A1", "A2", "A3", "A4", "A5")
GROUP_COLORS = {
    "attention": "#00798c",
    "attnres": "#edae49",
    "norm": "#8d6a9f",
    "dense_mlp": "#66a182",
    "moe_mlp": "#d1495b",
    "router": "#30638e",
    "indexer_topk": "#9c755f",
    "embedding": "#999999",
    "lm_head_logp": "#222222",
}


class TorchConvStrict(StrictOps):
    """Strict chain with the former torch stand-in for the q/k/v short conv (A/B timing only)."""

    conv_prefill = HFOps.conv_prefill
    conv_decode = HFOps.conv_decode


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def median(xs):
    return statistics.median(xs)


def cuda_time(fn, reps: int, warmup: int = 2) -> float:
    """Median seconds of ``fn`` over ``reps`` calls, CUDA events."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / 1e3)
    return median(ts)


# ------------------------------------------------------------------------------ op profiling


@contextlib.contextmanager
def op_profile(chain: K31Chain):
    """Collect per-op stream time per mode (``train`` / ``prefill`` / ``decode``).

    Every op boundary of the chain records a CUDA event (``K31Chain.timer``); the interval ending
    at a boundary is attributed to that boundary's op (it includes the glue since the previous one).
    """
    agg = collections.defaultdict(lambda: collections.defaultdict(float))
    calls = collections.Counter()
    orig = chain._forward

    def fwd(ids, tgt, seg, rt, store, grad=False):
        mode = (
            "train" if rt is None else ("decode" if all(n == 1 for n in seg.lengths) else "prefill")
        )
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        chain.timer = []
        try:
            out = orig(ids, tgt, seg, rt, store, grad)
            torch.cuda.synchronize()
            prev = start
            for (li, group, name, op), ev in chain.timer:
                agg[mode][(li, group, name, op)] += prev.elapsed_time(ev)
                prev = ev
        finally:
            chain.timer = None
        calls[mode] += 1
        return out

    chain._forward = fwd
    try:
        yield agg, calls
    finally:
        chain._forward = orig


def per_op_table(agg_mode: dict, ncalls: int) -> list[dict]:
    rows = [
        {"layer": k[0], "group": k[1], "name": k[2], "op": k[3], "ms_per_call": v / max(ncalls, 1)}
        for k, v in agg_mode.items()
    ]
    return sorted(rows, key=lambda r: -r["ms_per_call"])


# ------------------------------------------------------------------------------ perf section


def perf_section(w, fx, reps: int) -> dict:
    out: dict = {}
    strict = K31Chain(w, StrictOps())
    stand = K31Chain(w, TorchConvStrict())
    hf = K31Chain(w, HFOps())
    total = fx.total

    def train_secs(chain):
        chain.run_train(fx, record=False)  # warmup
        return median([chain.run_train(fx, record=False).seconds for _ in range(reps)])

    def rollout_stats(chain):
        chain.run_rollout(fx, record=False)  # warmup
        runs = [chain.run_rollout(fx, record=False) for _ in range(reps)]
        pre = median([r.extra["prefill_tokens"] / r.extra["prefill_seconds"] for r in runs])
        dec = median([r.extra["decode_tokens"] / r.extra["decode_seconds"] for r in runs])
        dsec = median([r.extra["decode_seconds"] / r.extra["calls"]["decode"] for r in runs])
        return pre, dec, dsec

    log("perf: strict train / rollout")
    t = train_secs(strict)
    pre, dec, dsec = rollout_stats(strict)
    log("perf: fwd+bwd")
    strict.run_train_backward(fx)
    bw = median([strict.run_train_backward(fx)[0].seconds for _ in range(max(2, reps - 1))])
    out["strict"] = {
        "train_prefill_seconds": t,
        "train_prefill_tokens_per_s": total / t,
        "rollout_chunked_prefill_tokens_per_s": pre,
        "rollout_decode_tokens_per_s": dec,
        "rollout_decode_ms_per_step": dsec * 1e3,
        "train_fwd_bwd_seconds": bw,
        "train_fwd_bwd_tokens_per_s": total / bw,
        "tokens": total,
        "lengths": list(fx.lengths),
        "decode_batch": fx.n,
    }
    log("perf: torch-stand-in conv chain")
    t2 = train_secs(stand)
    pre2, dec2, dsec2 = rollout_stats(stand)
    out["strict_torch_conv_standin"] = {
        "train_prefill_seconds": t2,
        "train_prefill_tokens_per_s": total / t2,
        "rollout_chunked_prefill_tokens_per_s": pre2,
        "rollout_decode_tokens_per_s": dec2,
        "rollout_decode_ms_per_step": dsec2 * 1e3,
    }
    log("perf: HF reference")
    hf.run_train(fx, record=False)
    th = median([hf.run_train(fx, record=False).seconds for _ in range(max(2, reps - 1))])
    out["hf_reference"] = {"train_prefill_seconds": th, "train_prefill_tokens_per_s": total / th}
    out["strict_vs_hf_train_prefill_speedup"] = th / t

    log("perf: per-op profile")
    ops = {}
    for name, chain in (("strict", strict), ("torch_conv_standin", stand)):
        with op_profile(chain) as (agg, calls):
            chain.run_train(fx, record=False)
            chain.run_rollout(fx, record=False)
        ops[name] = {
            m: {"calls": calls[m], "rows": per_op_table(agg[m], calls[m])}
            for m in ("train", "prefill", "decode")
        }
    out["per_op"] = ops
    conv = {}
    for name in ("strict", "torch_conv_standin"):
        conv[name] = {
            m: sum(r["ms_per_call"] for r in ops[name][m]["rows"] if r["op"] == "conv")
            for m in ("train", "prefill", "decode")
        }
    out["conv_ms_per_call_in_chain"] = conv
    out["bottlenecks"] = bottlenecks(out)
    return out


def bottlenecks(perf: dict) -> dict:
    """Name the dominant op group / op per mode from the per-op profile."""
    res = {}
    for mode in ("train", "prefill", "decode"):
        rows = perf["per_op"]["strict"][mode]["rows"]
        total = sum(r["ms_per_call"] for r in rows)
        top = rows[:4]
        res[mode] = {
            "stream_ms_per_call": total,
            "top": [
                {
                    "layer": r["layer"],
                    "op": f'{r["group"]}.{r["name"]}',
                    "ms": r["ms_per_call"],
                    "pct": 100 * r["ms_per_call"] / total,
                }
                for r in top
            ],
        }
    return res


def conv_microbench(w, reps: int) -> dict:
    """Short-conv kernel vs the torch stand-in on layer-0 weights, plus fused q|k|v vs 3 calls."""
    from rl_engine.validation.k31_chain.ops import kda_short_conv as torch_conv

    t = 2848
    cu_list = [0, 2304, 2720, 2848]
    cu = torch.tensor(cu_list, dtype=torch.int32)
    ws = [w.layers[0].t[f"self_attn.{s}_conv1d.weight"].reshape(-1, 4) for s in "qkv"]
    torch.manual_seed(0)
    xs = [(torch.randn(t, wi.shape[0], device=DEV) * 2).bfloat16() for wi in ws]
    xcat = torch.cat(xs, dim=1).contiguous()
    res = {
        "cuda_one_ms": cuda_time(lambda: cuda_conv(xs[0], ws[0], cu), reps * 5) * 1e3,
        "torch_standin_one_ms": cuda_time(lambda: torch_conv(xs[0], ws[0], cu_list), reps) * 1e3,
        "cuda_3x_ms": cuda_time(lambda: [cuda_conv(x, wi, cu) for x, wi in zip(xs, ws)], reps * 5)
        * 1e3,
        "cuda_fused_ms_given_cat": cuda_time(lambda: kda_short_conv_fused(xcat, ws, cu), reps * 5)
        * 1e3,
        "cuda_fused_ms_with_cat": cuda_time(
            lambda: kda_short_conv_fused(torch.cat(xs, dim=1), ws, cu), reps * 5
        )
        * 1e3,
    }
    res["speedup_vs_torch_standin"] = res["torch_standin_one_ms"] / res["cuda_one_ms"]
    return res


# ------------------------------------------------------------------------------ roofline


def roofline_section(w, fx, reps: int) -> tuple[list[RooflinePoint], dict]:
    from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp
    from rl_engine.validation.k31_chain.ops import det_linear, sparse_attention_ref

    D = DIMS
    st = StrictOps()
    T = 2848
    pts: list[RooflinePoint] = []
    info: dict = {}
    torch.manual_seed(0)
    lw0 = w.layers[0]

    # det-GEMM projection: KDA q_proj of layer 0
    wq = lw0["self_attn.q_proj.weight"]
    x = (torch.randn(T, D.hidden, device=DEV) * 0.5).bfloat16()
    n, k = wq.shape
    sec = cuda_time(lambda: det_linear(x, wq), reps * 3)
    pts.append(
        RooflinePoint(
            f"det-GEMM q_proj [{T}x{k}]x[{k}x{n}]",
            2 * T * n * k,
            2 * (T * k + n * k + T * n),
            sec,
            "BF16 tensor",
        )
    )

    # KDA core (recurrent, FP32 state)
    H, K = D.heads, D.head_dim
    q, kk, v = ((torch.randn(T, H, K, device=DEV) * 0.3).bfloat16() for _ in range(3))
    g = (torch.randn(T, H, K, device=DEV) * 0.3).bfloat16()
    beta = torch.randn(T, H, device=DEV).bfloat16()
    A_log, dt_bias = lw0["self_attn.A_log"], lw0["self_attn.dt_bias"]
    cu_list = [0, 2304, 2720, 2848]
    sec = cuda_time(lambda: st.kda_train(q, kk, v, g, beta, A_log, dt_bias, cu_list), reps * 2)
    # ~8 FLOP per state element per token (decay, S k, rank-1 update, S q); I/O q,k,g,v,o in BF16
    pts.append(
        RooflinePoint(
            f"KDA core (H={H}, K=V={K}, T={T})",
            8.0 * T * H * K * K,
            T * H * (5 * K * 2) + T * H * 2,
            sec,
            "FP32 (CUDA cores)",
        )
    )

    # DSA sparse attention reference (fixed-order FP32 stand-in), one 2304-token request
    Td = 2304
    kv_q = (torch.randn(Td, H, D.q_head, device=DEV) * 0.2).bfloat16()
    kv_k = (torch.randn(Td, H, D.q_head, device=DEV) * 0.2).bfloat16()
    kv_v = (torch.randn(Td, H, D.v_head, device=DEV) * 0.2).bfloat16()
    idx = torch.full((Td, D.topk), -1, dtype=torch.int32, device=DEV)
    nvis = []
    for i in range(Td):
        lo = max(0, i + 1 - D.topk)
        cnt = i + 1 - lo
        idx[i, :cnt] = torch.arange(lo, i + 1, dtype=torch.int32, device=DEV)
        nvis.append(cnt)
    sec = cuda_time(
        lambda: sparse_attention_ref(kv_q, kv_k, kv_v, idx, scale=D.q_head**-0.5), 2, warmup=1
    )
    keys = float(sum(nvis))
    pts.append(
        RooflinePoint(
            f"DSA sparse attention ref (stand-in, T={Td}, top-{D.topk})",
            2.0 * H * keys * (D.q_head + D.v_head),
            2 * Td * H * (D.q_head * 2 + D.v_head * 2) + 2 * Td * H * D.q_head,
            sec,
            "FP32 (CUDA cores)",
        )
    )
    info["dsa_ref_seconds"] = sec

    # MoE expert GEMMs: one routed expert MLP (w1, w3, w2) at the average per-expert load
    lw1 = w.layers[1]
    e0 = lw1.expert_ids[0]
    ew = lw1.experts[e0]
    me = T * D.top_k // len(lw1.expert_ids)
    xe = (torch.randn(me, D.routed_hidden, device=DEV) * 0.5).bfloat16()
    chain = K31Chain(w, StrictOps())
    sec = cuda_time(lambda: chain._mlp(xe, ew["w1"], ew["w3"], ew["w2"]), reps * 3)
    ni = ew["w1"].shape[0]
    pts.append(
        RooflinePoint(
            f"MoE expert MLP (w1,w3,w2; M={me}, {D.routed_hidden}x{ni}; per expert)",
            2 * me * D.routed_hidden * ni * 3,
            2 * 3 * D.routed_hidden * ni + 2 * me * (D.routed_hidden * 2 + ni * 4),
            sec,
            "BF16 tensor",
        )
    )
    info["moe_expert_tokens"] = me

    # LM-head selected-token logp
    fin = (torch.randn(T, D.hidden, device=DEV) * 0.5).bfloat16()
    tgt = torch.randint(0, D.vocab, (T,), device=DEV)
    sec = cuda_time(lambda: sm90_deterministic_linear_logp(fin, w.lm_head, tgt), reps * 2)
    pts.append(
        RooflinePoint(
            f"LM-head logp (fused det-GEMM, {T}x{D.hidden}x{D.vocab})",
            2.0 * T * D.hidden * D.vocab,
            2 * (D.vocab * D.hidden + T * D.hidden),
            sec,
            "BF16 tensor",
        )
    )

    # NEW kernel: q/k/v short conv (one of q|k|v), fp32 weights
    wcv = lw0.t["self_attn.q_conv1d.weight"].reshape(-1, 4)
    C = wcv.shape[0]
    xc = (torch.randn(T, C, device=DEV) * 2).bfloat16()
    cu = torch.tensor(cu_list, dtype=torch.int32)
    sec = cuda_time(lambda: cuda_conv(xc, wcv, cu), reps * 10)
    pts.append(
        RooflinePoint(
            f"k31_kda_short_conv (CUDA, T={T}, C={C})",
            T * C * 14.0,  # 4 mul + 4 add + SiLU (~6)
            2 * T * C * 2 + C * 4 * 4,
            sec,
            "FP32 (CUDA cores)",
        )
    )
    return pts, info


# ------------------------------------------------------------------------------ plotting


def plot_perf(perf: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    ax = axes[0, 0]
    rows = perf["per_op"]["strict"]["train"]["rows"]
    layers = [-1, 0, 1, 2, 3]
    groups = sorted(
        {r["group"] for r in rows},
        key=lambda g: -sum(r["ms_per_call"] for r in rows if r["group"] == g),
    )
    bottom = np.zeros(len(layers))
    for g in groups:
        vals = np.array(
            [
                sum(r["ms_per_call"] for r in rows if r["layer"] == li and r["group"] == g)
                for li in layers
            ]
        )
        ax.bar(
            range(len(layers)), vals, bottom=bottom, label=g, color=GROUP_COLORS.get(g, "#bbbbbb")
        )
        bottom += vals
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(
        ["global\n(embed/head)", "L0 KDA\n+dense", "L1 KDA\n+MoE", "L2 KDA\n+MoE", "L3 DSA\n+MoE"]
    )
    ax.set_ylabel("stream time per call (ms)")
    ax.set_title(
        "strict train prefill: time per layer by op group (T=%d)" % perf["strict"]["tokens"]
    )
    ax.legend(fontsize=8, ncol=2)

    ax = axes[0, 1]
    top = rows[:14][::-1]
    ax.barh(
        [f'L{r["layer"]} {r["group"]}.{r["name"]}' for r in top],
        [r["ms_per_call"] for r in top],
        color=[GROUP_COLORS.get(r["group"], "#bbbbbb") for r in top],
    )
    ax.set_xscale("log")
    ax.set_xlabel("ms per call")
    ax.set_title("strict train prefill: 14 most expensive op boundaries")

    ax = axes[1, 0]
    s, hf = perf["strict"], perf["hf_reference"]
    labels = ["train prefill", "rollout chunked\nprefill", "rollout decode", "train fwd+bwd"]
    vals = [
        s["train_prefill_tokens_per_s"],
        s["rollout_chunked_prefill_tokens_per_s"],
        s["rollout_decode_tokens_per_s"],
        s["train_fwd_bwd_tokens_per_s"],
    ]
    bars = ax.bar(labels, vals, color=["#00798c", "#30638e", "#d1495b", "#edae49"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom")
    ax.axhline(
        hf["train_prefill_tokens_per_s"],
        color="gray",
        linestyle="--",
        label=f'HF reference train prefill: {hf["train_prefill_tokens_per_s"]:,.0f} tok/s',
    )
    ax.set_yscale("log")
    ax.set_ylabel("tokens / s (4-layer chain, 1 x H20)")
    ax.set_title("strict chain throughput (decode batch = %d requests)" % s["decode_batch"])
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    c = perf["conv_ms_per_call_in_chain"]
    modes = ["train", "prefill", "decode"]
    xx = np.arange(len(modes))
    ax.bar(xx - 0.2, [c["strict"][m] for m in modes], 0.4, label="CUDA kernel", color="#00798c")
    ax.bar(
        xx + 0.2,
        [c["torch_conv_standin"][m] for m in modes],
        0.4,
        label="torch stand-in",
        color="#d1495b",
    )
    for i, m in enumerate(modes):
        a, b = c["strict"][m], c["torch_conv_standin"][m]
        ax.text(i, max(a, b), f"{b / a:.1f}x", ha="center", va="bottom")
    ax.set_xticks(xx)
    ax.set_xticklabels(["train prefill", "rollout prefill chunk", "rollout decode step"])
    ax.set_ylabel("q/k/v short-conv time per call, 3 KDA layers (ms)")
    ax.set_yscale("log")
    ax.set_title("short-conv kernel vs torch stand-in inside the chain")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def heatmap_panel(ax, store_order, row_report: dict, title: str):
    layers = [-1, 0, 1, 2, 3]
    names: list[str] = []
    for lay, grp, name in store_order:
        if name not in names:
            names.append(name)
    grid = np.full((len(layers), len(names)), np.nan)
    present = np.zeros_like(grid, dtype=bool)
    for lay, grp, name in store_order:
        present[layers.index(lay), names.index(name)] = True
    grid[present] = 0.0
    for g in row_report.get("growth", []):
        grid[layers.index(g["layer"]), names.index(g["name"])] = max(
            g["max_rel_to_boundary_amax"], 1e-9
        )
    shown = np.ma.masked_where(~present | (grid == 0), grid)
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_bad(alpha=0)
    ax.imshow(np.where(present, 1.0, np.nan), cmap="Greys", vmin=0, vmax=8, aspect="auto")
    im = ax.imshow(shown, cmap=cmap, norm=LogNorm(vmin=1e-6, vmax=1.0), aspect="auto")
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(["global", "L0 KDA", "L1 KDA", "L2 KDA", "L3 DSA"])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    first = row_report.get("first_drift")
    if first:
        ax.scatter(
            [names.index(first["name"])],
            [layers.index(first["layer"])],
            marker="*",
            s=180,
            color="cyan",
            edgecolor="black",
            zorder=5,
        )
        title += f'   first drift: L{first["layer"]} {first["name"]} (token {first["row"]})'
    else:
        title += "   bitwise zero at every boundary"
    ax.set_title(title, fontsize=10)
    return im


def plot_consistency(rows: dict, store_order, path: Path) -> None:
    panels = [(k, rows[k]) for k in ABL_KEYS if k in rows] + [("HF reference", rows["HF"])]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(20, 3.6 * len(panels)), constrained_layout=True
    )
    im = None
    for ax, (k, rep) in zip(axes, panels):
        if k == "HF reference":
            t = "strict train vs HF transcription (different contracts)"
        else:
            t = (ABLATIONS[k].__doc__ or k).strip().splitlines()[0]
        im = heatmap_panel(ax, store_order, rep, t[:110])
    fig.colorbar(
        im,
        ax=axes,
        fraction=0.012,
        pad=0.01,
        label="max |a-b| / boundary amax (grey cell = bitwise identical)",
    )
    fig.suptitle(
        "K3.1 four-layer chain: first-drift heatmaps (layer x op boundary). A0, C0-C2, B0-B2: "
        + ", ".join(
            f"{k}={'0' if rows[k]['bitwise_zero'] else 'DIFF'}"
            for k in ("A0", "C0", "C1", "C2", "B")
            if k in rows
        ),
        fontsize=11,
    )
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------ summary


def summarize(res: dict, roof_rows: list[dict], conv_micro: dict) -> str:
    rows, perf = res["consistency"], res["perf"]
    L = ["# Kimi-K3.1 four-layer chain (item 27): consistency, perf, roofline", ""]
    L.append(
        f"Device: {res['device']}. Fixture lengths {res['fixture_lengths']} "
        f"({res['tokens']} tokens). 1 x H20, no multi-GPU. Tensors: real Kimi-K3.1-Pro "
        "layers 0-3 (restricted-expert subset, see docs/contracts/four_layer_chain.md)."
    )
    L += ["", "## Consistency matrix", "", "| row | what | result |", "|---|---|---|"]

    def z(r):
        return "bitwise 0" if r["bitwise_zero"] else "DIFFERENT"

    L.append(
        f"| A0 | strict train vs rollout, {rows['A0']['compared_boundaries']} boundaries + "
        f"selected logp, {rows['A0']['trace_events']} #966 trace events | {z(rows['A0'])} |"
    )
    for k, what in (("C0", "batch composition"), ("C1", "request reorder"), ("C2", "run-to-run")):
        L.append(f"| {k} | {what} ({len(rows[k]['cases'])} cases) | {z(rows[k])} |")
    b = rows["B"]
    L.append(
        f"| B0-B2 | backward grads ({b['grad_boundaries']} grad boundaries): composition, "
        f"reorder, run-to-run | {z(b)} |"
    )
    L += [
        "",
        "| ablation | detected | first drift (layer, op, token) | expected | correct | "
        "logp rows differing | max abs logp diff |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in ABL_KEYS:
        r = rows[k]
        f = r["first_drift"]
        fd = (
            f'L{f["layer"]} {f["group"]}.{f["name"]} (tok {f["row"]}, elem {f["element"]})'
            if f
            else "-"
        )
        ex = r["expected_first_drift"]
        L.append(
            f'| {k} | {r["detected"]} | {fd} | L{ex["layer"]} {"/".join(ex["ops"])} | '
            f'{r["first_drift_correct"]} | {r["logp_rows_differing"]} / {res["tokens"]} | '
            f'{r["logp_max_abs_diff_vs_strict_train"]:.3g} |'
        )
    hf = rows["HF"]
    f = hf["first_drift"]
    L += [
        "",
        f'HF reference: first drift L{f["layer"]} {f["group"]}.{f["name"]} (token {f["row"]}); '
        f'selected-logp max |diff| {hf["logp_max_abs_diff"]:.4g}, mean {hf["logp_mean_abs_diff"]:.4g}, '  # noqa: E501
        f'{hf["logp_bitwise_equal_rows"]}/{hf["rows"]} rows bitwise equal. Different contracts; '
        "zero is not claimed.",
        "",
        "![consistency](four-layer-chain-consistency.png)",
        "",
    ]

    s, st, hfp = perf["strict"], perf["strict_torch_conv_standin"], perf["hf_reference"]
    L += [
        "## Perf (strict chain, 1 x H20)",
        "",
        "| mode | tokens/s | notes |",
        "|---|---|---|",
        f'| train prefill (packed varlen, {s["tokens"]} tok) | {s["train_prefill_tokens_per_s"]:,.0f} '  # noqa: E501
        f'| {s["train_prefill_seconds"]:.2f} s |',
        f'| rollout chunked prefill (512) | {s["rollout_chunked_prefill_tokens_per_s"]:,.0f} | |',  # noqa: E501
        f'| rollout decode (batch {s["decode_batch"]}) | {s["rollout_decode_tokens_per_s"]:.1f} '
        f'| {s["rollout_decode_ms_per_step"]:.1f} ms / step |',
        f'| train fwd+bwd (with boundary capture) | {s["train_fwd_bwd_tokens_per_s"]:,.0f} '
        f'| {s["train_fwd_bwd_seconds"]:.2f} s |',
        f'| HF reference train prefill | {hfp["train_prefill_tokens_per_s"]:,.0f} | strict takes '
        f'{1 / perf["strict_vs_hf_train_prefill_speedup"]:.2f}x the HF time |',
        "",
    ]
    c = perf["conv_ms_per_call_in_chain"]
    L += [
        "Short-conv kernel vs torch stand-in inside the chain (q/k/v of 3 KDA layers, stream ms "
        "per call):",
        "",
        "| mode | CUDA kernel | torch stand-in | speedup |",
        "|---|---|---|---|",
    ]
    for m, nm in (
        ("train", "train prefill"),
        ("prefill", "rollout prefill chunk"),
        ("decode", "rollout decode step"),
    ):
        a, bb = c["strict"][m], c["torch_conv_standin"][m]
        L.append(f"| {nm} | {a:.3f} | {bb:.3f} | {bb / a:.1f}x |")
    L += [
        "",
        f'End to end: train prefill {s["train_prefill_tokens_per_s"]:,.0f} tok/s (kernel) vs '
        f'{st["train_prefill_tokens_per_s"]:,.0f} (stand-in); decode '
        f'{s["rollout_decode_tokens_per_s"]:.1f} vs {st["rollout_decode_tokens_per_s"]:.1f} tok/s.',
        "",
        "Isolated, layer-0 q weights, T=2848: "
        + ", ".join(f"{k} {v:.4g}" for k, v in conv_micro.items()),
        "",
    ]
    L += ["### Bottlenecks (strict chain, per call, CUDA-stream time)", ""]
    for m, nm in (
        ("train", "train prefill"),
        ("prefill", "rollout prefill chunk"),
        ("decode", "rollout decode step"),
    ):
        bn = perf["bottlenecks"][m]
        top = "; ".join(
            f'L{t["layer"]} {t["op"]} {t["ms"]:.1f} ms ({t["pct"]:.0f}%)' for t in bn["top"]
        )
        L.append(f'* {nm}: {bn["stream_ms_per_call"]:.1f} ms. {top}')
    L += ["", "![perf](four-layer-chain-perf.png)", "", "## Roofline (H20)", ""]
    L += roofline_markdown(roof_rows)
    L += ["", "![roofline](four-layer-chain-roofline.png)", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--skip-matrix", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ok, why = W.cache_available()
    if not ok:
        raise SystemExit(f"tensor cache missing: {why}")
    res: dict = {"device": torch.cuda.get_device_name(), "reps": args.reps}
    w = W.ChainWeights(layers=4)
    fx = build_fixture(w, DEFAULT_LENGTHS, DEFAULT_SEED)
    res["fixture_lengths"] = list(fx.lengths)
    res["tokens"] = fx.total
    res["manifest"] = W.verify_manifest()

    # consistency
    m = Matrix(w, fx, log=log)
    log("matrix: A0 C0 C1 C2")
    for r in ("A0", "C0", "C1", "C2"):
        getattr(m, r)()
    log("matrix: backward")
    m.backward_rows()
    for k in ABL_KEYS:
        log(f"matrix: {k}")
        m.ablation(k)
    log("matrix: HF")
    m.hf_reference()
    res["consistency"] = m.rows
    store_order = list(m.base_train.store.order)
    del m
    torch.cuda.empty_cache()
    plot_consistency(res["consistency"], store_order, out / "four-layer-chain-consistency.png")

    # perf
    res["perf"] = perf_section(w, fx, args.reps)
    res["conv_microbench"] = conv_microbench(w, args.reps)
    plot_perf(res["perf"], out / "four-layer-chain-perf.png")

    # roofline
    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    pts, info = roofline_section(w, fx, args.reps)
    rr = roofline_rows(pts, roofs, bw)
    res["roofline"] = {"device": roofs.name, "measured_copy_bw_GBps": bw / 1e9, "rows": rr, **info}
    plot_roofline(
        pts,
        out / "four-layer-chain-roofline.png",
        roofs=roofs,
        measured_bw=bw,
        title="Kimi-K3.1 four-layer chain operators, H20 (compulsory-traffic bytes)",
    )

    (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
    (out / "summary.md").write_text(summarize(res, rr, res["conv_microbench"]))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
