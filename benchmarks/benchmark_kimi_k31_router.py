# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 strict router: train/rollout consistency ablation + performance.

RFC #924 work item 20 (``moe_router_top16``): 896-expert sigmoid router, top-16,
noaux_tc bias used for selection only, renormalised weights.

Part A routes the same tokens twice per stack: *train* (one large batch) and
*rollout* (decode-sized batches of 1 / 8 / 64) and compares expert sets, slot
order, weights, logit bits and the dX backward. Stacks:

* ``native``: NeMo ``KimiK3Gate`` arithmetic (cuBLAS ``F.linear``, ``sigmoid``,
  ``topk(sorted=False)``, ``w / (w.sum() + 1e-20)``);
* ``strict``: det-GEMM (``det_gemm_rowwise_fwd_fp32``) + the K3.1 router kernel.

Part B times router forward (GEMM + top-k + weights) and backward for several T.
Part C renders PNGs, ``summary.md`` and JSON.

Run from the repo root: ``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_router.py``.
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
import torch.nn.functional as F  # noqa: E402
import triton.testing  # noqa: E402

from rl_engine.backends.extension import _C  # noqa: E402
from rl_engine.contracts.operators.k31_router import K31RouterContract  # noqa: E402
from rl_engine.ops.router import k31_router_backward_dx, k31_router_forward  # noqa: E402

DEV = "cuda"
E, K, H = 896, 16, 7168
SCALE = 1.0
BATCHES = (1, 8, 64)
COLORS = {"native": "#d1495b", "strict": "#00798c"}
BWD_TOKENS = 2048  # backward ablation covers the first tokens (native autograd per chunk is slow)
HAVE_ROWWISE = hasattr(_C, "lm_head_sm90_forward_fp32")


# --------------------------------------------------------------------------- inputs


def make_inputs(tokens, seed=0):
    """Normalised-activation-like BF16 hidden states, a FP32 gate, a noaux_tc-sized bias."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    hidden = torch.randn(tokens, H, generator=g, device=DEV).bfloat16().float()
    weight = torch.randn(E, H, generator=g, device=DEV) * (1.5 / H**0.5)  # logit std ~ 1.5
    bias = torch.randn(E, generator=g, device=DEV) * 5e-3  # noaux_tc biases: 1e-3 .. 1e-2
    d_dense = torch.randn(tokens, E, generator=g, device=DEV)  # expert-indexed dL/dout
    return hidden, weight, bias, d_dense


# --------------------------------------------------------------------------- stacks


def native_gate(h, weight, bias):
    """NeMo ``KimiK3Gate.forward`` (sigmoid_with_bias, noaux_tc, renormalise, route_scale)."""
    w, idx, logits = _native_graph(h, weight, bias)
    return w, idx.int(), logits


def native_dx(h, weight, bias, d_dense):
    """Autograd dX through the native gate (expert-indexed upstream gradient)."""
    h = h.clone().requires_grad_(True)
    w, idx, _ = _native_graph(h, weight, bias)
    (w * d_dense.gather(1, idx)).sum().backward()
    return h.grad


def _native_graph(h, weight, bias):
    logits = F.linear(h.float(), weight.float(), None)
    scores = logits.sigmoid()
    idx = (scores + bias.unsqueeze(0)).topk(K, dim=-1, sorted=False)[1]
    w = scores.gather(1, idx)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    return w * SCALE, idx, logits


def strict_gate(h, weight, bias, contract):
    w, ids, logits = k31_router_forward(h, weight, bias, contract)
    return w, ids, logits


def strict_dx(h, weight, bias, d_dense, contract):
    w, ids, logits = k31_router_forward(h, weight, bias, contract)
    return k31_router_backward_dx(logits, ids, d_dense.gather(1, ids.long()), weight, contract)


# --------------------------------------------------------------------------- Part A


def dense(w, ids):
    return torch.zeros(w.shape[0], E, device=w.device).scatter_(1, ids.long(), w)


def bits(t):
    return t.contiguous().view(torch.int32)


def run_chunked(fn, h, b):
    outs = [fn(h[i : i + b]) for i in range(0, h.shape[0], b)]
    return tuple(torch.cat(x) for x in zip(*outs, strict=True))


def compare(ref, got):
    """Per-token set / order / weight / logit-bit differences between two routings."""
    (w0, i0, x0), (w1, i1, x1) = ref, got
    set_diff = (i0.sort(1).values != i1.sort(1).values).any(1)
    order_diff = (i0 != i1).any(1)
    wd = (dense(w0, i0) - dense(w1, i1)).abs()
    same = ~set_diff
    logit_ne = bits(x0) != bits(x1)
    return dict(
        set_diff_frac=set_diff.float().mean().item(),
        order_diff_frac=order_diff.float().mean().item(),
        order_diff_same_set_frac=(order_diff & same).float().mean().item(),
        max_weight_diff=wd.max().item(),
        max_weight_diff_same_set=(wd[same].max().item() if same.any() else 0.0),
        logit_bit_mismatch_frac=logit_ne.float().mean().item(),
        logit_token_mismatch_frac=logit_ne.any(1).float().mean().item(),
        max_logit_diff=(x0 - x1).abs().max().item(),
        set_diff_mask=set_diff.cpu().numpy(),
    )


def cutoff_gap(logits, bias):
    """FP64 key gap between the 16th and 17th expert, from the train logits."""
    key = torch.sigmoid(logits.double()) + bias.double()
    top = key.topk(K + 1, dim=-1).values
    return (top[:, K - 1] - top[:, K]).cpu().numpy()


def run_ablation(tokens, quick):
    contract = K31RouterContract()
    hidden, weight, bias, d_dense = make_inputs(tokens)
    stacks = {
        "native": lambda h: native_gate(h, weight, bias),
        "strict": lambda h: strict_gate(h, weight, bias, contract),
    }
    res = dict(tokens=tokens, batches=list(BATCHES), stacks={}, bwd_tokens=min(tokens, BWD_TOKENS))
    train = {}
    for name, fn in stacks.items():
        train[name] = fn(hidden)  # one big batch: the "training" routing
        res["stacks"][name] = {}
    flipped = np.zeros(tokens, dtype=bool)
    for b in BATCHES:
        for name, fn in stacks.items():
            got = run_chunked(fn, hidden, b)
            r = compare(train[name], got)
            mask = r.pop("set_diff_mask")
            if name == "native":
                flipped |= mask
            res["stacks"][name][str(b)] = r
        print(f"[ablation] rollout batch {b} done", flush=True)
    gap = cutoff_gap(train["native"][2], bias)
    res["cutoff_gap_all"] = gap.tolist()
    res["cutoff_gap_flipped"] = gap[flipped].tolist()

    # logit accuracy against FP64 (first 1024 tokens)
    n = min(tokens, 1024)
    ref = hidden[:n].double() @ weight.double().T
    res["logit_rel_err_vs_fp64"] = {
        name: ((train[name][2][:n].double() - ref).abs().max() / ref.abs().max()).item()
        for name in stacks
    }

    # backward: dX train (full batch) vs rollout chunks, expert-indexed upstream gradient
    nb = res["bwd_tokens"]
    dxs = dict(
        native=lambda h, d: native_dx(h, weight, bias, d),
        strict=lambda h, d: strict_dx(h, weight, bias, d, contract),
    )
    res["backward"] = {n_: {} for n_ in dxs}
    for name, fn in dxs.items():
        full = fn(hidden, d_dense)[:nb]
        for b in BATCHES:
            outs = [fn(hidden[i : i + b], d_dense[i : i + b]) for i in range(0, nb, b)]
            got = torch.cat(outs)
            ne = bits(full) != bits(got)
            res["backward"][name][str(b)] = dict(
                dx_bit_mismatch_frac=ne.float().mean().item(),
                dx_token_mismatch_frac=ne.any(1).float().mean().item(),
                max_dx_diff=(full - got).abs().max().item(),
                dx_scale=full.abs().max().item(),
            )
        print(f"[ablation] backward {name} done", flush=True)
    return res


# --------------------------------------------------------------------------- Part B


def bench_ms(fn, quick):
    kw = dict(warmup=20, rep=60) if quick else dict(warmup=50, rep=200)
    return float(triton.testing.do_bench(fn, return_mode="median", **kw))


def graph_ms(fn, quick, reps=20):
    """Per-call GPU time with CUDA-graph replay (no Python / launch overhead: decode regime)."""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(5 if quick else 15):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) / reps)
    return float(np.median(times))


def run_perf(quick):
    contract = K31RouterContract()
    Ts = [1, 64, 4096] if quick else [1, 8, 64, 512, 4096, 16384]
    perf = dict(Ts=Ts, forward={}, forward_graph={}, backward={}, backward_graph={}, split={})

    def put(table, impl, T, v):
        table.setdefault(impl, {})[str(T)] = v

    from rl_engine.kernels.ops.cuda.router import k31_route_topk_cuda
    from rl_engine.ops.router.k31_router import k31_gate_logits

    for T in Ts:
        hidden, weight, bias, d_dense = make_inputs(T, seed=1)
        d_slot = torch.randn(T, K, device=DEV)
        _, ids_s, logits_s = strict_gate(hidden, weight, bias, contract)
        hg = hidden.clone().requires_grad_(True)
        out, idx, _ = _native_graph(hg, weight, bias)
        d_nat = d_dense.gather(1, idx)
        bias_f = bias.contiguous()

        def fast(h=hidden):  # skip-validation hot path
            return k31_router_forward(h, weight, bias_f, contract, validate=False)

        fwd = {
            "strict (FMA GEMM)": lambda: strict_gate(hidden, weight, bias, contract),
            "strict (rowwise det-GEMM)": lambda: k31_router_forward(
                hidden, weight, bias, contract, gemm="rowwise"
            ),
            "native (NeMo)": lambda: native_gate(hidden, weight, bias),
        }
        for name, fn in fwd.items():
            if "rowwise" in name and (T > 4096 or not HAVE_ROWWISE):
                continue  # ~100 ms: the reason the tiled GEMMs exist
            put(perf["forward"], name, T, bench_ms(fn, quick))
        graph_fns = {"strict (FMA GEMM)": fast, "native (NeMo)": fwd["native (NeMo)"]}
        for name, fn in graph_fns.items():
            put(perf["forward_graph"], name, T, graph_ms(fn, quick))
        for name, kw in (("FMA GEMM (FP32)", {}), ("rowwise det-GEMM", {"gemm": "rowwise"})):
            if "rowwise" in name and (T > 4096 or not HAVE_ROWWISE):
                continue
            put(
                perf["split"],
                name,
                T,
                bench_ms(lambda kw=kw: k31_gate_logits(hidden, weight, **kw), quick),
            )
        put(
            perf["split"],
            "cuBLAS FP32 (not invariant)",
            T,
            bench_ms(lambda: F.linear(hidden, weight), quick),
        )
        put(
            perf["split"],
            "top-16 kernel",
            T,
            graph_ms(lambda: k31_route_topk_cuda(logits_s, bias_f, SCALE), quick),
        )

        def bwd():
            return k31_router_backward_dx(logits_s, ids_s, d_slot, weight, contract)

        def nat_bwd():
            return torch.autograd.grad(out, hg, d_nat, retain_graph=True)

        put(perf["backward"], "strict", T, bench_ms(bwd, quick))
        put(perf["backward"], "native (autograd)", T, bench_ms(nat_bwd, quick))
        put(perf["backward_graph"], "strict", T, graph_ms(bwd, quick))
        print(f"[perf] T={T} done", flush=True)
    return perf


def run_roofline(quick):
    """Roofline points (T = 64 and 16384) for the gate GEMMs, top-16 + weights, dgrad gather."""
    from benchmarks.common.roofline import RooflinePoint, device_roofs, measured_copy_bandwidth
    from rl_engine.kernels.ops.cuda.router import k31_route_topk_cuda
    from rl_engine.ops.router.k31_router import k31_gate_logits

    contract = K31RouterContract()
    pts = []
    for T in (64, 2048 if quick else 16384):
        hidden, weight, bias, _ = make_inputs(T, seed=1)
        _, ids, logits = strict_gate(hidden, weight, bias, contract)
        d_slot = torch.randn(T, K, device=DEV)
        reps = 20 if T <= 4096 else 2

        def sec(fn, reps=reps):
            return graph_ms(fn, quick, reps=reps) / 1e3

        gemm_flops = 2.0 * T * H * E
        gemm_bytes = 4.0 * (T * H + E * H + T * E)
        gemms = [
            ("cuBLAS FP32", "FP32 (CUDA cores)", lambda: F.linear(hidden, weight)),
            ("FMA GEMM", "FP32 (CUDA cores)", lambda: k31_gate_logits(hidden, weight)),
            (
                "rowwise det-GEMM",
                "FP32 (CUDA cores)",
                lambda: k31_gate_logits(hidden, weight, gemm="rowwise"),
            ),
        ]
        for name, roof, fn in gemms:
            if "rowwise" in name and not HAVE_ROWWISE:
                continue
            r = 1 if "rowwise" in name and T > 4096 else reps
            pts.append(
                RooflinePoint(f"gate GEMM {name} T={T}", gemm_flops, gemm_bytes, sec(fn, r), roof)
            )
        # top-16 + weights: ~60 FP32/int ops per logit (sigmoid ~25 incl. expf + div, key add,
        # 16 selection rounds over 896 keys ~ 2 ops per key per round amortised ~ 32 / logit)
        topk_bytes = 4.0 * (T * E + E) + 8.0 * T * K
        pts.append(
            RooflinePoint(
                f"top-16 + weights T={T}",
                60.0 * T * E,
                topk_bytes,
                sec(lambda: k31_route_topk_cuda(logits, bias, SCALE)),
                "FP32 (CUDA cores)",
            )
        )
        # Compulsory traffic: the gate is read once (its 16-row gathers per token hit L2), dX is
        # written once, plus the selected logits, ids and slot grads.
        bwd_bytes = 4.0 * (E * H + T * H) + 12.0 * T * K
        pts.append(
            RooflinePoint(
                f"dgrad gather T={T}",
                2.0 * T * K * H,
                bwd_bytes,
                sec(lambda: k31_router_backward_dx(logits, ids, d_slot, weight, contract)),
                "FP32 (CUDA cores)",
            )
        )
        print(f"[roofline] T={T} done", flush=True)
    return pts, device_roofs(), measured_copy_bandwidth()


# --------------------------------------------------------------------------- Part C


def style():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9,
        }
    )


def geom_title(what):
    dev = torch.cuda.get_device_name()
    return f"{what}\n{E} experts, top-{K}, hidden {H}, sigmoid + noaux_tc bias, {dev}"


def grouped_bars(ax, series, ylabel, title, floor=1e-9, fmt="{:.2e}"):
    """series: {stack: [value per batch size]}; zeros are drawn at the floor, labelled 0."""
    xs = np.arange(len(BATCHES))
    w = 0.38
    for j, (name, vals) in enumerate(series.items()):
        shown = [max(v, floor) for v in vals]
        bars = ax.bar(xs + (j - 0.5) * w, shown, w, color=COLORS[name], label=name)
        for b, v in zip(bars, vals):
            ax.annotate(
                fmt.format(v) if v else "0",
                (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"rollout batch {b}" for b in BATCHES])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)


def plot_consistency(abl, path):
    st = abl["stacks"]
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    pick = lambda name, key: [st[name][str(b)][key] for b in BATCHES]  # noqa: E731

    ax = axs[0, 0]
    xs = np.arange(len(BATCHES))
    w = 0.2
    for j, (name, key, hatch) in enumerate(
        (
            ("native", "set_diff_frac", ""),
            ("native", "order_diff_frac", "//"),
            ("strict", "set_diff_frac", ""),
            ("strict", "order_diff_frac", "//"),
        )
    ):
        vals = pick(name, key)
        bars = ax.bar(
            xs + (j - 1.5) * w,
            [max(v, 1e-5) for v in vals],
            w,
            color=COLORS[name],
            hatch=hatch,
            edgecolor="white",
            label=f"{name} {'expert set' if 'set' in key else 'slot order'}",
        )
        for b, v in zip(bars, vals):
            ax.annotate(
                f"{v:.1e}" if v else "0",
                (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center",
                va="bottom",
                fontsize=6,
            )
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"rollout batch {b}" for b in BATCHES])
    ax.set_ylabel(f"fraction of tokens (of {abl['tokens']})")
    ax.set_title("(a) train vs rollout: tokens whose top-16 set / slot order differs", fontsize=9)
    ax.legend(fontsize=7)

    grouped_bars(
        axs[0, 1],
        {n: pick(n, "logit_bit_mismatch_frac") for n in ("native", "strict")},
        "logit elements with different bits (fraction)",
        "(b) gate GEMM logits: cuBLAS vs det-GEMM, bitwise mismatches",
        floor=1e-8,
    )

    ax = axs[1, 0]
    bins = np.linspace(-9, 0, 37)
    gap = np.log10(np.clip(np.array(abl["cutoff_gap_all"]), 1e-12, None))
    fl = np.log10(np.clip(np.array(abl["cutoff_gap_flipped"]), 1e-12, None))
    ax.hist(gap, bins=bins, color="#cccccc", label=f"all tokens ({len(gap)})")
    if len(fl):
        ax.hist(fl, bins=bins, color=COLORS["native"], label=f"native flipped tokens ({len(fl)})")
    else:
        ax.text(0.5, 0.5, "no native set flips at this size", transform=ax.transAxes, ha="center")
    ax.axvline(np.log10(1.2e-7), color="k", ls=":", lw=1)
    ax.annotate("FP32 eps", (np.log10(1.2e-7), ax.get_ylim()[1] * 0.9), fontsize=7, rotation=90)
    ax.set_yscale("log")
    ax.set_xlabel("log10 of the key gap between the 16th and 17th expert")
    ax.set_ylabel("tokens")
    ax.legend(fontsize=8)
    ax.set_title("(c) where native set flips happen: the 16/17 boundary gap", fontsize=9)

    bw = abl["backward"]
    series = {n: [bw[n][str(b)]["dx_bit_mismatch_frac"] for b in BATCHES] for n in bw}
    grouped_bars(
        axs[1, 1],
        series,
        "dX elements with different bits (fraction)",
        f"(d) dX backward: train vs rollout chunks (first {abl['bwd_tokens']} tokens)",
        floor=1e-8,
    )
    fig.suptitle(geom_title("Kimi-K3.1 router train (one batch) vs rollout (decode batches)"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_perf(perf, path):
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    spec = [
        ("forward", "(a) forward, eager (GEMM + top-16 + weights)"),
        ("forward_graph", "(b) forward, CUDA-graph replay (decode regime)"),
        ("split", "(c) forward components"),
        ("backward", "(d) backward dX"),
    ]
    for ax, (key, title) in zip(axs.ravel(), spec):
        for impl, series in perf[key].items():
            pts = sorted((int(k), v) for k, v in series.items())
            color = COLORS["native"] if impl.startswith("native") else None
            ax.plot(*zip(*pts), marker="o", label=impl, color=color)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("tokens T")
        ax.set_ylabel("ms (median)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(geom_title("Kimi-K3.1 router: strict vs native (NeMo) performance"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_summary(abl, perf, roof, path):
    L = [
        f"### Kimi-K3.1 router ({E} experts, top-{K}, hidden {H}, {torch.cuda.get_device_name()})",
        "",
    ]
    if abl:
        L += [
            f"Train (one batch of {abl['tokens']} tokens) vs rollout (decode batches):",
            "",
            "| stack | rollout batch | set differs | order differs | max weight diff "
            "| logit bits differ | dX bits differ | max dX diff |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n, by in abl["stacks"].items():
            for b, r in by.items():
                bw = abl["backward"][n][b]
                L.append(
                    f"| {n} | {b} | {r['set_diff_frac']:.3e} | {r['order_diff_frac']:.3e} | "
                    f"{r['max_weight_diff']:.3e} | {r['logit_bit_mismatch_frac']:.3e} | "
                    f"{bw['dx_bit_mismatch_frac']:.3e} | {bw['max_dx_diff']:.3e} |"
                )
        gap, fl = np.array(abl["cutoff_gap_all"]), np.array(abl["cutoff_gap_flipped"])
        L += [
            "",
            f"Native tokens with a flipped expert set (any batch): {len(fl)}"
            + (
                f", median 16/17 key gap {np.median(fl):.2e} "
                f"(all tokens: {np.median(gap):.2e}, max flipped gap {fl.max():.2e})."
                if len(fl)
                else "."
            ),
            "",
            "Logit max relative error vs FP64 (first 1024 tokens): "
            + ", ".join(f"{k} {v:.2e}" for k, v in abl["logit_rel_err_vs_fp64"].items())
            + ".",
            "",
        ]
    if perf:
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
        for key, title in (
            ("forward", "Router forward, eager (ms)"),
            ("forward_graph", "Router forward, CUDA-graph replay (ms)"),
            ("backward", "Router backward, eager (ms)"),
            ("backward_graph", "Router backward, CUDA-graph replay (ms)"),
            ("split", "Forward components (ms)"),
        ):
            keys = perf["Ts"]
            L += [
                f"{title}:",
                "",
                "| impl | " + " | ".join(map(str, keys)) + " |",
                "|---" * (len(keys) + 1) + "|",
            ]
            L += [
                f"| {i} | " + " | ".join(fmt(s.get(str(k), "-")) for k in keys) + " |"
                for i, s in perf[key].items()
            ]
            L.append("")
    if roof:
        L += (
            [
                "Roofline (compulsory HBM bytes; top-16 flops estimated at ~60 ops per logit):",
                "",
            ]
            + roof
            + [""]
        )
    Path(path).write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-router")
    ap.add_argument("--tokens", type=int, default=16384, help="training-batch tokens (ablation)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    abl = perf = roof = None
    if not args.skip_ablation:
        abl = run_ablation(2048 if args.quick else args.tokens, args.quick)
        (out / "ablation.json").write_text(json.dumps(abl))
        plot_consistency(abl, out / "router-consistency.png")
    if not args.skip_perf:
        perf = run_perf(args.quick)
        (out / "perf.json").write_text(json.dumps(perf, indent=1))
        plot_perf(perf, out / "router-perf.png")
        from benchmarks.common.roofline import plot_roofline, roofline_markdown, roofline_rows

        pts, roofs, bw = run_roofline(args.quick)
        plot_roofline(
            pts,
            out / "router-roofline.png",
            roofs=roofs,
            measured_bw=bw,
            title=geom_title("Kimi-K3.1 router kernels: roofline"),
        )
        roof = roofline_markdown(roofline_rows(pts, roofs, bw))
    write_summary(abl, perf, roof, out / "summary.md")
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
