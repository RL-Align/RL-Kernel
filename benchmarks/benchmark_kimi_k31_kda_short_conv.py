# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 KDA short convolution (``k31-kda-short-conv-v1``): consistency, performance, roofline.

RFC #924 item 27 (under the KDA items 11-13). Part A: bitwise checks of the CUDA kernel against
the torch golden (prefill, decode, backward), chunked-prefill/decode parity, batch invariance and
run-to-run stability, on the real layer-0 conv weights when present. Part B: timings against
(1) the torch golden (identical numerics) and (2) cuDNN ``F.conv1d`` + ``F.silu`` (different
numerics, the fastest plain torch route). Part C: a roofline on the H20 peaks.

Run from the repo root: ``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_kda_short_conv.py``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.ops.linear_attn.k31_short_conv import (  # noqa: E402
    conv_weight_from_checkpoint,
    kda_short_conv,
    kda_short_conv_decode_,
    kda_short_conv_fused,
)
from rl_engine.reference.linear_attn.k31_short_conv import (  # noqa: E402
    short_conv_bwd_reference,
    short_conv_decode_reference,
    short_conv_reference,
)

DEV = "cuda"
BF = torch.bfloat16
C_ONE = 96 * 128  # Kimi-K3.1: 96 KDA heads x head_dim 128 per q / k / v
K = 4
NSEQ = 4
LAYER0 = os.environ.get(
    "K31_LAYER0_SAFETENSORS", "/root/autodl-tmp/work/k31_text4l/layer0.safetensors"
)
COLORS = {"cuda": "#00798c", "torch-golden": "#d1495b", "torch-cudnn": "#edae49"}
LABEL = {
    "cuda": "k31_kda_short_conv (CUDA)",
    "torch-golden": "torch golden (identical numerics)",
    "torch-cudnn": "torch F.conv1d + silu (cuDNN, different numerics)",
}


def cu_of(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def real_weights():
    if not os.path.exists(LAYER0):
        return None, "random (layer-0 checkpoint not found)"
    from safetensors import safe_open

    out = {}
    with safe_open(LAYER0, "pt", device="cpu") as f:
        for n in ("q", "k", "v"):
            key = f"language_model.model.layers.0.self_attn.{n}_conv1d.weight"
            out[n] = conv_weight_from_checkpoint(f.get_tensor(key)).to(DEV)
    return out, "real Kimi-K3.1 layer-0 q/k/v conv weights"


def rnd(gen, *shape, scale=2.0):
    return (torch.randn(*shape, generator=gen, device=DEV) * scale).to(BF)


def mism(a, b):
    """Number of elements whose bytes differ."""
    return (
        int((a.view(torch.int16) != b.view(torch.int16)).sum())
        if a.dtype == BF
        else int((a != b).sum())
    )


# --------------------------------------------------------------------------- Part A


def torch_cudnn_fwd(x, w, lengths):
    """F.conv1d + silu on equal-length sequences [N, L, C] -> same [T, C] layout."""
    N, L = len(lengths), lengths[0]
    xt = x.view(N, L, -1).transpose(1, 2)
    y = F.silu(F.conv1d(F.pad(xt, (w.shape[1] - 1, 0)), w[:, None, :].to(BF), groups=x.shape[1]))
    return y.transpose(1, 2).reshape(x.shape).contiguous()


def run_consistency(weights, quick):
    gen = torch.Generator(device=DEV).manual_seed(0)
    lengths = [37, 300, 1, 129] if quick else [37, 700, 1, 129, 256, 513]
    T, N = sum(lengths), len(lengths)
    cu = cu_of(lengths)
    rows = []

    def add(name, group, bad, total):
        rows.append({"check": name, "group": group, "mismatched": bad, "elements": total})

    for tag in ("q", "k", "v"):
        w = (
            weights[tag] if weights else (torch.randn(C_ONE, K, generator=gen, device=DEV) * 0.5)
        ).to(BF)
        x = rnd(gen, T, C_ONE)
        st = rnd(gen, N, C_ONE, K - 1)
        dy = rnd(gen, T, C_ONE, scale=1.0)
        y, fin = kda_short_conv(x, w, cu, st)
        ry, rf = short_conv_reference(x, w, cu, st)
        add(f"{tag}: prefill y vs golden", "golden", mism(y, ry), y.numel())
        add(f"{tag}: final state vs golden", "golden", mism(fin, rf), fin.numel())
        xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
        kda_short_conv(xg, wg, cu, st)[0].backward(dy)
        rdx, rdw = short_conv_bwd_reference(x, w, cu, dy, st)
        add(f"{tag}: dX vs golden", "golden", mism(xg.grad, rdx), rdx.numel())
        add(f"{tag}: dW vs golden", "golden", mism(wg.grad, rdw), rdw.numel())
        pool = rnd(gen, 8, C_ONE, K - 1)
        slots = torch.tensor([7, 2, 5, 0], dtype=torch.int64, device=DEV)
        xd = rnd(gen, 4, C_ONE)
        rp = pool.clone()
        ryd = short_conv_decode_reference(xd, w, rp, slots)
        yd = kda_short_conv_decode_(xd, w, pool, slots)
        add(
            f"{tag}: decode y + state vs golden",
            "golden",
            mism(yd, ryd) + mism(pool, rp),
            yd.numel() + pool.numel(),
        )
        if tag != "q":
            continue
        # chunked prefill + decode == one-shot prefill (single sequence of T tokens)
        x1 = x.contiguous()
        y1, f1 = kda_short_conv(x1, w, cu_of([T]))
        for chunk in (1, 7, 64, 100):
            s_, outs, pos = None, [], 0
            while pos < T:
                n = min(chunk, T - pos)
                yc, s_ = kda_short_conv(x1[pos : pos + n].contiguous(), w, cu_of([n]), s_)
                outs.append(yc)
                pos += n
            add(
                f"chunked prefill, chunk={chunk} vs one-shot",
                "parity",
                mism(torch.cat(outs), y1) + mism(s_, f1),
                y1.numel() + f1.numel(),
            )
        split = T // 2
        _, s_ = kda_short_conv(x1[:split].contiguous(), w, cu_of([split]))
        outs = []
        slot = torch.zeros(1, dtype=torch.int64, device=DEV)
        for t in range(split, T):
            outs.append(kda_short_conv_decode_(x1[t : t + 1].contiguous(), w, s_, slot))
        add(
            "prefill half + token-by-token decode vs one-shot",
            "parity",
            mism(torch.cat(outs), y1[split:]) + mism(s_, f1),
            y1[split:].numel() + f1.numel(),
        )
        # batch invariance: every sequence alone vs inside the pack
        bad = tot = 0
        for s in range(N):
            a, b = int(cu[s]), int(cu[s + 1])
            ya, _ = kda_short_conv(
                x[a:b].contiguous(), w, cu_of([b - a]), st[s : s + 1].contiguous()
            )
            xs = x[a:b].clone().requires_grad_()
            kda_short_conv(xs, w, cu_of([b - a]), st[s : s + 1].contiguous())[0].backward(
                dy[a:b].contiguous()
            )
            bad += mism(ya, y[a:b]) + mism(xs.grad, xg.grad[a:b])
            tot += ya.numel() * 2
        add("batch invariance: sequence alone vs packed (y, dX)", "invariance", bad, tot)
        # run to run
        bad = 0
        for _ in range(5):
            xg2, wg2 = x.clone().requires_grad_(), w.clone().requires_grad_()
            y2, _ = kda_short_conv(xg2, wg2, cu, st)
            y2.backward(dy)
            bad += mism(y2, y) + mism(xg2.grad, xg.grad) + mism(wg2.grad, wg.grad)
        add(
            "run-to-run x5 (y, dX, dW)",
            "invariance",
            bad,
            5 * (y.numel() + xg.grad.numel() + wg.grad.numel()),
        )
    # fused q|k|v
    ws = tuple(
        (weights[t] if weights else torch.randn(C_ONE, K, generator=gen, device=DEV)).to(BF)
        for t in "qkv"
    )
    xc = rnd(gen, T, 3 * C_ONE)
    yf, ff = kda_short_conv_fused(xc, ws, cu)
    bad = 0
    for i, w in enumerate(ws):
        sl = slice(i * C_ONE, (i + 1) * C_ONE)
        ys, fs = kda_short_conv(xc[:, sl].contiguous(), w, cu)
        bad += mism(yf[:, sl], ys) + mism(ff[:, sl], fs)
    add("fused q|k|v launch vs 3 separate launches", "invariance", bad, yf.numel() + ff.numel())
    # contrast: cuDNN conv1d + silu is a different arithmetic
    L = 256
    lens = [L] * NSEQ
    xe = rnd(gen, NSEQ * L, C_ONE)
    we = (weights["q"] if weights else torch.randn(C_ONE, K, generator=gen, device=DEV)).to(BF)
    yg, _ = short_conv_reference(xe, we, cu_of(lens))
    yc = torch_cudnn_fwd(xe, we, lens)
    add("CONTRAST torch F.conv1d+silu vs golden", "contrast", mism(yc, yg), yg.numel())
    return {"lengths": lengths, "rows": rows}


# --------------------------------------------------------------------------- Part B


def bench_ms(fn, iters=20, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return ts[len(ts) // 2]


def safe(fn, **kw):
    try:
        return bench_ms(fn, **kw)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "OOM"


def run_perf(quick):
    gen = torch.Generator(device=DEV).manual_seed(1)
    perf = {"prefill": {}, "fwd_bwd": {}, "decode": {}, "prefill_fused": {}}

    def put(table, impl, key, val):
        perf[table].setdefault(impl, {})[str(key)] = val

    sizes = [4096, 16384, 65536] if quick else [2048, 8192, 32768, 65536, 131072]
    w = (torch.randn(C_ONE, K, generator=gen, device=DEV) * 0.5).to(BF)
    for T in sizes:
        lengths = [T // NSEQ] * NSEQ
        cu = cu_of(lengths)
        x = rnd(gen, T, C_ONE)
        dy = rnd(gen, T, C_ONE, scale=1.0)
        put("prefill", "cuda", T, safe(lambda: kda_short_conv(x, w, cu)))
        if T <= 65536:
            put(
                "prefill",
                "torch-golden",
                T,
                safe(lambda: short_conv_reference(x, w, cu), iters=5, warmup=1),
            )
        put("prefill", "torch-cudnn", T, safe(lambda: torch_cudnn_fwd(x, w, lengths)))

        def kfb():
            xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
            kda_short_conv(xg, wg, cu)[0].backward(dy)

        def cfb():
            xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
            torch_cudnn_fwd(xg, wg, lengths).backward(dy)

        def gfb():
            short_conv_reference(x, w, cu)
            short_conv_bwd_reference(x, w, cu, dy)

        put("fwd_bwd", "cuda", T, safe(kfb))
        if T <= 65536:
            put("fwd_bwd", "torch-golden", T, safe(gfb, iters=3, warmup=1))
        put("fwd_bwd", "torch-cudnn", T, safe(cfb))
    for T in [4096, 16384] if quick else [4096, 16384, 32768]:
        lengths = [T // NSEQ] * NSEQ
        cu = cu_of(lengths)
        xc = rnd(gen, T, 3 * C_ONE)
        wq = tuple(w.clone() for _ in range(3))
        put("prefill_fused", "cuda", T, safe(lambda: kda_short_conv_fused(xc, wq, cu)))
        put(
            "prefill_fused",
            "torch-cudnn",
            T,
            safe(lambda: torch_cudnn_fwd(xc, torch.cat(wq), lengths)),
        )
    for n in [1, 16, 128] if quick else [1, 4, 16, 64, 256, 1024]:
        pool = rnd(gen, n, C_ONE, K - 1)
        slots = torch.arange(n, dtype=torch.int64, device=DEV)
        xd = rnd(gen, n, C_ONE)
        put(
            "decode",
            "cuda",
            n,
            safe(lambda: kda_short_conv_decode_(xd, w, pool, slots, check_slots=False)),
        )
        put(
            "decode",
            "torch-golden",
            n,
            safe(lambda: short_conv_decode_reference(xd, w, pool, slots)),
        )

        def cudnn_decode():
            win = torch.cat([pool, xd[:, :, None]], dim=2)
            F.silu((win * w[None]).sum(-1))  # torch's own (not bitwise) reduction

        put("decode", "torch-cudnn", n, safe(cudnn_decode))
    return perf


# --------------------------------------------------------------------------- Part C


def style():
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 130})


def plot_consistency(cons, path):
    rows = cons["rows"]
    fig, ax = plt.subplots(figsize=(11, 0.34 * len(rows) + 1.8))
    ys = range(len(rows))
    vals = [r["mismatched"] for r in rows]
    colors = ["#d1495b" if r["group"] == "contrast" else "#00798c" for r in rows]
    ax.barh(list(ys), [max(v, 0.8) for v in vals], color=colors)
    ax.set_xscale("log")
    ax.set_xlim(0.5, max(vals + [10]) * 20)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r["check"] for r in rows], fontsize=8)
    ax.invert_yaxis()
    for y, r in zip(ys, rows):
        txt = "0 mismatched (bitwise equal)" if r["mismatched"] == 0 else f"{r['mismatched']:,}"
        ax.text(
            max(r["mismatched"], 0.8) * 1.3,
            y,
            f"{txt} / {r['elements']:,}",
            va="center",
            fontsize=7,
        )
    ax.set_xlabel("elements with different bytes (log scale; 0 drawn as a stub)")
    ax.set_title("Kimi-K3.1 KDA short conv: bitwise consistency (teal = must be 0, red = contrast)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_perf(perf, path):
    panels = [
        ("prefill", "Prefill forward, single q|k|v (C=12288)", "tokens T"),
        ("fwd_bwd", "Forward + backward (C=12288)", "tokens T"),
        ("decode", "Decode step (C=12288)", "sequences N"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (key, title, xl) in zip(axes, panels):
        for impl, series in perf[key].items():
            pts = sorted((int(k), v) for k, v in series.items() if isinstance(v, float))
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                marker="o",
                color=COLORS[impl],
                label=LABEL[impl],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("ms (median)")
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def roofline_points(perf):
    pts = []
    fl_fwd, fl_bwd = 2 * K + 3, 8 * K + 9  # nominal useful FLOP per element
    b_fwd, b_bwd = 4, 6  # BF16: fwd reads x, writes y; bwd reads x and dy, writes dx
    t = str(max(int(k) for k, v in perf["prefill"]["cuda"].items() if isinstance(v, float)))
    n = int(t) * C_ONE
    pts.append(
        RooflinePoint(
            f"prefill cuda T={t}", fl_fwd * n, b_fwd * n, perf["prefill"]["cuda"][t] / 1e3
        )
    )
    pts.append(
        RooflinePoint(
            f"fwd+bwd cuda T={t}",
            (fl_fwd + fl_bwd) * n,
            (b_fwd + b_bwd) * n,
            perf["fwd_bwd"]["cuda"][t] / 1e3,
        )
    )
    if t in perf["prefill"].get("torch-cudnn", {}):
        pts.append(
            RooflinePoint(
                f"prefill torch-cudnn T={t}",
                fl_fwd * n,
                b_fwd * n,
                perf["prefill"]["torch-cudnn"][t] / 1e3,
            )
        )
    d = str(max(int(k) for k, v in perf["decode"]["cuda"].items() if isinstance(v, float)))
    nd = int(d) * C_ONE
    pts.append(
        RooflinePoint(
            f"decode cuda N={d}",
            fl_fwd * nd,
            (2 * 2 + 2 * 2 * (K - 1)) * nd,
            perf["decode"]["cuda"][d] / 1e3,
        )
    )
    return pts


def write_summary(cons, perf, wdesc, roof_lines, path):
    L = [
        f"### Kimi-K3.1 KDA short conv (k31-kda-short-conv-v1, C={C_ONE}, K={K}, "
        f"{torch.cuda.get_device_name()})",
        "",
    ]
    L += [
        f"Weights: {wdesc}. Pack lengths {cons['lengths']}.",
        "",
        "| check | mismatched elements | elements |",
        "|---|---|---|",
    ]
    L += [f"| {r['check']} | {r['mismatched']} | {r['elements']} |" for r in cons["rows"]]
    L.append("")
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    for key, title in (
        ("prefill", "Prefill forward (ms), single q/k/v conv"),
        ("prefill_fused", "Prefill forward (ms), fused q|k|v (C=36864)"),
        ("fwd_bwd", "Forward + backward (ms)"),
        ("decode", "Decode step (ms)"),
    ):
        keys = sorted({int(k) for s in perf[key].values() for k in s})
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
        sp = perf[key].get("cuda", {})
        for base in ("torch-golden", "torch-cudnn"):
            b = perf[key].get(base, {})
            vals = [
                (
                    f"{b[str(k)] / sp[str(k)]:.1f}x"
                    if isinstance(b.get(str(k)), float) and isinstance(sp.get(str(k)), float)
                    else "-"
                )
                for k in keys
            ]
            L.append(f"| speedup vs {base} | " + " | ".join(vals) + " |")
        L.append("")
    L += list(roof_lines)
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-kda-short-conv")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    weights, wdesc = real_weights()
    cons = run_consistency(weights, args.quick)
    perf = run_perf(args.quick)
    pts = roofline_points(perf)
    roofs, bw = device_roofs(), measured_copy_bandwidth()
    plot_roofline(
        pts,
        out / "kda-short-conv-roofline.png",
        roofs=roofs,
        measured_bw=bw,
        title="KDA short conv roofline (FLOPs nominal, bytes compulsory HBM traffic)",
    )
    roof_lines = [
        "Roofline (FLOPs nominal: fwd 2K+3, bwd 8K+9 per element; bytes = compulsory BF16 "
        "traffic):",
        "",
        *roofline_markdown(roofline_rows(pts, roofs, bw)),
        "",
    ]
    plot_consistency(cons, out / "kda-short-conv-consistency.png")
    plot_perf(perf, out / "kda-short-conv-perf.png")
    (out / "results.json").write_text(
        json.dumps(
            {
                "consistency": cons,
                "perf": perf,
                "weights": wdesc,
                "device": torch.cuda.get_device_name(),
                "measured_copy_bw_Bps": bw,
            },
            indent=1,
        )
    )
    write_summary(cons, perf, wdesc, roof_lines, out / "summary.md")
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
