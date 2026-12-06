# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 router / R3 / EP-order / MoE-quant ablation (RFC #924 item 48 ``ablation_moe_r3``).

Part A runs the matrix A0..A6, C0..C2 on the reduced MoE layer (router -> 16 routed + 2 shared
experts -> fixed-order combine -> reduced LM head -> selected logp): one packed training batch
with grad against decode batches of 1 / 8 / 64 tokens, one factor at a time. Routing divergence
and numeric drift are two separate groups of numbers. Part B times router, combine and the
layer (strict vs native, R3 on / off, combine kernel vs torch). Part C renders PNGs, the roofline,
``summary.md`` and JSON.

Run from the repo root (GPU timing under the shared lock):

    PYTHONPATH=. python benchmarks/benchmark_kimi_k31_abl_moe_r3.py --skip-perf
    PYTHONPATH=. flock /root/autodl-tmp/work/gpu.lock \\
        python benchmarks/benchmark_kimi_k31_abl_moe_r3.py --skip-ablation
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

from rl_engine.kernels.ops.cuda.moe.k31_combine import k31_moe_combine_cuda  # noqa: E402
from rl_engine.kernels.ops.pytorch.moe.k31_combine import k31_moe_combine  # noqa: E402
from rl_engine.ops.moe.k31_moe_ablation import ablation_rows  # noqa: E402
from rl_engine.ops.moe.k31_moe_layer import (  # noqa: E402
    HIDDEN,
    ROUTED,
    SLOTS,
    TOPK,
    K31MoEConfig,
    K31ReducedMoE,
)

COLORS = {"strict": "#00798c", "native": "#d1495b", "torch": "#edae49", "other": "#66a182"}
ROW_ORDER = ["A0", "A1", "A1s", "A2", "A2s", "A3", "A4", "A5", "A6", "C0", "C1", "C2"]
EPS = 1e-9  # display floor for zeros on log axes


# --------------------------------------------------------------------------- Part A


def _clean(d):
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items() if not k.startswith("_")}
    return d


STRESS_LOGIT_STD = (
    0.25  # dense keys: sigmoid scores bunch up, so 16/17 near-ties are ~6x rarer to avoid
)


def run_ablation(model, tokens, quick):
    rows = ablation_rows(model, tokens=tokens, quick=quick)
    # A1 / A2 again on a gate with denser keys (more 16/17 near-ties), same experts and tokens.
    gate = model.gate_w
    model.gate_w = (gate * (STRESS_LOGIT_STD / model.cfg.logit_std)).contiguous()
    try:
        extra = ablation_rows(model, tokens=tokens, quick=quick, native_only=True, suffix="s")
    finally:
        model.gate_w = gate
    for k, v in extra.items():
        v["desc"] += f" [dense keys: gate logit std {STRESS_LOGIT_STD}]"
    rows.update(extra)
    gaps = {"all": [], "flipped": [], "all_s": [], "flipped_s": []}
    out = {}
    for row, spec in rows.items():
        out[row] = {"desc": spec["desc"], "cases": {}}
        for label, res in spec["cases"].items():
            s = "_s" if row.endswith("s") else ""
            if row in ("A1", "A2", "A1s", "A2s"):
                gaps["flipped" + s].append(res["_gap_flipped"])
            if row in ("A1", "A1s") and label == "decode64":
                gaps["all" + s].append(res["_gap_all"])
            out[row]["cases"][label] = _clean(res)
    bins = np.linspace(-9, 0, 37)

    def hist(a):
        v = np.concatenate(a) if a else np.zeros(0)
        return np.histogram(np.log10(np.clip(v, 1e-12, None)), bins=bins)[0].tolist()

    return {
        "tokens": tokens,
        "config": model.cfg.__dict__,
        "rows": out,
        "gap_hist": {"bins": bins.tolist(), **{k: hist(v) for k, v in gaps.items()}},
    }


# --------------------------------------------------------------------------- Part B


def bench_ms(fn, quick):
    kw = dict(warmup=10, rep=30) if quick else dict(warmup=25, rep=100)
    return float(triton.testing.do_bench(fn, return_mode="median", **kw))


def graph_ms(fn, quick, reps=10):
    """Per-call GPU time under CUDA-graph replay (no launch overhead)."""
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


def run_perf(model, quick):
    Ts = [1, 64, 4096] if quick else [1, 64, 4096, 16384]
    perf = {"Ts": Ts, "router": {}, "combine": {}, "layer": {}, "r3_overhead": {}}

    def put(table, impl, T, v):
        table.setdefault(impl, {})[str(T)] = v

    for T in Ts:
        x, t = model.make_tokens(T, seed=5)
        strict = model.forward(x, t, with_logp=False)
        native = model.forward(x, t, router="native", with_logp=False)
        with torch.no_grad():
            put(perf["router"], "strict", T, bench_ms(lambda: model.route(x, "strict"), quick))
            put(perf["router"], "native", T, bench_ms(lambda: model.route(x, "native"), quick))
            put(
                perf["router"],
                "strict R3 replay",
                T,
                bench_ms(lambda: model.route(x, "strict", strict.ids), quick),
            )
            put(
                perf["router"],
                "native R3 replay",
                T,
                bench_ms(lambda: model.route(x, "native", native.ids), quick),
            )
            # combine: 18 BF16 rows per token, fixed order
            rows = torch.randn(T * SLOTS, HIDDEN, device="cuda").bfloat16()
            inv = torch.randperm(T * SLOTS, device="cuda").view(T, SLOTS)
            r = 1 if T >= 4096 else 5
            put(
                perf["combine"],
                "k31_moe_combine (CUDA)",
                T,
                graph_ms(lambda: k31_moe_combine_cuda(rows, inv, torch.bfloat16), quick, r),
            )
            put(
                perf["combine"],
                "golden (torch, fixed order)",
                T,
                bench_ms(lambda: k31_moe_combine(rows, inv, torch.bfloat16), quick),
            )
            put(
                perf["combine"],
                "torch gather + sum (not strict)",
                T,
                bench_ms(lambda: rows[inv].float().sum(1).bfloat16(), quick),
            )
            for name, kw in (
                ("strict, R3 off", {}),
                ("strict, R3 on", {"replay_ids": strict.ids}),
                ("native, R3 off", {"router": "native"}),
                ("native, R3 on", {"router": "native", "replay_ids": native.ids}),
            ):
                put(
                    perf["layer"],
                    name,
                    T,
                    bench_ms(lambda kw=kw: model.forward(x, t, with_logp=False, **kw), quick),
                )
        for stack in ("strict", "native"):
            off = perf["layer"][f"{stack}, R3 off"][str(T)]
            on = perf["layer"][f"{stack}, R3 on"][str(T)]
            put(perf["r3_overhead"], stack, T, 100.0 * (on - off) / off)
        print(f"[perf] T={T} done", flush=True)
    return perf


def run_roofline(model, quick):
    from benchmarks.common.roofline import RooflinePoint, device_roofs, measured_copy_bandwidth
    from rl_engine.kernels.ops.cuda.router import k31_route_topk_cuda
    from rl_engine.ops.router.k31_router import k31_gate_logits

    pts = []
    for T in (64, 4096 if quick else 16384):
        rows = torch.randn(T * SLOTS, HIDDEN, device="cuda").bfloat16()
        inv = torch.randperm(T * SLOTS, device="cuda").view(T, SLOTS)
        rows32 = rows.float()
        r = 1 if T >= 4096 else 10
        add = (SLOTS - 1) * T * HIDDEN
        pts.append(
            RooflinePoint(
                f"combine BF16 rows -> BF16 T={T}",
                add,
                2.0 * T * SLOTS * HIDDEN + 2.0 * T * HIDDEN + 8.0 * T * SLOTS,
                graph_ms(lambda: k31_moe_combine_cuda(rows, inv, torch.bfloat16), quick, r) / 1e3,
            )
        )
        pts.append(
            RooflinePoint(
                f"dX fan-in FP32 rows -> FP32 T={T}",
                add,
                4.0 * T * SLOTS * HIDDEN + 4.0 * T * HIDDEN + 8.0 * T * SLOTS,
                graph_ms(lambda: k31_moe_combine_cuda(rows32, inv, torch.float32), quick, r) / 1e3,
            )
        )
        x, _ = model.make_tokens(T, seed=6)
        logits = k31_gate_logits(x, model.gate_w)
        eg = 2.0 * T * HIDDEN * ROUTED
        pts.append(
            RooflinePoint(
                f"gate GEMM (FMA) T={T}",
                eg,
                2.0 * T * HIDDEN + 4.0 * (ROUTED * HIDDEN + T * ROUTED),
                graph_ms(lambda: k31_gate_logits(x, model.gate_w), quick, 5) / 1e3,
            )
        )
        pts.append(
            RooflinePoint(
                f"top-16 + weights T={T}",
                60.0 * T * ROUTED,
                4.0 * (T * ROUTED + ROUTED) + 8.0 * T * TOPK,
                graph_ms(lambda: k31_route_topk_cuda(logits, model.bias, 1.0), quick, 5) / 1e3,
            )
        )
        print(f"[roofline] T={T} done", flush=True)
    return pts, device_roofs(), measured_copy_bandwidth()


# --------------------------------------------------------------------------- Part C


def _pos(counts):
    """Histogram counts with empty bins dropped (log axis)."""
    c = np.asarray(counts, dtype=float)
    return np.where(c > 0, c, np.nan)


def style():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 8,
        }
    )


def _cases(abl):
    return [
        (r, c, abl["rows"][r]["cases"][c])
        for r in ROW_ORDER
        if r in abl["rows"]
        for c in abl["rows"][r]["cases"]
    ]


def _bars(ax, labels, series, title, ylabel):
    xs = np.arange(len(labels))
    w = 0.8 / len(series)
    for j, (name, (vals, color)) in enumerate(series.items()):
        ax.bar(
            xs + (j - (len(series) - 1) / 2) * w,
            [max(v, EPS) for v in vals],
            w,
            color=color,
            label=name,
        )
    ax.set_yscale("log")
    ax.set_ylim(EPS / 2, 2)
    ax.set_xticks(xs, labels, rotation=75, ha="right", fontsize=6)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)


def plot_consistency(abl, path):
    cases = _cases(abl)
    labels = [f"{r}/{c}" for r, c, _ in cases]
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    _bars(
        axs[0, 0],
        labels,
        {
            "expert set differs": ([c["routing"]["set_diff_frac"] for *_, c in cases], "#d1495b"),
            "slot order differs": ([c["routing"]["order_diff_frac"] for *_, c in cases], "#edae49"),
            "max gate-weight diff": (
                [c["routing"]["max_gate_weight_diff"] for *_, c in cases],
                "#66a182",
            ),
        },
        "(a) routing divergence (zeros drawn at the floor 1e-9)",
        "fraction of tokens / absolute",
    )
    _bars(
        axs[0, 1],
        labels,
        {
            "MoE out elements": ([c["drift"]["out_mismatch_frac"] for *_, c in cases], "#00798c"),
            "logp tokens": ([c["drift"]["logp_mismatch_frac"] for *_, c in cases], "#d1495b"),
            "dX elements": (
                [c["drift"].get("dx_mismatch_frac", 0.0) for *_, c in cases],
                "#30638e",
            ),
        },
        "(b) numeric drift: bitwise-mismatch fractions",
        "fraction",
    )
    ax = axs[1, 0]
    xs = np.arange(len(cases))
    for name, key, color, dx in (
        ("MoE out max_abs", "out_max_abs", "#00798c", 0),
        ("logp max_abs", "logp_max_abs", "#d1495b", 1),
        ("dX max_abs", "dx_max_abs", "#30638e", 2),
    ):
        ax.bar(
            xs + (dx - 1) * 0.27,
            [max(c["drift"].get(key, 0.0), EPS) for *_, c in cases],
            0.27,
            color=color,
            label=name,
        )
    ax.set_yscale("log")
    ax.set_ylim(EPS / 2, None)
    ax.set_xticks(xs, labels, rotation=75, ha="right", fontsize=6)
    ax.set_ylabel("max |difference|")
    ax.set_title("(c) numeric drift: max_abs", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[1, 1]
    h = abl["gap_hist"]
    bins = np.array(h["bins"])
    ctr = (bins[:-1] + bins[1:]) / 2
    w = np.diff(bins)
    ax.bar(
        ctr,
        _pos(h["all"]),
        width=w,
        color="#cccccc",
        label="all tokens (A1 decode64 reference)",
    )
    ax.step(
        ctr,
        _pos(h["all_s"]),
        where="mid",
        color="#777777",
        ls="--",
        label="all tokens, dense-key gate (A1s)",
    )
    for key, color, name in (
        ("flipped", COLORS["native"], "A1+A2"),
        ("flipped_s", COLORS["torch"], "A1s+A2s, dense keys"),
    ):
        if sum(h[key]):
            ax.bar(
                ctr,
                _pos(h[key]),
                width=w * 0.6,
                color=color,
                label=f"flipped tokens ({sum(h[key])}, {name})",
            )
    if not sum(h["flipped"]) and not sum(h["flipped_s"]):
        ax.text(0.5, 0.6, "no expert-set flips at this size", transform=ax.transAxes, ha="center")
    ax.axvline(np.log10(1.2e-7), color="k", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("log10 gap between the 16th and 17th key (FP64, reference logits)")
    ax.set_ylabel("tokens")
    ax.set_title("(d) where set flips happen: the 16/17 cutoff gap", fontsize=9)
    ax.legend(fontsize=7)
    dev = torch.cuda.get_device_name()
    fig.suptitle(
        f"Kimi-K3.1 router / R3 ablation: {abl['tokens']} training tokens vs decode 1/8/64, "
        f"{ROUTED} experts top-{TOPK} + 2 shared, ffn {abl['config']['ffn']}, {dev}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_perf(perf, path):
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    spec = [
        ("router", "(a) router forward (gate GEMM + selection + weights)"),
        ("combine", "(b) combine of 18 rows per token (BF16)"),
        ("layer", "(c) MoE layer forward (router + experts + combine)"),
    ]
    for ax, (key, title) in zip(axs.ravel(), spec):
        for impl, series in perf[key].items():
            pts = sorted((int(k), v) for k, v in series.items())
            color = (
                COLORS["native"]
                if "native" in impl
                else (COLORS["torch"] if "torch" in impl or "golden" in impl else COLORS["strict"])
            )
            ax.plot(
                *zip(*pts),
                marker="o",
                label=impl,
                color=color,
                ls="--" if "R3 on" in impl or "replay" in impl else "-",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("tokens T")
        ax.set_ylabel("ms (median)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    ax = axs[1, 1]
    for stack, series in perf["r3_overhead"].items():
        pts = sorted((int(k), v) for k, v in series.items())
        ax.plot(*zip(*pts), marker="o", label=stack, color=COLORS[stack])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("tokens T")
    ax.set_ylabel("layer time change with R3 on (%)")
    ax.set_title("(d) R3 replay overhead (negative = faster: no top-k selection)", fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle(
        f"Kimi-K3.1 MoE layer performance, strict vs native, {torch.cuda.get_device_name()}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _fmt(v):
    return "0" if v == 0 else f"{v:.2e}"


def write_summary(abl, perf, roof, path):
    L = [f"### Kimi-K3.1 router / R3 ablation ({torch.cuda.get_device_name()})", ""]
    if abl:
        c = abl["config"]
        L += [
            f"Reduced layer: 896 routed experts top-16 + 2 shared, hidden {HIDDEN}, expert ffn "
            f"{c['ffn']} (real 3072), vocab {c['vocab']} (real 163840). {abl['tokens']} training "
            "tokens (one packed batch, grad) vs decode batches 1 / 8 / 64 on the same tokens "
            "(batch 1 and 8 cover the first tokens only). dX = d sum(logp) / d x.",
            "",
            "Routing divergence (a) and numeric drift (b) are separate groups. `first` = first "
            "divergent boundary (token).",
            "",
            "| row | case | tokens | set div | order div | max w diff | out mism | out max_abs | "
            "logp mism | logp max_abs | dX mism | dX max_abs | first | 16/17 gap flipped (min) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r, cs, x in _cases(abl):
            ro, dr = x["routing"], x["drift"]
            gap = x["cutoff_gap"]["flipped_min"]
            L.append(
                f"| {r} | {cs} | {x['tokens']} | {_fmt(ro['set_diff_frac'])} | "
                f"{_fmt(ro['order_diff_frac'])} | {_fmt(ro['max_gate_weight_diff'])} | "
                f"{_fmt(dr['out_mismatch_frac'])} | {_fmt(dr['out_max_abs'])} | "
                f"{_fmt(dr['logp_mismatch_frac'])} | {_fmt(dr['logp_max_abs'])} | "
                f"{_fmt(dr.get('dx_mismatch_frac', 0))} | {_fmt(dr.get('dx_max_abs', 0))} | "
                f"{x['first_divergent_boundary']} ({x['first_divergent_token']}) | "
                f"{'-' if gap is None else f'{gap:.2e}'} |"
            )
        L += [""] + [f"- **{r}**: {abl['rows'][r]['desc']}" for r in ROW_ORDER if r in abl["rows"]]
        L += [""]
    if perf:
        Ts = perf["Ts"]
        for key, title in (
            ("router", "Router forward"),
            ("combine", "Combine (18 rows)"),
            ("layer", "MoE layer forward"),
        ):
            L += [
                f"{title}, ms (median):",
                "",
                "| impl | " + " | ".join(f"T={t}" for t in Ts) + " |",
                "|---|" + "---|" * len(Ts),
            ]
            for impl, s in perf[key].items():
                L.append(f"| {impl} | " + " | ".join(f"{s[str(t)]:.3f}" for t in Ts) + " |")
            L.append("")
        L += [
            "R3 on vs off, layer time change (%):",
            "",
            "| stack | " + " | ".join(f"T={t}" for t in Ts) + " |",
            "|---|" + "---|" * len(Ts),
        ]
        for st, s in perf["r3_overhead"].items():
            L.append(f"| {st} | " + " | ".join(f"{s[str(t)]:+.1f}" for t in Ts) + " |")
        L.append("")
    if roof:
        L += ["Roofline (compulsory HBM bytes):", ""] + roof + [""]
    Path(path).write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-abl-moe-r3")
    ap.add_argument("--tokens", type=int, default=8192, help="training-batch tokens")
    ap.add_argument("--ffn", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    model = K31ReducedMoE(K31MoEConfig(ffn=args.ffn, vocab=args.vocab))
    if not args.skip_ablation:
        abl = run_ablation(model, 1024 if args.quick else args.tokens, args.quick)
        (out / "ablation.json").write_text(json.dumps(abl, indent=1, default=float))
    if not args.skip_perf:
        perf = run_perf(model, args.quick)
        (out / "perf.json").write_text(json.dumps(perf, indent=1))
        from benchmarks.common.roofline import plot_roofline, roofline_rows

        pts, roofs, bw = run_roofline(model, args.quick)
        plot_roofline(
            pts,
            out / "abl-moe-r3-roofline.png",
            roofs=roofs,
            measured_bw=bw,
            title="Kimi-K3.1 MoE combine / router kernels: roofline",
        )
        (out / "roofline.json").write_text(
            json.dumps(roofline_rows(pts, roofs, bw), indent=1, default=float)
        )
    abl = (
        json.loads((out / "ablation.json").read_text())
        if (out / "ablation.json").exists()
        else None
    )
    perf = json.loads((out / "perf.json").read_text()) if (out / "perf.json").exists() else None
    roof = None
    if (out / "roofline.json").exists():
        from benchmarks.common.roofline import roofline_markdown

        roof = roofline_markdown(json.loads((out / "roofline.json").read_text()))
    if abl:
        plot_consistency(abl, out / "abl-moe-r3-consistency.png")
    if perf:
        plot_perf(perf, out / "abl-moe-r3-perf.png")
    write_summary(abl, perf, roof, out / "summary.md")
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
