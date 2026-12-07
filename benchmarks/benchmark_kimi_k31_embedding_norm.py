# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 embedding / RMSNorm: train/rollout consistency ablation + performance.

RFC #924 work item 08 (``embedding_norm_contract``).

Part A feeds the same BF16 activations to every RMSNorm arm, for each K3.1 norm width:

* ``native_train``: NeMo AutoModel ``KimiRMSNorm`` eager formula, ``w * bf16(x * rstd)``.
* ``native_rollout``: SGLang ``RMSNorm`` default (``cast_x_before_out_mul=False``), i.e. one FP32
  epilogue ``bf16(x * rstd * w)``. Uses ``sgl_kernel.rmsnorm`` when importable, else the same
  order in PyTorch (labelled ``emulated``).
* ``strict``: ``contract_rms_norm(impl="cuda")`` with one cast order in both roles.

It reports element / row mismatch between the trainer and rollout outputs, decode-vs-prefill
batch invariance, the effect of the MLA norm eps (1e-6 in the reference vs ``rms_norm_eps``),
and accuracy against FP64. Part B times forward and forward+backward, plus the embedding
gather and its deterministic weight gradient. Part C writes JSON and a markdown summary
(and PNGs when matplotlib is available).

Run from the repo root: ``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_embedding_norm.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rl_engine.contracts.operators.embedding_norm import (
    K31_CHECKPOINT,
    EmbeddingContract,
    RMSNormContract,
)
from rl_engine.ops.embedding.contract_embedding import contract_embedding
from rl_engine.ops.norm.contract_rmsnorm import contract_rms_norm

DEV = "cuda"
SITES = {  # name: (width, reference eps, config rms_norm_eps)
    "hidden (input/post_attention/final)": (7168, 1e-5, 1e-5),
    "q_a_layernorm": (1536, 1e-6, 1e-5),
    "kv_a_layernorm": (512, 1e-6, 1e-5),
    "routed_expert_norm": (3584, 1e-5, 1e-5),
}
ORDERS = ("round_then_weight", "fp32_epilogue")
VOCAB, HIDDEN, PAD = 163840, 7168, 163839
EPS_SWEEP_RMS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0)


# --------------------------------------------------------------------------- arms


def native_train(x, w, eps):
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(x.dtype)


def _sgl_rmsnorm():
    try:
        from sgl_kernel import rmsnorm  # type: ignore

        return rmsnorm
    except Exception:
        return None


SGL_RMSNORM = _sgl_rmsnorm()
ROLLOUT_LABEL = "sgl_kernel.rmsnorm" if SGL_RMSNORM is not None else "emulated fp32 epilogue"


def native_rollout(x, w, eps):
    if SGL_RMSNORM is not None:
        return SGL_RMSNORM(x.reshape(-1, x.shape[-1]).contiguous(), w, eps).view_as(x)
    h = x.float()
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def strict(order):
    def run(x, w, eps):
        c = RMSNormContract(hidden=x.shape[-1], eps=eps, cast_order=order)
        return contract_rms_norm(x, w, contract=c, impl="cuda")

    return run


# --------------------------------------------------------------------------- helpers


def make_inputs(rows, hidden, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(rows, hidden, device=DEV, generator=gen) * 3.0
    x[:, :: max(1, hidden // 16)] *= 40.0  # a few outlier channels, like a residual stream
    w = 1.0 + 0.25 * torch.randn(hidden, device=DEV, generator=gen)
    return x.to(torch.bfloat16), w.to(torch.bfloat16)


def _ordered(t):
    bits = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


def diff_stats(a, b):
    d = (_ordered(a) - _ordered(b)).abs()
    rows = (d.view(-1, a.shape[-1]) > 0).any(-1)
    return {
        "elem_pct": 100.0 * float((d > 0).float().mean()),
        "row_pct": 100.0 * float(rows.float().mean()),
        "max_ulp": int(d.max()),
    }


def decode_vs_prefill(fn, x, w, eps):
    full = fn(x, w, eps)
    single = torch.cat([fn(x[i : i + 1], w, eps) for i in range(x.shape[0])])
    return diff_stats(full, single)


def ref64(x, w, eps):
    x64 = x.double()
    return (x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + eps) * w.double()).to(
        torch.bfloat16
    )


def bench_ms(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


# --------------------------------------------------------------------------- part A


def run_ablation(rows):
    out = {
        "rollout_impl": ROLLOUT_LABEL,
        "rows": rows,
        "device": torch.cuda.get_device_name() if DEV == "cuda" else DEV,
        "sites": {},
    }
    for site, (hidden, eps, cfg_eps) in SITES.items():
        x, w = make_inputs(rows, hidden, seed=hidden)
        nt, nr = native_train(x, w, eps), native_rollout(x, w, eps)
        r = ref64(x, w, eps)
        entry = {
            "hidden": hidden,
            "eps": eps,
            "native_train_vs_native_rollout": diff_stats(nt, nr),
            "native_train_batch_invariance": decode_vs_prefill(native_train, x, w, eps),
            "native_rollout_batch_invariance": decode_vs_prefill(native_rollout, x, w, eps),
            "accuracy_vs_fp64": {
                "native_train": diff_stats(nt, r),
                "native_rollout": diff_stats(nr, r),
            },
        }
        for order in ORDERS:
            s = strict(order)
            a, b = s(x, w, eps), s(x, w, eps)
            entry[f"strict_{order}"] = {
                "train_vs_rollout": diff_stats(a, b),
                "batch_invariance": decode_vs_prefill(s, x, w, eps),
                "vs_native_train": diff_stats(a, nt),
                "vs_native_rollout": diff_stats(a, nr),
                "accuracy_vs_fp64": diff_stats(a, r),
            }
        if cfg_eps != eps:
            # eps only matters when mean(x^2) is comparable to it, so sweep the input RMS.
            x_rms = x.float().square().mean(-1, keepdim=True).sqrt()
            sweep = []
            for target in EPS_SWEEP_RMS:
                xs = (x.float() / x_rms * target).to(torch.bfloat16)
                sweep.append(
                    {
                        "input_rms": target,
                        "diff": diff_stats(native_train(xs, w, eps), native_train(xs, w, cfg_eps)),
                    }
                )
            entry["eps_mismatch"] = {"eps_reference": eps, "eps_config": cfg_eps, "sweep": sweep}
        out["sites"][site] = entry
    return out


# --------------------------------------------------------------------------- part B


def run_perf(quick):
    tokens = (1, 64, 1024) if quick else (1, 16, 128, 1024, 4096, 16384)
    perf = {"norm": [], "embedding": []}
    for site, (hidden, eps, _) in SITES.items():
        for t in tokens:
            x, w = make_inputs(t, hidden, seed=t)
            row = {"site": site, "hidden": hidden, "tokens": t}
            arms = {"native_train": native_train, "native_rollout": native_rollout}
            arms.update({f"strict_{o}": strict(o) for o in ORDERS})
            for name, fn in arms.items():
                row[f"{name}_fwd_ms"] = bench_ms(lambda fn=fn, x=x, w=w, e=eps: fn(x, w, e))
                if name == "native_rollout":
                    continue  # rollout arm: forward only
                xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
                dy = torch.randn_like(x)
                # Frozen norm weight (LoRA RL, Phase A): forward + dx only.
                row[f"{name}_fwd_dx_ms"] = bench_ms(
                    lambda fn=fn, xg=xg, w=w, dy=dy, e=eps: torch.autograd.grad(
                        fn(xg, w, e), xg, dy
                    )
                )
                # Trainable weight: forward + dx + deterministic FP32 dW row fold.
                row[f"{name}_fwd_bwd_ms"] = bench_ms(
                    lambda fn=fn, xg=xg, wg=wg, dy=dy, e=eps: torch.autograd.grad(
                        fn(xg, wg, e), (xg, wg), dy
                    )
                )
            perf["norm"].append(row)
    c = EmbeddingContract(vocab_size=VOCAB, hidden=HIDDEN, padding_idx=PAD)
    gen = torch.Generator(device=DEV).manual_seed(0)
    table = (torch.randn(VOCAB, HIDDEN, device=DEV, generator=gen) * 0.02).to(torch.bfloat16)
    sm90 = torch.cuda.get_device_capability()[0] == 9
    for t in tokens:
        ids = torch.randint(0, VOCAB, (t,), device=DEV, generator=gen)
        row = {"tokens": t}
        row["torch_gather_ms"] = bench_ms(
            lambda ids=ids: contract_embedding(ids, table, contract=c, check_ids=False)
        )
        if sm90:
            row["sm90_gather_ms"] = bench_ms(
                lambda ids=ids: contract_embedding(
                    ids, table, contract=c, impl="sm90", check_ids=False
                )
            )
        if t <= 4096:  # the FP32 dW table is ~4.7 GB; time a few iterations only
            wg = table.clone().requires_grad_()
            dy = torch.randn(t, HIDDEN, device=DEV, dtype=torch.bfloat16)
            row["deterministic_dw_ms"] = bench_ms(
                lambda ids=ids, wg=wg, dy=dy: torch.autograd.grad(
                    contract_embedding(ids, wg, contract=c, check_ids=False), wg, dy
                ),
                iters=5,
                warmup=1,
            )
            del wg
        perf["embedding"].append(row)
    return perf


# --------------------------------------------------------------------------- part C


def _fmt(s):
    return f"{s['elem_pct']:.2f}% / {s['row_pct']:.1f}% / {s['max_ulp']}"


def write_summary(abl, perf, path):
    dev = torch.cuda.get_device_name()
    lines = [
        f"### Kimi-K3.1 embedding / RMSNorm ({dev})",
        "",
        f"Checkpoint `{K31_CHECKPOINT}`. Rollout arm: `{abl['rollout_impl'] if abl else '-'}`.",
        "Cells are `element mismatch / row mismatch / max ulp` (BF16).",
        "",
    ]
    if abl:
        lines += [
            "| site | native train vs rollout | strict rtw train vs rollout | "
            "strict fp32e train vs rollout | native train decode vs prefill | "
            "strict decode vs prefill |",
            "|---|---|---|---|---|---|",
        ]
        for site, e in abl["sites"].items():
            lines.append(
                f"| {site} | {_fmt(e['native_train_vs_native_rollout'])} | "
                f"{_fmt(e['strict_round_then_weight']['train_vs_rollout'])} | "
                f"{_fmt(e['strict_fp32_epilogue']['train_vs_rollout'])} | "
                f"{_fmt(e['native_train_batch_invariance'])} | "
                f"{_fmt(e['strict_round_then_weight']['batch_invariance'])} |"
            )
        lines += [
            "",
            "Accuracy against the correctly rounded FP64 result:",
            "",
            "| site | native train | native rollout | strict rtw | strict fp32e |",
            "|---|---|---|---|---|",
        ]
        for site, e in abl["sites"].items():
            acc = e["accuracy_vs_fp64"]
            lines.append(
                f"| {site} | {_fmt(acc['native_train'])} | {_fmt(acc['native_rollout'])} | "
                f"{_fmt(e['strict_round_then_weight']['accuracy_vs_fp64'])} | "
                f"{_fmt(e['strict_fp32_epilogue']['accuracy_vs_fp64'])} |"
            )
        eps_rows = [(s, e["eps_mismatch"]) for s, e in abl["sites"].items() if "eps_mismatch" in e]
        if eps_rows:
            lines += [
                "",
                "MLA norm eps 1e-6 (reference) vs `rms_norm_eps` 1e-5, by input RMS:",
                "",
                "| site | " + " | ".join(f"rms {r:g}" for r in EPS_SWEEP_RMS) + " |",
                "|---|" + "---|" * len(EPS_SWEEP_RMS),
            ]
            for s, m in eps_rows:
                cells = " | ".join(_fmt(p["diff"]) for p in m["sweep"])
                lines.append(f"| {s} | {cells} |")
    if perf:
        lines += [
            "",
            "RMSNorm latency (ms, median). `fwd_dx`: frozen weight (the LoRA RL path); "
            "`fwd_bwd`: adds the deterministic FP32 dW row fold.",
            "",
        ]
        keys = [k for k in perf["norm"][0] if k.endswith("_ms")]
        lines += ["| site | T | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
        for r in perf["norm"]:
            cells = " | ".join(f"{r[k]:.4f}" if k in r else "-" for k in keys)
            lines.append(f"| {r['site']} | {r['tokens']} | {cells} |")
        lines += ["", "Embedding (ms, median):", ""]
        ekeys = sorted({k for r in perf["embedding"] for k in r if k.endswith("_ms")})
        lines += ["| T | " + " | ".join(ekeys) + " |", "|---|" + "---|" * len(ekeys)]
        for r in perf["embedding"]:
            cells = " | ".join(f"{r[k]:.4f}" if k in r else "-" for k in ekeys)
            lines.append(f"| {r['tokens']} | {cells} |")
    Path(path).write_text("\n".join(lines) + "\n")


SHORT = {
    "hidden (input/post_attention/final)": "hidden 7168",
    "q_a_layernorm": "q_a 1536",
    "kv_a_layernorm": "kv_a 512",
    "routed_expert_norm": "routed_expert 3584",
}
COLORS = {"native": "#d1495b", "rtw": "#edae49", "fp32e": "#00798c"}


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def _bars(ax, groups, arms, metric, ymax=118.0, digits=1):
    width = 0.8 / len(arms)
    for i, (label, color, get) in enumerate(arms):
        xs = [j + (i - (len(arms) - 1) / 2) * width for j in range(len(groups))]
        stats = [get(g) for g in groups]
        vals = [s[metric] for s in stats]
        ax.bar(xs, vals, width, label=label, color=color)
        for x, v, s in zip(xs, vals, stats, strict=True):
            text = "0" if s["max_ulp"] == 0 else f"{v:.{digits}f}%\n{s['max_ulp']} ulp"
            ax.text(x, v + ymax * 0.012, text, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(groups)), [SHORT.get(g, g) for g in groups], fontsize=8)
    ax.set_ylim(0, ymax)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(arms))


def plot_consistency(abl, path, plt):
    sites = list(abl["sites"])
    e = abl["sites"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    _bars(
        a1,
        sites,
        [
            (
                "native trainer vs native rollout",
                COLORS["native"],
                lambda s: e[s]["native_train_vs_native_rollout"],
            ),
            (
                "strict round_then_weight",
                COLORS["rtw"],
                lambda s: e[s]["strict_round_then_weight"]["train_vs_rollout"],
            ),
            (
                "strict fp32_epilogue",
                COLORS["fp32e"],
                lambda s: e[s]["strict_fp32_epilogue"]["train_vs_rollout"],
            ),
        ],
        "row_pct",
    )
    a1.set_ylabel("rows with any differing element (%)")
    a1.set_title("Trainer vs rollout, same inputs", fontsize=10)
    _bars(
        a2,
        sites,
        [
            (
                "native trainer formula",
                COLORS["native"],
                lambda s: e[s]["native_train_batch_invariance"],
            ),
            (
                "strict round_then_weight",
                COLORS["rtw"],
                lambda s: e[s]["strict_round_then_weight"]["batch_invariance"],
            ),
            (
                "strict fp32_epilogue",
                COLORS["fp32e"],
                lambda s: e[s]["strict_fp32_epilogue"]["batch_invariance"],
            ),
        ],
        "row_pct",
        ymax=0.3,
        digits=2,
    )
    a2.set_ylabel("rows differing (%)")
    a2.set_title("Decode (1 row) vs prefill (all rows), same tokens", fontsize=10)
    fig.suptitle(f"K3.1 RMSNorm consistency ({abl.get('device', '')})", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_eps(abl, path, plt):
    rows = [(s, e["eps_mismatch"]) for s, e in abl["sites"].items() if "eps_mismatch" in e]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for (site, m), color in zip(rows, (COLORS["native"], COLORS["fp32e"]), strict=False):
        xs = [p["input_rms"] for p in m["sweep"]]
        ys = [p["diff"]["elem_pct"] for p in m["sweep"]]
        ax.plot(xs, ys, "o-", color=color, label=SHORT.get(site, site))
        for x, y, p in zip(xs, ys, m["sweep"], strict=True):
            ax.annotate(
                f"{p['diff']['max_ulp']} ulp",
                (x, y),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7,
            )
    ax.set_xscale("log")
    ax.set_ylim(-5, 112)
    ax.set_xlabel("input RMS of the normalized row")
    ax.set_ylabel("elements differing (%)")
    ax.set_title("MLA norm: eps 1e-6 (reference) vs rms_norm_eps 1e-5", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_perf(perf, path, plt, device=""):
    sites = list(dict.fromkeys(r["site"] for r in perf["norm"]))
    fig, axes = plt.subplots(1, len(sites), figsize=(4 * len(sites), 3.8), sharey=True)
    arms = [
        ("native_train_fwd_dx_ms", "native trainer, fwd+dx", COLORS["native"], "-"),
        ("strict_round_then_weight_fwd_dx_ms", "strict rtw, fwd+dx", COLORS["rtw"], "-"),
        ("strict_fp32_epilogue_fwd_dx_ms", "strict fp32e, fwd+dx", COLORS["fp32e"], "-"),
        ("native_train_fwd_bwd_ms", "native trainer, +dW", COLORS["native"], ":"),
        (
            "strict_fp32_epilogue_fwd_bwd_ms",
            "strict fp32e, +dW (FP32 row fold)",
            COLORS["fp32e"],
            ":",
        ),
    ]
    for ax, site in zip(axes, sites, strict=True):
        rows = [r for r in perf["norm"] if r["site"] == site]
        ts = [r["tokens"] for r in rows]
        for key, label, color, style in arms:
            ax.plot(
                ts, [r[key] for r in rows], marker="o", ms=3, ls=style, color=color, label=label
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(SHORT.get(site, site), fontsize=10)
        ax.set_xlabel("tokens")
    axes[0].set_ylabel("ms (median)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"K3.1 RMSNorm latency ({device}); solid = frozen weight (LoRA path)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all(abl, perf, out):
    plt = _pyplot()
    if plt is None:
        return
    if abl:
        plot_consistency(abl, out / "embedding-norm-consistency.png", plt)
        plot_eps(abl, out / "embedding-norm-eps.png", plt)
    if perf:
        plot_perf(perf, out / "embedding-norm-perf.png", plt, (abl or {}).get("device", ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-embedding-norm")
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw PNGs from existing JSON")
    ap.add_argument("--device-name", default=None, help="label for --plot-only figures")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if args.plot_only:
        abl = json.loads((out / "ablation.json").read_text())
        perf = json.loads((out / "perf.json").read_text())
        if args.device_name:
            abl["device"] = args.device_name
        plot_all(abl, perf, out)
        return
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    out.mkdir(parents=True, exist_ok=True)
    abl = perf = None
    if not args.skip_ablation:
        abl = run_ablation(256 if args.quick else args.rows)
        (out / "ablation.json").write_text(json.dumps(abl, indent=1))
    if not args.skip_perf:
        perf = run_perf(args.quick)
        (out / "perf.json").write_text(json.dumps(perf, indent=1))
    plot_all(abl, perf, out)
    write_summary(abl, perf, out / "summary.md")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
