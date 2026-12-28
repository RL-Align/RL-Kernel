# flake8: noqa: E501
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ablation + perf of the Kimi-K3.1 ``AttnRes -> norm -> LM head -> logp`` chain (RFC #924 item 51).

* Ablation (A0..A5c, C0..C2): train (one full packed batch, autograd) vs rollout (slices of
  1/7/64 tokens, no grad), full vocabulary (163840) and hidden size (7168), bf16. Per row and
  tensor: max_abs and bit-mismatch fraction, first divergent token and operator boundary.
* Perf: fused AttnRes+norm kernel vs unfused strict vs native (NeMo eager / NeMo Triton mix +
  torch RMSNorm), T in {1, 64, 4096, 16384}, k in {1, 4, 8}; end-to-end chain time of every row
  configuration; roofline of the fused kernel against HBM.

Writes ``ablation.json``, ``perf.json``, ``summary.md``, ``abl-consistency.png``,
``abl-perf.png`` and ``abl-roofline.png`` into ``--out-dir``. Wrap in ``flock`` on a shared GPU.
Run from the repo root: ``PYTHONPATH=.:benchmarks python benchmarks/benchmark_kimi_k31_abl_attnres_logp.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import torch
from common.roofline import (
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)

from rl_engine.contracts.diagnostics.k31_attnres_logp import ABLATION_ROWS, BOUNDARIES
from rl_engine.ops.norm.attn_res_logp_ablation import make_problem, run_ablation
from rl_engine.ops.norm.attn_res_logp_chain import (
    ChainConfig,
    attn_res_norm_fused,
    attn_res_norm_unfused,
    chain_forward,
    native_rmsnorm,
    nemo_attn_res_eager,
    nemo_attn_res_triton,
)

HIDDEN = 7168
VOCAB = 163840
EPS = 1e-5
ABL_T = 1024
ABL_K = 8
KS_PERF = (1, 4, 8)
TS_PERF = (1, 64, 4096, 16384)
E2E_TS = (1, 64, 1024)
VARIANTS = ("native-eager", "native-triton", "unfused-strict", "fused-strict")
COLORS = {  # Okabe-Ito
    "native-eager": "#0072B2",
    "native-triton": "#CC79A7",
    "unfused-strict": "#E69F00",
    "fused-strict": "#009E73",
}
E2E_CONFIGS = {
    "all strict (A0)": ChainConfig(),
    "attnres nemo-eager (A1)": ChainConfig(attnres="nemo_eager"),
    "attnres nemo-triton (A1t)": ChainConfig(attnres="nemo_triton"),
    "norm native (A2)": ChainConfig(norm="native"),
    "lm_head cuBLAS (A3)": ChainConfig(lm_head="cublas"),
    "logp native (A4)": ChainConfig(logp="native"),
    "fused attn+norm (A5a)": ChainConfig(fuse_attn_norm=True),
    "fused linear_logp (A5b)": ChainConfig(fuse_linear_logp=True),
    "both fused (A5c)": ChainConfig(fuse_attn_norm=True, fuse_linear_logp=True),
    "all native": ChainConfig(attnres="nemo_eager", norm="native", lm_head="cublas", logp="native"),
}
FLOOR = 1e-9


# ------------------------------------------------------------------------------------ perf
def _inputs(T, k, seed=3):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    return dict(
        prefix=rnd(T, HIDDEN).bfloat16(),
        block=rnd(T, k, HIDDEN).bfloat16(),
        nw=1.0 + 0.2 * rnd(HIDDEN),
        pw=rnd(HIDDEN),
        norm_w=(1.0 + 0.2 * rnd(HIDDEN)).bfloat16(),
    )


def _fns(contract):
    return {
        "native-eager": lambda p, b, nw, pw, w: native_rmsnorm(
            nemo_attn_res_eager(p, b, nw, pw, EPS), w, EPS
        ),
        "native-triton": lambda p, b, nw, pw, w: native_rmsnorm(
            nemo_attn_res_triton(p, b, nw, pw, EPS), w, EPS
        ),
        "unfused-strict": lambda p, b, nw, pw, w: attn_res_norm_unfused(
            p, b, nw, pw, w, contract=contract, eps_norm=EPS
        ),
        "fused-strict": lambda p, b, nw, pw, w: attn_res_norm_fused(
            p, b, nw, pw, w, contract=contract, eps_norm=EPS
        ),
    }


def _is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _perf_mix_norm(contract, quick):
    from triton.testing import do_bench

    ks = (1, 8) if quick else KS_PERF
    ts = TS_PERF[:3] if quick else TS_PERF
    kw = dict(warmup=10, rep=40) if quick else dict(warmup=25, rep=100)
    res = {str(k): {v: {} for v in VARIANTS} for k in ks}
    for k in ks:
        for T in ts:
            x = _inputs(T, k)
            for name, fn in _fns(contract).items():
                args = (x["prefix"], x["block"], x["nw"], x["pw"], x["norm_w"])
                try:
                    with torch.no_grad():
                        res[str(k)][name][str(T)] = do_bench(
                            lambda fn=fn, args=args: fn(*args), **kw
                        )
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    res[str(k)][name][str(T)] = None
                torch.cuda.empty_cache()
            print(f"[perf] k={k} T={T}", flush=True)
            del x
            torch.cuda.empty_cache()
    return res


def _perf_fwdbwd(contract, quick):
    """Forward + backward of the unfused vs fused (replayed backward) pair."""
    from triton.testing import do_bench

    out = {}
    for k in (1, 8):
        for T in (64, 4096):
            x = _inputs(T, k)
            dout = torch.randn(T, HIDDEN, device="cuda").bfloat16()
            for name in ("unfused-strict", "fused-strict"):
                fn = _fns(contract)[name]
                leaves = [
                    x[n].detach().clone().requires_grad_(True)
                    for n in ("prefix", "block", "nw", "pw", "norm_w")
                ]

                def step(fn=fn, leaves=leaves, dout=dout):
                    fn(*leaves).backward(dout)

                out.setdefault(f"k{k}_T{T}", {})[name] = do_bench(
                    step, warmup=10, rep=30 if quick else 60
                )
            del x
            torch.cuda.empty_cache()
    return out


def _perf_e2e(prob_full, quick):
    from triton.testing import do_bench

    res = {}
    for name, cfg in E2E_CONFIGS.items():
        res[name] = {}
        for T in E2E_TS:
            prob = {
                **prob_full,
                "prefix": prob_full["prefix"][:T].contiguous(),
                "block": prob_full["block"][:T].contiguous(),
                "targets": prob_full["targets"][:T].contiguous(),
            }

            def run(cfg=cfg, prob=prob):
                with torch.no_grad():
                    return chain_forward(
                        cfg,
                        prob["params"],
                        prob["prefix"],
                        prob["block"],
                        prob["targets"],
                        contract=prob["contract"],
                        eps_norm=EPS,
                    )

            try:
                res[name][str(T)] = do_bench(run, warmup=5, rep=10 if quick else 25)
            except Exception as exc:
                if not _is_oom(exc):
                    raise
                res[name][str(T)] = None
            torch.cuda.empty_cache()
        print(f"[e2e] {name}", flush=True)
    return res


# -------------------------------------------------------------------------------- roofline
def _flops(T, k):
    """6 per element per entry for the mix, + 4 per element for the norm (x*x, add, 2 mul)."""
    return 6.0 * T * (k + 1) * HIDDEN + 4.0 * T * HIDDEN


def _bytes_fused(T, k):
    """Compulsory HBM traffic of the fused kernel: read k+1 bf16 rows, write one, FP32 weights."""
    return T * HIDDEN * 2 * (k + 2) + 3 * HIDDEN * 4


def _bytes_unfused(T, k):
    """Compulsory traffic of mix then norm: ``out`` is written once and read back once."""
    return _bytes_fused(T, k) + 2 * T * HIDDEN * 2


def _roofline_points(mixnorm):
    pts = {}
    for k, by in mixnorm.items():
        for T in ("4096", "16384"):
            for name, nbytes in (
                ("fused-strict", _bytes_fused),
                ("unfused-strict", _bytes_unfused),
            ):
                ms = by[name].get(T)
                if ms is not None:
                    pts[(name, k, T)] = RooflinePoint(
                        f"{name} k={k} T={T}",
                        _flops(int(T), int(k)),
                        nbytes(int(T), int(k)),
                        ms * 1e-3,
                    )
    return pts


# ------------------------------------------------------------------------------------ plots
def _plot_consistency(abl, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = ["out", "x", "logits", "logp", "d_prefix", "d_block", "d_norm_weight"]
    ids = [r.row_id for r in ABLATION_ROWS if r.row_id in abl]
    mat = np.full((len(ids), len(cols)), np.nan)
    txt = [["n/a"] * len(cols) for _ in ids]
    for i, rid in enumerate(ids):
        for j, c in enumerate(cols):
            d = abl[rid]["tensors"].get(c)
            if d is None:
                continue
            m = d["mismatch"]
            mat[i, j] = math.log10(max(m, FLOOR))
            txt[i][j] = "0" if m == 0 else f"{m:.1e}\n|d|={d['max_abs']:.0e}"
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(17, 0.62 * len(ids) + 3), gridspec_kw={"width_ratios": [3.2, 1.7]}
    )
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(mat, cmap=cmap, vmin=math.log10(FLOOR), vmax=0, aspect="auto")
    for i in range(len(ids)):
        for j in range(len(cols)):
            v = mat[i, j]
            ax.text(
                j, i, txt[i][j], ha="center", va="center", fontsize=7,
                color="white" if (not np.isnan(v) and v > -4.5) else "black",
            )  # fmt: skip
    ax.set_xticks(range(len(cols)), cols, rotation=25, ha="right")
    ax.set_yticks(range(len(ids)), [f"{r} {abl[r]['label'][:46]}" for r in ids], fontsize=8)
    ax.set_title("Train (full batch, grad) vs rollout (slices 1/7/64): bit-mismatch fraction")
    fig.colorbar(im, ax=ax, label="log10 mismatch fraction (0 = bitwise equal)")
    ax2.axis("off")
    rows = []
    for rid in ids:
        r = abl[rid]
        ft = r.get("first_divergent_token", {})
        tok = ft.get(r["first_divergent_boundary"]) if r["first_divergent_boundary"] else None
        rows.append(
            [
                rid,
                r["expect"],
                "bitwise" if r["bitwise"] else "DRIFT",
                r["first_divergent_boundary"] or "-",
                "-" if tok is None else str(tok),
                "ok" if r["passed"] else "FAIL",
            ]
        )
    tbl = ax2.table(
        cellText=rows,
        colLabels=["row", "expect", "result", "first boundary", "first token", "check"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    ax2.set_title("First divergence")
    fig.suptitle(
        f"Kimi-K3.1 AttnRes/norm/LM-head/logp ablation (T={ABL_T}, k={ABL_K}, H={HIDDEN}, V={VOCAB})"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_perf(mixnorm, fwdbwd, e2e, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = list(mixnorm)
    fig, axes = plt.subplots(2, max(len(ks), 2), figsize=(5.2 * max(len(ks), 2), 9), squeeze=False)
    for ax, k in zip(axes[0], ks, strict=True):
        for v in VARIANTS:
            ts = [t for t, ms in mixnorm[k][v].items() if ms is not None]
            ax.plot(
                [int(t) for t in ts], [mixnorm[k][v][t] for t in ts], "o-", color=COLORS[v], label=v
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("tokens T")
        ax.set_ylabel("forward ms (no_grad)")
        ax.set_title(f"AttnRes mix + norm, k={k}, H={HIDDEN}, bf16")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax = axes[1][0]
    names = list(e2e)
    w = 0.8 / len(E2E_TS)
    for i, T in enumerate(E2E_TS):
        vals = [e2e[n][str(T)] or np.nan for n in names]
        ax.bar(np.arange(len(names)) + i * w, vals, w, label=f"T={T}")
    ax.set_xticks(np.arange(len(names)) + w, names, rotation=40, ha="right", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("chain forward ms (no_grad)")
    ax.set_title(f"End-to-end chain (mix, norm, LM head V={VOCAB}, logp)")
    ax.legend(fontsize=8)
    ax = axes[1][1]
    keys = list(fwdbwd)
    for i, v in enumerate(("unfused-strict", "fused-strict")):
        ax.bar(
            np.arange(len(keys)) + i * 0.4,
            [fwdbwd[kk][v] for kk in keys],
            0.4,
            color=COLORS[v],
            label=v,
        )
    ax.set_xticks(np.arange(len(keys)) + 0.2, keys, fontsize=8)
    ax.set_ylabel("fwd+bwd ms")
    ax.set_title("Training step of the pair (fused backward replays the unfused pair)")
    ax.legend(fontsize=8)
    for ax in axes[1][2:]:
        ax.axis("off")
    for ax in axes[0][len(ks) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------------- summary
def _summary(device, abl, mixnorm, fwdbwd, e2e, roof_lines, bw):
    L = [
        "# Kimi-K3.1 AttnRes / norm / LM-head / logp ablation (RFC #924 item 51)",
        "",
        f"Device: {device}; H = {HIDDEN}, V = {VOCAB}, bf16 activations and LM head, FP32 mix weights, "
        f"eps = {EPS}. Ablation: T = {ABL_T} tokens, k = {ABL_K} block entries, rollout slices 1/7/64.",
        "",
    ]
    if abl:
        L += [
            "## A/C matrix",
            "",
            "Each cell is `max_abs / mismatch fraction` (0 / 0 = bitwise equal). Gradient columns compare "
            "the train and the rollout configuration, both differentiated on the full batch.",
            "",
        ]
        cols = ["out", "x", "logits", "logp", "d_prefix", "d_block", "d_norm_weight"]
        L += [
            "| row | expect | bitwise | first boundary | first token | " + " | ".join(cols) + " |"
        ]
        L += ["|" + "---|" * (5 + len(cols))]
        for r in ABLATION_ROWS:
            a = abl.get(r.row_id)
            if a is None:
                continue
            ft = a.get("first_divergent_token", {})
            tok = ft.get(a["first_divergent_boundary"]) if a["first_divergent_boundary"] else None
            cells = []
            for c in cols:
                d = a["tensors"].get(c)
                cells.append("-" if d is None else f"{d['max_abs']:.2e} / {d['mismatch']:.2e}")
            L.append(
                f"| {r.row_id} {a['label']} | {a['expect']} | {a['bitwise']} | "
                f"{a['first_divergent_boundary'] or '-'} | {'-' if tok is None else tok} | "
                + " | ".join(cells)
                + " |"
            )
        L.append("")
        L += ["Per-boundary first divergent token of the drift rows:", ""]
        for r in ABLATION_ROWS:
            a = abl.get(r.row_id)
            if a and a.get("first_divergent_token"):
                L.append(f"- {r.row_id}: {a['first_divergent_token']}")
        L.append("")
    if mixnorm:
        L += ["## Fused AttnRes + norm vs unfused vs native (forward, no_grad, ms)", ""]
        L += [
            "| k | T | "
            + " | ".join(VARIANTS)
            + " | fused speedup vs unfused | vs native-eager | fused GB/s |"
        ]
        L += ["|" + "---|" * (5 + len(VARIANTS))]
        for k, by in mixnorm.items():
            for T in by["fused-strict"]:
                cells = [by[v].get(T) for v in VARIANTS]
                f, u, n = by["fused-strict"][T], by["unfused-strict"][T], by["native-eager"][T]
                L.append(
                    f"| {k} | {T} | "
                    + " | ".join("OOM" if c is None else f"{c:.4f}" for c in cells)
                    + f" | {'-' if f is None or u is None else f'{u / f:.2f}x'}"
                    f" | {'-' if f is None or n is None else f'{n / f:.2f}x'}"
                    f" | {'-' if f is None else f'{_bytes_fused(int(T), int(k)) / f / 1e6:.0f}'} |"
                )
        L.append("")
    if fwdbwd:
        L += [
            "## Forward + backward of the pair (ms)",
            "",
            "| shape | unfused-strict | fused-strict |",
            "|---|---|---|",
        ]
        for kk, d in fwdbwd.items():
            L.append(f"| {kk} | {d['unfused-strict']:.4f} | {d['fused-strict']:.4f} |")
        L.append("")
    if e2e:
        L += [
            "## End-to-end chain forward (ms, no_grad)",
            "",
            "| config | " + " | ".join(f"T={t}" for t in E2E_TS) + " |",
        ]
        L += ["|" + "---|" * (1 + len(E2E_TS))]
        for n, d in e2e.items():
            L.append(
                f"| {n} | "
                + " | ".join("OOM" if d[str(t)] is None else f"{d[str(t)]:.3f}" for t in E2E_TS)
                + " |"
            )
        L.append("")
    return L + roof_lines


def main() -> None:
    global ABL_T, VOCAB, E2E_TS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-abl-attnres-logp")
    ap.add_argument("--quick", action="store_true", help="smaller shapes and fewer repeats")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--vocab", type=int, default=VOCAB)
    args = ap.parse_args()
    VOCAB = args.vocab
    if args.quick:
        ABL_T = 256
        E2E_TS = (1, 64, ABL_T)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name()
    abl = mixnorm = fwdbwd = e2e = None
    roof_lines: list[str] = []
    bw = None
    prob = make_problem(ABL_T, ABL_K, HIDDEN, VOCAB, eps=EPS, seed=0)
    if not args.skip_ablation:
        abl = run_ablation(prob, log=lambda m: print("[abl]", m, flush=True))
        (out_dir / "ablation.json").write_text(
            json.dumps(
                {
                    "device": device,
                    "tokens": ABL_T,
                    "k": ABL_K,
                    "hidden": HIDDEN,
                    "vocab": VOCAB,
                    "boundaries": list(BOUNDARIES),
                    "rows": abl,
                },
                indent=2,
            )
        )
        _plot_consistency(abl, out_dir / "abl-consistency.png")
    if not args.skip_perf:
        contract = prob["contract"]
        mixnorm = _perf_mix_norm(contract, args.quick)
        fwdbwd = _perf_fwdbwd(contract, args.quick)
        e2e = _perf_e2e(prob, args.quick)
        roofs, bw = device_roofs(), measured_copy_bandwidth()
        (out_dir / "perf.json").write_text(
            json.dumps(
                {
                    "device": device,
                    "hidden": HIDDEN,
                    "vocab": VOCAB,
                    "measured_copy_bw_Bps": bw,
                    "mix_norm_fwd_ms": mixnorm,
                    "mix_norm_fwdbwd_ms": fwdbwd,
                    "e2e_chain_fwd_ms": e2e,
                },
                indent=2,
            )
        )
        _plot_perf(mixnorm, fwdbwd, e2e, out_dir / "abl-perf.png")
        pts = _roofline_points(mixnorm)
        plot_roofline(
            list(pts.values()),
            out_dir / "abl-roofline.png",
            roofs=roofs,
            measured_bw=bw,
            title=f"Fused vs unfused AttnRes mix + RMSNorm forward (H={HIDDEN}, bf16), {device}",
        )
        rows = roofline_rows(list(pts.values()), roofs, bw)
        roof_lines = [
            "## Roofline (forward, memory-bound)",
            "",
            f"Roof: measured device copy bandwidth {bw / 1e12:.2f} TB/s (datasheet "
            f"{roofs.hbm_bytes_per_s / 1e12:.2f} TB/s). FLOPs: 6*T*(k+1)*H (mix) + 4*T*H (norm). "
            "Compulsory HBM bytes: fused = (k+2)*T*H*2 + 12*H (read k+1 rows, write the normed row); "
            "unfused = fused + 2*T*H*2 (`out` written and read back).",
            "",
            *roofline_markdown(rows),
            "",
        ]
    lines = _summary(device, abl, mixnorm, fwdbwd, e2e, roof_lines, bw)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
