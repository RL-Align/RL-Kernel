# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 embedding / RMSNorm: train/rollout consistency, ablations and performance.

RFC #924 work item 08 (``embedding_norm_contract``).

RMSNorm arms, all fed the same BF16 activations for each K3.1 norm width:

* ``native_train``: NeMo AutoModel ``KimiRMSNorm`` eager formula, ``w * bf16(x * rstd)``.
* ``native_rollout``: SGLang ``RMSNorm`` default order, one FP32 epilogue ``bf16(x * rstd * w)``.
  ``sgl_kernel.rmsnorm`` when importable, else the same order in PyTorch (``emulated``).
* ``row_tree``: the existing ``_C.rmsnorm_forward`` kernel (``rmsnorm-row-tree-v1``), the
  stand-in the item 27/28 chains use today.
* ``k31_fp32e`` / ``k31_rtw``: the ``k31-rmsnorm-v1`` kernel in either cast order.

Part A: trainer vs rollout mismatch, decode vs prefill, accuracy vs FP64, kernel vs bit-exact
golden, the MLA eps sweep and ablation rows A1-A5. Part B: latency of forward and forward + dx
(the LoRA path) and forward + dx + dW, effective bandwidth against a measured device copy, and the
embedding gather and weight gradient on a Zipf token distribution. Part C: JSON, summary.md and
PNGs. ``--plot-only`` redraws the PNGs from the JSON without a GPU.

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
VOCAB, HIDDEN, PAD = 163840, 7168, 163839
EPS_SWEEP_RMS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0)
STRICT_ARMS = ("row_tree", "k31_fp32e", "k31_rtw")
LABELS = {
    "native_train": "native trainer (NeMo order)",
    "native_rollout": "native rollout (SGLang order)",
    "row_tree": "row-tree kernel (chain stand-in)",
    "k31_fp32e": "k31 fp32_epilogue",
    "k31_rtw": "k31 round_then_weight",
}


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


def strict(arm, *, golden=False):
    impl, order = {
        "row_tree": ("cuda", "fp32_epilogue"),
        "k31_fp32e": ("k31", "fp32_epilogue"),
        "k31_rtw": ("k31", "round_then_weight"),
    }[arm]
    if golden:
        impl = "k31_golden"

    def run(x, w, eps):
        c = RMSNormContract(hidden=x.shape[-1], eps=eps, cast_order=order)
        return contract_rms_norm(x, w, contract=c, impl=impl)

    return run


ARMS = {
    "native_train": native_train,
    "native_rollout": native_rollout,
    **{a: strict(a) for a in STRICT_ARMS},
}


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
        "max_ulp": int(d.max()) if d.numel() else 0,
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


_L2_FLUSH = None


def _flush_l2():
    """Overwrite a buffer twice the L2 size so timed inputs start cold in HBM."""
    global _L2_FLUSH
    if _L2_FLUSH is None:
        l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or (128 << 20)
        _L2_FLUSH = torch.empty(2 * l2 // 4, dtype=torch.int32, device=DEV)
    _L2_FLUSH.zero_()


def bench_ms(fn, iters=50, warmup=10, flush=True):
    """Median CUDA-event time of ``fn``; by default each iteration starts with a cold L2."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        if flush:
            _flush_l2()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def copy_bandwidth_gbs(nbytes=1 << 30):
    """Measured device-to-device copy bandwidth (read + write bytes per second), GB/s."""
    src = torch.empty(nbytes // 2, dtype=torch.bfloat16, device=DEV)
    dst = torch.empty_like(src)
    ms = bench_ms(lambda: dst.copy_(src), iters=20, warmup=5, flush=False)
    return 2 * nbytes / (ms * 1e-3) / 1e9


def zipf_ids(n, vocab, seed, s=1.1):
    """Token ids with a Zipf rank distribution (a few ids occur hundreds of times)."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    ranks = torch.arange(1, vocab + 1, device=DEV, dtype=torch.float64)
    probs = ranks.pow(-s)
    ids = torch.multinomial(probs / probs.sum(), n, replacement=True, generator=gen)
    perm = torch.randperm(vocab, device=DEV, generator=gen)  # spread hot ids over the table
    return perm[ids]


# --------------------------------------------------------------------------- part A


def run_ablation(rows):
    out = {
        "rollout_impl": ROLLOUT_LABEL,
        "rows": rows,
        "device": torch.cuda.get_device_name(),
        "sites": {},
    }
    for site, (hidden, eps, cfg_eps) in SITES.items():
        x, w = make_inputs(rows, hidden, seed=hidden)
        outs = {name: fn(x, w, eps) for name, fn in ARMS.items()}
        r = ref64(x, w, eps)
        entry = {
            "hidden": hidden,
            "eps": eps,
            "native_train_vs_native_rollout": diff_stats(
                outs["native_train"], outs["native_rollout"]
            ),
            "batch_invariance": {
                name: decode_vs_prefill(fn, x, w, eps)
                for name, fn in ARMS.items()
                if name != "native_rollout" or SGL_RMSNORM is None
            },
            "accuracy_vs_fp64": {name: diff_stats(o, r) for name, o in outs.items()},
            "strict_train_vs_rollout": {
                a: diff_stats(outs[a], ARMS[a](x, w, eps)) for a in STRICT_ARMS
            },
            "k31_equals_golden": {
                a: bool(torch.equal(outs[a], strict(a, golden=True)(x, w, eps)))
                for a in ("k31_fp32e", "k31_rtw")
            },
            "ablations": {
                "A1_cast_order": diff_stats(outs["k31_fp32e"], outs["k31_rtw"]),
                "A2_torch_mean_statistic": diff_stats(outs["k31_fp32e"], outs["native_rollout"]),
                "A4_profile_mismatch": diff_stats(outs["k31_fp32e"], outs["row_tree"]),
            },
        }
        if cfg_eps != eps:
            # eps only matters when mean(x^2) is comparable to it, so sweep the input RMS.
            x_rms = x.float().square().mean(-1, keepdim=True).sqrt()
            k31 = strict("k31_fp32e")
            sweep = []
            for target in EPS_SWEEP_RMS:
                xs = (x.float() / x_rms * target).to(torch.bfloat16)
                sweep.append(
                    {"input_rms": target, "diff": diff_stats(k31(xs, w, eps), k31(xs, w, cfg_eps))}
                )
            entry["eps_mismatch"] = {"eps_reference": eps, "eps_config": cfg_eps, "sweep": sweep}
            entry["ablations"]["A3_mla_eps_rms0.03"] = sweep[EPS_SWEEP_RMS.index(3e-2)]["diff"]
        out["sites"][site] = entry
    out["A5_embedding_pad_row"] = _pad_row_ablation()
    return out


def _pad_row_ablation():
    vocab, hidden = 4096, 256
    gen = torch.Generator(device=DEV).manual_seed(5)
    w = (torch.randn(vocab, hidden, device=DEV, generator=gen) * 0.02).to(torch.bfloat16)
    ids = torch.randint(0, vocab, (2048,), device=DEV, generator=gen)
    ids[::5] = vocab - 1  # right padding
    dy = torch.randn(2048, hidden, device=DEV, generator=gen).to(torch.bfloat16)
    grads = []
    for pad in (vocab - 1, None):
        c = EmbeddingContract(vocab_size=vocab, hidden=hidden, padding_idx=pad)
        wr = w.clone().requires_grad_()
        (g,) = torch.autograd.grad(contract_embedding(ids, wr, contract=c), wr, dy)
        grads.append(g)
    differing = (grads[0] != grads[1]).any(-1)
    return {"rows_differing": int(differing.sum()), "pad_row_differs": bool(differing[-1])}


# --------------------------------------------------------------------------- part B


def run_perf(quick):
    tokens = (1, 64, 1024) if quick else (1, 16, 128, 1024, 4096, 16384)
    perf = {"copy_gbs": copy_bandwidth_gbs(), "norm": [], "embedding": []}
    for site, (hidden, eps, _) in SITES.items():
        for t in tokens:
            x, w = make_inputs(t, hidden, seed=t)
            dy = torch.randn_like(x)
            row = {"site": site, "hidden": hidden, "tokens": t}
            # Kernel floor: the extension call alone (no contract checks, no autograd).
            from rl_engine.backends.extension import _C

            row["k31_kernel_only_fwd_ms"] = bench_ms(
                lambda x=x, w=w, e=eps: _C.k31_rmsnorm_forward(x, w, e, False)
            )
            for name, fn in ARMS.items():
                row[f"{name}_fwd_ms"] = bench_ms(lambda fn=fn, x=x, w=w, e=eps: fn(x, w, e))
                if name == "native_rollout":
                    continue  # rollout arm: forward only
                xg = x.clone().requires_grad_()
                row[f"{name}_fwd_dx_ms"] = bench_ms(
                    lambda fn=fn, xg=xg, w=w, dy=dy, e=eps: torch.autograd.grad(
                        fn(xg, w, e), xg, dy
                    )
                )
                if name in ("native_train", "k31_fp32e"):
                    wg = w.clone().requires_grad_()
                    row[f"{name}_fwd_bwd_ms"] = bench_ms(
                        lambda fn=fn, xg=xg, wg=wg, dy=dy, e=eps: torch.autograd.grad(
                            fn(xg, wg, e), (xg, wg), dy
                        )
                    )
            # Ideal HBM traffic of the forward: read x and write y once (weights and rstd are
            # negligible). forward + dx is not rated: whether dx re-reads x from HBM or L2
            # depends on the size, so a fixed byte count would over- or under-state it.
            nbytes = 4 * t * hidden
            for name in ("row_tree", "k31_fp32e", "k31_rtw"):
                gbs = nbytes / (row[f"{name}_fwd_ms"] * 1e-3) / 1e9
                row[f"{name}_fwd_pct_copy"] = 100.0 * gbs / perf["copy_gbs"]
            perf["norm"].append(row)
    perf["embedding"] = _embedding_perf(tokens)
    return perf


def _embedding_perf(tokens):
    c = EmbeddingContract(vocab_size=VOCAB, hidden=HIDDEN, padding_idx=PAD)
    gen = torch.Generator(device=DEV).manual_seed(0)
    table = (torch.randn(VOCAB, HIDDEN, device=DEV, generator=gen) * 0.02).to(torch.bfloat16)
    sm90 = torch.cuda.get_device_capability()[0] == 9
    rows = []
    for t in tokens:
        ids = zipf_ids(t, VOCAB, seed=t)
        uniq, counts = torch.unique(ids, return_counts=True)
        row = {"tokens": t, "unique_ids": int(uniq.numel()), "max_count": int(counts.max())}
        row["torch_gather_ms"] = bench_ms(
            lambda ids=ids: contract_embedding(ids, table, contract=c, check_ids=False)
        )
        if sm90:
            row["sm90_gather_ms"] = bench_ms(
                lambda ids=ids: contract_embedding(
                    ids, table, contract=c, impl="sm90", check_ids=False
                )
            )
        dy = torch.randn(t, HIDDEN, device=DEV, generator=gen).to(torch.bfloat16)
        wg = table.clone().requires_grad_()

        def dw(impl, ids=ids, dy=dy, wg=wg):
            out = contract_embedding(ids, wg, contract=c, check_ids=False, dw_impl=impl)
            return torch.autograd.grad(out, wg, dy)[0]

        row["fold_dw_ms"] = bench_ms(lambda: dw("fold"), iters=10, warmup=2)
        # Reference reducer: padded [unique, max_count, H] FP32 + an FP32 [vocab, H] table.
        ref_gb = (row["unique_ids"] * row["max_count"] * HIDDEN + VOCAB * HIDDEN) * 4 / 1e9
        row["reference_dw_est_gb"] = ref_gb
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        if ref_gb < 0.5 * free_gb:
            row["reference_dw_ms"] = bench_ms(lambda: dw("reference"), iters=5, warmup=1)
            row["fold_equals_reference"] = bool(torch.equal(dw("fold"), dw("reference")))
        del wg
        torch.cuda.empty_cache()
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- part C


def _fmt(s):
    return f"{s['elem_pct']:.2f}% / {s['row_pct']:.2f}% / {s['max_ulp']}"


def write_summary(abl, perf, path):
    dev = (abl or {}).get("device") or torch.cuda.get_device_name()
    lines = [
        f"### Kimi-K3.1 embedding / RMSNorm ({dev})",
        "",
        f"Checkpoint `{K31_CHECKPOINT}`. Rollout arm: `{abl['rollout_impl'] if abl else '-'}`.",
        "Cells are `element mismatch / row mismatch / max ulp` (BF16).",
        "",
    ]
    if abl:
        sites = abl["sites"]
        lines += [
            "Trainer vs rollout on the same inputs (strict arms: two independent calls):",
            "",
            "| site | native trainer vs rollout | "
            + " | ".join(LABELS[a] for a in STRICT_ARMS)
            + " | k31 == bit-exact golden |",
            "|---|---|" + "---|" * len(STRICT_ARMS) + "---|",
        ]
        for site, e in sites.items():
            cells = " | ".join(_fmt(e["strict_train_vs_rollout"][a]) for a in STRICT_ARMS)
            eq = "yes" if all(e["k31_equals_golden"].values()) else "NO"
            lines.append(
                f"| {site} | {_fmt(e['native_train_vs_native_rollout'])} | {cells} | {eq} |"
            )
        names = list(next(iter(sites.values()))["batch_invariance"])
        lines += [
            "",
            "Decode (one row at a time) vs prefill (all rows), same tokens:",
            "",
            "| site | " + " | ".join(LABELS[n] for n in names) + " |",
            "|---|" + "---|" * len(names),
        ]
        for site, e in sites.items():
            cells = " | ".join(_fmt(e["batch_invariance"][n]) for n in names)
            lines.append(f"| {site} | {cells} |")
        names = list(ARMS)
        lines += [
            "",
            "Accuracy against the correctly rounded FP64 result:",
            "",
            "| site | " + " | ".join(LABELS[n] for n in names) + " |",
            "|---|" + "---|" * len(names),
        ]
        for site, e in sites.items():
            cells = " | ".join(_fmt(e["accuracy_vs_fp64"][n]) for n in names)
            lines.append(f"| {site} | {cells} |")
        lines += [
            "",
            "Ablations (one factor changed between trainer and rollout; strict k31 fp32_epilogue "
            "otherwise):",
            "",
            "| row | factor | " + " | ".join(SHORT.get(s, s) for s in sites) + " |",
            "|---|---|" + "---|" * len(sites),
        ]
        factors = {
            "A1_cast_order": "rollout uses round_then_weight",
            "A2_torch_mean_statistic": "rollout uses the torch.mean statistic (same cast order)",
            "A3_mla_eps_rms0.03": "MLA norm eps 1e-5 instead of 1e-6 (input RMS 0.03)",
            "A4_profile_mismatch": "rollout uses the row-tree kernel",
        }
        for key, text in factors.items():
            cells = " | ".join(
                _fmt(e["ablations"][key]) if key in e["ablations"] else "n/a"
                for e in sites.values()
            )
            lines.append(f"| {key.split('_')[0]} | {text} | {cells} |")
        a5 = abl["A5_embedding_pad_row"]
        lines.append(
            f"| A5 | embedding dW without padding_idx | {a5['rows_differing']} dW row(s) differ "
            f"(pad row: {a5['pad_row_differs']}) |" + " |" * (len(sites) - 1)
        )
        eps_rows = [(s, e["eps_mismatch"]) for s, e in sites.items() if "eps_mismatch" in e]
        if eps_rows:
            lines += [
                "",
                "MLA norm eps 1e-6 (reference) vs `rms_norm_eps` 1e-5, by input RMS:",
                "",
                "| site | " + " | ".join(f"rms {r:g}" for r in EPS_SWEEP_RMS) + " |",
                "|---|" + "---|" * len(EPS_SWEEP_RMS),
            ]
            for s, m in eps_rows:
                lines.append(f"| {s} | " + " | ".join(_fmt(p["diff"]) for p in m["sweep"]) + " |")
    if perf:
        lines += [
            "",
            f"Measured device copy bandwidth: {perf['copy_gbs']:.0f} GB/s.",
            "",
            "RMSNorm GPU time (ms, median of CUDA events, cold L2 before every iteration; host "
            "overhead overlaps the flush and is not included). `fwd+dx`: frozen "
            "weight (the LoRA RL path); `+dW`: adds the deterministic FP32 dW row fold. "
            "`kernel only`: the extension call without contract checks or autograd. `% copy`: "
            "forward read-x + write-y bytes per second as a share of the measured copy.",
            "",
        ]
        cols = [
            ("native_train_fwd_dx_ms", "native fwd+dx"),
            ("row_tree_fwd_dx_ms", "row-tree fwd+dx"),
            ("k31_fp32e_fwd_dx_ms", "k31 fp32e fwd+dx"),
            ("k31_rtw_fwd_dx_ms", "k31 rtw fwd+dx"),
            ("row_tree_fwd_ms", "row-tree fwd"),
            ("k31_fp32e_fwd_ms", "k31 fp32e fwd"),
            ("k31_kernel_only_fwd_ms", "k31 kernel only fwd"),
            ("row_tree_fwd_pct_copy", "row-tree fwd % copy"),
            ("k31_fp32e_fwd_pct_copy", "k31 fwd % copy"),
            ("native_train_fwd_bwd_ms", "native +dW"),
            ("k31_fp32e_fwd_bwd_ms", "k31 +dW"),
        ]
        lines += [
            "| site | T | " + " | ".join(c[1] for c in cols) + " |",
            "|---|---|" + "---|" * len(cols),
        ]
        for r in perf["norm"]:
            cells = " | ".join(
                (f"{r[k]:.1f}%" if k.endswith("pct_copy") else f"{r[k]:.4f}") if k in r else "-"
                for k, _ in cols
            )
            lines.append(f"| {SHORT.get(r['site'], r['site'])} | {r['tokens']} | {cells} |")
        lines += [
            "",
            "Embedding, Zipf(1.1) token ids (ms, median; reference dW skipped when its padded "
            "FP32 buffer would not fit):",
            "",
            "| T | unique ids | max count | gather (torch) | gather (sm90) | dW fold "
            "| dW reference | reference buffer | fold == reference |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in perf["embedding"]:

            def f(key, r=r):
                return f"{r[key]:.3f}" if key in r else "-"

            eq = r.get("fold_equals_reference")
            lines.append(
                f"| {r['tokens']} | {r['unique_ids']} | {r['max_count']} | "
                f"{f('torch_gather_ms')} | {f('sm90_gather_ms')} | {f('fold_dw_ms')} | "
                f"{f('reference_dw_ms')} | "
                f"{r['reference_dw_est_gb']:.1f} GB | {'-' if eq is None else eq} |"
            )
    Path(path).write_text("\n".join(lines) + "\n")


SHORT = {
    "hidden (input/post_attention/final)": "hidden 7168",
    "q_a_layernorm": "q_a 1536",
    "kv_a_layernorm": "kv_a 512",
    "routed_expert_norm": "routed_expert 3584",
}
COLORS = {
    "native_train": "#d1495b",
    "native_rollout": "#8d96a3",
    "row_tree": "#66a182",
    "k31_fp32e": "#00798c",
    "k31_rtw": "#edae49",
}


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def _bars(ax, groups, arms, ymax, digits):
    width = 0.8 / len(arms)
    for i, (label, color, get) in enumerate(arms):
        xs = [j + (i - (len(arms) - 1) / 2) * width for j in range(len(groups))]
        stats = [get(g) for g in groups]
        vals = [s["row_pct"] for s in stats]
        ax.bar(xs, vals, width, label=label, color=color)
        for x, v, s in zip(xs, vals, stats, strict=True):
            text = "0" if s["max_ulp"] == 0 else f"{v:.{digits}f}%\n{s['max_ulp']} ulp"
            ax.text(x, v + ymax * 0.012, text, ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(groups)), [SHORT.get(g, g) for g in groups], fontsize=8)
    ax.set_ylim(0, ymax)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)


def plot_consistency(abl, path, plt):
    sites = list(abl["sites"])
    e = abl["sites"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
    arms1 = [
        (
            "native trainer vs native rollout",
            COLORS["native_train"],
            lambda s: e[s]["native_train_vs_native_rollout"],
        )
    ] + [
        (LABELS[a], COLORS[a], lambda s, a=a: e[s]["strict_train_vs_rollout"][a])
        for a in STRICT_ARMS
    ]
    _bars(a1, sites, arms1, 118.0, 1)
    a1.set_ylabel("rows with any differing element (%)")
    a1.set_title("Trainer vs rollout, same inputs", fontsize=10)
    names = list(e[sites[0]]["batch_invariance"])
    arms2 = [
        (LABELS[n], COLORS[n], lambda s, n=n: e[s]["batch_invariance"][n])
        for n in names
        if n != "native_rollout"
    ]
    _bars(a2, sites, arms2, 0.3, 2)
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
    for (site, m), color in zip(rows, ("#d1495b", "#00798c"), strict=False):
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
    fig, axes = plt.subplots(2, len(sites), figsize=(4 * len(sites), 7.2), sharex=True)
    lat = [
        ("native_train_fwd_dx_ms", "native trainer", "native_train", "-"),
        ("row_tree_fwd_dx_ms", "row-tree kernel", "row_tree", "-"),
        ("k31_fp32e_fwd_dx_ms", "k31 fp32e", "k31_fp32e", "-"),
        ("k31_rtw_fwd_dx_ms", "k31 rtw", "k31_rtw", "--"),
        ("k31_fp32e_fwd_bwd_ms", "k31 fp32e +dW", "k31_fp32e", ":"),
    ]
    bw = [
        ("row_tree_fwd_pct_copy", "row-tree fwd", "row_tree", "-"),
        ("k31_fp32e_fwd_pct_copy", "k31 fwd", "k31_fp32e", "-"),
        ("k31_rtw_fwd_pct_copy", "k31 rtw fwd", "k31_rtw", "--"),
    ]
    for col, site in enumerate(sites):
        rows = [r for r in perf["norm"] if r["site"] == site]
        ts = [r["tokens"] for r in rows]
        for ax, series, log in ((axes[0][col], lat, True), (axes[1][col], bw, False)):
            for key, label, color, style in series:
                if key in rows[0]:
                    ax.plot(
                        ts,
                        [r[key] for r in rows],
                        marker="o",
                        ms=3,
                        ls=style,
                        color=COLORS[color],
                        label=label,
                    )
            ax.set_xscale("log")
            if log:
                ax.set_yscale("log")
        axes[0][col].set_title(SHORT.get(site, site), fontsize=10)
        axes[1][col].set_xlabel("tokens")
        axes[1][col].set_ylim(0, 105)
    axes[0][0].set_ylabel("fwd + dx latency, ms (median)")
    axes[1][0].set_ylabel("forward, % of measured copy bandwidth")
    axes[0][0].legend(fontsize=7)
    axes[1][0].legend(fontsize=7)
    fig.suptitle(
        f"K3.1 RMSNorm performance ({device}); copy = {perf['copy_gbs']:.0f} GB/s", fontsize=11
    )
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
    ap.add_argument(
        "--plot-only", action="store_true", help="redraw PNGs and summary.md from existing JSON"
    )
    ap.add_argument("--device-name", default=None, help="label for --plot-only figures")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if args.plot_only:
        abl = json.loads((out / "ablation.json").read_text())
        perf = json.loads((out / "perf.json").read_text())
        if args.device_name:
            abl["device"] = args.device_name
        plot_all(abl, perf, out)
        write_summary(abl, perf, out / "summary.md")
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
