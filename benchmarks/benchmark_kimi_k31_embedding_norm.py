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

ULP_BINS = 8  # 0, 1, ..., 6, >= 7
GRAD_ARMS = ("native_train", "row_tree", "k31_fp32e", "k31_rtw")


def ulp_distance(a, b):
    return (_ordered(a) - _ordered(b)).abs()


def ulp_hist(a, b):
    d = ulp_distance(a, b).clamp(max=ULP_BINS - 1).flatten()
    return torch.bincount(d, minlength=ULP_BINS).tolist()


def row_max_ulp(a, b):
    """Histogram of the per-row max ulp distance (rows with max 0, 1, ..., >= ULP_BINS - 1)."""
    per_row = ulp_distance(a, b).view(-1, a.shape[-1]).amax(-1).clamp(max=ULP_BINS - 1)
    return torch.bincount(per_row, minlength=ULP_BINS).tolist()


def fwd_bwd(fn, x, w, dy, eps):
    xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
    y = fn(xg, wg, eps)
    dx, dw = torch.autograd.grad(y, (xg, wg), dy)
    return y.detach(), dx, dw


def ref64_fwd_bwd(x, w, dy, eps):
    xg, wg = x.double().requires_grad_(), w.double().requires_grad_()
    y = xg * torch.rsqrt(xg.square().mean(-1, keepdim=True) + eps) * wg
    dx, dw = torch.autograd.grad(y, (xg, wg), dy.double())
    return y.detach(), dx, dw


def rel_l2(a, ref):
    return float((a.double() - ref).norm() / ref.norm().clamp_min(1e-300))


def dx_decode_vs_prefill(fn, x, w, dy, eps, rows=512):
    """dx of rows run one at a time vs the same rows inside the full batch."""
    rows = min(rows, x.shape[0])
    _, full, _ = fwd_bwd(fn, x, w, dy, eps)
    single = torch.cat([fwd_bwd(fn, x[i : i + 1], w, dy[i : i + 1], eps)[1] for i in range(rows)])
    return diff_stats(full[:rows], single)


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
        # ULP distance distributions and per-row maxima (trainer vs rollout).
        entry["ulp_hist"] = {
            "native": ulp_hist(outs["native_train"], outs["native_rollout"]),
            **{a: ulp_hist(outs[a], ARMS[a](x, w, eps)) for a in STRICT_ARMS},
        }
        entry["row_max_ulp"] = {
            "native": row_max_ulp(outs["native_train"], outs["native_rollout"]),
            "k31_fp32e": row_max_ulp(outs["k31_fp32e"], ARMS["k31_fp32e"](x, w, eps)),
        }
        # Backward: dx batch invariance and relative L2 error of y / dx / dW against FP64.
        gen = torch.Generator(device=DEV).manual_seed(hidden + 1)
        dy = torch.randn(rows, hidden, device=DEV, generator=gen).to(torch.bfloat16)
        entry["dx_batch_invariance"] = {
            a: dx_decode_vs_prefill(ARMS[a], x, w, dy, eps) for a in GRAD_ARMS
        }
        y64, dx64, dw64 = ref64_fwd_bwd(x, w, dy, eps)
        entry["rel_l2_vs_fp64"] = {}
        for a in GRAD_ARMS:
            y, dx, dw = fwd_bwd(ARMS[a], x, w, dy, eps)
            entry["rel_l2_vs_fp64"][a] = {
                "y": rel_l2(y, y64),
                "dx": rel_l2(dx, dx64),
                "dw": rel_l2(dw, dw64),
            }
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
        if "rel_l2_vs_fp64" in next(iter(sites.values())):
            lines += [
                "",
                "Relative L2 error vs FP64 autograd (out / dx / dW), and dx decode vs prefill:",
                "",
                "| site | " + " | ".join(LABELS[a] for a in GRAD_ARMS) + " |",
                "|---|" + "---|" * len(GRAD_ARMS),
            ]
            for site, e in sites.items():
                cells = " | ".join(
                    f"{e['rel_l2_vs_fp64'][a]['y']:.2e} / {e['rel_l2_vs_fp64'][a]['dx']:.2e} / "
                    f"{e['rel_l2_vs_fp64'][a]['dw']:.2e}; dx {_fmt(e['dx_batch_invariance'][a])}"
                    for a in GRAD_ARMS
                )
                lines.append(f"| {site} | {cells} |")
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
        pts = roofline_points(perf)
        lines += [
            "",
            f"Roofline at T = {pts[0]['tokens']} (memory roof = measured copy; FLOP and compulsory "
            "bytes per element: forward 4 / 4, forward + dx 11 / 8):",
            "",
            "| site | mode | " + " | ".join(LABELS[a] for a, _ in ROOF_ARMS) + " |",
            "|---|---|" + "---|" * len(ROOF_ARMS),
        ]
        for site in dict.fromkeys(p["site"] for p in pts):
            for mode in ROOF_MODES:
                cells = []
                for a, _ in ROOF_ARMS:
                    m = [
                        p for p in pts if p["site"] == site and p["mode"] == mode and p["arm"] == a
                    ]
                    cells.append(f"{m[0]['pct_roof']:.0f}% of roof" if m else "-")
                lines.append(f"| {SHORT.get(site, site)} | {mode} | " + " | ".join(cells) + " |")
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
    "routed_expert_norm": "routed 3584",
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
    """Four panels in the style of the other K3.1 items (#930-#998)."""
    sites = list(abl["sites"])
    e = abl["sites"]
    hid = sites[0]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    a1, a2, a3, a4 = axes[0][0], axes[0][1], axes[1][0], axes[1][1]

    # (a) trainer vs rollout, rows differing, every site.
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
    a1.set_title("(a) trainer vs rollout, same inputs", fontsize=10)

    # (b) rows by their max ulp distance, trainer vs rollout, hidden width.
    hist = e[hid]["row_max_ulp"]
    bins = range(ULP_BINS)
    rows = sum(hist["native"])
    for off, key, label in (
        (-0.2, "native", "native trainer vs rollout"),
        (0.2, "k31_fp32e", "k31 trainer vs rollout"),
    ):
        color = COLORS["native_train" if key == "native" else "k31_fp32e"]
        a2.bar(
            [b + off for b in bins],
            [h if h else 0.5 for h in hist[key]],
            0.4,
            color=color,
            label=label,
        )
        for b, h in zip(bins, hist[key], strict=True):
            if not h:
                a2.text(b + off, 0.6, "0", ha="center", va="bottom", fontsize=7)
    a2.set_yscale("log")
    a2.set_xticks(list(bins), [str(b) for b in range(ULP_BINS - 1)] + [f">={ULP_BINS - 1}"])
    a2.set_xlabel("per-row max |trainer - rollout| (BF16 ulp)")
    a2.set_ylabel(f"rows (of {rows})")
    a2.set_title(f"(b) rows by max difference, {SHORT.get(hid, hid)}", fontsize=10)
    a2.legend(fontsize=7, loc="upper right")

    # (c) batch invariance of y and dx, every site (worst over sites).
    names = [n for n in ("native_train", "row_tree", "k31_fp32e", "k31_rtw")]
    groups = ("y", "dx")
    width = 0.8 / len(names)
    for k, n in enumerate(names):
        vals, ulps = [], []
        for g in groups:
            key = "batch_invariance" if g == "y" else "dx_batch_invariance"
            st = [e[s][key][n] for s in sites if n in e[s].get(key, {})]
            vals.append(max((x["row_pct"] for x in st), default=0.0))
            ulps.append(max((x["max_ulp"] for x in st), default=0))
        xs = [j + (k - (len(names) - 1) / 2) * width for j in range(len(groups))]
        a3.bar(xs, [v if v else 1e-3 for v in vals], width, color=COLORS[n], label=LABELS[n])
        for x, v, u in zip(xs, vals, ulps, strict=True):
            a3.text(
                x,
                (v if v else 1e-3) * 1.15,
                "0" if not u else f"{v:.2f}%\n{u} ulp",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    a3.set_yscale("log")
    a3.set_ylim(5e-4, 20)
    a3.set_xticks(range(len(groups)), ["forward y", "backward dx"])
    a3.set_ylabel("rows differing, decode vs prefill (%; worst site)")
    a3.set_title("(c) batch invariance (1 row at a time vs full batch)", fontsize=10)
    a3.legend(fontsize=7, loc="upper left")

    # (d) ulp distance histogram, trainer vs rollout, all sites pooled.
    hist = [sum(e[s]["ulp_hist"]["native"][b] for s in sites) for b in range(ULP_BINS)]
    strict_hist = [sum(e[s]["ulp_hist"]["k31_fp32e"][b] for s in sites) for b in range(ULP_BINS)]
    bx = range(ULP_BINS)
    a4.bar(
        [b - 0.2 for b in bx],
        [h if h else 0.5 for h in hist],
        0.4,
        color=COLORS["native_train"],
        label="native trainer vs rollout",
    )
    a4.bar(
        [b + 0.2 for b in bx],
        [h if h else 0.5 for h in strict_hist],
        0.4,
        color=COLORS["k31_fp32e"],
        label="k31 trainer vs rollout",
    )
    for b in bx:
        for off, h in ((-0.2, hist[b]), (0.2, strict_hist[b])):
            if not h:
                a4.text(b + off, 0.6, "0", ha="center", va="bottom", fontsize=7)
    a4.set_yscale("log")
    a4.set_xticks(list(bx), [str(b) for b in range(ULP_BINS - 1)] + [f">={ULP_BINS - 1}"])
    a4.set_xlabel("BF16 ulp distance")
    a4.set_ylabel("output elements (all sites)")
    a4.set_title("(d) ulp distance, trainer vs rollout", fontsize=10)
    a4.legend(fontsize=7)

    fig.suptitle(
        f"K3.1 RMSNorm consistency ({abl.get('device', '')}, {abl.get('rows', '')} rows per site)."
        " Bars annotated 0 are exactly zero, drawn at the plotting floor.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy(abl, path, plt):
    sites = list(abl["sites"])
    fig, axes = plt.subplots(1, len(sites), figsize=(4.2 * len(sites), 4), sharey=True)
    qs = ("y", "dx", "dw")
    width = 0.8 / len(GRAD_ARMS)
    for ax, site in zip(axes, sites, strict=True):
        acc = abl["sites"][site]["rel_l2_vs_fp64"]
        for k, a in enumerate(GRAD_ARMS):
            xs = [j + (k - (len(GRAD_ARMS) - 1) / 2) * width for j in range(len(qs))]
            ax.bar(xs, [acc[a][q] for q in qs], width, color=COLORS[a], label=LABELS[a])
        ax.set_yscale("log")
        ax.set_xticks(range(len(qs)), ["out", "dx", "dW"])
        ax.set_title(SHORT.get(site, site), fontsize=10)
    axes[0].set_ylabel("relative L2 error vs FP64")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"K3.1 RMSNorm accuracy, BF16 inputs ({abl.get('device', '')})", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# FLOPs and compulsory HBM bytes per element: forward reads x, writes y (x*x, +, *rstd, *w);
# forward + dx also reads dy and writes dx (dy*w, x*rstd, g*xh, +, xh*c, -, *rstd).
ROOF_MODES = {"fwd": (4.0, 4.0), "fwd_dx": (11.0, 8.0)}
ROOF_ARMS = (("native_train", "o"), ("row_tree", "s"), ("k31_fp32e", "D"))
SITE_COLORS = ("#0072b2", "#e69f00", "#009e73", "#cc79a7")


def roofline_points(perf):
    t_max = max(r["tokens"] for r in perf["norm"])
    pts = []
    for r in perf["norm"]:
        if r["tokens"] != t_max:
            continue
        elems = r["tokens"] * r["hidden"]
        for mode, (flop, byte) in ROOF_MODES.items():
            for arm, _ in ROOF_ARMS:
                ms = r.get(f"{arm}_{mode}_ms")
                if ms is None:
                    continue
                ai = flop / byte
                achieved = flop * elems / (ms * 1e-3)
                roof = perf["copy_gbs"] * 1e9 * ai
                pts.append(
                    {
                        "site": r["site"],
                        "mode": mode,
                        "arm": arm,
                        "tokens": t_max,
                        "ai": ai,
                        "flops": achieved,
                        "pct_roof": 100.0 * achieved / roof,
                    }
                )
    return pts


def plot_roofline(perf, path, plt, device=""):
    """Left: classic roofline at the true intensities. Right: share of the roof per point."""
    pts = roofline_points(perf)
    sites = list(dict.fromkeys(p["site"] for p in pts))
    arms = [a for a, _ in ROOF_ARMS]
    bw = perf["copy_gbs"] * 1e9
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ais = [0.3, 5.0]
    a1.plot(ais, [bw * a for a in ais], "--", color="gray")
    for p in pts:
        a1.scatter(
            p["ai"],
            p["flops"],
            marker=dict(ROOF_ARMS)[p["arm"]],
            facecolors=SITE_COLORS[sites.index(p["site"])] if p["mode"] == "fwd" else "none",
            edgecolors=SITE_COLORS[sites.index(p["site"])],
            s=55,
            zorder=3,
        )
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlim(*ais)
    a1.set_xticks([0.3, 0.5, 1.0, 1.375, 2.0, 4.0], ["0.3", "0.5", "1.0", "1.375", "2.0", "4.0"])
    a1.xaxis.set_minor_formatter(plt.NullFormatter())
    a1.grid(True, which="both", alpha=0.3)
    a1.set_xlabel("arithmetic intensity (FLOP / byte of compulsory HBM traffic)")
    a1.set_ylabel("achieved FLOP/s")
    a1.set_title(
        f"roofline, T = {pts[0]['tokens']} (filled: forward at 1.0; open: forward + dx at 1.375)",
        fontsize=9,
    )
    handles = [plt.Line2D([], [], ls="--", color="gray", label="measured copy roof")]
    handles += [
        plt.Line2D([], [], ls="", marker=m, color="black", label=LABELS[a]) for a, m in ROOF_ARMS
    ]
    handles += [
        plt.Line2D([], [], ls="", marker="o", color=SITE_COLORS[i], label=SHORT.get(s, s))
        for i, s in enumerate(sites)
    ]
    a1.legend(handles=handles, fontsize=7, loc="lower right")

    groups = [(s, m) for s in sites for m in ROOF_MODES]
    width = 0.8 / len(arms)
    for k, a in enumerate(arms):
        xs = [j + (k - (len(arms) - 1) / 2) * width for j in range(len(groups))]
        vals = []
        for s, m in groups:
            hit = [p for p in pts if p["site"] == s and p["mode"] == m and p["arm"] == a]
            vals.append(hit[0]["pct_roof"] if hit else 0.0)
        a2.bar(xs, vals, width, color=COLORS[a], label=LABELS[a])
        for x, v in zip(xs, vals, strict=True):
            a2.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.5)
    a2.axhline(100, color="gray", ls="--", lw=1)
    a2.set_xticks(
        range(len(groups)),
        [f"{SHORT.get(s, s)}\n{'fwd' if m == 'fwd' else 'fwd+dx'}" for s, m in groups],
        fontsize=7,
    )
    a2.set_ylim(0, 112)
    a2.set_ylabel("% of the measured copy roof")
    a2.set_title("share of the roof per point", fontsize=9)
    a2.legend(fontsize=7, loc="upper right", ncol=3)
    fig.suptitle(
        f"K3.1 RMSNorm roofline ({device}); memory-bound at about 1 FLOP/byte, "
        "the compute roof is far above the plot",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ablation(abl, path, plt):
    sites = list(abl["sites"])
    keys = ("A1_cast_order", "A2_torch_mean_statistic", "A3_mla_eps_rms0.03", "A4_profile_mismatch")
    labels = (
        "A1 cast order",
        "A2 torch.mean statistic",
        "A3 MLA eps (RMS 0.03)",
        "A4 row-tree vs k31",
    )
    fig, ax = plt.subplots(figsize=(11, 4.4))
    width = 0.8 / len(sites)
    for k, s in enumerate(sites):
        ab = abl["sites"][s]["ablations"]
        xs = [j + (k - (len(sites) - 1) / 2) * width for j in range(len(keys))]
        vals = [ab[key]["row_pct"] if key in ab else 0.0 for key in keys]
        # Factors that do not apply to a site (A3 is MLA-only) get no bar, only an "n/a" label.
        heights = [
            (v if v else 1e-2) if key in ab else 0.0 for v, key in zip(vals, keys, strict=True)
        ]
        ax.bar(xs, heights, width, color=SITE_COLORS[k], label=SHORT.get(s, s))
        for x, v, key in zip(xs, vals, keys, strict=True):
            if key not in ab:
                ax.text(x, 1.2e-2, "n/a", ha="center", fontsize=6.5)
            else:
                ax.text(x, v * 1.1, f"{ab[key]['max_ulp']} ulp", ha="center", fontsize=6.5)
    a5 = abl.get("A5_embedding_pad_row", {})
    ax.set_yscale("log")
    ax.set_ylim(8e-3, 300)
    ax.set_xticks(range(len(keys)), labels)
    ax.set_ylabel("rows differing from the strict trainer (%)")
    ax.set_title(
        "Ablations: one factor changed in the rollout, strict k31 fp32_epilogue trainer "
        f"(A5 embedding pad row: {a5.get('rows_differing', '?')} dW row differs)",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_embedding(perf, path, plt, device=""):
    rows = perf["embedding"]
    ts = [r["tokens"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
    a1.plot(
        ts,
        [r["fold_dw_ms"] for r in rows],
        "o-",
        color=COLORS["k31_fp32e"],
        label="fold kernel (this PR)",
    )
    ref = [(r["tokens"], r["reference_dw_ms"]) for r in rows if "reference_dw_ms" in r]
    a1.plot(
        [t for t, _ in ref],
        [m for _, m in ref],
        "s-",
        color=COLORS["native_train"],
        label="existing reference reducer",
    )
    for r in rows:
        if "reference_dw_ms" not in r:
            a1.annotate(
                f"reference: needs {r['reference_dw_est_gb']:.0f} GB",
                (r["tokens"], r["fold_dw_ms"]),
                xytext=(-120, 40),
                textcoords="offset points",
                fontsize=8,
                arrowprops={"arrowstyle": "->", "color": "gray"},
            )
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel("tokens (Zipf 1.1 ids)")
    a1.set_ylabel("embedding dW, ms (median)")
    a1.set_title("dW time, K3.1 table [163840, 7168]", fontsize=10)
    a1.legend(fontsize=8)
    a2.plot(
        ts,
        [r["reference_dw_est_gb"] for r in rows],
        "s-",
        color=COLORS["native_train"],
        label="reference: padded FP32 buffer + FP32 table",
    )
    a2.plot(
        ts,
        [163840 * 7168 * 2 / 1e9] * len(ts),
        "o-",
        color=COLORS["k31_fp32e"],
        label="fold: BF16 output table only",
    )
    a2.axhline(80, color="gray", ls=":", label="80 GB (one H100)")
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlabel("tokens (Zipf 1.1 ids)")
    a2.set_ylabel("dW working memory, GB")
    a2.set_title("dW memory", fontsize=10)
    a2.legend(fontsize=8)
    fig.suptitle(f"K3.1 embedding weight gradient ({device})", fontsize=11)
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
    device = (abl or {}).get("device", "")
    if abl:
        plot_consistency(abl, out / "embedding-norm-consistency.png", plt)
        plot_eps(abl, out / "embedding-norm-eps.png", plt)
        plot_ablation(abl, out / "embedding-norm-ablation.png", plt)
        if "rel_l2_vs_fp64" in next(iter(abl["sites"].values())):
            plot_accuracy(abl, out / "embedding-norm-accuracy.png", plt)
    if perf:
        plot_perf(perf, out / "embedding-norm-perf.png", plt, device)
        plot_roofline(perf, out / "embedding-norm-roofline.png", plt, device)
        plot_embedding(perf, out / "embedding-norm-embedding-dw.png", plt, device)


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
        (out / "ablation.json").write_text(json.dumps(abl, separators=(",", ":")) + "\n")
    if not args.skip_perf:
        perf = run_perf(args.quick)
        (out / "perf.json").write_text(json.dumps(perf, separators=(",", ":")) + "\n")
    plot_all(abl, perf, out)
    write_summary(abl, perf, out / "summary.md")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
