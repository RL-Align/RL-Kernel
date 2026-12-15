# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 KDA strict kernels: train/rollout consistency ablation + performance.

RFC #924 work item 46 (``ablation_kda_scan``) and the performance evidence for
items 11-13 (strict KDA prefill, decode, backward).

Part A compares, per stack, a *train* output (packed prefill) against a
*rollout* output (token-by-token continuous-batch decode over a state pool) for
identical tokens: native fla (``chunk_kda`` vs ``fused_recurrent_kda``) and the
strict CUDA / Triton kernels (``kda_recurrent`` vs ``kda_decode_``).
Part B times prefill, forward+backward and decode, and places them on a roofline.
Part C renders PNGs and a
markdown summary.

Run from the repo root: ``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_kda.py``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton.testing  # noqa: E402

from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.contracts.operators.kda import KDAContract  # noqa: E402
from rl_engine.ops.linear_attn.kda import kda_decode_, kda_recurrent  # noqa: E402
from rl_engine.reference.linear_attn.kda import kda_sequence_reference  # noqa: E402

DEV = "cuda"
K = V = 128
LB = -5.0
BIN = 64
VOCAB = 4096
IMPLS = ("cuda", "triton")
COLORS = {"native": "#d1495b", "native-prefill-rollout": "#edae49", "strict-cuda": "#00798c",
          "strict-triton": "#30638e"}  # fmt: skip


# --------------------------------------------------------------------------- inputs / helpers


def make_contract(heads):
    return KDAContract(num_heads=heads, num_v_heads=heads, head_k_dim=K, head_v_dim=V,
                       gate_mode="lower_bound_sigmoid", lower_bound=LB)  # fmt: skip


def make_inputs(heads, lengths, seed=0, dtype=torch.bfloat16):
    """Model-like bf16 inputs (g scaled x2, A_log / dt_bias x0.5 randn), as in the tests."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(lengths)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device=DEV) * scale).to(dtype)

    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int64)
    return dict(
        q=rnd(T, heads, K), k=rnd(T, heads, K), v=rnd(T, heads, V), g=rnd(T, heads, K, scale=2.0),
        beta=rnd(T, heads),
        A_log=torch.randn(heads, generator=gen, device=DEV) * 0.5,
        dt_bias=torch.randn(heads * K, generator=gen, device=DEV) * 0.5,
        cu_seqlens=cu,
    )  # fmt: skip


TOK = ("q", "k", "v", "g", "beta")


def slice_seq(x, s, e):
    out = {n: (x[n][s:e] if n in TOK else x[n]) for n in x}
    out["cu_seqlens"] = torch.tensor([0, e - s], dtype=torch.int64)
    return out


def rel_l2(a, ref):
    return ((a.double() - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def _fla():
    from fla.ops.kda import chunk_kda, fused_recurrent_kda
    from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

    return chunk_kda, fused_recurrent_kda, fused_recurrent_kda_fwd


# --------------------------------------------------------------------------- stacks


def native_train(x, cu_dev=None):
    """fla ``chunk_kda`` over the packed batch ([1, T, ...] inputs, V-first state)."""
    chunk_kda, _, _ = _fla()
    cu = (x["cu_seqlens"] if cu_dev is None else cu_dev).to(DEV, torch.int32)
    o, _ = chunk_kda(
        q=x["q"][None], k=x["k"][None], v=x["v"][None], g=x["g"][None], beta=x["beta"][None],
        A_log=x["A_log"], dt_bias=x["dt_bias"], use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=LB,
        state_v_first=True, cu_seqlens=cu,
    )  # fmt: skip
    return o[0]


def native_prefill_recurrent(x):
    """fla ``fused_recurrent_kda`` over the packed batch (prefill mode)."""
    _, frk, _ = _fla()
    o, _ = frk(
        q=x["q"][None], k=x["k"][None], v=x["v"][None], g=x["g"][None], beta=x["beta"][None],
        A_log=x["A_log"], dt_bias=x["dt_bias"], use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, lower_bound=LB,
        state_v_first=True, cu_seqlens=x["cu_seqlens"].to(DEV, torch.int32),
    )  # fmt: skip
    return o[0]


def native_decode_step(x, pool, slots, rows=None):
    """One in-place decode step with fla (vLLM path): one token per active sequence."""
    _, _, frk_fwd = _fla()
    n = slots.numel()
    sel = (lambda t: t) if rows is None else (lambda t: t[rows])
    cu = torch.arange(n + 1, dtype=torch.int32, device=DEV)
    o, _ = frk_fwd(
        q=sel(x["q"])[None], k=sel(x["k"])[None], v=sel(x["v"])[None], g=sel(x["g"])[None],
        beta=sel(x["beta"])[None], A_log=x["A_log"], dt_bias=x["dt_bias"], initial_state=pool,
        inplace_final_state=True, state_v_first=True, cu_seqlens=cu,
        ssm_state_indices=slots.to(torch.int32), use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, lower_bound=LB,
    )  # fmt: skip
    return o[0]


def strict_decode_step(x, pool, slots, contract, impl, rows=None):
    sel = (lambda t: t) if rows is None else (lambda t: t[rows])
    return kda_decode_(sel(x["q"]), sel(x["k"]), sel(x["v"]), sel(x["g"]), sel(x["beta"]),
                       x["A_log"], x["dt_bias"], pool, slots, contract=contract, impl=impl,
                       check_indices=False)  # fmt: skip


def rollout(step_fn, x, lengths, heads):
    """Continuous-batch decode: every sequence with tokens left advances one token per step."""
    starts = x["cu_seqlens"].tolist()
    pool = torch.zeros(len(lengths), heads, V, K, dtype=torch.float32, device=DEV)
    out = torch.empty_like(x["v"])
    for t in range(max(lengths)):
        active = [n for n, ln in enumerate(lengths) if t < ln]
        rows = torch.tensor([starts[n] + t for n in active], dtype=torch.int64, device=DEV)
        slots = torch.tensor(active, dtype=torch.int64, device=DEV)
        out[rows] = step_fn(x, pool, slots, rows)
    return out


def train_rollout_pairs(x, lengths, heads, contract):
    """Returns {stack: (train_out, rollout_out)} for identical tokens."""
    pairs = {}
    train = native_train(x)
    pairs["native"] = (train, rollout(native_decode_step, x, lengths, heads))
    pairs["native-prefill-rollout"] = (train, native_prefill_recurrent(x))
    for impl in IMPLS:
        tr = kda_recurrent(**x, contract=contract, impl=impl)
        ro = rollout(lambda xx, p, s, r, impl=impl: strict_decode_step(xx, p, s, contract, impl, r),
                     x, lengths, heads)  # fmt: skip
        pairs[f"strict-{impl}"] = (tr, ro)
    return pairs


# --------------------------------------------------------------------------- Part A


def diff_metrics(a, b):
    d = (a.float() - b.float()).abs()
    return dict(
        mismatch_fraction=(a != b).float().mean().item(), max_abs=d.max().item(),
        mean_abs=d.mean().item(), per_token_max=d.amax(dim=(1, 2)).tolist(),
    )  # fmt: skip


def binned_head_matrix(a, b):
    d = (a.float() - b.float()).abs().amax(-1)  # [T, HV]
    T = d.shape[0]
    pad = (-T) % BIN
    if pad:
        d = torch.cat([d, d.new_zeros(pad, d.shape[1])])
    return d.view(-1, BIN, d.shape[1]).amax(1).cpu().numpy().tolist()  # [bins, HV]


def logprob_probe(a, b, seed=123):
    """Selected-token log-prob of a fixed random projection head on train vs rollout outputs."""
    T = a.shape[0]
    gen = torch.Generator(device=DEV).manual_seed(seed)
    feat = a.shape[1] * a.shape[2]
    proj = torch.randn(feat, VOCAB, generator=gen, device=DEV) / math.sqrt(feat)
    tgt = torch.randint(0, VOCAB, (T, 1), generator=gen, device=DEV)

    def lp(o):
        logits = o.float().reshape(T, -1) @ proj
        return torch.log_softmax(logits, -1).gather(1, tgt)[:, 0]

    la, lb = lp(a), lp(b)
    d = (la - lb).abs()
    return dict(
        mismatched_tokens=int((la != lb).sum().item()),
        num_tokens=T,
        max_abs=d.max().item(),
        mean_abs=d.mean().item(),
        per_token_abs=d.tolist(),
    )


def batch_invariance(x, lengths, contract, seq=2):
    """Sequence #``seq`` alone vs inside the packed batch, per stack."""
    cu = x["cu_seqlens"].tolist()
    s, e = cu[seq], cu[seq + 1]
    alone = slice_seq(x, s, e)
    res = {}
    packed = {"native": native_train(x)[s:e]}
    single = {"native": native_train(alone)}
    for impl in IMPLS:
        packed[f"strict-{impl}"] = kda_recurrent(**x, contract=contract, impl=impl)[s:e]
        single[f"strict-{impl}"] = kda_recurrent(**alone, contract=contract, impl=impl)
    for name in packed:
        m = diff_metrics(packed[name], single[name])
        res[name] = dict(mismatch_fraction=m["mismatch_fraction"], max_abs=m["max_abs"])
    return res


def run_ablation(heads, quick):
    lengths = [300, 60, 140] if quick else [1500, 300, 700]
    contract = make_contract(heads)
    x = make_inputs(heads, lengths)
    print(f"[ablation] lengths={lengths} heads={heads}", flush=True)
    pairs = train_rollout_pairs(x, lengths, heads, contract)
    ref, _ = kda_sequence_reference(**x, contract=contract)
    res = dict(lengths=lengths, heads=heads, stacks={}, accuracy_rel_l2_vs_fp64={})
    for name, (tr, ro) in pairs.items():
        entry = diff_metrics(tr, ro)
        entry["logprob_probe"] = logprob_probe(tr, ro)
        if name == "native":
            entry["token_bin_head_max_abs"] = binned_head_matrix(tr, ro)
        res["stacks"][name] = entry
        res["accuracy_rel_l2_vs_fp64"][name] = dict(train=rel_l2(tr, ref), rollout=rel_l2(ro, ref))
        print(
            f"  {name}: mismatch={entry['mismatch_fraction']:.3e} max={entry['max_abs']:.3e} "
            f"lp_mismatch_tokens={entry['logprob_probe']['mismatched_tokens']}",
            flush=True,
        )
    res["batch_invariance"] = batch_invariance(x, lengths, contract)
    return res


# --------------------------------------------------------------------------- Part B


def safe(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - record, never crash the sweep
        torch.cuda.empty_cache()
        return f"error: {type(exc).__name__}: {str(exc)[:160]}"


def bench_ms(fn):
    return float(triton.testing.do_bench(fn, warmup=100, rep=500, return_mode="median"))


def packed_x(heads, T, nseq=4):
    return make_inputs(heads, [T // nseq] * nseq, seed=1)


def run_perf(heads, quick):
    contract = make_contract(heads)
    Ts = [1024, 4096] if quick else [2048, 8192, 32768]
    Ns = [1, 8, 32] if quick else [1, 8, 32, 128, 256]
    perf = dict(prefill={}, fwd_bwd={}, fwd_bwd_peak_mem_mb={}, decode={})

    def put(table, impl, key, val):
        table.setdefault(impl, {})[str(key)] = val

    for T in Ts:
        x = packed_x(heads, T)
        print(f"[perf] T={T}", flush=True)
        fns = {
            f"strict-{i}": (lambda i=i, x=x: kda_recurrent(**x, contract=contract, impl=i))
            for i in IMPLS
        }
        fns["fla-chunk"] = lambda x=x: native_train(x)
        fns["fla-fused-recurrent"] = lambda x=x: native_prefill_recurrent(x)
        for name, fn in fns.items():
            put(perf["prefill"], name, T, safe(lambda fn=fn: bench_ms(fn)))
        do = torch.randn(T, heads, V, device=DEV).to(torch.bfloat16)
        for name in ("strict-cuda", "strict-triton", "fla-chunk"):
            leaves = {n: x[n].detach().clone().requires_grad_() for n in (*TOK, "A_log", "dt_bias")}

            def fwd_bwd(name=name, leaves=leaves, x=x, do=do):
                for t in leaves.values():
                    t.grad = None
                if name == "fla-chunk":
                    o = native_train({**x, **leaves})
                else:
                    o = kda_recurrent(**{**x, **leaves}, contract=contract, impl=name.split("-")[1])
                o.backward(do)

            def peak(fwd_bwd=fwd_bwd, leaves=leaves):
                fwd_bwd()
                torch.cuda.synchronize()
                for t in leaves.values():
                    t.grad = None
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                fwd_bwd()
                torch.cuda.synchronize()
                return (torch.cuda.max_memory_allocated() - base) / 2**20

            put(perf["fwd_bwd"], name, T, safe(lambda f=fwd_bwd: bench_ms(f)))
            put(perf["fwd_bwd_peak_mem_mb"], name, T, safe(peak))
        torch.cuda.empty_cache()

    for N in Ns:
        x = make_inputs(heads, [1] * N, seed=2)
        slots = torch.arange(N, dtype=torch.int64, device=DEV)
        fns = {}
        for i in IMPLS:
            pool = torch.zeros(N, heads, V, K, dtype=torch.float32, device=DEV)
            fns[f"strict-{i}"] = lambda i=i, p=pool, x=x, slots=slots: strict_decode_step(
                x, p, slots, contract, i
            )
        pool = torch.zeros(N, heads, V, K, dtype=torch.float32, device=DEV)
        fns["fla-fused-recurrent"] = lambda x=x, pool=pool, slots=slots: native_decode_step(
            x, pool, slots
        )
        for name, fn in fns.items():
            put(perf["decode"], name, N, safe(lambda fn=fn: bench_ms(fn)))
        print(f"[perf] decode N={N} done", flush=True)
    return perf


# --------------------------------------------------------------------------- Part C


def style():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "font.size": 9})  # fmt: skip


def geom_title(heads, what):
    return f"{what}\nH=HV={heads}, K=V={K}, lower_bound={LB}, {torch.cuda.get_device_name()}"


def floor_of(arrs):
    pos = [a[a > 0].min() for a in arrs if (a > 0).any()]
    return (min(pos) / 10) if pos else 1e-8


def draw_floor_series(ax, name, y, floor, color, bitwise_label="0 (bitwise equal)"):
    y = np.asarray(y, dtype=float)
    if (y > 0).any():
        ax.plot(np.where(y > 0, y, floor), ".", ms=2, color=color, label=name, alpha=0.7)
    else:
        ax.plot(np.full(len(y), floor), "-", lw=2, color=color, label=f"{name}: {bitwise_label}")


def plot_consistency(abl, heads, path):
    st = abl["stacks"]
    names = list(st)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    ax = axs[0, 0]
    vals = [st[n]["mismatch_fraction"] for n in names]
    bars = ax.bar(
        range(len(names)), [max(v, 1e-12) for v in vals], color=[COLORS[n] for n in names]
    )
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)), names, rotation=15)
    for b, v in zip(bars, vals, strict=True):
        ax.annotate(
            f"{v:.3e}" if v else "0",
            (b.get_x() + b.get_width() / 2, b.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("mismatched output elements (fraction)")
    ax.set_title("(a) train vs rollout: bitwise-mismatched elements")

    ax = axs[0, 1]
    pt = {n: np.array(st[n]["per_token_max"]) for n in names}
    fl = floor_of(list(pt.values()))
    for n in names:
        draw_floor_series(ax, n, pt[n], fl, COLORS[n])
    ax.set_yscale("log")
    ax.set_xlabel("token index (packed)")
    ax.set_ylabel("max |train - rollout|")
    ax.legend(fontsize=8)
    ax.set_title("(b) per-token max abs difference")

    ax = axs[1, 0]
    m = np.array(st["native"]["token_bin_head_max_abs"])
    mm = np.where(m > 0, m, np.nan)
    pos = m[m > 0]
    if pos.size:
        im = ax.imshow(mm.T, aspect="auto", origin="lower", cmap="magma_r",
                       norm=matplotlib.colors.LogNorm(vmin=pos.min(), vmax=pos.max()))  # fmt: skip
        fig.colorbar(im, ax=ax, label="max |diff|")
    ax.grid(False)
    ax.set_xlabel(f"token bin ({BIN} tokens)")
    ax.set_ylabel("head")
    ax.set_title("(c) native stack: max |train - rollout| per token bin x head")

    ax = axs[1, 1]
    lp = {
        n: np.array(st[n]["logprob_probe"]["per_token_abs"])
        for n in ("native", "strict-cuda", "strict-triton")
    }
    fl = floor_of(list(lp.values()))
    for n, y in lp.items():
        draw_floor_series(ax, n, y, fl, COLORS[n])
    ax.set_yscale("log")
    ax.set_xlabel("token index (packed)")
    ax.set_ylabel("|logp_train - logp_rollout|")
    ax.legend(fontsize=8)
    cnt = ", ".join(f"{n.split('-')[-1]}={st[n]['logprob_probe']['mismatched_tokens']}" for n in lp)
    n_tok = st["native"]["logprob_probe"]["num_tokens"]
    ax.set_title(f"(d) toy selected-token logprob diff; mismatched tokens/{n_tok}: {cnt}")
    ax.title.set_fontsize(8)
    fig.suptitle(
        geom_title(heads, "KDA train (packed prefill) vs rollout (token decode) consistency")
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy(abl, heads, path):
    acc = abl["accuracy_rel_l2_vs_fp64"]
    names = list(acc)
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.38
    xs = np.arange(len(names))
    for j, (role, hatch) in enumerate((("train", ""), ("rollout", "//"))):
        ys = [acc[n][role] for n in names]
        bars = ax.bar(xs + (j - 0.5) * w, ys, w, label=role, hatch=hatch,
                      color=[COLORS[n] for n in names], edgecolor="white")  # fmt: skip
        for b, y in zip(bars, ys, strict=True):
            ax.annotate(
                f"{y:.1e}", (b.get_x() + b.get_width() / 2, y), ha="center", va="bottom", fontsize=7
            )
    ax.set_yscale("log")
    ax.set_xticks(xs, names, rotation=15)
    ax.set_ylabel("relative L2 error vs FP64 reference")
    ax.legend()
    ax.set_title(
        geom_title(heads, "KDA output accuracy vs FP64 reference (bf16 outputs)"), fontsize=10
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_perf(perf, heads, path):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    spec = [("prefill", "prefill forward latency", "total tokens T (4 seqs)"),
            ("fwd_bwd", "forward + backward latency", "total tokens T (4 seqs)"),
            ("decode", "decode step latency (1 token / seq)", "batch size N")]  # fmt: skip
    for ax, (key, title, xl) in zip(axs, spec, strict=True):
        for impl, series in perf[key].items():
            pts = [(int(k), v) for k, v in series.items() if isinstance(v, float)]
            if pts:
                ax.plot(*zip(*sorted(pts), strict=True), marker="o", label=impl)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("ms (median)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle(geom_title(heads, "KDA strict (CUDA / Triton) vs fla native performance"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Roofline work model per (token, value head), K = V = 128, bf16 I/O. FLOPs count the
# recurrence's useful FP32 work: per token the state is decayed (VK), u = S.k (2VK),
# S += w k^T (2VK) and o = S.qs (2VK), i.e. 7VK. The backward recomputes the forward
# state update (5VK) and the reverse scan does about 15VK. Bytes are compulsory HBM
# traffic only: inputs read once and outputs written once. Checkpoints and scratch are
# excluded, because they are a design choice rather than compulsory traffic. Decode also
# reads and writes the FP32 state.
_TOKEN_IO = (3 * K + 2 * V) * 2 + 2  # q, k, g, v in + o out (bf16) + beta
_BWD_IO = (3 * K + V) * 2 + 2 + V * 2 + (3 * K + V) * 2 + 2  # re-read inputs, dout, grads


def roofline_points(perf, heads):
    vk = V * K
    roof = {"fla-chunk": "BF16 tensor"}
    pts = []

    def add(label, impl, ms, flops, nbytes):
        if isinstance(ms, float):
            pts.append(
                RooflinePoint(label, flops, nbytes, ms / 1e3, roof.get(impl, "FP32 (CUDA cores)"))
            )

    t = str(max(int(k) for k in perf["prefill"]["strict-cuda"]))
    for impl, s in perf["prefill"].items():
        n = int(t) * heads
        add(f"prefill {impl} T={t}", impl, s.get(t), 7 * vk * n, _TOKEN_IO * n)
    for impl, s in perf["fwd_bwd"].items():
        n = int(t) * heads
        add(f"fwd+bwd {impl} T={t}", impl, s.get(t), 27 * vk * n, (_TOKEN_IO + _BWD_IO) * n)
    for nb in ("1", str(max(int(k) for k in perf["decode"]["strict-cuda"]))):
        for impl, s in perf["decode"].items():
            n = int(nb) * heads
            add(f"decode {impl} N={nb}", impl, s.get(nb), 7 * vk * n, (8 * vk + _TOKEN_IO) * n)
    return pts


def write_roofline(perf, heads, path):
    """Plot the roofline and return its summary.md lines."""
    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    pts = roofline_points(perf, heads)
    plot_roofline(
        pts,
        path,
        roofs=roofs,
        measured_bw=bw,
        title=geom_title(heads, "KDA roofline (FLOPs = useful recurrence work)"),
    )
    return [
        "Roofline (FLOPs = useful recurrence work; bytes = compulsory HBM traffic; "
        "% of the attainable datasheet roof):",
        "",
        *roofline_markdown(roofline_rows(pts, roofs, bw)),
        "",
    ]


def write_summary(abl, perf, heads, path, roofline_lines=()):
    L = [
        f"### Kimi-K3.1 KDA (H=HV={heads}, K=V={K}, lower_bound={LB}, "
        f"{torch.cuda.get_device_name()})",
        "",
    ]
    if abl:
        L += [f"Train-vs-rollout consistency (lengths {abl['lengths']}):", "",
              "| stack | mismatched elems | max abs diff | logprob mismatched tokens "
              "| max logprob diff | rel L2 train / rollout vs FP64 |",
              "|---|---|---|---|---|---|"]  # fmt: skip
        for n, s in abl["stacks"].items():
            a, lp = abl["accuracy_rel_l2_vs_fp64"][n], s["logprob_probe"]
            L.append(f"| {n} | {s['mismatch_fraction']:.3e} | {s['max_abs']:.3e} | "
                     f"{lp['mismatched_tokens']}/{lp['num_tokens']} | {lp['max_abs']:.3e} | "
                     f"{a['train']:.2e} / {a['rollout']:.2e} |")  # fmt: skip
        L += [
            "",
            "Batch invariance (sequence #2 alone vs packed):",
            "",
            "| stack | mismatch fraction | max abs |",
            "|---|---|---|",
        ]
        L += [
            f"| {n} | {b['mismatch_fraction']:.3e} | {b['max_abs']:.3e} |"
            for n, b in abl["batch_invariance"].items()
        ]
        L.append("")
    if perf:
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
        tables = (
            ("prefill", "Prefill forward (ms)"),
            ("fwd_bwd", "Forward+backward (ms)"),
            ("fwd_bwd_peak_mem_mb", "Forward+backward peak memory delta (MiB)"),
            ("decode", "Decode step (ms)"),
        )
        for key, title in tables:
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
            L.append("")
    L += list(roofline_lines)
    Path(path).write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-kda")
    ap.add_argument("--heads", type=int, default=12, help="12 = Kimi-K3.1 96 KDA heads / TP8")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument(
        "--from-json",
        action="store_true",
        help="re-render plots and summary from ablation.json / perf.json in --out-dir",
    )
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    abl = perf = None
    if args.from_json:
        abl = json.loads((out / "ablation.json").read_text())
        perf = json.loads((out / "perf.json").read_text())
    if not args.skip_ablation:
        if abl is None:
            abl = run_ablation(args.heads, args.quick)
            (out / "ablation.json").write_text(json.dumps(abl))
        plot_consistency(abl, args.heads, out / "kda-consistency.png")
        plot_accuracy(abl, args.heads, out / "kda-accuracy.png")
    roofline_lines = []
    if not args.skip_perf:
        if perf is None:
            perf = run_perf(args.heads, args.quick)
            (out / "perf.json").write_text(json.dumps(perf, indent=1))
        plot_perf(perf, args.heads, out / "kda-perf.png")
        roofline_lines = write_roofline(perf, args.heads, out / "kda-roofline.png")
    write_summary(abl, perf, args.heads, out / "summary.md", roofline_lines)
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
