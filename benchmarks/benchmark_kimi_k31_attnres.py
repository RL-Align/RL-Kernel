# flake8: noqa: E501
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark of the strict AttnRes mix (Kimi-K3.1, RFC #924 item 24 ``attnres_residual``).

Compares the strict CUDA op (``attn-res-cuda-v1``) with the native NeMo AutoModel chain run
eagerly ("native-eager") and through ``torch.compile`` ("native-compiled"), H = 7168, bf16.

* Ablation: train (fwd+bwd, full batch; compiled for native) vs rollout (no_grad forward over
  decode-sized slices; eager for native), batch invariance of ``out``/``dx``/``d_block``,
  parameter-gradient batching invariance and run-to-run determinism.
* Accuracy: relative L2 vs an FP64 reference (bf16 and fp32 inputs).
* Perf: forward and forward+backward latency vs T for k in {1, 4, 8} block entries.

Writes ``perf.json``, ``ablation.json``, ``summary.md``, ``attnres-consistency.png``,
``attnres-accuracy.png`` and ``attnres-perf.png`` into ``--out-dir``. ``--quick`` shrinks every
part. Run from the repo root: ``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_attnres.py``.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch
from _nemo_attn_res_triton import (  # NeMo AutoModel Triton kernels (native baseline)
    AttnResTritonFunction,
)
from common.roofline import (
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)

from rl_engine.backends.cuda.norm.attn_res import backend_name
from rl_engine.contracts.operators.attn_res import AttnResContract
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
from rl_engine.ops.norm.attn_res import (
    attn_res_mix,
    attn_res_mix_param_grad_rows,
    attn_res_mix_reference,
)

HIDDEN = 7168
EPS = 1e-5  # rms_norm_eps of the pinned Kimi-K3.1-Pro config
CONTRACT = AttnResContract(hidden=HIDDEN, eps=EPS)
KS_PERF = (1, 4, 8)
TS_PERF = (1024, 8192, 32768)
CONS_T = 4096
CONS_K = 8  # the maximum for 93 layers / block size 12
ROLLOUT_CHUNKS = (1, 7, 64, 256)
SUBSET_SIZES = (1, 7, 64, 512)
SUBSET_STARTS = (0, 1000)
MICRO_CHUNKS = (7, 64, 256, 1)
DETERMINISM_RUNS = 10
TENSORS = ("out", "d_prefix", "d_block", "d_param")
STACKS = ("native-eager", "native-compiled", "native-triton", "strict-cuda")
NATIVE_PAIR = "native (compiled train vs eager rollout)"
EAGER_PAIR = "native-eager (train vs rollout)"
COLORS = {  # Okabe-Ito
    "native-eager": "#0072B2",
    "native-compiled": "#E69F00",
    "native-triton": "#CC79A7",
    "strict-cuda": "#009E73",
    NATIVE_PAIR: "#D55E00",
    EAGER_PAIR: "#0072B2",
}
FLOOR = 1e-10


# ------------------------------------------------------------------------- native baselines
# Verbatim copy of ``_attn_res_core`` and the cat in ``_apply_attn_res`` from NeMo AutoModel
# (``nemo_automodel/components/models/kimi_k3/situ.py``, Apache-2.0, (c) NVIDIA CORPORATION);
# only the docstring is shortened.
def _attn_res_core(
    values: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    variance_epsilon: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """fp32 attention-residual mixing chain (NeMo AutoModel, verbatim body)."""
    values_fp32 = values.float()
    variance = values_fp32.pow(2).mean(-1, keepdim=True)
    keys = values_fp32 * torch.rsqrt(variance + variance_epsilon)
    score_weight = norm_weight.float() * proj_weight.float()
    probabilities = (keys * score_weight).sum(-1).softmax(-1)
    mixed = (probabilities.unsqueeze(-1) * values_fp32).sum(dim=1)
    return mixed.to(out_dtype)


def _native_eager(prefix, block, nw, pw):
    values = torch.cat((block, prefix.unsqueeze(1)), dim=1)  # as in ``_apply_attn_res``
    return _attn_res_core(values, nw, pw, EPS, values.dtype)


def _make_native_compiled():
    core = torch.compile(_attn_res_core, dynamic=False)

    def fn(prefix, block, nw, pw):
        values = torch.cat((block, prefix.unsqueeze(1)), dim=1)
        return core(values, nw, pw, EPS, values.dtype)

    return fn


def _native_triton(prefix, block, nw, pw):
    return AttnResTritonFunction.apply(prefix, block, nw, pw, EPS)


def _strict(prefix, block, nw, pw):
    return attn_res_mix(prefix, block, nw, pw, contract=CONTRACT)


# -------------------------------------------------------------------------------- helpers
def _inputs(T, k, dtype=torch.bfloat16, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    return dict(
        prefix=rnd(T, HIDDEN).to(dtype),
        block=rnd(T, k, HIDDEN).to(dtype),
        nw=1.0 + 0.2 * rnd(HIDDEN),
        pw=rnd(HIDDEN),
        dout=rnd(T, HIDDEN).to(dtype),
    )


def _leaves(x):
    return [x[n].detach().clone().requires_grad_(True) for n in ("prefix", "block", "nw", "pw")]


def _fwdbwd(fn, x):
    """Forward + backward on fresh leaves; returns detached (out, d_prefix, d_block, d_param)."""
    leaves = _leaves(x)
    out = fn(*leaves)
    out.backward(x["dout"])
    p, b, nw, pw = leaves
    return out.detach(), p.grad, b.grad, torch.stack((nw.grad, pw.grad))


def _rollout(fn, x):
    outs, start, step = [], 0, 0
    T = x["prefix"].shape[0]
    with torch.no_grad():
        while start < T:
            n = ROLLOUT_CHUNKS[step % len(ROLLOUT_CHUNKS)]
            sl = slice(start, start + n)
            outs.append(fn(x["prefix"][sl], x["block"][sl], x["nw"], x["pw"]))
            start += n
            step += 1
    return torch.cat(outs)


def _slice(x, sl):
    return {
        **x,
        "prefix": x["prefix"][sl].contiguous(),
        "block": x["block"][sl].contiguous(),
        "dout": x["dout"][sl].contiguous(),
    }


def _diff(a, b):
    return {
        "max_abs": (a.double() - b.double()).abs().max().item(),
        "mismatch": (a != b).double().mean().item(),
    }


def _rel(a, b):
    return ((a.double() - b).norm() / b.norm().clamp_min(1e-300)).item()


def _fp64_reference(x):
    leaves = [x[n].detach().double().requires_grad_(True) for n in ("prefix", "block", "nw", "pw")]
    out = attn_res_mix_reference(*leaves, EPS)
    out.backward(x["dout"].double())
    p, b, nw, pw = leaves
    return out.detach(), p.grad, b.grad, nw.grad, pw.grad


# ------------------------------------------------------------------------------ accuracy
def _accuracy(stacks, T):
    res = {}
    for dtype in (torch.bfloat16, torch.float32):
        x = _inputs(T, CONS_K, dtype, seed=1)
        ref = _fp64_reference(x)
        for name, fn in stacks.items():
            o, dp, db, dpar = _fwdbwd(fn, x)
            res.setdefault(str(dtype).replace("torch.", ""), {})[name] = {
                "out": _rel(o, ref[0]),
                "d_prefix": _rel(dp, ref[1]),
                "d_block": _rel(db, ref[2]),
                "d_norm": _rel(dpar[0], ref[3]),
                "d_proj": _rel(dpar[1], ref[4]),
            }
    return res


# ---------------------------------------------------------------------------- consistency
def _micro_param_grads(x, name, fn):
    """Parameter gradient of the whole batch re-aggregated from micro-batches (see summary).

    native / strict-plain: autograd per micro-batch, FP32 accumulation in micro-batch order.
    strict-rows: per-token FP32 rows of every micro-batch, concatenated in logical token order
    and reduced with ``reduce_rows_fp32`` (the intended aggregation for the strict op).
    """
    T = x["prefix"].shape[0]
    start, step, acc, rows = 0, 0, None, []
    while start < T:
        n = MICRO_CHUNKS[step % len(MICRO_CHUNKS)]
        sub = _slice(x, slice(start, start + n))
        if name == "strict-rows":
            _, _, r = attn_res_mix_param_grad_rows(
                sub["prefix"], sub["block"], sub["nw"], sub["pw"], sub["dout"], contract=CONTRACT
            )
            rows.append(r)
        else:
            g = _fwdbwd(fn, sub)[3]
            acc = g if acc is None else acc + g
        start += n
        step += 1
    if name == "strict-rows":
        dsw = reduce_rows_fp32(torch.cat(rows))
        return torch.stack((dsw * x["pw"].float(), dsw * x["nw"].float()))
    return acc


def _consistency(stacks, T, runs):
    x = _inputs(T, CONS_K, seed=2)
    full = {name: _fwdbwd(fn, x) for name, fn in stacks.items()}

    pairs = {NATIVE_PAIR: ("native-compiled", "native-eager"), EAGER_PAIR: ("native-eager",) * 2}
    pairs["strict-cuda"] = ("strict-cuda", "strict-cuda")
    train_vs_rollout, per_token = {}, {}
    for pname, (train, rollout) in pairs.items():
        if train not in stacks:
            continue
        r_out = _rollout(stacks[rollout], x)
        train_vs_rollout[pname] = _diff(full[train][0], r_out)
        per_token[pname] = (full[train][0].double() - r_out.double()).abs().amax(1).cpu().numpy()

    batch_invariance = {}
    for name, fn in stacks.items():
        per_subset = {}
        for start in SUBSET_STARTS:
            for n in SUBSET_SIZES:
                if start + n > T:
                    continue
                sl = slice(start, start + n)
                sub = _fwdbwd(fn, _slice(x, sl))
                per_subset[f"start{start}_n{n}"] = {
                    t: _diff(s, f[sl])
                    for t, s, f in zip(TENSORS[:3], sub[:3], full[name][:3], strict=True)
                }
        batch_invariance[name] = {
            t: {k: max(d[t][k] for d in per_subset.values()) for k in ("max_abs", "mismatch")}
            for t in TENSORS[:3]
        }

    micro = {}
    for name, fn in [*stacks.items(), ("strict-rows", None)]:
        ref = full["strict-cuda" if name == "strict-rows" else name][3]
        micro[name] = _diff(_micro_param_grads(x, name, fn), ref)
    for name in ("strict-rows",):
        batch_invariance[name] = {"d_param": micro.pop(name)}
    for name in stacks:
        batch_invariance[name]["d_param"] = micro[name]

    determinism = {}
    for name, fn in stacks.items():
        first = full[name][3]
        diffs = [_diff(_fwdbwd(fn, x)[3], first) for _ in range(runs - 1)]
        determinism[name] = {
            "runs": runs,
            "not_bitwise_equal_to_first": sum(d["mismatch"] > 0 for d in diffs),
            "max_abs": max(d["max_abs"] for d in diffs),
            "max_mismatch": max(d["mismatch"] for d in diffs),
        }
    return {
        "tokens": T,
        "k": CONS_K,
        "rollout_chunks": list(ROLLOUT_CHUNKS),
        "micro_chunks": list(MICRO_CHUNKS),
        "train_vs_rollout": train_vs_rollout,
        "batch_invariance": batch_invariance,
        "param_grad_determinism": determinism,
    }, per_token


# ------------------------------------------------------------------------------------ perf
def _is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _perf(quick):
    from triton.testing import do_bench

    ts = TS_PERF[:2] if quick else TS_PERF
    ks = (1, 8) if quick else KS_PERF
    kw = dict(warmup=10, rep=40) if quick else dict(warmup=25, rep=100)
    perf = {
        k: {s: {"fwd_ms": {}, "fwdbwd_ms": {}, "fwdbwd_peak_mib": {}} for s in STACKS} for k in ks
    }
    for k in ks:
        for T in ts:
            x = _inputs(T, k, seed=3)
            torch._dynamo.reset()
            fns = {
                "native-eager": _native_eager,
                "native-compiled": _make_native_compiled(),
                "native-triton": _native_triton,
                "strict-cuda": _strict,
            }
            for name, fn in fns.items():
                rec = perf[k][name]
                leaves = _leaves(x)

                def fwd(fn=fn, leaves=leaves):
                    with torch.no_grad():
                        return fn(*leaves)

                def fwdbwd(fn=fn, leaves=leaves, x=x):
                    for t in leaves:
                        t.grad = None
                    fn(*leaves).backward(x["dout"])

                for key, f in (("fwd_ms", fwd), ("fwdbwd_ms", fwdbwd)):
                    try:
                        rec[key][str(T)] = do_bench(f, return_mode="median", **kw)
                        if key == "fwdbwd_ms":
                            torch.cuda.synchronize()
                            for t in leaves:
                                t.grad = None
                            base = torch.cuda.memory_allocated()
                            torch.cuda.reset_peak_memory_stats()
                            f()
                            torch.cuda.synchronize()
                            rec["fwdbwd_peak_mib"][str(T)] = (
                                torch.cuda.max_memory_allocated() - base
                            ) / 2**20
                    except Exception as exc:  # OOM at the largest native shapes; backends vary
                        if not _is_oom(exc):
                            raise
                        rec[key][str(T)] = None
                        print(f"OOM: {name} {key} T={T} k={k}", flush=True)
                    for t in leaves:
                        t.grad = None
                    torch.cuda.empty_cache()
                # The closures hold x and the leaves; drop them before the next allocation.
                leaves = fwd = fwdbwd = f = None
            print(f"[perf] k={k} T={T} done", flush=True)
            x = None
            torch.cuda.empty_cache()
    return perf


# ------------------------------------------------------------------------------------ plots
def _logbars(ax, xs, vals, width, floor, **kw):
    vals = np.asarray(vals, dtype=float)
    ax.bar(xs, np.maximum(vals, floor), width, **kw)
    for xv, v in zip(xs, vals, strict=True):
        if v == 0:
            ax.text(xv, floor, "0", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(bottom=floor / 3)


def _plot_consistency(cons, per_token, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    (ax_a, ax_b), (ax_c, ax_d) = axes
    T = cons["tokens"]

    tvr = cons["train_vs_rollout"]
    xs = np.arange(len(tvr))
    _logbars(ax_a, xs, [v["mismatch"] for v in tvr.values()], 0.6, 1e-9,
             color=[COLORS[n] for n in tvr])  # fmt: skip
    ax_a.set_xticks(xs, [n.replace(" (", "\n(") for n in tvr], fontsize=8)
    ax_a.set_ylabel("fraction of bitwise-mismatched outputs")
    ax_a.set_title("(a) train (fwd+bwd, full batch) vs rollout (fwd, token slices)")

    idx = np.arange(T)
    for i, (name, vals) in enumerate(per_token.items()):
        if vals.max() == 0:
            ax_b.axhline(FLOOR, color=COLORS[name], lw=4 - 1.2 * i, ls="--",
                         label=f"{name}: 0 (bitwise equal)")  # fmt: skip
        else:
            ax_b.scatter(idx, np.maximum(vals, FLOOR), s=3, color=COLORS[name], label=name)
    ax_b.set_yscale("log")
    ax_b.set_ylim(bottom=FLOOR / 3)
    ax_b.set_xlabel("token index")
    ax_b.set_ylabel("per-token max |train - rollout|")
    ax_b.set_title("(b) per-token train vs rollout difference")
    ax_b.legend(fontsize=7, markerscale=3)

    bi = cons["batch_invariance"]
    names = [n for n in (*STACKS, "strict-rows") if n in bi]
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        pos = np.arange(len(TENSORS)) + (i - (len(names) - 1) / 2) * width
        vals = [bi[name][t]["max_abs"] if t in bi[name] else np.nan for t in TENSORS]
        ok = ~np.isnan(vals)
        _logbars(ax_c, pos[ok], np.asarray(vals)[ok], width, FLOOR, color=COLORS.get(name, "#56B4E9"),
                 label=name if name != "strict-rows" else "strict-cuda (per-token rows)")  # fmt: skip
    ax_c.set_xticks(np.arange(len(TENSORS)), TENSORS)
    ax_c.set_ylabel("max abs diff vs full batch (worst over subsets)")
    ax_c.set_title("(c) batch invariance; d_param: micro-batched re-aggregation")
    ax_c.legend(fontsize=8)

    det = cons["param_grad_determinism"]
    xs = np.arange(len(det))
    _logbars(
        ax_d, xs, [d["max_abs"] for d in det.values()], 0.6, FLOOR, color=[COLORS[n] for n in det]
    )
    for xv, d in zip(xs, det.values(), strict=True):
        ax_d.text(xv, max(d["max_abs"], FLOOR) * 1.5, f"{d['not_bitwise_equal_to_first']}/{d['runs'] - 1} runs differ",
                  ha="center", fontsize=8)  # fmt: skip
    ax_d.set_xticks(xs, list(det))
    ax_d.set_ylabel("max |d_param(run i) - d_param(run 0)|")
    ax_d.set_title("(d) parameter-gradient run-to-run determinism")

    for ax in axes.flat:
        ax.grid(True, which="major", axis="y", alpha=0.3)
    fig.text(0.5, 0.005, "Bars annotated 0 are exactly zero (bitwise equal), drawn at the plotting floor. "
             f"T={T}, k={cons['k']}, H={HIDDEN}, bf16.", ha="center", fontsize=8)  # fmt: skip
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_accuracy(acc, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ("out", "d_prefix", "d_block", "d_norm", "d_proj")
    fig, axes = plt.subplots(1, len(acc), figsize=(6.5 * len(acc), 4.5))
    for ax, (dtype, by_stack) in zip(np.atleast_1d(axes), acc.items(), strict=True):
        width = 0.8 / len(by_stack)
        for i, (name, vals) in enumerate(by_stack.items()):
            pos = np.arange(len(keys)) + (i - (len(by_stack) - 1) / 2) * width
            ax.bar(pos, [vals[k] for k in keys], width, color=COLORS[name], label=name)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(keys)), keys)
        ax.set_ylabel("relative L2 error vs FP64")
        ax.set_title(f"{dtype} inputs (T={CONS_T}, k={CONS_K}, H={HIDDEN})")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_perf(perf, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = list(perf)
    fig, axes = plt.subplots(2, len(ks), figsize=(5 * len(ks), 7.5), squeeze=False)
    for col, k in enumerate(ks):
        for row, (key, title) in enumerate(
            (("fwd_ms", "forward"), ("fwdbwd_ms", "forward + backward"))
        ):
            ax = axes[row, col]
            for name in STACKS:
                pts = [(int(t), v) for t, v in perf[k][name][key].items() if v is not None]
                if pts:
                    ax.plot(
                        *zip(*sorted(pts), strict=True), marker="o", color=COLORS[name], label=name
                    )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("tokens T")
            ax.set_ylabel("ms (median)")
            ax.set_title(f"{title}, k={k} (H={HIDDEN}, bf16)")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------- summary
def _fwd_bytes(T, k):
    """Minimum HBM traffic of the forward: read k+1 entries, write the output (bf16)."""
    return T * HIDDEN * 2 * (k + 2)


def _fwdbwd_bytes(T, k, name):
    """Minimum traffic of fwd+bwd: fwd + bwd (read k+2 rows, write k+1 grads). Only strict-cuda
    also writes one FP32 parameter row per token and reads the rows once to reduce them."""
    rows = 4 + 4 if name == "strict-cuda" else 0
    return _fwd_bytes(T, k) + T * HIDDEN * (2 * (k + 2) + 2 * (k + 1) + rows)


def _gbs(ms, nbytes):
    return "-" if ms is None else f"{nbytes / ms / 1e6:.0f}"


ROOFLINE_TS = (8192, 32768)


def _fwd_flops(T, k):
    """6 FLOP per element per entry: v*v + add, v*sw + add, p*v + add."""
    return 6.0 * T * (k + 1) * HIDDEN


def _fwdbwd_flops(T, k):
    """fwd + bwd: dp = g*v + add (2), dv = p*g + csw*sw + cx*v (3 mul + 2 add), dsw row
    csw*v + add (2) = 9 per element per entry, plus the T*H adds of the token reduction."""
    return _fwd_flops(T, k) + 9.0 * T * (k + 1) * HIDDEN + T * HIDDEN


def _roofline_points(perf, key):
    pts = {}
    for k, by_stack in perf.items():
        for T in ROOFLINE_TS:
            for name in STACKS:
                ms = by_stack[name][key].get(str(T))
                if ms is None:
                    continue
                fl, by = (
                    (_fwd_flops(T, k), _fwd_bytes(T, k))
                    if key == "fwd_ms"
                    else (_fwdbwd_flops(T, k), _fwdbwd_bytes(T, k, name))
                )
                pts[(name, k, T)] = RooflinePoint(f"{name} k={k} T={T}", fl, by, ms * 1e-3)
    return pts


def _fmt(v, f="{:.3e}"):
    return "OOM" if v is None else f.format(v)


def _summary_lines(device, acc, cons, perf):
    L = [
        "# Kimi-K3.1 AttnRes mix benchmark",
        "",
        f"Device: {device}; H = {HIDDEN}, bf16 activations, FP32 weights, eps = {EPS}. "
        "native-eager = NeMo AutoModel `_attn_res_core` (verbatim); native-compiled = "
        f"`torch.compile` of it; native-triton = NeMo's own fused Triton kernels (`benchmarks/_nemo_attn_res_triton.py`, verbatim); strict-cuda = `attn-res-cuda-v1` ({backend_name()} kernels).",
        "",
    ]
    if cons:
        L += [
            f"## Train/rollout consistency (T = {cons['tokens']}, k = {cons['k']})",
            "",
            f"### Train (fwd+bwd, full batch) vs rollout (no_grad fwd, slices {cons['rollout_chunks']})",
            "",
            "| pair | mismatch fraction | max abs diff |",
            "|---|---|---|",
        ]
        for n, d in cons["train_vs_rollout"].items():
            L.append(f"| {n} | {d['mismatch']:.3e} | {d['max_abs']:.3e} |")
        L += [
            "",
            f"### Batch invariance (worst over sizes {list(SUBSET_SIZES)} at starts "
            f"{list(SUBSET_STARTS)}; max abs diff / mismatch fraction). `d_param` is the parameter "
            f"gradient of the whole batch vs re-aggregation from micro-batches {cons['micro_chunks']} "
            "(strict-rows: per-token rows concatenated in token order and reduced with "
            "`reduce_rows_fp32`; the strict op's own left-fold kernel is bit-identical to it)",
            "",
            "| stack | out | d_prefix | d_block | d_param |",
            "|---|---|---|---|---|",
        ]
        for n, res in cons["batch_invariance"].items():
            cells = " | ".join(
                f"{res[t]['max_abs']:.3e} / {res[t]['mismatch']:.3e}" if t in res else "-"
                for t in TENSORS
            )
            L.append(f"| {n} | {cells} |")
        L += [
            "",
            f"### Parameter-gradient run-to-run determinism ({DETERMINISM_RUNS} runs, full batch)",
            "",
            "| stack | repeat runs not bitwise equal to first | max abs diff |",
            "|---|---|---|",
        ]
        for n, d in cons["param_grad_determinism"].items():
            L.append(
                f"| {n} | {d['not_bitwise_equal_to_first']} / {d['runs'] - 1} | {d['max_abs']:.3e} |"
            )
        L.append("")
    if acc:
        for dtype, by_stack in acc.items():
            L += [
                f"## Accuracy, relative L2 vs FP64 ({dtype} inputs, T = {CONS_T}, k = {CONS_K})",
                "",
                "| stack | out | d_prefix | d_block | d_norm | d_proj |",
                "|---|---|---|---|---|---|",
            ]
            for n, a in by_stack.items():
                L.append(
                    f"| {n} | {a['out']:.3e} | {a['d_prefix']:.3e} | {a['d_block']:.3e} | "
                    f"{a['d_norm']:.3e} | {a['d_proj']:.3e} |"
                )
            L.append("")
    if perf:
        L += ["## Performance (ms, median; peak MiB = extra memory of one fwd+bwd)", ""]
        L += ["| k | T | impl | fwd ms | fwd GB/s | fwd+bwd ms | fwd+bwd GB/s | fwd+bwd peak MiB | speedup vs native-eager (fwd / fwd+bwd) |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for k, by_stack in perf.items():
            for T in by_stack["strict-cuda"]["fwd_ms"]:
                for n in STACKS:
                    r = by_stack[n]
                    e = by_stack["native-eager"]

                    def sp(key, r=r, e=e, T=T):
                        a, b = e[key].get(T), r[key].get(T)
                        return "-" if a is None or b is None else f"{a / b:.2f}x"

                    L.append(
                        f"| {k} | {T} | {n} | {_fmt(r['fwd_ms'].get(T), '{:.4f}')} | {_gbs(r['fwd_ms'].get(T), _fwd_bytes(int(T), int(k)))} | "
                        f"{_fmt(r['fwdbwd_ms'].get(T), '{:.4f}')} | {_gbs(r['fwdbwd_ms'].get(T), _fwdbwd_bytes(int(T), int(k), n))} | "
                        f"{_fmt(r['fwdbwd_peak_mib'].get(T), '{:.0f}')} | {sp('fwd_ms')} / {sp('fwdbwd_ms')} |"
                    )
        L.append("")
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-attnres")
    ap.add_argument("--quick", action="store_true", help="smaller shapes and fewer repeats")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    global CONS_T, DETERMINISM_RUNS
    if args.quick:
        CONS_T, DETERMINISM_RUNS = 1536, 4
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name()
    acc = cons = perf = None
    extra = []
    if not args.skip_ablation:
        stacks = {"native-eager": _native_eager, "native-compiled": _make_native_compiled(),
                  "native-triton": _native_triton, "strict-cuda": _strict}  # fmt: skip
        acc = _accuracy(stacks, CONS_T)
        cons, per_token = _consistency(stacks, CONS_T, DETERMINISM_RUNS)
        (out_dir / "ablation.json").write_text(
            json.dumps(
                {
                    "device": device,
                    "strict_backend": backend_name(),
                    "accuracy_rel_l2_vs_fp64": acc,
                    "consistency": cons,
                },
                indent=2,
            )
        )
        _plot_consistency(cons, per_token, out_dir / "attnres-consistency.png")
        _plot_accuracy(acc, out_dir / "attnres-accuracy.png")
    if not args.skip_perf:
        roofs = device_roofs()
        perf = _perf(args.quick)
        bw = measured_copy_bandwidth()
        (out_dir / "perf.json").write_text(
            json.dumps(
                {
                    "device": device,
                    "strict_backend": backend_name(),
                    "hidden": HIDDEN,
                    "measured_copy_bw_Bps": bw,
                    "perf": perf,
                },
                indent=2,
            )
        )
        _plot_perf(perf, out_dir / "attnres-perf.png")
        roof_lines = [
            "## Roofline (memory-bound op; roof = measured device copy bandwidth "
            f"{bw / 1e12:.2f} TB/s, datasheet {roofs.hbm_bytes_per_s / 1e12:.2f} TB/s)",
            "",
            "FLOP model: forward 6 per element per entry (6*T*(k+1)*H); fwd+bwd 15 per element per "
            "entry plus T*H adds of the token reduction. Bytes are the compulsory HBM traffic "
            "(bf16 activations, FP32 parameter rows): forward reads (k+1)*T*H and writes T*H "
            "values; backward reads (k+2)*T*H and writes (k+1)*T*H grads; strict-cuda also writes "
            "T*H FP32 rows and its reduction reads them once.",
            "",
        ]
        for key, tag, png in (
            ("fwd_ms", "Forward", "attnres-roofline.png"),
            ("fwdbwd_ms", "Forward + backward", "attnres-roofline-fwdbwd.png"),
        ):
            pts = _roofline_points(perf, key)
            if not pts:
                continue
            plot_roofline(
                list(pts.values()),
                out_dir / png,
                roofs=roofs,
                measured_bw=bw,
                title=f"{tag} roofline, AttnRes mix (H={HIDDEN}, bf16), {device}",
            )
            rows = roofline_rows(list(pts.values()), roofs, bw)
            roof_lines += [f"### {tag}", "", *roofline_markdown(rows), ""]
        extra = roof_lines
    lines = _summary_lines(device, acc, cons, perf) + extra
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
