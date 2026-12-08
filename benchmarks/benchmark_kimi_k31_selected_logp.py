# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 selected-token logp: native trainer / rollout vs k31-selected-logp-v1 (#924 item 26).

Arms (LM head [163840, 7168] BF16, synthetic values; vocab-parallel TP emulated on one GPU by
running every rank's shard and replaying the collective in rank order):

* ``sglang``   native rollout. Miles' score-centering recipe forces ``--enable-fp32-lm-head``:
               ``torch.mm(h, W_r.T, out_dtype=fp32)`` per shard, logits all-gathered,
               ``log_softmax`` over the vocabulary (sglang@9e29fd260f8b logits_processor.py).
* ``megatron`` native trainer. Miles score centering keeps BF16 logits (``fp32_output=False``)
               and computes ``z_t - max - log(sum exp(z - max))`` with all-reduces over TP
               (miles@e48b55133a96 score_centering/selected_log_probs.py).
* ``strict-tp`` the existing strict TP entry ``sm90_deterministic_linear_logp_tp``: det-GEMM
               BF16 logits, per-rank (target logit, lse) merged in rank order. At TP 1 the
               strict entry is the fused kernel, so this arm starts at TP 2.
* ``k31``      ``k31-selected-logp-v1``: fused SM90 kernel, per-split partials, global split fold.

Run on an SM90 GPU from the repo root:
``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_selected_logp.py``. ``--perf`` adds timings;
do not use it on a shared GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

V, D = 163840, 7168
TPS = (1, 2, 4, 8)
ARMS = ("sglang", "megatron", "strict-tp", "k31")
CHECKPOINT = "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16"


def _C():
    from rl_engine.backends.extension import _C

    return _C


def shards(w, tp):
    width = V // tp
    return [w[r * width : (r + 1) * width].contiguous() for r in range(tp)]


def logp_sglang(h, w, t, tp):
    z = torch.cat([torch.mm(h, ws.T, out_dtype=torch.float32) for ws in shards(w, tp)], 1)
    return torch.log_softmax(z, -1).gather(1, t[:, None]).squeeze(1)


def logp_megatron(h, w, t, tp, *, grad=False):
    """Miles ``_SelectedLogProbs`` forward over BF16 logits; all-reduces in rank order."""
    width = V // tp
    zs = [F.linear(h, ws).float() for ws in shards(w, tp)]
    maximum = zs[0].amax(-1, keepdim=True)
    for z in zs[1:]:
        maximum = torch.maximum(maximum, z.amax(-1, keepdim=True))
    den = None
    sel = None
    for r, z in enumerate(zs):
        d = (z - maximum).exp().sum(-1, keepdim=True)
        local = t - r * width
        owned = (local >= 0) & (local < width)
        s = torch.where(owned[:, None], z.gather(-1, local.clamp(0, width - 1)[:, None]), 0.0)
        den = d if den is None else den + d
        sel = s if sel is None else sel + s
    return (sel - maximum - den.log()).squeeze(1)


def logp_strict_tp(h, w, t, tp):
    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear
    from rl_engine.backends.cuda.logprob.ordered_merge import ordered_logp_merge

    width = V // tp
    zts, lses = [], []
    for r, ws in enumerate(shards(w, tp)):
        z = det_gemm_linear(h, ws).contiguous()
        zt, lse = _C().linear_logp_local_bf16_forward(z, t, r * width)
        zts.append(zt)
        lses.append(lse)
    return ordered_logp_merge(torch.stack(lses).contiguous(), torch.stack(zts).contiguous())[0]


def logp_k31(h, w, t, tp):
    C = _C()
    width = V // tp
    parts = [
        C.fused_linear_logp_sm90_split_partials(h, ws, t, r * width, 64 // tp, None, -1, False)
        for r, ws in enumerate(shards(w, tp))
    ]
    return C.fused_linear_logp_sm90_combine(*[torch.cat([p[i] for p in parts]) for i in range(3)])[
        0
    ]


RUN = {
    "sglang": logp_sglang,
    "megatron": logp_megatron,
    "strict-tp": logp_strict_tp,
    "k31": logp_k31,
}


def arm_tps(arm):
    return TPS[1:] if arm == "strict-tp" else TPS


def stats(a, b):
    d = (a.double() - b.double()).abs()
    return {"mismatch": round((a != b).float().mean().item(), 6), "max_abs": d.max().item()}


def fp64_logp(h, w, t):
    z = torch.cat([h.double() @ w[v : v + 16384].double().T for v in range(0, V, 16384)], 1)
    return z.gather(1, t[:, None]).squeeze(1) - torch.logsumexp(z, -1)


def k31_grad(h, w, t, contract):
    from rl_engine.ops.logprob.k31_selected_logp import k31_selected_logp

    h = h.clone().requires_grad_(True)
    k31_selected_logp(h, w, t, contract=contract)[0].sum().backward()
    return h.grad


def megatron_grad(h, w, t):
    h = h.clone().requires_grad_(True)
    logp_megatron(h, w, t, 1).sum().backward()
    return h.grad


@torch.no_grad()
def run_consistency(rows, decode_rows, seed=0):
    from rl_engine.contracts.operators.selected_logp import (
        k31_pinned_config,
        kimi_k31_selected_logp_contract,
    )

    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(V, D, device="cuda", generator=g) * 0.02).bfloat16()
    h = torch.randn(rows, D, device="cuda", generator=g).bfloat16()
    t = torch.randint(0, V, (rows,), device="cuda", generator=g)
    ref = fp64_logp(h, w, t)
    out = {
        "device": torch.cuda.get_device_name(),
        "checkpoint": CHECKPOINT,
        "rows": rows,
        "decode_rows": decode_rows,
        "weight": "randn * 0.02 (BF16), hidden randn (BF16)",
        "arms": {},
    }
    results = {}
    for arm in ARMS:
        a = {"tp": {}}
        for tp in arm_tps(arm):
            results[arm, tp] = RUN[arm](h, w, t, tp)
            err = (results[arm, tp].double() - ref).abs()
            a["tp"][str(tp)] = {
                "max_abs_vs_fp64": err.max().item(),
                "mean_abs_vs_fp64": err.mean().item(),
            }
        base_tp = arm_tps(arm)[0]
        base = results[arm, base_tp]
        for tp in arm_tps(arm)[1:]:
            a["tp"][str(tp)]["vs_own_base_tp"] = stats(results[arm, tp], base)
        dec = torch.cat(
            [RUN[arm](h[i : i + 1], w, t[i : i + 1], base_tp) for i in range(decode_rows)]
        )
        a["decode_vs_prefill"] = stats(dec, base[:decode_rows])
        out["arms"][arm] = a
    out["pairs"] = {
        "native train TP1 vs rollout TP1 (megatron vs sglang)": stats(
            results["megatron", 1], results["sglang", 1]
        ),
        "native train TP4 vs rollout TP8": stats(results["megatron", 4], results["sglang", 8]),
        "strict-tp train TP4 vs rollout TP8": stats(
            results["strict-tp", 4], results["strict-tp", 8]
        ),
        "strict-tp TP2 vs fused strict TP1": stats(results["strict-tp", 2], results["k31", 1]),
        "k31 train TP4 vs rollout TP8": stats(results["k31", 4], results["k31", 8]),
        "k31 train TP1 vs rollout TP8": stats(results["k31", 1], results["k31", 8]),
    }
    contract = kimi_k31_selected_logp_contract(k31_pinned_config())
    n = min(rows, 64)
    with torch.enable_grad():
        bwd = {}
        for name, fn in (
            ("k31", lambda x, y: k31_grad(x, w, y, contract)),
            ("megatron", lambda x, y: megatron_grad(x, w, y)),
        ):
            full = fn(h[:n], t[:n])
            dec = torch.cat([fn(h[i : i + 1], t[i : i + 1]) for i in range(decode_rows)])
            rows_bad = (dec != full[:decode_rows]).any(-1).float().mean().item()
            bwd[name] = {
                "decode_vs_prefill": {**stats(dec, full[:decode_rows]), "row_mismatch": rows_bad}
            }
        # FP64 dL/dhidden of sum(logp), vocab-chunked (a full FP64 head would be 9.4 GB)
        h64 = h[:16].double()
        z = torch.cat([h64 @ w[v : v + 16384].double().T for v in range(0, V, 16384)], 1)
        dz = -torch.softmax(z, -1)
        dz[torch.arange(16), t[:16]] += 1.0
        ref_grad = sum(dz[:, v : v + 16384] @ w[v : v + 16384].double() for v in range(0, V, 16384))
        for name, fn in (
            ("k31", lambda x, y: k31_grad(x, w, y, contract)),
            ("megatron", lambda x, y: megatron_grad(x, w, y)),
        ):
            gr = fn(h[:16], t[:16]).double()
            bwd[name]["rel_max_err_vs_fp64"] = (
                (gr - ref_grad).abs().max() / ref_grad.abs().max()
            ).item()
    out["backward_dhidden"] = bwd
    return out


def bench_ms(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


def run_perf(rows_list=(1, 128, 1024, 4096)):
    from rl_engine.contracts.operators.selected_logp import (
        k31_pinned_config,
        kimi_k31_selected_logp_contract,
    )

    contract = kimi_k31_selected_logp_contract(k31_pinned_config())
    w = (torch.randn(V, D, device="cuda") * 0.02).bfloat16()
    perf = {"device": torch.cuda.get_device_name(), "fwd_ms": {}, "fwd_bwd_ms": {}}
    for n in rows_list:
        h = torch.randn(n, D, device="cuda").bfloat16()
        t = torch.randint(0, V, (n,), device="cuda")
        with torch.no_grad():
            perf["fwd_ms"][str(n)] = {
                arm: bench_ms(lambda arm=arm, h=h, t=t: RUN[arm](h, w, t, 1))
                for arm in ("sglang", "megatron", "k31")
            }
        perf["fwd_bwd_ms"][str(n)] = {
            "k31": bench_ms(lambda h=h, t=t: k31_grad(h, w, t, contract), iters=3, warmup=1),
            "megatron": bench_ms(lambda h=h, t=t: megatron_grad(h, w, t), iters=3, warmup=1),
        }
    return perf


def _fmt(s):
    return f"{100 * s['mismatch']:.1f}% / {s['max_abs']:.1e}"


def write_summary(res, path):
    L = [f"### Kimi-K3.1 selected-token logp ({res['device']})", ""]
    L.append(
        f"Checkpoint `{res['checkpoint']}` shape [163840, 7168]; values: {res['weight']}; "
        f"{res['rows']} tokens, decode = {res['decode_rows']} tokens one at a time. "
        "Cells: `token mismatch / max |diff|`."
    )
    L += [
        "",
        "| arm | max err vs FP64 (TP1 or TP2) | decode vs prefill | TP2 / TP4 / TP8 vs own base |",
        "|---|---|---|---|",
    ]
    for arm, a in res["arms"].items():
        tps = a["tp"]
        base = tps[next(iter(tps))]
        cross = " ; ".join(
            _fmt(tps[k]["vs_own_base_tp"]) for k in tps if "vs_own_base_tp" in tps[k]
        )
        dec = _fmt(a["decode_vs_prefill"])
        L.append(f"| {arm} | {base['max_abs_vs_fp64']:.1e} | {dec} | {cross or '-'} |")
    L += ["", "| train vs rollout | mismatch / max |diff| |", "|---|---|"]
    L += [f"| {k} | {_fmt(v)} |" for k, v in res["pairs"].items()]
    L += [
        "",
        "Input gradient (dL/dhidden):",
        "",
        "| arm | decode vs prefill (rows) | rel. max err vs FP64 |",
        "|---|---|---|",
    ]
    for k, v in res["backward_dhidden"].items():
        rows = 100 * v["decode_vs_prefill"]["row_mismatch"]
        L.append(f"| {k} | {rows:.0f}% | {v['rel_max_err_vs_fp64']:.1e} |")
    open(path, "w").write("\n".join(L) + "\n")


def plot(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"sglang": "#4C72B0", "megatron": "#DD8452", "strict-tp": "#8172B2", "k31": "#55A868"}

    def label(ax, bars, fmt, horizontal=False):
        # Zero bars are invisible; print every value so 0 reads as 0, not as missing.
        for b in bars:
            v = b.get_width() if horizontal else b.get_height()
            if horizontal:
                ax.text(v + 1, b.get_y() + b.get_height() / 2, fmt(v), va="center", fontsize=8)
            else:
                ax.text(
                    b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom", fontsize=8
                )

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    arms = list(res["arms"])
    errs = [res["arms"][a]["tp"][next(iter(res["arms"][a]["tp"]))]["max_abs_vs_fp64"] for a in arms]
    label(ax[0, 0], ax[0, 0].bar(arms, errs, color=[colors[a] for a in arms]), "{:.1e}".format)
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_title("(a) max |logp - FP64|")
    dec = [100 * res["arms"][a]["decode_vs_prefill"]["mismatch"] for a in arms]
    label(ax[0, 1], ax[0, 1].bar(arms, dec, color=[colors[a] for a in arms]), "{:.1f}%".format)
    ax[0, 1].set_title("(b) decode vs prefill: tokens that differ (%)")
    ax[0, 1].set_ylim(0, 105)
    width = 0.2
    for i, a in enumerate(arms):
        tps = res["arms"][a]["tp"]
        ks = [k for k in tps if "vs_own_base_tp" in tps[k]]
        xs = [TPS.index(int(k)) + (i - 1.5) * width for k in ks]
        bars = ax[1, 0].bar(
            xs,
            [100 * tps[k]["vs_own_base_tp"]["mismatch"] for k in ks],
            width,
            label=a,
            color=colors[a],
        )
        label(ax[1, 0], bars, "{:.0f}".format)
    ax[1, 0].set_xticks(range(1, len(TPS)), [f"TP{tp}" for tp in TPS[1:]])
    ax[1, 0].set_title("(c) vs the same arm at TP1 (strict-tp: TP2): tokens that differ (%)")
    ax[1, 0].set_ylim(0, 105)
    ax[1, 0].legend()
    pairs = list(res["pairs"])
    bars = ax[1, 1].barh(
        range(len(pairs)),
        [100 * res["pairs"][p]["mismatch"] for p in pairs],
        color=["#DD8452", "#DD8452", "#8172B2", "#8172B2", "#55A868", "#55A868"],
    )
    label(ax[1, 1], bars, "{:.1f}%".format, horizontal=True)
    ax[1, 1].set_yticks(range(len(pairs)), pairs, fontsize=8)
    ax[1, 1].set_xlim(0, 115)
    ax[1, 1].set_title("(d) train vs rollout: tokens that differ (%)")
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.suptitle("Kimi-K3.1 selected-token logp, LM head [163840, 7168]")
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-selected-logp")
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--decode-rows", type=int, default=32)
    ap.add_argument("--perf", action="store_true", help="add timings (dedicated GPU only)")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "consistency.json")
    if args.plot_only:
        res = json.load(open(path))
    else:
        res = run_consistency(args.rows, args.decode_rows)
        if args.perf:
            res["perf"] = run_perf()
        open(path, "w").write(json.dumps(res, separators=(",", ":")) + "\n")
    write_summary(res, os.path.join(args.out_dir, "summary.md"))
    plot(res, os.path.join(args.out_dir, "selected-logp-consistency.png"))


if __name__ == "__main__":
    main()
