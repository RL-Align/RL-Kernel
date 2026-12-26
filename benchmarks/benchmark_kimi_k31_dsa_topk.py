# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA top-k: train/rollout consistency ablation + performance.

RFC #924 work item 16 (``dsa_topk_exact``) and the ablation counterpart (item 47 style).

Part A builds indexer scores with the NeMo AutoModel ``KimiDSAIndexer`` formula
(``sum_h relu(q_h . k) * w_h``, 32 heads x 128, causal) on a synthetic activation pattern that
yields the exact-zero ties ReLU produces, then compares the *train* selection (NeMo-style
``torch.topk`` over 2048-query chunks) with the *rollout* selection (one ``torch.topk`` per
decode token) against the strict ``stable_topk`` in both roles. The same score matrix feeds
every selector, so differences come from the selection alone. Part B times decode and prefill
selection. Part C renders PNGs and a markdown summary.

Run from the repo root: ``PYTHONPATH=. python benchmarks/benchmark_kimi_k31_dsa_topk.py``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from benchmarks.common.roofline import (
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.contracts.operators.dsa_topk import DSATopKContract
from rl_engine.ops.attention.dsa_topk import (
    dsa_topk_decode,
    dsa_topk_prefill,
    dsa_topk_select,
    packed_causal_ranges,
    sort_indices_ascending,
)

DEV = "cuda"
TOPK = 2048
HEADS = 32
HEAD_DIM = 128
CHUNK = 2048  # NeMo KimiDSAIndexer._query_chunk_size
ACTIVE_FRACTION = 0.25  # share of keys any query head fires on; the rest score exactly 0
ATT_DIM = 64
CONTRACT = DSATopKContract(top_k=TOPK)
COLORS = {"native": "#d1495b", "cross": "#edae49", "strict": "#00798c"}
LABELS = {
    "native": "torch.topk train vs torch.topk rollout",
    "cross": "torch.topk train vs stable_topk rollout",
    "strict": "stable_topk train vs stable_topk rollout",
}
STACKS = tuple(LABELS)


# --------------------------------------------------------------------------- scores


def make_scores(T, seed=0):
    """Causal indexer scores ``[T, T]`` (FP32, ``-inf`` above the diagonal) via the NeMo formula.

    Keys are "active" (+u, share ACTIVE_FRACTION) or "inactive" (-u); every head's logit of an
    inactive key is negative, so ReLU zeroes it and the row score is exactly 0 (a tie group).
    """
    gen = torch.Generator(device=DEV).manual_seed(seed)
    u = torch.randn(HEAD_DIM, generator=gen, device=DEV)
    u = u / u.norm()
    sign = torch.where(torch.rand(T, generator=gen, device=DEV) < ACTIVE_FRACTION, 1.0, -1.0)
    k = sign[:, None] * u + 0.1 * torch.randn(T, HEAD_DIM, generator=gen, device=DEV)
    q = u + 0.1 * torch.randn(T, HEADS, HEAD_DIM, generator=gen, device=DEV)
    w = torch.randn(T, HEADS, generator=gen, device=DEV) * (HEAD_DIM * HEADS) ** -0.5
    scores = torch.empty(T, T, device=DEV, dtype=torch.float32)
    for s in range(0, T, 512):
        e = min(s + 512, T)
        acc = torch.zeros(e - s, T, device=DEV, dtype=torch.float32)
        for h in range(HEADS):  # same accumulation as KimiDSAIndexer.select
            acc.addcmul_((q[s:e, h] @ k.T).relu_(), w[s:e, h, None])
        scores[s:e] = acc
    causal = torch.ones(T, T, dtype=torch.bool, device=DEV).tril_()
    return scores.masked_fill_(~causal, float("-inf"))


# --------------------------------------------------------------------------- selectors


def native_train(scores):
    """NeMo ``select``: ``topk`` per 2048-query chunk, keep finite picks. Returns [T, TOPK] (-1 pad)
    sorted ascending, plus the k-th value per query (``-inf`` if fewer than TOPK visible)."""
    T = scores.shape[0]
    out = torch.full((T, TOPK), -1, dtype=torch.int32, device=DEV)
    kth = torch.full((T,), float("-inf"), device=DEV)
    for s in range(0, T, CHUNK):
        e = min(s + CHUNK, T)
        if e <= TOPK:  # every visible key fits: NeMo selects all of them
            tk_i = torch.arange(e, device=DEV).expand(e - s, e)
            vals = scores[s:e, :e].gather(1, tk_i)
            idx = torch.where(vals.isfinite(), tk_i, -1)
            out[s:e, :e] = idx.to(torch.int32)
            continue
        top = scores[s:e, :e].topk(TOPK, dim=-1)
        out[s:e] = torch.where(top.values.isfinite(), top.indices, -1).to(torch.int32)
        kth[s:e] = top.values[:, -1]
    return sort_indices_ascending(out), kth


def native_rollout(scores):
    """Per-token decode: ``torch.topk`` over the visible history of one row."""
    T = scores.shape[0]
    out = torch.full((T, TOPK), -1, dtype=torch.int32, device=DEV)
    for t in range(T):
        n = t + 1
        row = scores[t : t + 1, :n]  # [1, n]: a batch-1 decode call
        idx = torch.arange(n, device=DEV) if n <= TOPK else row.topk(TOPK, dim=-1).indices[0]
        out[t, : idx.numel()] = idx.to(torch.int32)
    return sort_indices_ascending(out)


def strict_train(scores):
    cu = torch.tensor([0, scores.shape[0]], dtype=torch.int64)
    return sort_indices_ascending(dsa_topk_prefill(scores, cu, contract=CONTRACT))


def strict_rollout(scores):
    T = scores.shape[0]
    out = torch.full((T, TOPK), -1, dtype=torch.int32, device=DEV)
    for t in range(T):
        n = t + 1
        lens = torch.tensor([n], dtype=torch.int32, device=DEV)
        out[t] = dsa_topk_decode(scores[t : t + 1, :n], lens, contract=CONTRACT)[0]
    return sort_indices_ascending(out)


# --------------------------------------------------------------------------- metrics


def to_mask(idx, T):
    """Boolean selection mask [Q, T] from padded sorted indices."""
    m = torch.zeros(idx.shape[0], T + 1, dtype=torch.bool, device=DEV)
    m.scatter_(1, torch.where(idx >= 0, idx.long(), T), True)
    return m[:, :T]


def set_diff(a, b, T):
    ma, mb = to_mask(a, T), to_mask(b, T)
    differ = ma != mb
    per_query = differ.sum(1)  # |A xor B| keys
    qdiff = per_query > 0
    res = dict(
        queries=int(a.shape[0]),
        queries_differing=int(qdiff.sum()),
        fraction_queries_differing=float(qdiff.float().mean()),
        total_differing_keys=int((ma & ~mb).sum()),  # picked by A, not by B
        per_query_differing_keys=(ma & ~mb).sum(1).tolist(),
        first_divergent_query=None,
        first_divergent_key=None,
    )
    if bool(qdiff.any()):
        q = int(qdiff.nonzero()[0])
        res["first_divergent_query"] = q
        res["first_divergent_key"] = int(differ[q].nonzero()[0])
    return res


def tie_stats(scores, kth):
    """Queries whose top-k cutoff splits a group of equal scores."""
    T = scores.shape[0]
    visible = torch.arange(1, T + 1, device=DEV)
    valid = (visible > TOPK) & torch.isfinite(kth)
    ge = (scores >= kth[:, None]).sum(1)  # candidates at or above the cutoff value
    gt = (scores > kth[:, None]).sum(1)
    group = ge - gt  # size of the tie group at the cutoff value
    straddle = valid & (ge > TOPK)
    return dict(
        queries_with_more_than_topk_visible=int(valid.sum()),
        straddling_queries=int(straddle.sum()),
        straddling_fraction=float(straddle.sum() / valid.sum().clamp_min(1)),
        cutoff_group_size_mean=float(group[straddle].float().mean()) if straddle.any() else 0.0,
        cutoff_group_size_max=int(group[straddle].max()) if straddle.any() else 0,
        cutoff_value_zero_fraction=(
            float((kth[straddle] == 0).float().mean()) if straddle.any() else 0.0
        ),
        per_query_group=torch.where(straddle, group, 0).tolist(),
    )


def toy_attention(idx, att, T):
    """Softmax over the selected keys' dot products (single head, dim ATT_DIM)."""
    q, k, v = att
    out = torch.empty(T, ATT_DIM, device=DEV, dtype=torch.float32)
    for s in range(0, T, 256):
        e = min(s + 256, T)
        ix = idx[s:e].long()
        pad = ix < 0
        ix = ix.clamp_min(0)
        logit = torch.einsum("qd,qkd->qk", q[s:e], k[ix]) / math.sqrt(ATT_DIM)
        p = torch.softmax(logit.masked_fill(pad, float("-inf")), dim=-1)
        out[s:e] = torch.einsum("qk,qkd->qd", p, v[ix])
    return out


def attention_diff(a, b):
    d = (a - b).abs().amax(1)
    return dict(
        fraction_queries_differing=float((a != b).any(1).float().mean()),
        max_abs=float(d.max()),
        mean_abs_per_query=float(d.mean()),
        per_query_max_abs=d.tolist(),
    )


# --------------------------------------------------------------------------- Part A


def run_ablation(lengths):
    res = {"lengths": lengths, "runs": {}}
    for T in lengths:
        print(f"[ablation] T={T}", flush=True)
        scores = make_scores(T, seed=T)
        gen = torch.Generator(device=DEV).manual_seed(1)
        att = tuple(torch.randn(T, ATT_DIM, generator=gen, device=DEV) for _ in range(3))
        n_train, kth = native_train(scores)
        n_roll = native_rollout(scores)
        s_train, s_roll = strict_train(scores), strict_rollout(scores)
        entry = dict(
            ties=tie_stats(scores, kth),
            native=set_diff(n_train, n_roll, T),
            strict=set_diff(s_train, s_roll, T),
            cross=set_diff(n_train, s_roll, T),
            strict_run_to_run_equal=bool(torch.equal(s_train, strict_train(scores))),
            zero_score_fraction=float((scores[scores.isfinite()] == 0).float().mean()),
        )
        outs = {n: toy_attention(i, att, T) for n, i in
                (("nt", n_train), ("nr", n_roll), ("st", s_train), ("sr", s_roll))}  # fmt: skip
        entry["attention"] = dict(
            native=attention_diff(outs["nt"], outs["nr"]),
            cross=attention_diff(outs["nt"], outs["sr"]),
            strict=attention_diff(outs["st"], outs["sr"]),
        )
        res["runs"][str(T)] = entry
        nat, st = entry["native"], entry["strict"]
        print(
            f"  native: {nat['queries_differing']}/{T} queries differ, "
            f"{nat['total_differing_keys']} keys, first q={nat['first_divergent_query']} "
            f"key={nat['first_divergent_key']}; "
            f"cross: {entry['cross']['queries_differing']} differ, "
            f"{entry['cross']['total_differing_keys']} keys; "
            f"strict: {st['queries_differing']} differ; "
            f"straddle {entry['ties']['straddling_queries']}/"
            f"{entry['ties']['queries_with_more_than_topk_visible']}",
            flush=True,
        )
        del scores, outs
        torch.cuda.empty_cache()
    return res


# --------------------------------------------------------------------------- Part B


def safe(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - record, never crash the sweep
        torch.cuda.empty_cache()
        return f"error: {type(exc).__name__}: {str(exc)[:160]}"


def bench_ms(fn):
    import triton.testing

    return float(triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median"))


def torch_topk_chunked(scores):
    """Raw NeMo-style selection cost: ``torch.topk`` per 2048-query chunk, no post-processing."""
    for s in range(0, scores.shape[0], CHUNK):
        e = min(s + CHUNK, scores.shape[0])
        if e > TOPK:
            scores[s:e, :e].topk(TOPK, dim=-1)


def run_perf(quick):
    Ns = [1, 8] if quick else [1, 8, 32, 128]
    Ws = [8192] if quick else [8192, 32768, 65536, 131072]
    Ts = [3072] if quick else [4096, 8192, 16384]
    perf = dict(decode={}, prefill={}, threads={})
    for W in Ws:
        for N in Ns:
            x = torch.randn(N, W, device=DEV).relu_()
            lens = torch.full((N,), W, dtype=torch.int32, device=DEV)
            zeros, out = torch.zeros_like(lens), torch.empty(N, TOPK, dtype=torch.int32, device=DEV)
            row = perf["decode"].setdefault(f"N={N} W={W}", {})
            buffers = (x.new_empty(N, TOPK), torch.empty_like(out, dtype=torch.long))
            row["torch.topk"] = safe(
                lambda x=x, buffers=buffers: bench_ms(
                    lambda: torch.topk(x, TOPK, dim=-1, out=buffers)
                )
            )
            kw = dict(contract=CONTRACT, out=out, zero_starts=zeros, check_ranges=False)
            row["stable_topk"] = safe(
                lambda x=x, lens=lens, kw=kw: bench_ms(lambda: dsa_topk_decode(x, lens, **kw))
            )
            sweep = perf["threads"].setdefault(f"N={N} W={W}", {})
            for th in (0, 256, 512, 1024):
                sweep[str(th or "auto")] = safe(
                    lambda th=th, x=x, lens=lens, out=out, zeros=zeros: bench_ms(
                        lambda: dsa_topk_decode(x, lens, contract=CONTRACT, out=out, threads=th,
                                                zero_starts=zeros, check_ranges=False)
                    )  # fmt: skip
                )
            sweep["hbm_floor_1pass"] = N * W * 4 / device_roofs().hbm_bytes_per_s * 1e3
            print(f"[perf] decode N={N} W={W}: {row}", flush=True)
    for T in Ts:
        scores = make_scores(T, seed=T)
        starts, ends, _ = packed_causal_ranges(torch.tensor([0, T]), device=DEV)
        row = perf["prefill"].setdefault(f"T={T}", {})
        row["torch.topk (2048-query chunks)"] = safe(
            lambda scores=scores: bench_ms(lambda: torch_topk_chunked(scores))
        )
        row["stable_topk"] = safe(
            lambda scores=scores, starts=starts, ends=ends: bench_ms(
                lambda: dsa_topk_select(scores, starts, ends, contract=CONTRACT, check_ranges=False)
            )
        )
        print(f"[perf] prefill T={T}: {row}", flush=True)
        torch.cuda.empty_cache()
    return perf


# --------------------------------------------------------------------------- Part C


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def style():
    plt = _pyplot()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "font.size": 9})  # fmt: skip


def geom_title(what):
    return (
        f"{what}\ntop-k={TOPK}, {HEADS} heads x {HEAD_DIM}, {ACTIVE_FRACTION:.0%} active keys, "
        f"{torch.cuda.get_device_name()}"
    )


def plot_consistency(abl, path):
    plt = _pyplot()
    runs = abl["runs"]
    lengths = list(runs)
    big = lengths[-1]
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))

    ax = axs[0, 0]
    xs = np.arange(len(lengths))
    for j, name in enumerate(STACKS):
        vals = [runs[L][name]["fraction_queries_differing"] for L in lengths]
        bars = ax.bar(xs + (j - 1) * 0.27, [max(v, 1e-6) for v in vals], 0.27,
                      color=COLORS[name], label=LABELS[name])  # fmt: skip
        for b, v in zip(bars, vals, strict=True):
            ax.annotate(f"{v:.3f}" if v else "0", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=9)  # fmt: skip
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"T={L}" for L in lengths])
    ax.set_ylabel("queries whose selected SET differs")
    ax.legend(fontsize=8)
    ax.set_title("(a) queries with a different selected set")

    ax = axs[0, 1]
    for name in STACKS:
        y = np.array(runs[big][name]["per_query_differing_keys"], dtype=float)
        ax.plot(np.where(y > 0, y, 0.5), ".", ms=2, color=COLORS[name], alpha=0.6,
                label=f"{LABELS[name]}: {int(y.sum())} keys")  # fmt: skip
    ax.set_yscale("log")
    ax.set_xlabel("query position")
    ax.set_ylabel("keys picked by train but not rollout (0.5 = none)")
    ax.legend(fontsize=8)
    ax.set_title(f"(b) per-query differing keys, T={big}")

    ax = axs[1, 0]
    g = np.array(runs[big]["ties"]["per_query_group"], dtype=float)
    ax.plot(np.where(g > 0, g, np.nan), ".", ms=2, color="#555555")
    ax.axvline(TOPK, color="k", lw=0.8, ls="--")
    ax.set_yscale("log")
    t = runs[big]["ties"]
    ax.set_xlabel("query position (dashed: top-k visible keys)")
    ax.set_ylabel("tied keys at the cutoff score")
    ax.set_title(
        f"(c) tie group straddling the top-k cutoff, T={big}: "
        f"{t['straddling_queries']}/{t['queries_with_more_than_topk_visible']} queries"
    )

    ax = axs[1, 1]
    for name in STACKS:
        a = runs[big]["attention"][name]
        y = np.array(a["per_query_max_abs"])
        floor = 1e-9
        if (y > 0).any():
            ax.plot(np.where(y > 0, y, floor), ".", ms=2, color=COLORS[name], alpha=0.6,
                    label=f"{LABELS[name]}: {a['fraction_queries_differing']:.1%} queries differ")  # fmt: skip  # noqa: E501
        else:
            ax.plot(np.full(len(y), floor), "-", lw=2, color=COLORS[name],
                    label=f"{LABELS[name]}: 0 (bitwise equal)")  # fmt: skip
    ax.set_yscale("log")
    ax.set_xlabel("query position")
    ax.set_ylabel("max |attn_train - attn_rollout|")
    ax.legend(fontsize=8)
    ax.set_title(f"(d) toy sparse-attention output over selected keys, T={big}")
    fig.suptitle(geom_title("DSA top-k: train (chunked) vs rollout (token decode) consistency"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_perf(perf, path):
    plt = _pyplot()
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    for ax, key, title in ((axs[0], "decode", "decode: one query row per sequence"),
                           (axs[1], "prefill", "prefill: causal sequence, all rows")):  # fmt: skip
        cases = list(perf[key])
        impls = list(next(iter(perf[key].values())))
        xs = np.arange(len(cases))
        w = 0.8 / len(impls)
        for j, impl in enumerate(impls):
            ys = [perf[key][c][impl] if isinstance(perf[key][c][impl], float) else np.nan
                  for c in cases]  # fmt: skip
            ax.bar(xs + (j - (len(impls) - 1) / 2) * w, ys, w, label=impl,
                   color="#d1495b" if impl.startswith("torch") else "#00798c")  # fmt: skip
        ax.set_yscale("log")
        ax.set_xticks(xs, cases, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("ms (median)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle(geom_title("DSA top-k latency: stable_topk vs torch.topk"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def roofline_points(perf):
    """Model one read per scanned score and the actual outputs of each implementation.

    flops = 1 comparison per scanned score element (rounded up to ``top_k`` is not counted).
    """
    pts = []
    impls = {"torch.topk": "torch.topk", "stable_topk": "stable_topk"}
    for case, row in perf["decode"].items():
        n, w = (int(t.split("=")[1]) for t in case.split())
        if n not in (1, 128) or w not in (8192, 65536, 131072):
            continue
        for key, name in impls.items():
            if isinstance(row[key], float):
                scanned = n * w
                # torch.topk writes FP32 values and int64 indices, without range inputs.
                per_row = TOPK * 12 if key == "torch.topk" else 8 + TOPK * 4
                nbytes = scanned * 4 + n * per_row
                pts.append(RooflinePoint(f"{name} decode N={n} W={w // 1024}K", scanned, nbytes,
                                         row[key] / 1e3))  # fmt: skip
    for case, row in perf["prefill"].items():
        t = int(case.split("=")[1])
        for key, name in (("torch.topk (2048-query chunks)", "torch.topk"),
                          ("stable_topk", "stable_topk")):  # fmt: skip
            if isinstance(row[key], float):
                if key == "stable_topk":
                    scanned = t * (t + 1) // 2
                    nbytes = scanned * 4 + t * (8 + TOPK * 4)
                else:
                    # Mirror torch_topk_chunked, including its skipped initial block.
                    scanned = written = 0
                    for start in range(0, t, CHUNK):
                        end = min(start + CHUNK, t)
                        if end > TOPK:
                            scanned += (end - start) * end
                            written += (end - start) * TOPK
                    if not written:
                        continue
                    nbytes = scanned * 4 + written * 12
                pts.append(RooflinePoint(f"{name} prefill T={t}", scanned, nbytes, row[key] / 1e3))
    return pts


def write_summary(abl, perf, path, roof_lines=None):
    L = [f"### Kimi-K3.1 DSA top-k (top-k={TOPK}, {torch.cuda.get_device_name()})", ""]
    if abl:
        L += ["Train (NeMo-style 2048-query chunked `torch.topk`) vs rollout (one row per decode "
              "token) selection; same scores in every row. stable_topk breaks ties toward the "
              "larger "
              "index, torch.topk toward the smaller.", "",
              "| T | stack | queries with different SET | differing keys | first divergent "
              "(query, key) | toy attention: queries differing / max abs |",
              "|---|---|---|---|---|---|"]  # fmt: skip
        for T, r in abl["runs"].items():
            for name in STACKS:
                s, a = r[name], r["attention"][name]
                first = (s["first_divergent_query"], s["first_divergent_key"])
                L.append(f"| {T} | {LABELS[name]} | {s['queries_differing']}/{s['queries']} "
                         f"({s['fraction_queries_differing']:.2%}) | {s['total_differing_keys']} | "
                         f"{first if first[0] is not None else '-'} | "
                         f"{a['fraction_queries_differing']:.2%} / {a['max_abs']:.2e} |")  # fmt: skip  # noqa: E501
        L += ["", "Tie groups at the top-k cutoff:", "",
              "| T | exact-zero scores | queries > top-k visible | straddling cutoff | mean / max "
              "cutoff group | strict run-to-run equal |",
              "|---|---|---|---|---|---|"]  # fmt: skip
        for T, r in abl["runs"].items():
            t = r["ties"]
            L.append(f"| {T} | {r['zero_score_fraction']:.1%} | "
                     f"{t['queries_with_more_than_topk_visible']} | {t['straddling_queries']} "
                     f"({t['straddling_fraction']:.1%}) | {t['cutoff_group_size_mean']:.0f} / "
                     f"{t['cutoff_group_size_max']} | {r['strict_run_to_run_equal']} |")  # fmt: skip  # noqa: E501
        L.append("")
    if perf:
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
        for key, title in (
            ("decode", "Decode selection (ms)"),
            ("prefill", "Prefill selection (ms)"),
        ):
            impls = list(next(iter(perf[key].values())))
            L += [f"{title}:", "", "| case | " + " | ".join(impls) + " | speedup |",
                  "|---" * (len(impls) + 2) + "|"]  # fmt: skip
            for case, row in perf[key].items():
                vals = [row[i] for i in impls]
                sp = f"{vals[0] / vals[1]:.2f}x" if all(isinstance(v, float) for v in vals) else "-"
                L.append(f"| {case} | " + " | ".join(fmt(v) for v in vals) + f" | {sp} |")
            L.append("")
        keys = ["auto", "256", "512", "1024", "hbm_floor_1pass"]
        L += ["Launch-shape sweep for `stable_topk` decode (ms; every shape returns identical "
              "bytes, verified by tests) vs the HBM floor for reading the scores once at "
              f"{device_roofs().hbm_bytes_per_s / 1e12:.2f} TB/s:", "",
              "| case | threads=auto | 256 | 512 | 1024 | HBM floor (1 pass) | auto / floor |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
        for case, row in perf["threads"].items():
            vals = [row[k] for k in keys]
            ratio = f"{vals[0] / vals[4]:.0f}x" if isinstance(vals[0], float) else "-"
            cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in vals]
            L.append(f"| {case} | " + " | ".join(cells) + f" | {ratio} |")
        L.append("")
        L += [
            "Decode uses preallocated buffers for both operators. torch.topk also writes "
            "values and int64 indices and does not guarantee stable ties. "
            "Strict decode uses the allocation-free hot path "
            "(`out=`, `zero_starts=`, `check_ranges=False`) and precomputed ranges. "
            "Prefill includes output allocation. torch.topk skips the first query chunk and "
            "processes rectangular prefixes, while stable_topk uses per-row causal ranges.",
            "",
        ]
        if roof_lines:
            L += [
                "Roofline (scanned scores, strict row ranges, and implementation-specific outputs; "
                "FLOP = 1 comparison per scanned score; `dsa-topk-roofline.png`):",
                "",
                *roof_lines,
                "",
            ]
    Path(path).write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-dsa-topk")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    abl = perf = None
    if not args.skip_ablation:
        abl = run_ablation([3072] if args.quick else [4096, 8192])
        (out / "ablation.json").write_text(json.dumps(abl))
        plot_consistency(abl, out / "dsa-topk-consistency.png")
    roof_lines = None
    if not args.skip_perf:
        perf = run_perf(args.quick)
        roofs, bw = device_roofs(), measured_copy_bandwidth()
        points = roofline_points(perf)
        rows = roofline_rows(points, roofs, bw)
        perf["roofline"] = dict(measured_copy_bw=bw, rows=rows)
        (out / "perf.json").write_text(json.dumps(perf, indent=1))
        plot_perf(perf, out / "dsa-topk-perf.png")
        plot_roofline(points, out / "dsa-topk-roofline.png", roofs=roofs, measured_bw=bw,
                      title=f"DSA top-k roofline on {roofs.name} (FLOP = comparisons)")  # fmt: skip
        roof_lines = roofline_markdown(rows)
    write_summary(abl, perf, out / "summary.md", roof_lines)
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
