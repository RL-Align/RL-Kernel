# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 13-layer AttnRes-boundary chain (RFC #924 item 28): consistency, perf, roofline.

* consistency: the #230 matrix (A0, C0-C2, B0-B2, A1-A8, HF) over all 13 layers on real checkpoint
  tensors, a 13 x op first-drift heatmap per ablation and the per-layer drift-growth curves;
* perf: per-layer / per-op time of the strict train prefill, tokens/s of train prefill, rollout
  chunked prefill, rollout decode and train fwd+bwd, strict vs the HF transcription, and the
  AttnRes block-history commit kernel vs the torch glue (isolated and inside the chain);
* roofline: the main chain operators and the new commit kernel against the H20 peaks.

Run from the repo root on the H20 (strict det-GEMM environment):
``CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 PYTHONPATH=. python
benchmarks/benchmark_kimi_k31_13layer_boundary.py``. Needs the 13-layer real-tensor cache
(``K31_TEXT13L_CACHE``). Output: ``docs/assets/validation/kimi-k31-13layer-boundary/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from benchmarks.benchmark_kimi_k31_four_layer_chain import (  # noqa: E402
    GROUP_COLORS,
    cuda_time,
    log,
    median,
    op_profile,
    per_op_table,
    roofline_section,
)
from benchmarks.common.roofline import (  # noqa: E402
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.contracts.diagnostics.k31_13layer import (  # noqa: E402
    CHAIN_ROWS_13L,
    COMMIT_LAYERS,
    DSA_LAYERS_0BASED,
    LAYER_PLAN_13L,
)
from rl_engine.ops.norm.k31_attn_res_history import attn_res_history_commit  # noqa: E402
from rl_engine.reference.norm.k31_attn_res_history import (  # noqa: E402
    attn_res_history_commit_reference,
    attn_res_history_gather_reference,
)
from rl_engine.validation.k31_chain import weights as W  # noqa: E402
from rl_engine.validation.k31_chain.ablations13 import (  # noqa: E402
    ABLATIONS_13L,
    CHAIN_KWARGS_13L,
    DECODE_TOKENS_13L,
    EXPECTED_13L,
    LENGTHS_13L,
    SEED_13L,
    dsa_history_report,
)
from rl_engine.validation.k31_chain.chain import (  # noqa: E402
    HFOps,
    K31Chain,
    StrictOps,
    build_fixture,
)
from rl_engine.validation.k31_chain.config import DIMS, layer_schedule  # noqa: E402
from rl_engine.validation.k31_chain.matrix import Matrix  # noqa: E402

OUT = Path("docs/assets/validation/kimi-k31-13layer-boundary")
DEV = "cuda"
ABL_KEYS = ("A1", "A2", "A3", "A4", "A5", "A6", "A6b", "A7", "A8")
LAYERS = list(range(-1, 13))
LAYER_LABELS = ["global"] + [
    f"L{i} {'DSA' if a == 'dsa' else 'KDA'}" + ("+dense" if m == "dense" else "")
    for i, (a, m) in enumerate(LAYER_PLAN_13L)
]


class LegacyStackStrict(StrictOps):
    """The pre-kernel glue: every mix gathers the history with a fresh ``torch.stack`` copy."""

    commit = HFOps.commit

    def gather(self, hist):
        return attn_res_history_gather_reference(list(hist.unbind(1)))


# ------------------------------------------------------------------------------ perf section


def perf_section(w, fx, reps: int) -> dict:
    out: dict = {}
    strict = K31Chain(w, StrictOps())
    legacy = K31Chain(w, LegacyStackStrict())
    hf = K31Chain(w, HFOps())
    total = fx.total

    def train_secs(chain):
        chain.run_train(fx, record=False)
        return median([chain.run_train(fx, record=False).seconds for _ in range(reps)])

    def rollout_stats(chain):
        chain.run_rollout(fx, record=False, decode_tokens=DECODE_TOKENS_13L)
        runs = [
            chain.run_rollout(fx, record=False, decode_tokens=DECODE_TOKENS_13L)
            for _ in range(reps)
        ]
        pre = median([r.extra["prefill_tokens"] / r.extra["prefill_seconds"] for r in runs])
        dec = median([r.extra["decode_tokens"] / r.extra["decode_seconds"] for r in runs])
        dsec = median([r.extra["decode_seconds"] / r.extra["calls"]["decode"] for r in runs])
        return pre, dec, dsec

    log("perf: strict train / rollout")
    t = train_secs(strict)
    pre, dec, dsec = rollout_stats(strict)
    log("perf: fwd+bwd")
    strict.run_train_backward(fx)
    bw = median([strict.run_train_backward(fx)[0].seconds for _ in range(max(2, reps - 1))])
    out["strict"] = {
        "train_prefill_seconds": t,
        "train_prefill_tokens_per_s": total / t,
        "rollout_chunked_prefill_tokens_per_s": pre,
        "rollout_decode_tokens_per_s": dec,
        "rollout_decode_ms_per_step": dsec * 1e3,
        "train_fwd_bwd_seconds": bw,
        "train_fwd_bwd_tokens_per_s": total / bw,
        "tokens": total,
        "lengths": list(fx.lengths),
        "decode_batch": fx.n,
    }
    log("perf: legacy per-mix torch.stack history glue")
    t2 = train_secs(legacy)
    pre2, dec2, dsec2 = rollout_stats(legacy)
    out["strict_legacy_stack_glue"] = {
        "train_prefill_seconds": t2,
        "train_prefill_tokens_per_s": total / t2,
        "rollout_chunked_prefill_tokens_per_s": pre2,
        "rollout_decode_tokens_per_s": dec2,
        "rollout_decode_ms_per_step": dsec2 * 1e3,
    }
    log("perf: HF reference")
    hf.run_train(fx, record=False)
    th = median([hf.run_train(fx, record=False).seconds for _ in range(max(1, reps - 2))])
    out["hf_reference"] = {"train_prefill_seconds": th, "train_prefill_tokens_per_s": total / th}
    out["strict_vs_hf_train_prefill_speedup"] = th / t

    log("perf: per-op profile")
    ops = {}
    for name, chain in (("strict", strict), ("legacy_stack_glue", legacy)):
        with op_profile(chain) as (agg, calls):
            chain.run_train(fx, record=False)
            chain.run_rollout(fx, record=False, decode_tokens=DECODE_TOKENS_13L)
        ops[name] = {
            m: {"calls": calls[m], "rows": per_op_table(agg[m], calls[m])}
            for m in ("train", "prefill", "decode")
        }
    out["per_op"] = ops
    out["history_ms_per_call_in_chain"] = {
        name: {
            m: sum(
                r["ms_per_call"]
                for r in ops[name][m]["rows"]
                if r["group"] == "attnres" and r["name"] in ("attn_mix", "mlp_mix")
            )
            for m in ("train", "prefill", "decode")
        }
        for name in ops
    }
    out["bottlenecks"] = bottlenecks(out)
    out["layer_share_train"] = layer_share(ops["strict"]["train"]["rows"])
    return out


def layer_share(rows: list[dict]) -> dict:
    tot = sum(r["ms_per_call"] for r in rows)
    per: dict = {}
    for r in rows:
        per[r["layer"]] = per.get(r["layer"], 0.0) + r["ms_per_call"]
    return {str(k): {"ms": v, "pct": 100 * v / tot} for k, v in sorted(per.items())}


def bottlenecks(perf: dict) -> dict:
    res = {}
    for mode in ("train", "prefill", "decode"):
        rows = perf["per_op"]["strict"][mode]["rows"]
        total = sum(r["ms_per_call"] for r in rows)
        groups: dict = {}
        for r in rows:
            groups[r["group"]] = groups.get(r["group"], 0.0) + r["ms_per_call"]
        res[mode] = {
            "stream_ms_per_call": total,
            "top": [
                {
                    "layer": r["layer"],
                    "op": f'{r["group"]}.{r["name"]}',
                    "ms": r["ms_per_call"],
                    "pct": 100 * r["ms_per_call"] / total,
                }
                for r in rows[:5]
            ],
            "groups_pct": {
                g: 100 * v / total for g, v in sorted(groups.items(), key=lambda kv: -kv[1])
            },
        }
    return res


def history_microbench(reps: int) -> dict:
    """Commit kernel vs torch.cat golden vs the per-mix torch.stack glue (``[T, k, H]`` bf16)."""
    T, H = 4360, DIMS.hidden
    torch.manual_seed(0)
    res: dict = {"tokens": T, "hidden": H, "cases": []}
    for k in (0, 1, 2):
        blocks = [(torch.randn(T, H, device=DEV) * 2).bfloat16() for _ in range(k)]
        hist = attn_res_history_gather_reference(blocks) if k else None
        prefix = (torch.randn(T, H, device=DEV) * 2).bfloat16()
        kern = cuda_time(lambda: attn_res_history_commit(hist, prefix), reps * 20) * 1e3
        cat = cuda_time(lambda: attn_res_history_commit_reference(hist, prefix), reps * 20) * 1e3
        row = {"k": k, "kernel_ms": kern, "torch_cat_ms": cat, "speedup_vs_cat": cat / kern}
        # read k + 1 slots, write k + 1 slots; the first commit (k = 0) is a zero-copy view
        row["bytes"] = (2 * (k + 1) * T * H) * 2 if k else 0
        row["kernel_GBps"] = row["bytes"] / (kern * 1e-3) / 1e9
        if k:
            stack = cuda_time(lambda: attn_res_history_gather_reference(blocks), reps * 20) * 1e3
            row["torch_stack_ms"] = stack
        got = attn_res_history_commit(hist, prefix)
        row["bytes_equal_to_golden"] = bool(
            torch.equal(
                got.contiguous().view(torch.uint8),
                attn_res_history_commit_reference(hist, prefix).contiguous().view(torch.uint8),
            )
        )
        res["cases"].append(row)
    # per-chain glue: 13 layers x 2 mixes of stack (legacy) vs 2 commits (kernel)
    stack1 = res["cases"][1].get("torch_stack_ms", 0.0)
    stack2 = res["cases"][2].get("torch_stack_ms", 0.0)
    legacy = 2 * (1 * stack1) + 2 * 11 * stack1 + 2 * 2 * stack2  # layers 1-11: k=1; layer 12: k=2
    new = res["cases"][0]["kernel_ms"] + res["cases"][2]["kernel_ms"]
    res["chain_glue_ms_legacy_stack_per_mix"] = legacy
    res["chain_glue_ms_kernel_commit_per_block"] = new
    res["chain_glue_speedup"] = legacy / new
    # prefix accumulation (prefix = prefix + sublayer_out, 2 per layer) vs the commit: the only
    # place a fused add+commit could save anything is the 2 commits, so bound it by the commit time.
    a = (torch.randn(T, H, device=DEV) * 2).bfloat16()
    b = (torch.randn(T, H, device=DEV) * 2).bfloat16()
    add_ms = cuda_time(lambda: a + b, reps * 20) * 1e3
    res["prefix_add_ms"] = add_ms
    res["prefix_adds_per_pass"] = 2 * 13
    res["prefix_add_total_ms"] = add_ms * 26
    res["fused_add_commit_upper_bound_saving_ms"] = 2 * min(add_ms, new / 2)
    return res


# ------------------------------------------------------------------------------ roofline


def roofline_points(w, fx, reps: int):
    pts, info = roofline_section(w, fx, reps)
    T, H = fx.total, DIMS.hidden
    for k in (1, 2):
        hist = torch.randn(T, k, H, device=DEV).bfloat16()
        prefix = torch.randn(T, H, device=DEV).bfloat16()
        sec = cuda_time(lambda: attn_res_history_commit(hist, prefix), reps * 20)
        elems = float((k + 1) * T * H)
        pts.append(
            RooflinePoint(
                f"k31_attn_res_history_commit (CUDA, T={T}, k={k}->{k + 1}, byte move)",
                elems,  # one move per element (no arithmetic); the roof is HBM bandwidth
                2 * elems * 2,
                sec,
                "FP32 (CUDA cores)",
            )
        )
    return pts, info


# ------------------------------------------------------------------------------ plotting


def plot_perf(perf: dict, micro: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    ax = axes[0, 0]
    rows = perf["per_op"]["strict"]["train"]["rows"]
    groups = sorted(
        {r["group"] for r in rows},
        key=lambda g: -sum(r["ms_per_call"] for r in rows if r["group"] == g),
    )
    bottom = np.zeros(len(LAYERS))
    for g in groups:
        vals = np.array(
            [
                sum(r["ms_per_call"] for r in rows if r["layer"] == li and r["group"] == g)
                for li in LAYERS
            ]
        )
        ax.bar(
            range(len(LAYERS)), vals, bottom=bottom, label=g, color=GROUP_COLORS.get(g, "#bbbbbb")
        )
        bottom += vals
    ax.set_xticks(range(len(LAYERS)))
    ax.set_xticklabels([s.replace(" ", "\n") for s in LAYER_LABELS], fontsize=7)
    ax.set_ylabel("stream time per call (ms)")
    ax.set_title(
        "strict train prefill (T=%d): time per layer by op group" % perf["strict"]["tokens"]
    )
    ax.legend(fontsize=8, ncol=2)

    ax = axes[0, 1]
    s, hf = perf["strict"], perf["hf_reference"]
    labels = ["train prefill", "rollout chunked\nprefill", "rollout decode", "train fwd+bwd"]
    vals = [
        s["train_prefill_tokens_per_s"],
        s["rollout_chunked_prefill_tokens_per_s"],
        s["rollout_decode_tokens_per_s"],
        s["train_fwd_bwd_tokens_per_s"],
    ]
    bars = ax.bar(labels, vals, color=["#00798c", "#30638e", "#d1495b", "#edae49"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom")
    ax.axhline(
        hf["train_prefill_tokens_per_s"],
        color="gray",
        linestyle="--",
        label=f'HF reference train prefill: {hf["train_prefill_tokens_per_s"]:,.0f} tok/s',
    )
    ax.set_yscale("log")
    ax.set_ylabel("tokens / s (13-layer chain, 1 x H20)")
    ax.set_title("strict chain throughput (decode batch = %d requests)" % s["decode_batch"])
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    top = rows[:14][::-1]
    ax.barh(
        [f'L{r["layer"]} {r["group"]}.{r["name"]}' for r in top],
        [r["ms_per_call"] for r in top],
        color=[GROUP_COLORS.get(r["group"], "#bbbbbb") for r in top],
    )
    ax.set_xscale("log")
    ax.set_xlabel("ms per call")
    ax.set_title("strict train prefill: 14 most expensive op boundaries")

    ax = axes[1, 1]
    cases = micro["cases"]
    xx = np.arange(len(cases))
    ax.bar(xx - 0.27, [c["kernel_ms"] for c in cases], 0.27, label="CUDA commit", color="#00798c")
    ax.bar(
        xx, [c["torch_cat_ms"] for c in cases], 0.27, label="torch.cat (golden)", color="#d1495b"
    )
    ax.bar(
        xx + 0.27,
        [c.get("torch_stack_ms", 0.0) for c in cases],
        0.27,
        label="torch.stack (legacy per-mix gather)",
        color="#edae49",
    )
    for i, c in enumerate(cases):
        ax.text(i - 0.27, c["kernel_ms"], f'{c["speedup_vs_cat"]:.2f}x', ha="center", va="bottom")
    ax.set_xticks(xx)
    ax.set_xticklabels([f'k={c["k"]} -> {c["k"] + 1} slots' for c in cases])
    ax.set_ylabel("ms (T=%d, H=%d, BF16)" % (micro["tokens"], micro["hidden"]))
    ax.set_title(
        "AttnRes history commit kernel vs torch glue; per chain: %.2f ms (stack per mix) -> "
        "%.2f ms (commit per block)"
        % (
            micro["chain_glue_ms_legacy_stack_per_mix"],
            micro["chain_glue_ms_kernel_commit_per_block"],
        ),  # noqa: E501
        fontsize=10,
    )
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _grid(store_order, report: dict):
    names: list[str] = []
    for _, _, name in store_order:
        if name not in names:
            names.append(name)
    grid = np.full((len(LAYERS), len(names)), np.nan)
    present = np.zeros_like(grid, dtype=bool)
    for lay, _, name in store_order:
        present[LAYERS.index(lay), names.index(name)] = True
    grid[present] = 0.0
    for g in report.get("growth", []):
        grid[LAYERS.index(g["layer"]), names.index(g["name"])] = max(
            g["max_rel_to_boundary_amax"], 1e-9
        )
    return names, present, grid


def heatmap_panel(ax, store_order, report: dict, title: str):
    names, present, grid = _grid(store_order, report)
    shown = np.ma.masked_where(~present | (grid == 0), grid)
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_bad(alpha=0)
    ax.imshow(np.where(present, 1.0, np.nan), cmap="Greys", vmin=0, vmax=8, aspect="auto")
    im = ax.imshow(shown, cmap=cmap, norm=LogNorm(vmin=1e-6, vmax=1.0), aspect="auto")
    ax.set_yticks(range(len(LAYERS)))
    ax.set_yticklabels(LAYER_LABELS, fontsize=6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=5)
    first = report.get("first_drift")
    if first:
        ax.scatter(
            [names.index(first["name"])],
            [LAYERS.index(first["layer"])],
            marker="*",
            s=160,
            color="cyan",
            edgecolor="black",
            zorder=5,
        )
        title += f'  first drift: L{first["layer"]} {first["name"]} (tok {first["row"]})'
    else:
        title += "  bitwise zero at every boundary"
    ax.set_title(title, fontsize=8)
    return im


def plot_heatmaps(rows: dict, store_order, path: Path) -> None:
    keys = [k for k in ABL_KEYS if k in rows] + ["HF"]
    ncol = 2
    nrow = (len(keys) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(26, 4.4 * nrow), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    im = None
    for ax, k in zip(axes, keys):
        if k == "HF":
            t = "HF: strict train vs HF transcription (different contracts)"
        else:
            t = f"{k}: " + (ABLATIONS_13L[k].__doc__ or k).strip().splitlines()[0]
        im = heatmap_panel(ax, store_order, rows[k], t[:96])
    for ax in axes[len(keys) :]:
        ax.axis("off")
    fig.colorbar(
        im,
        ax=list(axes),
        fraction=0.01,
        pad=0.01,
        label="max |a-b| / boundary amax (grey = bitwise identical)",
    )
    fig.suptitle("K3.1 13-layer chain: first-drift heatmaps (layer x op boundary)", fontsize=12)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def growth_curve(report: dict) -> np.ndarray:
    """Max relative drift (to the boundary amax) over the boundaries of each layer; 0 = bitwise."""
    v = np.zeros(len(LAYERS))
    for g in report.get("growth", []):
        i = LAYERS.index(g["layer"])
        v[i] = max(v[i], g["max_rel_to_boundary_amax"])
    return v


def plot_consistency(rows: dict, path: Path, res: dict) -> None:
    fig = plt.figure(figsize=(20, 14), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1])
    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    lines = [["row", "what", "result", "first drift (layer, op) / note"]]
    colors = []

    def z(r):
        return "bitwise 0" if r["bitwise_zero"] else "DIFFERENT"

    a0 = rows["A0"]
    lines.append(
        [
            "A0",
            f"train vs rollout, {a0['compared_boundaries']} boundaries + logp",
            z(a0),
            f"{a0['trace_events']} #966 trace events identical",
        ]
    )
    colors.append(a0["bitwise_zero"])
    for k, what in (("C0", "batch composition"), ("C1", "request reorder"), ("C2", "run-to-run")):
        lines.append([k, what, z(rows[k]), f"{len(rows[k]['cases'])} cases"])
        colors.append(rows[k]["bitwise_zero"])
    b = rows["B"]
    lines.append(
        [
            "B0-B2",
            "backward grads (comp./reorder/rerun)",
            z(b),
            f"{b['grad_boundaries']} boundaries",
        ]
    )  # noqa: E501
    colors.append(b["bitwise_zero"])
    for k in ABL_KEYS:
        r = rows[k]
        f = r["first_drift"]
        ex = r["expected_first_drift"]
        lines.append(
            [
                k,
                (ABLATIONS_13L[k].__doc__ or k).strip().splitlines()[0][:62],
                "detected" if r["detected"] else "MISSED",
                (f'L{f["layer"]} {f["name"]} (tok {f["row"]})' if f else "-")
                + f' | expected L{ex["layer"]} {"/".join(ex["ops"])}'
                + (" ok" if r["first_drift_correct"] else " WRONG"),
            ]
        )
        colors.append(r["detected"] and r["first_drift_correct"])
    hf = rows["HF"]
    f = hf["first_drift"]
    lines.append(
        [
            "HF",
            "strict vs HF transcription (different contract)",
            "reported",
            f'L{f["layer"]} {f["name"]}; logp max|d|={hf["logp_max_abs_diff"]:.3g}',
        ]
    )
    colors.append(True)
    tbl = ax.table(cellText=lines[1:], colLabels=lines[0], loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.auto_set_column_width([0, 1, 2, 3])
    tbl.scale(1.0, 1.35)
    for i, ok in enumerate(colors, start=1):
        tbl[(i, 2)].set_facecolor("#c9e7c5" if ok else "#f4b6b6")
    ax.set_title(
        f"K3.1 13-layer AttnRes-boundary chain, {res['tokens']} tokens {res['fixture_lengths']}: "
        "matrix (green = expected outcome)",
        fontsize=11,
    )

    ax = fig.add_subplot(gs[1, 0])
    for k in ABL_KEYS + ("HF",):
        c = growth_curve(rows[k])
        c = np.where(c > 0, c, np.nan)
        ax.plot(LAYERS, c, marker="o", markersize=3, label=k)
    for cl in COMMIT_LAYERS:
        ax.axvline(cl - 0.5 if cl else 0, color="gray", linestyle=":", linewidth=0.8)
    ax.axvline(11.5, color="black", linestyle="--", linewidth=1, label="block boundary 11|12")
    for d in DSA_LAYERS_0BASED:
        ax.axvspan(d - 0.5, d + 0.5, color="#9c755f", alpha=0.12)
    ax.set_yscale("log")
    ax.set_xticks(LAYERS)
    ax.set_xlabel("layer (-1 = embedding/head boundaries; brown = DSA layers)")
    ax.set_ylabel("max |a-b| / boundary amax over the layer's boundaries")
    ax.set_title("drift growth along the chain (gaps = bitwise identical)")
    ax.legend(fontsize=7, ncol=3)

    ax = fig.add_subplot(gs[1, 1])
    rep = res["dsa_history"]["train"]
    labels, kept, valid = [], [], []
    for li, per in sorted(rep.items(), key=lambda kv: int(kv[0])):
        for e in per["requests"]:
            labels.append(f"L{li} r{e['request']}\n(len {e['length']})")
            valid.append(e["max_valid_history"])
            kept.append(e["kept_max"])
    xx = np.arange(len(labels))
    ax.bar(xx - 0.2, valid, 0.4, label="max valid history (keys)", color="#9c755f")
    ax.bar(xx + 0.2, kept, 0.4, label="max keys kept by top-k", color="#00798c")
    ax.axhline(2048, color="black", linestyle="--", linewidth=1, label="index_topk = 2048")
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_title("sparse top-k history at every DSA layer (measured from dsa_topk boundaries)")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------ summary


def summarize(res: dict, roof_rows: list[dict]) -> str:
    rows, perf, micro = res["consistency"], res["perf"], res["history_microbench"]
    L = ["# Kimi-K3.1 13-layer AttnRes-boundary chain (item 28): consistency, perf, roofline", ""]
    L.append(
        f"Device: {res['device']}. Fixture lengths {res['fixture_lengths']} "
        f"({res['tokens']} tokens, decode steps: {res['decode_tokens']} per request). "
        "1 x H20, no multi-GPU. Tensors: real Kimi-K3.1-Pro layers 0-12 (restricted-expert "
        f"subsets, {res['experts_mode']} expert weights), see docs/contracts/13layer_boundary.md."
    )
    L += ["", "## Consistency matrix", "", "| row | what | result |", "|---|---|---|"]

    def z(r):
        return "bitwise 0" if r["bitwise_zero"] else "DIFFERENT"

    L.append(
        f"| A0 | strict train vs rollout, {rows['A0']['compared_boundaries']} boundaries + "
        f"selected logp, {rows['A0']['trace_events']} #966 trace events | {z(rows['A0'])} |"
    )
    for k, what in (("C0", "batch composition"), ("C1", "request reorder"), ("C2", "run-to-run")):
        L.append(f"| {k} | {what} ({len(rows[k]['cases'])} cases) | {z(rows[k])} |")
    b = rows["B"]
    L.append(
        f"| B0-B2 | backward grads ({b['grad_boundaries']} grad boundaries): composition, "
        f"reorder, run-to-run | {z(b)} |"
    )
    L += [
        "",
        "| ablation | detected | first drift (layer, op, token) | expected | correct | "
        "logp rows differing | max abs logp diff |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in ABL_KEYS:
        r = rows[k]
        f = r["first_drift"]
        fd = (
            f'L{f["layer"]} {f["group"]}.{f["name"]} (tok {f["row"]}, pos {f["pos_in_request"]}, '
            f'elem {f["element"]})'
            if f
            else "-"
        )
        ex = r["expected_first_drift"]
        L.append(
            f'| {k} | {r["detected"]} | {fd} | L{ex["layer"]} {"/".join(ex["ops"])} | '
            f'{r["first_drift_correct"]} | {r["logp_rows_differing"]} / {res["tokens"]} | '
            f'{r["logp_max_abs_diff_vs_strict_train"]:.3g} |'
        )
    hf = rows["HF"]
    f = hf["first_drift"]
    L += [
        "",
        f'HF reference: first drift L{f["layer"]} {f["group"]}.{f["name"]} (token {f["row"]}); '
        f'selected-logp max |diff| {hf["logp_max_abs_diff"]:.4g}, mean {hf["logp_mean_abs_diff"]:.4g}, '  # noqa: E501
        f'{hf["logp_bitwise_equal_rows"]}/{hf["rows"]} rows bitwise equal. Different contracts; '
        "zero is not claimed.",
        "",
        "### Drift growth along the chain (max |a-b| / boundary amax per layer; '-' = bitwise 0)",
        "",
        "| layer | " + " | ".join(ABL_KEYS + ("HF",)) + " |",
        "|---|" + "---|" * (len(ABL_KEYS) + 1),
    ]
    curves = {k: growth_curve(rows[k]) for k in ABL_KEYS + ("HF",)}
    for i, lab in enumerate(LAYER_LABELS):
        L.append(
            f"| {lab} | "
            + " | ".join(f"{curves[k][i]:.2e}" if curves[k][i] > 0 else "-" for k in curves)
            + " |"
        )
    L += ["", "### DSA history at every DSA layer (from the recorded `dsa_topk` boundaries)", ""]
    L += ["| side | layer | request | length | rows with history > 2048 | kept = 2048 on all | "
          "max keys dropped |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for side in ("train", "rollout"):
        for li, per in sorted(res["dsa_history"][side].items(), key=lambda kv: int(kv[0])):
            for e in per["requests"]:
                L.append(
                    f"| {side} | L{li} | {e['request']} | {e['length']} | {e['rows_over_topk']} | "
                    f"{e['kept_equals_topk_on_all_over_rows']} | {e['max_dropped_keys']} |"
                )
    L += [
        "",
        "![consistency](13layer-boundary-consistency.png)",
        "",
        "![heatmaps](13layer-boundary-heatmaps.png)",
        "",
    ]

    s, st, hfp = perf["strict"], perf["strict_legacy_stack_glue"], perf["hf_reference"]
    L += [
        "## Perf (strict chain, 1 x H20)",
        "",
        "| mode | tokens/s | notes |",
        "|---|---|---|",
        f'| train prefill (packed varlen, {s["tokens"]} tok) | {s["train_prefill_tokens_per_s"]:,.0f} '  # noqa: E501
        f'| {s["train_prefill_seconds"]:.2f} s |',
        f'| rollout chunked prefill (512) | {s["rollout_chunked_prefill_tokens_per_s"]:,.0f} | |',  # noqa: E501
        f'| rollout decode (batch {s["decode_batch"]}) | {s["rollout_decode_tokens_per_s"]:.1f} '
        f'| {s["rollout_decode_ms_per_step"]:.1f} ms / step |',
        f'| train fwd+bwd (with boundary capture) | {s["train_fwd_bwd_tokens_per_s"]:,.0f} '
        f'| {s["train_fwd_bwd_seconds"]:.2f} s |',
        f'| HF reference train prefill | {hfp["train_prefill_tokens_per_s"]:,.0f} | strict takes '
        f'{1 / perf["strict_vs_hf_train_prefill_speedup"]:.2f}x the HF time |',
        "",
        "Per-layer share of the strict train prefill stream time: "
        + ", ".join(
            f"L{k} {v['pct']:.1f}%" for k, v in perf["layer_share_train"].items() if k != "-1"
        )
        + f' (global {perf["layer_share_train"]["-1"]["pct"]:.1f}%).',
        "",
        "### AttnRes block-history commit kernel (this PR's new kernel)",
        "",
        "| k -> k+1 slots | kernel ms | torch.cat ms | speedup | torch.stack ms (legacy gather) | "
        "kernel GB/s | bytes equal to golden |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in micro["cases"]:
        L.append(
            f'| {c["k"]} -> {c["k"] + 1} | {c["kernel_ms"]:.4f} | {c["torch_cat_ms"]:.4f} | '
            f'{c["speedup_vs_cat"]:.2f}x | {c.get("torch_stack_ms", float("nan")):.4f} | '
            f'{c["kernel_GBps"]:.0f} | {c["bytes_equal_to_golden"]} |'
        )
    h = perf["history_ms_per_call_in_chain"]
    L += [
        "",
        f"Chain glue (13 layers, 2 mixes each): torch.stack per mix "
        f'{micro["chain_glue_ms_legacy_stack_per_mix"]:.3f} ms vs commit per block '
        f'{micro["chain_glue_ms_kernel_commit_per_block"]:.3f} ms '
        f'({micro["chain_glue_speedup"]:.1f}x). Stream time of the two mixes per call (incl. the '
        f'gather): train {h["strict"]["train"]:.2f} vs {h["legacy_stack_glue"]["train"]:.2f} ms '
        f'(legacy), decode step {h["strict"]["decode"]:.3f} vs '
        f'{h["legacy_stack_glue"]["decode"]:.3f} ms. End to end: train prefill '
        f'{s["train_prefill_tokens_per_s"]:,.0f} tok/s (kernel) vs '
        f'{st["train_prefill_tokens_per_s"]:,.0f} (legacy stack glue); decode '
        f'{s["rollout_decode_tokens_per_s"]:.1f} vs {st["rollout_decode_tokens_per_s"]:.1f} tok/s.',
        f'Prefix accumulation (a + b, {micro["prefix_adds_per_pass"]} per pass): '
        f'{micro["prefix_add_ms"]:.4f} ms each, {micro["prefix_add_total_ms"]:.3f} ms per pass; a '
        f"fused add+commit could save at most "
        f'{micro["fused_add_commit_upper_bound_saving_ms"]:.4f} ms per pass (2 commits), so no '
        f"fused kernel was written.",
        "",
    ]
    L += ["### Bottlenecks (strict chain, per call, CUDA-stream time)", ""]
    for m, nm in (
        ("train", "train prefill"),
        ("prefill", "rollout prefill chunk"),
        ("decode", "rollout decode step"),
    ):
        bn = perf["bottlenecks"][m]
        top = "; ".join(
            f'L{t["layer"]} {t["op"]} {t["ms"]:.1f} ms ({t["pct"]:.0f}%)' for t in bn["top"]
        )
        grp = ", ".join(f"{g} {p:.0f}%" for g, p in list(bn["groups_pct"].items())[:4])
        L.append(f'* {nm}: {bn["stream_ms_per_call"]:.1f} ms. {top}. By group: {grp}.')
    L += ["", "![perf](13layer-boundary-perf.png)", "", "## Roofline (H20)", ""]
    L += roofline_markdown(roof_rows)
    L += ["", "![roofline](13layer-boundary-roofline.png)", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--experts", default="auto", choices=("auto", "eager", "jit"))
    ap.add_argument("--skip-matrix", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = W.cache_dir_13l()
    ok, why = W.cache_available(path, layers=13)
    if not ok:
        raise SystemExit(f"tensor cache missing: {why}")
    res: dict = {"device": torch.cuda.get_device_name(), "reps": args.reps}
    w = W.ChainWeights(path, layers=13, experts=args.experts)
    res["experts_mode"] = w.experts_mode
    fx = build_fixture(w, LENGTHS_13L, SEED_13L)
    res["fixture_lengths"] = list(fx.lengths)
    res["tokens"] = fx.total
    res["decode_tokens"] = DECODE_TOKENS_13L
    res["manifest"] = W.verify_manifest(path)
    res["schedule"] = list(layer_schedule(13))
    res["expected_first_drift"] = {k: [v[0], sorted(v[1])] for k, v in EXPECTED_13L.items()}
    res["rows_contract"] = [r.row_id for r in CHAIN_ROWS_13L]

    m = Matrix(
        w,
        fx,
        log=log,
        decode_tokens=DECODE_TOKENS_13L,
        ablations=ABLATIONS_13L,
        expected=EXPECTED_13L,
        chain_kwargs=CHAIN_KWARGS_13L,
    )
    log("matrix: A0 C0 C1 C2")
    for r in ("A0", "C0", "C1", "C2"):
        getattr(m, r)()
        log(f"  {r} done")
    sched = layer_schedule(13)
    res["dsa_history"] = {
        "train": dsa_history_report(m.base_train.store, fx.cu, sched),
        "rollout": dsa_history_report(m.base_roll.store, fx.cu, sched),
    }
    log("matrix: backward")
    m.backward_rows()
    for k in ABL_KEYS:
        log(f"matrix: {k}")
        m.ablation(k)
    log("matrix: HF")
    m.hf_reference()
    res["consistency"] = m.rows
    store_order = list(m.base_train.store.order)
    del m
    torch.cuda.empty_cache()
    plot_consistency(res["consistency"], out / "13layer-boundary-consistency.png", res)
    plot_heatmaps(res["consistency"], store_order, out / "13layer-boundary-heatmaps.png")

    res["perf"] = perf_section(w, fx, args.reps)
    res["history_microbench"] = history_microbench(args.reps)
    plot_perf(res["perf"], res["history_microbench"], out / "13layer-boundary-perf.png")

    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    pts, info = roofline_points(w, fx, args.reps)
    rr = roofline_rows(pts, roofs, bw)
    res["roofline"] = {"device": roofs.name, "measured_copy_bw_GBps": bw / 1e9, "rows": rr, **info}
    plot_roofline(
        pts,
        out / "13layer-boundary-roofline.png",
        roofs=roofs,
        measured_bw=bw,
        title="Kimi-K3.1 13-layer chain operators, H20 (compulsory-traffic bytes)",
    )
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
    (out / "summary.md").write_text(summarize(res, rr))
    log(f"wrote {out}  ({time.strftime('%H:%M:%S')})")


if __name__ == "__main__":
    main()
