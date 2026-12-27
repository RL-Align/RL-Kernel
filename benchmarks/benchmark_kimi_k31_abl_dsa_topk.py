# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA top-k ablation (RFC #924 item 47): consistency matrix + performance.

Part A runs the A/C rows of ``rl_engine.ops.attention.dsa_topk_ablation`` on an 8K-token
sequence and a packed multi-sequence batch (train = packed causal prefill; rollout = chunked
prefill + token-by-token paged decode). Part B times the DeepGEMM indexer logits (contiguous
prefill vs paged decode), ``stable_topk`` vs ``torch.topk`` and the first-divergence locator
kernel vs its torch reference. Part C renders PNGs, ``summary.md`` and JSON.

Run on an SM90 GPU with DeepGEMM, from the repo root::

    CUDA_HOME=/path/to/cuda-12.8 PYTHONPATH=. python \
        benchmarks/benchmark_kimi_k31_abl_dsa_topk.py [--quick] [--skip-perf|--skip-ablation]

Timing runs share the GPU: wrap them in ``flock`` when other jobs are active.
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

from benchmarks.common.roofline import (  # noqa: E402
    H20,
    DeviceRoofs,
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.contracts.diagnostics.k31_dsa_topk import K31_DSA_TOPK_ROWS  # noqa: E402
from rl_engine.contracts.operators.dsa_topk import DSATopKContract  # noqa: E402
from rl_engine.ops.attention import dsa_topk_ablation as abl  # noqa: E402
from rl_engine.ops.attention.dsa_topk import dsa_topk_select  # noqa: E402

DEV = "cuda"
TOPK = 2048
HEADS = 32
HEAD_DIM = 128
CONTRACT = DSATopKContract(top_k=TOPK)
FP8_ROOF = 296e12  # H20 dense FP8 tensor peak (not in the shared table; added locally)
ROW_LABEL = {r.row_id: r.label for r in K31_DSA_TOPK_ROWS}
OUT_DIR = "docs/assets/validation/kimi-k31-abl-dsa-topk"


# --------------------------------------------------------------------------- Part A


def run_consistency(quick: bool) -> dict:
    if quick:
        cfg = abl.AblationConfig(
            layouts={"long": (3000,), "packed": (1800, 700, 900)},
            top_k=256,
            chunk=512,
            relevant_frac=0.06,
        )
    else:
        cfg = abl.AblationConfig()
    res = abl.run_ablation(cfg)
    for name, layout in res.items():
        layout["problems"] = {
            r: abl.check_row(r, rep, layout["meta"]) for r, rep in layout["rows"].items()
        }
        status = ", ".join(
            f"{r}={'ok' if not p else 'MISMATCH'}" for r, p in layout["problems"].items()
        )
        print(f"[ablation] {name}: {status}", flush=True)
    return {"top_k": cfg.top_k, "layouts": res}


def _cell(rep: dict) -> str:
    ft = rep["first_divergent_token"]
    if ft is None and rep.get("out_max_abs", 0) == 0:
        return "bitwise 0 (indices + output)"
    out = rep.get("out_max_abs")
    out_s = "" if out is None else f"\nout max_abs {out:.2g}"
    if ft is None:
        return f"indices equal{out_s}"
    return (
        f"set {100 * rep['set_diff_frac']:.1f}% / order {100 * rep['order_diff_frac']:.1f}%\n"
        f"1st tok {ft['query']} rank {ft['rank']}\nkey {ft['key_a']} vs {ft['key_b']}{out_s}"
    )


def plot_consistency(cons: dict, path: Path) -> None:
    layouts = cons["layouts"]
    rows = list(next(iter(layouts.values()))["rows"])
    fig = plt.figure(figsize=(15, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], hspace=0.28, wspace=0.18, top=0.93)
    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    cells = [
        [f"{r}  {ROW_LABEL[r]}"] + [_cell(layouts[n]["rows"][r]) for n in layouts] for r in rows
    ]
    table = ax.table(
        cellText=cells,
        colLabels=["row"] + [f"{n} {layouts[n]['meta']['lengths']}" for n in layouts],
        loc="center",
        cellLoc="left",
        colWidths=[0.28] + [0.36] * len(layouts),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 3.6)
    for i, r in enumerate(rows, start=1):
        for j, n in enumerate(layouts, start=1):
            rep = layouts[n]["rows"][r]
            exact = rep["bitwise_equal"] and rep.get("out_max_abs", 0) == 0
            table[i, j].set_facecolor("#cfe8e8" if exact else "#f5d5d5")
    meta = next(iter(layouts.values()))["meta"]
    fig.suptitle(
        f"Kimi-K3.1 DSA top-{cons['top_k']} train vs rollout ablation, "
        f"{torch.cuda.get_device_name()}"
        f"\n{meta['zero_score_frac']:.0%} of visible scores are exactly 0; first divergent token = "
        "query position of the first row whose indices differ (rank order or set)",
        fontsize=10,
        y=0.975,
    )
    ax1 = fig.add_subplot(gs[1, 0])
    width = 0.8 / len(layouts)
    for k, n in enumerate(layouts):
        for i, r in enumerate(rows):
            rep = layouts[n]["rows"][r]
            ax1.bar(i + k * width, 100 * rep["set_diff_frac"], width, color="#d1495b", alpha=0.85,
                    label="set differs" if (i, k) == (0, 0) else None)  # fmt: skip
            ax1.bar(i + k * width, 100 * rep["order_diff_frac"], width, color="#edae49", alpha=0.45,
                    label="order differs (incl. set)" if (i, k) == (0, 0) else None)  # fmt: skip
    ax1.set_xticks(np.arange(len(rows)) + width * (len(layouts) - 1) / 2, rows)
    ax1.set_ylabel("% of queries (left bar long, right packed)")
    ax1.set_title("fraction of queries whose top-k differs")
    ax1.legend(fontsize=8)
    ax2 = fig.add_subplot(gs[1, 1])
    plotted = False
    for r, color in (("A1", "#00798c"), ("A2", "#d1495b")):
        rep = layouts["long"]["rows"][r] if "long" in layouts else None
        gap = rep and rep["cutoff_gap"]
        if gap and gap["n"]:
            vals = np.array(gap["values"])
            pos = vals[vals > 0]
            lab = f"{r} {ROW_LABEL[r]}: {gap['tie_frac']:.0%} exact ties (gap 0), n={gap['n']}"
            offset = 0.3 if r == "A2" else -0.3
            ax2.bar([-8 + offset], [int((vals == 0).sum())], 0.5, color=color, alpha=0.6, label=lab)
            if pos.size:
                ax2.hist(np.log10(pos), bins=40, alpha=0.6, color=color)
            plotted = True
    ax2.set_xlabel("log10 score gap at the 2048/2049 cutoff (flipped queries; ties = bar at -8)")
    ax2.set_ylabel("flipped queries")
    ax2.set_title("cutoff gap of queries whose top-k set flipped (long sequence)")
    if plotted:
        ax2.legend(fontsize=7)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Part B


def bench_ms(fn) -> float:
    return float(triton.testing.do_bench(fn, warmup=10, rep=40, return_mode="median"))


def safe(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - record, never crash the sweep
        torch.cuda.empty_cache()
        return f"error: {type(exc).__name__}: {str(exc)[:160]}"


def _fp8_inputs(n_q: int, n_k: int, seed: int = 0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(n_q, HEADS, HEAD_DIM, generator=gen, device=DEV)
    k = torch.randn(n_k, HEAD_DIM, generator=gen, device=DEV)
    w = (0.5 + torch.rand(n_q, HEADS, generator=gen, device=DEV)).float()
    q8, w_eff = abl.quantize_q(q.to(torch.bfloat16), w)
    k8, ksc = abl.quantize_k(k.to(torch.bfloat16))
    return q8, w_eff, k8, ksc


class _Pool:
    """A paged cache of one K sequence that every decode query shares (bounds memory)."""

    def __init__(self, k8, ksc):
        n = k8.shape[0]
        fx = type("FX", (), {})()
        fx.cfg = abl.AblationConfig(layouts={"x": (n,)})
        fx.lengths, fx.seq_starts = (n,), [0]
        self.cache, self.table = abl.build_paged_cache(fx, k8, ksc)


def run_perf(quick: bool) -> dict:
    from rl_engine.kernels.ops.cuda.indexer import select as sel

    hist = [4096, 16384] if quick else [4096, 16384, 65536]
    batches = [1, 64] if quick else [1, 64, 4096]
    perf: dict = {"logits": {}, "topk": {}, "locator": {}}
    for h in hist:
        base = _fp8_inputs(1, h)
        pool = _Pool(base[2], base[3])
        for n in batches:
            q8, w_eff, k8, ksc = _fp8_inputs(n, h, seed=n)
            k8, ksc = base[2], base[3]
            ks = torch.zeros(n, dtype=torch.int32, device=DEV)
            ke = torch.full((n,), h, dtype=torch.int32, device=DEV)
            table = pool.table.expand(n, -1).contiguous()
            lens = ke.view(n, 1)
            row = perf["logits"].setdefault(f"Q={n} H={h}", {})
            row["prefill (contiguous K)"] = safe(
                lambda: bench_ms(lambda: sel.indexer_logits_prefill(q8, w_eff, k8, ksc, ks, ke))
            )
            row["decode (paged cache)"] = safe(
                lambda: bench_ms(
                    lambda: sel.indexer_logits_decode(
                        q8.unsqueeze(1), w_eff, pool.cache, lens, table, h
                    )
                )
            )
            logits = sel.indexer_logits_prefill(q8, w_eff, k8, ksc, ks, ke).relu_()
            out = torch.empty(n, TOPK, dtype=torch.int32, device=DEV)
            trow = perf["topk"].setdefault(f"Q={n} H={h}", {})
            trow["stable_topk"] = safe(
                lambda: bench_ms(
                    lambda: dsa_topk_select(logits, ks, ke, contract=CONTRACT, out=out,
                                            check_ranges=False)  # fmt: skip
                )
            )
            trow["torch.topk"] = safe(lambda: bench_ms(lambda: logits.topk(TOPK, dim=-1)))
            print(f"[perf] Q={n} H={h}: {row} {trow}", flush=True)
            torch.cuda.empty_cache()
    rows_list = [1024, 8192, 32768] if not quick else [1024, 8192]
    for r in rows_list:
        gen = torch.Generator(device=DEV).manual_seed(r)
        a = torch.stack([torch.randperm(8192, generator=gen, device=DEV)[:TOPK] for _ in range(64)])
        a = a.repeat(-(-r // 64), 1)[:r].int().contiguous()
        cases = {"identical": a.clone()}
        b = a.clone()
        b[:, 100:140] = b[:, 100:140].flip(1)
        cases["order-only (every row)"] = b
        c = a.clone()
        c[:, 7] = 70000
        cases["set differs (every row)"] = c
        for name, other in cases.items():
            row = perf["locator"].setdefault(f"R={r} {name}", {})
            row["CUDA kernel (32-bit keys)"] = safe(
                lambda: bench_ms(lambda: abl.locate(a, other, "cuda"))
            )
            row["CUDA kernel (max_key, 17 bits)"] = safe(
                lambda: bench_ms(lambda: abl.locate(a, other, "cuda", max_key=70000))
            )
            row["torch reference"] = safe(lambda: bench_ms(lambda: abl.locate(a, other, "torch")))
            ok = all(torch.equal(x, y) for x, y in zip(abl.locate(a, other, "cuda", max_key=70000),
                                                       abl.locate(a, other, "torch")))  # fmt: skip
            row["byte_equal_to_torch"] = ok
            print(f"[perf] locator R={r} {name}: {row}", flush=True)
    return perf


def roofline_points(perf: dict) -> list[RooflinePoint]:
    pts = []
    for case, row in perf["logits"].items():
        n, h = (int(t.split("=")[1]) for t in case.split())
        if (n, h) not in {(64, 16384), (4096, 16384), (4096, 65536)}:
            continue
        flops = 2.0 * n * h * HEADS * HEAD_DIM
        nbytes = n * HEADS * HEAD_DIM + h * (HEAD_DIM + 4) + n * HEADS * 4 + n * h * 4
        for key in ("prefill (contiguous K)", "decode (paged cache)"):
            if isinstance(row[key], float):
                pts.append(RooflinePoint(f"indexer logits {key.split()[0]} Q={n} H={h // 1024}K",
                                         flops, nbytes, row[key] / 1e3, "FP8 tensor"))  # fmt: skip
    for case, row in perf["topk"].items():
        n, h = (int(t.split("=")[1]) for t in case.split())
        if (n, h) not in {(64, 16384), (4096, 16384), (1, 65536)}:
            continue
        for key in ("stable_topk", "torch.topk"):
            if isinstance(row[key], float):
                nbytes = n * h * 4 + 8 * n + n * TOPK * 4
                pts.append(RooflinePoint(f"{key} Q={n} H={h // 1024}K", n * h, nbytes,
                                         row[key] / 1e3))  # fmt: skip
    for case, row in perf["locator"].items():
        r = int(case.split()[0].split("=")[1])
        if r != 32768 or case.split(maxsplit=1)[1] == "order-only (every row)":
            continue
        nbytes = 2 * r * TOPK * 4 + 3 * r * 4 + 16
        for key in ("CUDA kernel (max_key, 17 bits)", "torch reference"):
            if isinstance(row[key], float):
                impl = "CUDA (17-bit keys)" if key.startswith("CUDA") else "torch"
                label = f"locator {impl} R={r} {case.split(maxsplit=1)[1]}"
                pts.append(RooflinePoint(label, r * TOPK, nbytes, row[key] / 1e3))
    return pts


def plot_perf(perf: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, key, title, pairs in (
        (axes[0], "logits", "DeepGEMM indexer logits (32 heads x 128, FP8)",
         ("prefill (contiguous K)", "decode (paged cache)")),
        (axes[1], "topk", "top-2048 selection on [Q, H] scores", ("stable_topk", "torch.topk")),
        (axes[2], "locator", "first-divergence locator, [R, 2048] int32",
         ("CUDA kernel (32-bit keys)", "CUDA kernel (max_key, 17 bits)", "torch reference")),
    ):  # fmt: skip
        cases = [c for c in perf[key] if all(isinstance(perf[key][c][p], float) for p in pairs)]
        x = np.arange(len(cases))
        for i, p in enumerate(pairs):
            wd = 0.8 / len(pairs)
            ax.bar(x + (i - (len(pairs) - 1) / 2) * wd, [perf[key][c][p] for c in cases], wd,
                   label=p, color=("#00798c", "#edae49", "#d1495b")[i])  # fmt: skip
        ax.set_xticks(x, [c.replace(" ", "\n", 1) for c in cases], rotation=90, fontsize=6)
        ax.set_yscale("log")
        ax.set_ylabel("ms (median)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(f"Kimi-K3.1 DSA ablation kernels on {torch.cuda.get_device_name()}")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- Part C


def write_summary(cons: dict | None, perf: dict | None, path: Path, roof_lines=None) -> None:
    L = [f"### Kimi-K3.1 DSA top-k ablation (RFC #924 item 47), {torch.cuda.get_device_name()}", ""]
    if cons:
        L += [
            f"Consistency: top-k={cons['top_k']}, 32 heads x 128. Train = packed causal prefill, "
            "rollout = chunked prefill + token-by-token paged decode. set / order = share of "
            "queries whose top-k set / rank order differs; first divergence = (query position, "
            "rank, key A vs key B); gap = score margin at the cutoff of flipped queries.",
            "",
        ]
        for name, layout in cons["layouts"].items():
            m = layout["meta"]
            L += [
                f"**{name}** lengths {m['lengths']}: {m['selectable_queries']} queries with more "
                f"than top-k visible keys, {m['zero_score_frac']:.1%} of visible scores exactly 0, "
                f"ties at the cutoff for {m['tie_at_cutoff_frac']:.1%} of them, "
                f"{m['decode_tokens']} decoded tokens.",
                "",
                "| row | factor | bitwise | set diff | order diff | first divergent token "
                "| rank | first set-diff token | key A vs B | tie share of flips "
                "| out max_abs | required |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
            for r, rep in layout["rows"].items():
                ft = rep["first_divergent_token"]
                gap = rep["cutoff_gap"]
                ties = "-" if not gap["n"] else f"{gap['tie_frac']:.0%} (n={gap['n']})"
                fs = rep["first_set_divergent_token"]
                prob = layout["problems"][r]
                L.append(
                    f"| {r} | {ROW_LABEL[r]} | {'yes' if rep['bitwise_equal'] else 'no'} | "
                    f"{100 * rep['set_diff_frac']:.2f}% | {100 * rep['order_diff_frac']:.2f}% | "
                    f"{'-' if ft is None else ft['query']} | {'-' if ft is None else ft['rank']} | "
                    f"{fs if fs is not None else '-'} | "
                    f"{'-' if ft is None else str(ft['key_a']) + ' vs ' + str(ft['key_b'])} | "
                    f"{ties} | {rep.get('out_max_abs', float('nan')):.3g} | "
                    f"{'ok' if not prob else 'FAIL: ' + '; '.join(prob)} |"
                )
            a3 = layout["rows"]["A3a"]["parts"]["decode_paged_vs_prefill"]
            L += [
                "",
                f"A3a logits: paged decode vs contiguous prefill, {a3['logit_mismatch_entries']} "
                f"mismatching entries over {a3['queries']} decoded tokens, max_abs "
                f"{a3['logit_max_abs']:.3g}.",
                "",
            ]
    if perf:
        for key, title in (
            ("logits", "Indexer logits (ms): prefill vs paged decode"),
            ("topk", "Top-2048 selection (ms)"),
            ("locator", "First-divergence locator (ms), R rows x 2048"),
        ):
            names = [k for k in next(iter(perf[key].values())) if k != "byte_equal_to_torch"]
            L += ["", f"**{title}**", "", "| case | " + " | ".join(names) + " |",
                  "|---|" + "---|" * len(names)]  # fmt: skip
            for case, row in perf[key].items():
                cells = [
                    f"{row[n]:.4f}" if isinstance(row[n], float) else str(row[n]) for n in names
                ]
                L.append(f"| {case} | " + " | ".join(cells) + " |")
        if roof_lines:
            L += ["", "**Roofline (compulsory HBM traffic)**", "", *roof_lines]
    path.write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    cons = perf = None
    cons_path, perf_path = out / "ablation.json", out / "perf.json"
    if args.skip_ablation:
        cons = json.loads(cons_path.read_text()) if cons_path.exists() else None
    else:
        cons = run_consistency(args.quick)
        cons_path.write_text(json.dumps(cons, indent=1))
    if cons:
        plot_consistency(cons, out / "dsa-topk-ablation-consistency.png")
    roof_lines = None
    if args.skip_perf:
        perf = json.loads(perf_path.read_text()) if perf_path.exists() else None
    else:
        perf = run_perf(args.quick)
    if perf:
        base = device_roofs()
        fp8 = FP8_ROOF if base is H20 else 1979e12
        roofs = DeviceRoofs(
            base.name, base.hbm_bytes_per_s, {**base.compute_flops_per_s, "FP8 tensor": fp8}
        )
        bw = perf.get("roofline", {}).get("measured_copy_bw") or measured_copy_bandwidth()
        points = roofline_points(perf)
        rows = roofline_rows(points, roofs, bw)
        perf["roofline"] = {"measured_copy_bw": bw, "rows": rows}
        perf_path.write_text(json.dumps(perf, indent=1))
        plot_perf(perf, out / "dsa-topk-ablation-perf.png")
        plot_roofline(
            points,
            out / "dsa-topk-ablation-roofline.png",
            roofs=roofs,
            measured_bw=bw,
            title=f"Ablation kernels on {roofs.name} (FLOP = MACs x2 / comparisons)",
        )
        roof_lines = roofline_markdown(rows)
    write_summary(cons, perf, out / "summary.md", roof_lines)
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
