# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 MXFP4/MXFP8 ablation (RFC #924 item 49): consistency matrix + epilogue performance.

Part A runs the A/C rows of ``rl_engine.ops.quant.mx_ablation`` on the routed-expert MLP block and
a dense all-linear projection at Kimi-K3.1 widths (hidden 7168). Part B times the new fused
``k31_mx_epilogue`` kernel against the unfused PyTorch golden and against the best chain of
existing in-repo kernels (item-25 ``lora_epilogue_add`` + ``mxfp8_act_quant``), with byte-equality
checks. Part C renders PNGs, ``summary.md`` and JSON.

Run on an SM90 GPU from the repo root::

    PYTHONPATH=. python benchmarks/benchmark_kimi_k31_abl_mxfp.py [--quick]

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
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.contracts.diagnostics.k31_mx_ablation import K31_MX_ROWS  # noqa: E402
from rl_engine.ops.quant import k31_mx_epilogue as epi  # noqa: E402
from rl_engine.ops.quant import mx_ablation as abl  # noqa: E402

DEV = "cuda"
ROW_LABEL = {r.row_id: r.label for r in K31_MX_ROWS}
OUT_DIR = "docs/assets/validation/kimi-k31-abl-mxfp"
# ~12 FP32 operations per element: 2 scale muls + LoRA mul/add + BF16 round + amax + divide + clamp
FLOP_PER_ELEM = 12


# --------------------------------------------------------------------------- Part A


def run_consistency(quick: bool) -> dict:
    if quick:
        cfg = abl.AblationConfig(
            hidden=1024, moe_intermediate=512, dense_out=512, tokens=40, vocab=256
        )
    else:
        cfg = abl.AblationConfig()
    res = abl.run_ablation(cfg)
    for name, tgt in res.items():
        tgt["problems"] = {r: abl.check_row(r, rep, tgt["meta"]) for r, rep in tgt["rows"].items()}
        status = ", ".join(
            f"{r}={'ok' if not p else 'MISMATCH'}" for r, p in tgt["problems"].items()
        )
        print(f"[ablation] {name}: {status}", flush=True)
    return {
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
        "targets": res,
    }


def _cell(rep: dict) -> str:
    ft = rep.get("first_divergent_token")
    if rep["bitwise_equal"]:
        return "bitwise 0"
    ulp = rep.get("median_ulp")
    ulp_s = "" if ulp is None else f" / med ULP {ulp:.0f}"
    where = "-" if ft is None else f"1st ({ft['token']},{ft['element']})"
    return (
        f"{100 * rep['mismatch_frac']:.2g}% differ, {where}\n"
        f"max_abs {rep['max_abs']:.3g} / max ULP {rep['max_ulp']}{ulp_s}"
    )


def _is_control(r: str) -> bool:
    return r in ("A0", "C0", "C1", "C2")


def plot_consistency(cons: dict, path: Path) -> None:
    targets = cons["targets"]
    rows = list(next(iter(targets.values()))["rows"])
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.7, 1], hspace=0.3, wspace=0.18, top=0.89)
    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    cells = [
        [f"{r}  {ROW_LABEL[r]}"] + [_cell(targets[n]["rows"][r]) for n in targets] for r in rows
    ]
    table = ax.table(
        cellText=cells,
        colLabels=["row (one factor vs strict contract)"] + list(targets),
        loc="center",
        cellLoc="left",
        colWidths=[0.30] + [0.34] * len(targets),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 3.1)
    for i, r in enumerate(rows, start=1):
        for j, n in enumerate(targets, start=1):
            rep = targets[n]["rows"][r]
            if _is_control(r):
                color = "#cfe8e8" if rep["bitwise_equal"] else "#e8a0a0"
            else:  # a different contract: drift is the expected, documented outcome
                color = "#f7e3b5" if not rep["bitwise_equal"] else "#e8f0d0"
            table[i, j].set_facecolor(color)
    m0 = next(iter(targets.values()))["meta"]
    fig.suptitle(
        f"Kimi-K3.1 MXFP4-weight / MXFP8-activation ablation on {torch.cuda.get_device_name()}: "
        f"{m0['tokens']} tokens, hidden {m0['hidden']}, LoRA r={m0['lora_rank']}\n"
        "teal = bitwise 0 under ONE contract (A0 strict train vs rollout, C controls); amber = "
        "a different contract, drift reported (no zero-mismatch claim across contracts)",
        fontsize=10,
        y=0.975,
    )
    a_rows = [r for r in rows if r.startswith("A") and r != "A0"]
    width = 0.8 / len(targets)
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])
    colors = ["#00798c", "#d1495b", "#edae49"]
    for k, n in enumerate(targets):
        reps = targets[n]["rows"]
        x = np.arange(len(a_rows)) + k * width
        ax1.bar(x, [100 * reps[r]["mismatch_frac"] or np.nan for r in a_rows], width,
                color=colors[k], label=n)  # fmt: skip
        drift = [reps[r].get("logp", {}).get("max_abs", np.nan) for r in a_rows]
        ax2.bar(
            x, [d if d == d and d > 0 else np.nan for d in drift], width, color=colors[k], label=n
        )
    for ax, ylabel, title in (
        (
            ax1,
            "% of output elements that differ (log; no bar = 0)",
            "BF16 output elements changed by the factor",
        ),
        (
            ax2,
            "max |delta selected logp| (log; no bar = not measured)",
            "selected-token logp drift (tiny LM-head stand-in)",
        ),
    ):
        ax.set_xticks(np.arange(len(a_rows)) + width * (len(targets) - 1) / 2, a_rows)
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Part B


def bench_ms(fn) -> float:
    return float(triton.testing.do_bench(fn, warmup=10, rep=50, return_mode="median"))


def safe(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - record, never crash the sweep
        torch.cuda.empty_cache()
        return f"error: {type(exc).__name__}: {str(exc)[:160]}"


def _inputs(m: int, n: int, seed: int = 0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    acc = torch.randn(m, n, generator=g, device=DEV) * 3.0
    delta = torch.randn(m, n, generator=g, device=DEV)
    return acc, delta


def _chain(acc, delta, scale):
    """Best chain of existing in-repo kernels: item-25 epilogue kernel, then the MXFP8 quant."""
    from rl_engine.kernels.ops.cuda.moe.mxfp8_act_quant import mxfp8_act_quant_fwd_cuda
    from rl_engine.models.kimi_k31.lora import lora_epilogue_add

    out = lora_epilogue_add(acc, delta, scale)
    return out, mxfp8_act_quant_fwd_cuda(out, check_finite=False)


def run_perf(quick: bool) -> dict:
    shapes = [(64, 4096), (512, 7168), (4096, 4096)] if quick else [
        (64, 7168), (512, 7168), (4096, 4096), (4096, 7168), (16384, 7168),
    ]  # fmt: skip
    scale = 2.0
    perf: dict = {"epilogue": {}}
    for m, n in shapes:
        acc, delta = _inputs(m, n, m)
        key = f"M={m} N={n}"
        row: dict = {}
        row["fused CUDA k31_mx_epilogue"] = safe(
            lambda acc=acc, delta=delta: bench_ms(
                lambda: epi.k31_mx_epilogue(acc, delta, scale, check_finite=False)
            )
        )
        row["fused CUDA, no re-quant"] = safe(
            lambda acc=acc, delta=delta: bench_ms(
                lambda: epi.k31_mx_epilogue(acc, delta, scale, requant=False, check_finite=False)
            )
        )
        row["CUDA chain (lora_epilogue_add + mxfp8_act_quant)"] = safe(
            lambda acc=acc, delta=delta: bench_ms(lambda: _chain(acc, delta, scale))
        )
        row["torch golden (unfused)"] = safe(
            lambda acc=acc, delta=delta: bench_ms(
                lambda: epi.k31_mx_epilogue_reference(acc, delta, scale)
            )
        )
        try:
            fused = epi.k31_mx_epilogue(acc, delta, scale)
            gold = epi.k31_mx_epilogue_reference(acc, delta, scale)
            chain_out, chain_mx = _chain(acc, delta, scale)
            if fused.mx is None or gold.mx is None:
                raise RuntimeError("missing re-quantized payload")
            eq = lambda a, b: bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))  # noqa: E731
            row["byte_equal_to_torch_golden"] = (
                eq(fused.out, gold.out)
                and bool(torch.equal(fused.mx.codes, gold.mx.codes))
                and bool(torch.equal(fused.mx.scales, gold.mx.scales))
            )
            row["byte_equal_to_cuda_chain"] = (
                eq(fused.out, chain_out)
                and bool(torch.equal(fused.mx.codes, chain_mx.codes))
                and bool(torch.equal(fused.mx.scales, chain_mx.scales))
            )
        except (RuntimeError, MemoryError) as exc:
            row["byte_equal_to_torch_golden"] = row["byte_equal_to_cuda_chain"] = (
                f"unverified: {type(exc).__name__}: {str(exc)[:160]}"
            )
        perf["epilogue"][key] = row
        print(f"[perf] {key}: {row}", flush=True)
        torch.cuda.empty_cache()
    return perf


def epilogue_bytes(m: int, n: int, requant: bool = True) -> float:
    """Compulsory HBM traffic: FP32 acc + FP32 delta in, BF16 out (+ codes + E8M0 scales)."""
    base = m * n * (4 + 4 + 2)
    return base + (m * n + m * n // 32 if requant else 0)


def roofline_points(perf: dict) -> list[RooflinePoint]:
    pts = []
    for case, row in perf["epilogue"].items():
        m, n = (int(t.split("=")[1]) for t in case.split())
        if m * n < 4096 * 4096:
            continue
        flops = float(FLOP_PER_ELEM * m * n)
        nbytes = epilogue_bytes(m, n)
        for key, label in (
            ("fused CUDA k31_mx_epilogue", "fused k31_mx_epilogue"),
            ("CUDA chain (lora_epilogue_add + mxfp8_act_quant)", "CUDA chain (2 kernels)"),
            ("torch golden (unfused)", "torch golden"),
        ):
            if isinstance(row[key], float):
                # every implementation is charged the same compulsory traffic, so the
                # percentage of roof is comparable (the unfused ones really move more bytes)
                pts.append(RooflinePoint(f"{label} {m}x{n}", flops, nbytes, row[key] / 1e3))
    return pts


def plot_perf(perf: dict, path: Path) -> None:
    cases = list(perf["epilogue"])
    keys = [
        "fused CUDA k31_mx_epilogue",
        "CUDA chain (lora_epilogue_add + mxfp8_act_quant)",
        "torch golden (unfused)",
    ]
    colors = ["#00798c", "#edae49", "#d1495b"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    x = np.arange(len(cases))
    wd = 0.8 / len(keys)
    for i, k in enumerate(keys):
        vals = [perf["epilogue"][c][k] if isinstance(perf["epilogue"][c][k], float) else np.nan
                for c in cases]  # fmt: skip
        axes[0].bar(x + (i - 1) * wd, vals, wd, label=k, color=colors[i])
    axes[0].set_xticks(x, [c.replace(" ", "\n") for c in cases], fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("ms (median)")
    axes[0].set_title(
        "fused FP32 epilogue + MXFP8 re-quant (acc FP32 + delta FP32 -> BF16 + MXFP8)"
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)
    for i, k in enumerate(keys[1:], start=1):
        sp = []
        for case in cases:
            row = perf["epilogue"][case]
            base, fused = row[k], row[keys[0]]
            valid = isinstance(base, float) and isinstance(fused, float) and fused > 0 and base > 0
            sp.append(base / fused if valid else np.nan)
        axes[1].bar(x + (i - 1.5) * 0.4, sp, 0.4, label=f"vs {k}", color=colors[i])
    axes[1].axhline(1.0, color="black", linewidth=0.8)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, [c.replace(" ", "\n") for c in cases], fontsize=8)
    axes[1].set_ylabel("speedup of the fused kernel (x)")
    axes[1].set_title("speedup over the unfused paths (byte-equal outputs)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle(f"k31_mx_epilogue on {torch.cuda.get_device_name()}")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- Part C


def write_summary(cons: dict | None, perf: dict | None, path: Path, roof_lines=None) -> None:
    L = [
        f"### Kimi-K3.1 MXFP4/MXFP8 ablation (RFC #924 item 49), {torch.cuda.get_device_name()}",
        "",
    ]
    if cons:
        L += [
            "Strict contract: MXFP8 (E4M3, block 32, OCP floor E8M0) activations x dequantized "
            "MXFP4 "
            "(E2M1, block 32) weights in a batch-invariant FP32 GEMM, FP32 epilogue with FP32 LoRA "
            "delta and ONE BF16 rounding (`k31_mx_epilogue`). Rows A1-A6 change one choice; they "
            "are different contracts, so drift is reported and never claimed equal. Weights are "
            "synthetic heavy-tailed; MXFP4 weight dequant (item 10) and the grouped expert GEMM "
            "(item 22) are stand-ins. first divergent = (token, element) of the first differing "
            "BF16 output; ULP is the BF16 ordered-integer distance (sign flips near zero make it "
            "large, hence the median); logp = max change of the selected-token log-prob on a tiny "
            "LM-head stand-in; requant = share of the output's MXFP8 bytes the next layer would "
            "see differently.",
            "",
        ]
        for name, tgt in cons["targets"].items():
            m = tgt["meta"]
            lay = ", ".join(f"{ly['name']} {ly['N']}x{ly['K']}" for ly in m["layers"])
            sat = m["act_saturation"]["floor"]
            L += [
                f"**{name}**: {m['tokens']} tokens over {m['experts_materialized']} expert(s) "
                f"{m['tokens_per_expert']}, layers {lay}, LoRA r={m['lora_rank']} scale "
                f"{m['lora_scale']}; BF16 dequant of the weights exact: "
                f"{m['weight_dequant_bf16_exact']}; activation saturation under the floor rule: "
                f"{100 * sat['elem_frac']:.2f}% of elements, "
                f"{100 * sat['block_frac']:.1f}% of blocks.",
                "",
                "| row | factor | bitwise | % elems differ | first divergent (token, elem) "
                "| max_abs "
                "| max ULP | median ULP | logp max abs | requant code diff | required |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
            for r, rep in tgt["rows"].items():
                ft = rep.get("first_divergent_token")
                lp = rep.get("logp", {}).get("max_abs")
                rq = rep.get("requant", {}).get("code_mismatch_frac")
                prob = tgt["problems"][r]
                L.append(
                    f"| {r} | {ROW_LABEL[r]} | {'yes' if rep['bitwise_equal'] else 'no'} | "
                    f"{100 * rep['mismatch_frac']:.3g} | "
                    f"{'-' if ft is None else (ft['token'], ft['element'])} | "
                    f"{rep['max_abs']:.3g} | "
                    f"{rep['max_ulp']} | {rep.get('median_ulp', 0):.0f} | "
                    f"{'-' if lp is None else format(lp, '.3g')} | "
                    f"{'-' if rq is None else format(100 * rq, '.3g') + '%'} | "
                    f"{'ok' if not prob else 'FAIL: ' + '; '.join(prob)} |"
                )
            a0 = tgt["rows"]["A0"]
            L += [
                "",
                f"A0 also covers the gradients (dX): {a0['grad']['numel']} elements, "
                f"{a0['grad']['n_mismatch']} differ; and the MXFP8 bytes of the output: "
                f"{a0['requant']['code_mismatch']} code / {a0['requant']['scale_mismatch']} scale "
                "bytes differ.",
                "",
            ]
    if perf:
        names = [k for k in next(iter(perf["epilogue"].values())) if not k.startswith("byte_equal")]
        L += ["**k31_mx_epilogue (ms, median)**", "", "| case | " + " | ".join(names)
              + " | byte-equal torch golden | byte-equal CUDA chain |",
              "|---|" + "---|" * (len(names) + 2)]  # fmt: skip
        for case, row in perf["epilogue"].items():
            cells = [f"{row[n]:.4f}" if isinstance(row[n], float) else str(row[n]) for n in names]
            L.append(
                f"| {case} | " + " | ".join(cells)
                + f" | {row['byte_equal_to_torch_golden']} | {row['byte_equal_to_cuda_chain']} |"
            )  # fmt: skip
        if roof_lines:
            L += [
                "",
                "**Roofline** (compulsory HBM traffic = FP32 acc + FP32 delta in, BF16 + MXFP8 "
                f"codes + scales out; ~{FLOP_PER_ELEM} FLOP per element; every implementation is "
                "charged the same compulsory bytes)",
                "",
                *roof_lines,
            ]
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
    cons_path, perf_path = out / "results.json", out / "perf.json"
    if args.skip_ablation:
        cons = json.loads(cons_path.read_text()) if cons_path.exists() else None
    else:
        cons = run_consistency(args.quick)
        cons_path.write_text(json.dumps(cons, indent=1))
    if cons:
        plot_consistency(cons, out / "mx-ablation-consistency.png")
    roof_lines = None
    if args.skip_perf:
        perf = json.loads(perf_path.read_text()) if perf_path.exists() else None
    else:
        perf = run_perf(args.quick)
    if perf:
        roofs = device_roofs()
        bw = perf.get("roofline", {}).get("measured_copy_bw") or measured_copy_bandwidth()
        points = roofline_points(perf)
        rows = roofline_rows(points, roofs, bw)
        perf["roofline"] = {"measured_copy_bw": bw, "rows": rows}
        perf_path.write_text(json.dumps(perf, indent=1))
        plot_perf(perf, out / "mx-ablation-perf.png")
        plot_roofline(
            points,
            out / "mx-ablation-roofline.png",
            roofs=roofs,
            measured_bw=bw,
            title=f"k31_mx_epilogue on {roofs.name} (FLOP ~{FLOP_PER_ELEM}/element)",
        )
        roof_lines = roofline_markdown(rows)
    write_summary(cons, perf, out / "summary.md", roof_lines)
    print(f"wrote results to {out}")


if __name__ == "__main__":
    main()
