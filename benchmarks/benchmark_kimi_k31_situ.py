# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark of the strict SiTU-GLU activation (Kimi-K3.1, RFC #924 item 23).

Times forward and forward+backward for I = 3072, bf16, with routing weights: strict CUDA,
strict Triton and an eager PyTorch baseline (the reference chain in FP32, cast to bf16).
Also reports relative L2 error against an FP64 reference, and a train/rollout consistency
study comparing the native stacks (eager and ``torch.compile`` of the same chain) with the
strict ops: train-vs-rollout mismatch, batch invariance, run-to-run determinism of ``dw`` and
the strict CUDA vs Triton cross-profile mismatch. Writes ``perf.json``, ``summary.md``,
``situ-perf.png``, ``situ-roofline.png`` and ``situ-consistency.png`` into ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import pathlib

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
from rl_engine.ops.activation.situ_glu import situ_glu, situ_glu_reference

BETA = 4.0
LINEAR_BETA = 25.0
INTER = 3072
ROWS = (1024, 8192, 32768)
IMPLS = ("cuda", "triton", "eager")

CONS_ROWS = 4096
ROLLOUT_CHUNKS = (1, 7, 64, 256)
SUBSET_SIZES = (1, 7, 64, 512)
SUBSET_STARTS = (0, 1000)
DETERMINISM_RUNS = 10
ULP_BINS = 8
TENSORS = ("out", "dx", "dw")
NATIVE_PAIR = "native (compiled train vs eager rollout)"
STRICT_STACKS = ("strict-cuda", "strict-triton")
COLORS = {  # Okabe-Ito
    "native-eager": "#0072B2",
    "native-compiled": "#E69F00",
    "strict-cuda": "#009E73",
    "strict-triton": "#CC79A7",
    NATIVE_PAIR: "#D55E00",
}
FLOOR = 1e-10


def _eager(x, w):
    return situ_glu_reference(x, BETA, LINEAR_BETA, w, dtype=torch.float32).to(x.dtype)


def _fwd_fn(impl, x, w):
    if impl == "eager":
        return lambda: _eager(x, w)
    return lambda: situ_glu(x, beta=BETA, linear_beta=LINEAR_BETA, routing_weights=w, impl=impl)


def _fwdbwd_fn(impl, x, w, dout):
    xg = x.clone().requires_grad_(True)
    wg = w.clone().requires_grad_(True)
    fwd = _fwd_fn(impl, xg, wg)

    def run():
        xg.grad = None
        wg.grad = None
        fwd().backward(dout)

    return run


def _accuracy(x, w, dout):
    ref_x = x.double().requires_grad_(True)
    ref_w = w.double().requires_grad_(True)
    ref = situ_glu_reference(ref_x, BETA, LINEAR_BETA, ref_w)
    ref.backward(dout.double())
    res = {}
    for impl in IMPLS:
        xg = x.clone().requires_grad_(True)
        wg = w.clone().requires_grad_(True)
        out = _fwd_fn(impl, xg, wg)()
        out.backward(dout)

        def rel(a, b):
            return ((a.double() - b).norm() / b.norm()).item()

        res[impl] = {
            "out": rel(out.detach(), ref.detach()),
            "dx": rel(xg.grad, ref_x.grad),
            "dw": rel(wg.grad, ref_w.grad),
        }
    return res


def _perf_and_accuracy():
    from triton.testing import do_bench

    perf = {impl: {"fwd_ms": {}, "fwdbwd_ms": {}} for impl in IMPLS}
    gen = torch.Generator(device="cuda").manual_seed(0)
    for rows in ROWS:
        x = (torch.randn(rows, 2 * INTER, device="cuda", generator=gen) * 2).to(torch.bfloat16)
        w = torch.rand(rows, device="cuda", generator=gen) + 0.1
        dout = torch.randn(rows, INTER, device="cuda", generator=gen).to(torch.bfloat16)
        for impl in IMPLS:
            perf[impl]["fwd_ms"][str(rows)] = do_bench(_fwd_fn(impl, x, w))
            perf[impl]["fwdbwd_ms"][str(rows)] = do_bench(_fwdbwd_fn(impl, x, w, dout))
    gen = torch.Generator(device="cuda").manual_seed(1)
    rows = 4096
    ax = (torch.randn(rows, 2 * INTER, device="cuda", generator=gen) * 2).to(torch.bfloat16)
    aw = torch.rand(rows, device="cuda", generator=gen) + 0.1
    ad = torch.randn(rows, INTER, device="cuda", generator=gen).to(torch.bfloat16)
    return perf, _accuracy(ax, aw, ad)


def _strict_fn(impl):
    return lambda x, w: situ_glu(
        x, beta=BETA, linear_beta=LINEAR_BETA, routing_weights=w, impl=impl
    )


def _fwdbwd(fn, x, w, dout):
    """Forward + backward of ``fn`` on fresh leaves; returns detached (out, dx, dw)."""
    xg = x.detach().clone().requires_grad_(True)
    wg = w.detach().clone().requires_grad_(True)
    out = fn(xg, wg)
    out.backward(dout)
    return out.detach(), xg.grad, wg.grad


def _rollout(fn, x, w):
    """Forward-only under no_grad over decode-like row slices of cycling sizes."""
    outs = []
    start = 0
    step = 0
    with torch.no_grad():
        while start < x.shape[0]:
            n = ROLLOUT_CHUNKS[step % len(ROLLOUT_CHUNKS)]
            outs.append(fn(x[start : start + n], w[start : start + n]))
            start += n
            step += 1
    return torch.cat(outs)


def _diff(a, b):
    return {
        "max_abs": (a.double() - b.double()).abs().max().item(),
        "mismatch": (a != b).double().mean().item(),
    }


def _ordered_bits(t):
    i = t.view(torch.int16).to(torch.int32)
    m = i & 0x7FFF
    return torch.where(i < 0, -m, m)


def _consistency():
    gen = torch.Generator(device="cuda").manual_seed(2)
    x = (torch.randn(CONS_ROWS, 2 * INTER, device="cuda", generator=gen) * 2).to(torch.bfloat16)
    w = torch.rand(CONS_ROWS, device="cuda", generator=gen) + 0.1
    dout = torch.randn(CONS_ROWS, INTER, device="cuda", generator=gen).to(torch.bfloat16)

    stacks = {"native-eager": _eager}
    compiled = torch.compile(_eager, dynamic=False)
    try:
        _fwdbwd(compiled, x, w, dout)
        stacks["native-compiled"] = compiled
    except Exception as e:  # compile backend failures vary widely (inductor, triton, driver)
        print(f"note: torch.compile of the native core failed, skipping native-compiled: {e!r}")
    stacks.update({f"strict-{impl}": _strict_fn(impl) for impl in ("cuda", "triton")})

    full = {name: _fwdbwd(fn, x, w, dout) for name, fn in stacks.items()}

    pairs = {NATIVE_PAIR: ("native-compiled", "native-eager")}
    pairs.update({name: (name, name) for name in STRICT_STACKS})
    train_vs_rollout = {}
    per_row = {}
    for name, (train, rollout) in pairs.items():
        if train not in stacks:
            continue
        t_out = full[train][0]
        r_out = _rollout(stacks[rollout], x, w)
        train_vs_rollout[name] = _diff(t_out, r_out)
        per_row[name] = (t_out.double() - r_out.double()).abs().amax(dim=1).cpu().numpy()

    batch_invariance = {}
    for name, fn in stacks.items():
        per_subset = {}
        for start in SUBSET_STARTS:
            for n in SUBSET_SIZES:
                sl = slice(start, start + n)
                sub = _fwdbwd(fn, x[sl], w[sl], dout[sl])
                per_subset[f"start{start}_n{n}"] = {
                    t: _diff(s, f[sl]) for t, s, f in zip(TENSORS, sub, full[name])
                }
        worst = {
            t: {k: max(d[t][k] for d in per_subset.values()) for k in ("max_abs", "mismatch")}
            for t in TENSORS
        }
        batch_invariance[name] = {"worst": worst, "subsets": per_subset}

    determinism = {}
    for name, fn in stacks.items():
        first_dw = full[name][2]
        differing = sum(
            not torch.equal(_fwdbwd(fn, x, w, dout)[2], first_dw)
            for _ in range(DETERMINISM_RUNS - 1)
        )
        determinism[name] = {"runs": DETERMINISM_RUNS, "dw_not_bitwise_equal_to_first": differing}

    cross_profile = {
        t: _diff(c, tr) for t, c, tr in zip(TENSORS, full["strict-cuda"], full["strict-triton"])
    }

    cons = {
        "rows": CONS_ROWS,
        "rollout_chunks": list(ROLLOUT_CHUNKS),
        "train_vs_rollout": train_vs_rollout,
        "batch_invariance": batch_invariance,
        "dw_determinism": determinism,
        "cross_profile_cuda_vs_triton": cross_profile,
    }
    if "native-compiled" in full:
        ulp = (
            (_ordered_bits(full["native-compiled"][0]) - _ordered_bits(full["native-eager"][0]))
            .abs()
            .flatten()
            .clamp(max=ULP_BINS - 1)
        )
        cons["ulp_hist_compiled_vs_eager"] = torch.bincount(ulp, minlength=ULP_BINS).tolist()
    return cons, per_row


def _logbars(ax, xs, vals, width, floor, **kw):
    """Bars on a log axis; exact zeros become a floor bar annotated with '0'."""
    vals = np.asarray(vals, dtype=float)
    ax.bar(xs, np.maximum(vals, floor), width, **kw)
    for xv, v in zip(xs, vals):
        if v == 0:
            ax.text(xv, floor, "0", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(bottom=floor / 3)


def _plot_consistency(cons, per_row, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    tvr = cons["train_vs_rollout"]
    xs = np.arange(len(tvr))
    _logbars(
        ax_a,
        xs,
        [v["mismatch"] for v in tvr.values()],
        0.6,
        1e-9,
        color=[COLORS[n] for n in tvr],
    )
    ax_a.set_xticks(xs, [n.replace(" (", "\n(") for n in tvr], fontsize=8)
    ax_a.set_ylabel("fraction of bitwise-mismatched outputs")
    ax_a.set_title("(a) train (fwd+bwd, full batch) vs rollout (fwd, row slices)")

    idx = np.arange(CONS_ROWS)
    for i, (name, vals) in enumerate(per_row.items()):
        if vals.max() == 0:
            ax_b.axhline(
                FLOOR,
                color=COLORS[name],
                lw=4 - 1.5 * i,
                ls="--",
                label=f"{name}: 0 (bitwise equal)",
            )
        else:
            ax_b.scatter(idx, np.maximum(vals, FLOOR), s=3, color=COLORS[name], label=name)
    ax_b.set_yscale("log")
    ax_b.set_ylim(bottom=FLOOR / 3)
    ax_b.set_xlabel("row index")
    ax_b.set_ylabel("per-row max |train - rollout|")
    ax_b.set_title("(b) per-row train vs rollout difference")
    ax_b.legend(fontsize=7, markerscale=3)

    bi = cons["batch_invariance"]
    width = 0.8 / len(bi)
    for i, (name, res) in enumerate(bi.items()):
        pos = np.arange(len(TENSORS)) + (i - (len(bi) - 1) / 2) * width
        _logbars(
            ax_c,
            pos,
            [res["worst"][t]["max_abs"] for t in TENSORS],
            width,
            FLOOR,
            color=COLORS[name],
            label=name,
        )
    ax_c.set_xticks(np.arange(len(TENSORS)), TENSORS)
    ax_c.set_ylabel("max |subset run - full-batch rows| (worst over subsets)")
    ax_c.set_title("(c) batch invariance (sizes 1/7/64/512, starts 0/1000)")
    ax_c.legend(fontsize=8)

    ulp = cons.get("ulp_hist_compiled_vs_eager")
    if ulp is None:
        ax_d.text(0.5, 0.5, "native-compiled unavailable", ha="center", transform=ax_d.transAxes)
    else:
        _logbars(ax_d, np.arange(ULP_BINS), ulp, 0.7, 0.5, color=COLORS["native-compiled"])
        labels = [str(i) for i in range(ULP_BINS - 1)] + [f">={ULP_BINS - 1}"]
        ax_d.set_xticks(np.arange(ULP_BINS), labels)
    ax_d.set_xlabel("bf16 ulp distance")
    ax_d.set_ylabel("output elements")
    ax_d.set_title("(d) native compiled vs eager outputs")

    for ax in axes.flat:
        ax.grid(True, which="major", axis="y", alpha=0.3)
    fig.text(
        0.5,
        0.005,
        "Bars annotated 0 are exactly zero (bitwise equal), drawn at the plotting floor.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _consistency_lines(cons):
    lines = [
        "",
        f"## Train/rollout consistency ({cons['rows']} rows)",
        "",
        "### Train (fwd+bwd, full batch) vs rollout (fwd, no_grad, row slices "
        f"{cons['rollout_chunks']})",
        "",
        "| pair | mismatch fraction | max abs diff |",
        "|---|---|---|",
    ]
    for name, d in cons["train_vs_rollout"].items():
        lines.append(f"| {name} | {d['mismatch']:.3e} | {d['max_abs']:.3e} |")
    lines += [
        "",
        "### Batch invariance (worst over subset sizes "
        f"{list(SUBSET_SIZES)} at starts {list(SUBSET_STARTS)}; max abs diff / mismatch fraction)",
        "",
        "| stack | out | dx | dw |",
        "|---|---|---|---|",
    ]
    for name, res in cons["batch_invariance"].items():
        cells = " | ".join(
            f"{res['worst'][t]['max_abs']:.3e} / {res['worst'][t]['mismatch']:.3e}" for t in TENSORS
        )
        lines.append(f"| {name} | {cells} |")
    lines += [
        "",
        f"### dw run-to-run determinism ({DETERMINISM_RUNS} runs)",
        "",
        "| stack | repeat runs not bitwise equal to first |",
        "|---|---|",
    ]
    for name, d in cons["dw_determinism"].items():
        lines.append(f"| {name} | {d['dw_not_bitwise_equal_to_first']} / {d['runs'] - 1} |")
    lines += [
        "",
        "### Cross-profile: strict-cuda vs strict-triton",
        "",
        "| tensor | mismatch fraction | max abs diff |",
        "|---|---|---|",
    ]
    for t, d in cons["cross_profile_cuda_vs_triton"].items():
        lines.append(f"| {t} | {d['mismatch']:.3e} | {d['max_abs']:.3e} |")
    ulp = cons.get("ulp_hist_compiled_vs_eager")
    if ulp is not None:
        lines += [
            "",
            "### Native compiled vs eager output, bf16 ulp distance histogram "
            f"(last bin >= {ULP_BINS - 1})",
            "",
            "| ulp | " + " | ".join(str(i) for i in range(ULP_BINS)) + " |",
            "|---" * (ULP_BINS + 1) + "|",
            "| elements | " + " | ".join(str(c) for c in ulp) + " |",
        ]
    return lines


def _plot(perf, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("fwd_ms", "fwdbwd_ms"), ("forward", "forward + backward")):
        for impl in IMPLS:
            ax.plot(ROWS, [perf[impl][key][str(r)] for r in ROWS], marker="o", label=impl)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("rows (I = 3072, bf16, with routing weights)")
        ax.set_ylabel("ms")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _perf_lines(perf, accuracy):
    lines = [
        "| impl | rows | fwd ms | fwd+bwd ms |",
        "|---|---|---|---|",
    ]
    for impl in IMPLS:
        for r in ROWS:
            lines.append(
                f"| {impl} | {r} | {perf[impl]['fwd_ms'][str(r)]:.4f} "
                f"| {perf[impl]['fwdbwd_ms'][str(r)]:.4f} |"
            )
    lines += [
        "",
        "## Accuracy (relative L2 vs FP64 reference, 4096 rows)",
        "",
        "| impl | out | dx | dw |",
        "|---|---|---|---|",
    ]
    for impl in IMPLS:
        a = accuracy[impl]
        lines.append(f"| {impl} | {a['out']:.3e} | {a['dx']:.3e} | {a['dw']:.3e} |")
    return lines


# Roofline work model per output element (I columns of a row, bf16 I/O, FP32 math).
# Forward, 12 FP32 ops including 3 transcendentals counted as 1 op each:
#   g/beta, tanh, *beta, exp(-g), 1+, 1/x, a*s, u/lb, tanh, *lb, p*U, *w
# Forward bytes: read g, u (2 x 2) and write out (2), so 6 per element.
# Backward: the recompute (11) plus the derivatives (15) is 26 ops. Its bytes are read x (4) +
# dout (2) and write dx (4), so 10 per element.
# fwd+bwd as timed (an autograd step) is the sum of the two. The routing weights add 4 bytes
# per row and are negligible.
_FWD_OPS, _FWD_BYTES = 12, 6
_BWD_OPS, _BWD_BYTES = 26, 10


def _roofline(perf, path):
    """Plot the roofline of the largest timed size; return its summary.md lines."""
    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    rows = str(max(ROWS))
    n = int(rows) * INTER
    pts = []
    for impl in IMPLS:
        pts.append(
            RooflinePoint(
                f"fwd {impl} rows={rows}",
                _FWD_OPS * n,
                _FWD_BYTES * n,
                perf[impl]["fwd_ms"][rows] / 1e3,
            )
        )
        pts.append(
            RooflinePoint(
                f"fwd+bwd {impl} rows={rows}",
                (_FWD_OPS + _BWD_OPS) * n,
                (_FWD_BYTES + _BWD_BYTES) * n,
                perf[impl]["fwdbwd_ms"][rows] / 1e3,
            )
        )
    plot_roofline(
        pts,
        path,
        roofs=roofs,
        measured_bw=bw,
        title=f"SiTU-GLU roofline (I = {INTER}, bf16, routing weights; "
        f"transcendentals counted as 1 op)",
    )
    return [
        "## Roofline (bytes = compulsory HBM traffic; % of the attainable datasheet roof)",
        "",
        *roofline_markdown(roofline_rows(pts, roofs, bw)),
        "",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="docs/assets/validation/kimi-k31-situ")
    ap.add_argument("--skip-perf", action="store_true", help="skip perf and FP64 accuracy parts")
    ap.add_argument("--skip-consistency", action="store_true", help="skip the consistency study")
    ap.add_argument(
        "--perf-from-json",
        action="store_true",
        help="reuse perf and accuracy from --out-dir/perf.json instead of timing again",
    )
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "device": torch.cuda.get_device_name(),
        "config": {"beta": BETA, "linear_beta": LINEAR_BETA, "I": INTER, "dtype": "bfloat16"},
    }
    lines = [
        "# Kimi-K3.1 SiTU-GLU benchmark",
        "",
        f"Device: {result['device']}; I = {INTER}, bf16, routing weights, beta = {BETA}, "
        f"linear_beta = {LINEAR_BETA}.",
        "",
    ]
    if not args.skip_perf:
        if args.perf_from_json:
            old = json.loads((out_dir / "perf.json").read_text())
            perf, accuracy = old["perf"], old["accuracy_rel_l2_vs_fp64"]
        else:
            perf, accuracy = _perf_and_accuracy()
        result["perf"] = perf
        result["accuracy_rel_l2_vs_fp64"] = accuracy
        lines += _perf_lines(perf, accuracy)
        _plot(perf, out_dir / "situ-perf.png")
        lines += _roofline(perf, out_dir / "situ-roofline.png")
    if not args.skip_consistency:
        cons, per_row = _consistency()
        result["consistency"] = cons
        lines += _consistency_lines(cons)
        _plot_consistency(cons, per_row, out_dir / "situ-consistency.png")
    (out_dir / "perf.json").write_text(json.dumps(result, indent=2))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
