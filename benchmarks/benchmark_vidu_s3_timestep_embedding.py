# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
# ruff: noqa: E501, B023
"""Benchmark of the Vidu S3 timestep embedding (RFC #1015 item 25), profile ``vidu-s3-temb-cuda-v1``.

Perf: forward latency (cold HBM, L2 flushed before every call, and warm) of the fused CUDA op
versus torch eager on CUDA (the released module semantics: arange/exp/mul/cos/sin/cat/linear/
silu/linear) and versus the released CPU precompute (``build_released_table``); forward +
backward for training-sized batches. Roofline: bytes are the two weight matrices plus the
hidden activation round trip, FLOPs are ``2 M H (256 + H)`` against the BF16 tensor-core roof.

Consistency: bitwise mismatch counts of every recompute path against the pinned CPU table of
the released model (real weights via ``--weights name=path``, else synthetic), and batch
invariance of the CUDA op versus torch CUDA / torch CPU.

Writes ``perf.json``, ``summary.md``, ``temb-perf.png``, ``temb-consistency.png`` and
``temb-roofline.png`` into ``--out-dir``. Hold the shared GPU lock while running.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time

import torch

from benchmarks.common.roofline import (
    RooflinePoint,
    device_roofs,
    measured_copy_bandwidth,
    plot_roofline,
    roofline_markdown,
    roofline_rows,
)
from rl_engine.ops.embedding import vidu_s3_timestep_embedding as op

H = 4096
MS = (1, 4, 8, 64, 256, 1024, 4096)
TRAIN_MS = (64, 1024, 4096)
COLORS = {"cuda": "#009E73", "torch": "#0072B2", "cpu": "#D55E00"}


def _bits(x):
    return x.view(torch.int16)


def _mismatch(a, b):
    return int((_bits(a.cpu()) != _bits(b.cpu())).sum())


def _synthetic(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        (torch.randn(H, 256, generator=g) * 0.05).bfloat16(),
        (torch.randn(H, generator=g) * 0.1).bfloat16(),
        (torch.randn(H, H, generator=g) * 0.02).bfloat16(),
        (torch.randn(H, generator=g) * 0.1).bfloat16(),
    )


def _load(path):
    from safetensors.torch import load_file

    sd = load_file(path)
    return tuple(
        sd[f"timestep_embed.{k}"]
        for k in ("linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias")
    )


_flush = None


def _time(fn, *, cold, iters):
    global _flush
    if _flush is None:
        _flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    if cold:
        for _ in range(iters):
            _flush.zero_()
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / iters


def _lat_one(fn, m):
    it = 100 if m <= 1024 else 20
    return {
        "cold_us": _time(fn, cold=True, iters=it) * 1e3,
        "warm_us": _time(fn, cold=False, iters=it) * 1e3,
    }


def _train_one(impl, gemm, w_cuda, t, dout):
    ws = [p.detach().clone().requires_grad_(True) for p in w_cuda]

    def step():
        out = op.vidu_s3_timestep_embedding(t, *ws, impl=impl, gemm=gemm)
        out.backward(dout)

    return _time(step, cold=False, iters=10)


def _baseline(w_cuda):
    """torch eager (the released module semantics) -- run in a process WITHOUT the det_gemm env."""
    t_all = _times_all()
    res = {"lat": {}, "train": {}}
    for m in MS:
        t = t_all[:m].contiguous()
        res["lat"][m] = _lat_one(lambda: op.timestep_embedding_reference(t, *w_cuda), m)
    for m in TRAIN_MS:
        t = t_all[:m].contiguous()
        dout = torch.randn(m, H, device="cuda").bfloat16()
        res["train"][m] = _train_one("reference", "det", w_cuda, t, dout)
    return res


def _times_all():
    return torch.rand(
        max(MS), device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)
    ).bfloat16()


def _perf(w_cuda, baseline):
    t_all = _times_all()
    perf = {"lat": {"det": {}, "fused": {}, "torch": baseline["lat"]}, "train": {}}
    for m in MS:
        t = t_all[:m].contiguous()
        for prof in ("det", "fused"):
            perf["lat"][prof][m] = _lat_one(
                lambda: op.vidu_s3_timestep_embedding(t, *w_cuda, gemm=prof), m
            )
    for m in TRAIN_MS:
        t = t_all[:m].contiguous()
        dout = torch.randn(m, H, device="cuda").bfloat16()
        perf["train"][m] = {
            "det": _train_one("cuda", "det", w_cuda, t, dout),
            "fused": _train_one("cuda", "fused", w_cuda, t, dout),
            "torch": baseline["train"][m],
        }
    return perf


def _cpu_precompute(w_cpu):
    sched = op.released_schedule("avatar", 0.5)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        op.build_released_table(*w_cpu, sched, fp32_silu=True)
        times.append((time.perf_counter() - t0) * 1e3)
    return {"rows": len(sched), "ms_median": statistics.median(times)}


def _consistency(name, w_cpu, task):
    w_cuda = [p.cuda() for p in w_cpu]
    tab = op.PinnedTimestepTable.build(*w_cpu, task=task)
    sched = tab.identity.schedule
    t = torch.tensor(sched, dtype=torch.bfloat16)
    fs = tab.identity.fp32_silu
    res = {
        "task": task,
        "sha256_prefix": (tab.identity.sha256[:16] if name == "synthetic" else "withheld"),
        "total": tab.table.numel(),
    }
    v = {}
    v["CPU, one batched call"] = op.timestep_embedding_reference(t, *w_cpu, fp32_silu=fs)
    with torch.backends.mkldnn.flags(enabled=False):
        v["CPU, mkldnn off"] = op.build_released_table(*w_cpu, sched, fp32_silu=fs)
    v["CUDA torch, one batched call"] = op.timestep_embedding_reference(
        t.cuda(), *w_cuda, fp32_silu=fs
    )
    v["CUDA torch, M=1 per time"] = torch.cat(
        [
            op.timestep_embedding_reference(t[i : i + 1].cuda(), *w_cuda, fp32_silu=fs)
            for i in range(len(sched))
        ]
    )
    for prof in ("det", "fused"):
        v[f"CUDA temb {prof}"] = op.vidu_s3_timestep_embedding(t.cuda(), *w_cuda, gemm=prof)
        v[f"CUDA temb {prof}, M=1 per time"] = torch.cat(
            [
                op.vidu_s3_timestep_embedding(t[i : i + 1].cuda(), *w_cuda, gemm=prof)
                for i in range(len(sched))
            ]
        )
    res["vs_pinned_cpu_table"] = {k: _mismatch(tab.table, x) for k, x in v.items()}
    res["max_abs_diff"] = {
        k: float((tab.table.float() - x.cpu().float()).abs().max()) for k, x in v.items()
    }
    # batch invariance: 4096 random times, row result vs the same time alone / in a batch of 64
    g = torch.Generator(device="cuda").manual_seed(5)
    tb = torch.rand(4096, device="cuda", generator=g).bfloat16()
    bi = {}
    for label, fn in (
        ("CUDA temb det", lambda x: op.vidu_s3_timestep_embedding(x, *w_cuda, gemm="det")),
        ("CUDA temb fused", lambda x: op.vidu_s3_timestep_embedding(x, *w_cuda, gemm="fused")),
        ("CUDA torch", lambda x: op.timestep_embedding_reference(x, *w_cuda)),
        ("CPU torch", lambda x: op.timestep_embedding_reference(x.cpu(), *w_cpu).cuda()),
    ):
        full = fn(tb)
        sub = fn(tb[:64].contiguous())
        solo = torch.cat([fn(tb[i : i + 1].contiguous()) for i in range(0, 16)])
        bi[label] = {
            "rows_64_vs_4096_mismatch": _mismatch(sub, full[:64]),
            "rows_1_vs_4096_mismatch": _mismatch(solo, full[:16]),
            "elements64": full[:64].numel(),
            "elements16": solo.numel(),
        }
    res["batch_invariance"] = bi
    # CPU vs CUDA at each stage (same inputs)
    ft = op.timestep_features_reference(t)
    res["stage_mismatch"] = {
        "features (cos/sin/exp CPU vs CUDA)": _mismatch(
            ft, op.timestep_features_reference(t.cuda())
        ),
        "features total": ft.numel(),
    }
    return res


def _plot_perf(perf, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ms = list(MS)
    style = {
        "det": (COLORS["cuda"], "o-", "CUDA op, det_gemm profile (default)"),
        "fused": ("#CC79A7", "^-", "CUDA op, fused latency profile"),
        "torch": (COLORS["torch"], "s-", "torch eager CUDA"),
    }
    for k, (c, mk, lab) in style.items():
        ax[0].plot(ms, [perf["lat"][k][m]["cold_us"] for m in ms], mk, color=c, label=lab)
    ax[0].axhline(
        perf["cpu"]["ms_median"] * 1e3,
        color=COLORS["cpu"],
        ls=":",
        label=f"CPU table precompute ({perf['cpu']['rows']} rows)",
    )
    ax[0].set(
        xscale="log",
        yscale="log",
        xlabel="M (timesteps in batch)",
        ylabel="forward latency, cold HBM (us)",
        title="Forward latency, hidden 4096",
    )
    ax[0].legend(fontsize=7)
    tm = list(TRAIN_MS)
    for i, (k, (c, _, lab)) in enumerate(style.items()):
        ax[1].bar(
            [j + (i - 1) * 0.27 for j in range(len(tm))],
            [perf["train"][m][k] for m in tm],
            0.27,
            color=c,
            label=lab,
        )
    ax[1].set_xticks(list(range(len(tm))), [str(m) for m in tm])
    ax[1].set(xlabel="M", ylabel="ms", yscale="log", title="Training step: forward + backward")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_consistency(cons, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(cons)
    keys = list(cons[names[0]]["vs_pinned_cpu_table"])
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [100 * cons[n]["vs_pinned_cpu_table"][k] / cons[n]["total"] for k in keys]
        ax[0].bar(np.arange(len(keys)) + i * w, vals, w, label=n)
    ax[0].set_xticks(np.arange(len(keys)) + 0.4 - w / 2, keys, rotation=30, ha="right", fontsize=7)
    ax[0].set(
        ylabel="% of table elements differing bitwise",
        title="Recompute vs pinned CPU table (released path)",
    )
    ax[0].legend(fontsize=7)
    bkeys = list(cons[names[0]]["batch_invariance"])
    for i, k in enumerate(bkeys):
        vals = [
            cons[n]["batch_invariance"][k]["rows_64_vs_4096_mismatch"]
            / cons[n]["batch_invariance"][k]["elements64"]
            * 100
            for n in names
        ]
        ax[1].bar(np.arange(len(names)) + i * 0.27, vals, 0.27, label=k)
    ax[1].set_xticks(np.arange(len(names)) + 0.27, names, rotation=20, ha="right", fontsize=7)
    ax[1].set(ylabel="% elements differing", title="Batch invariance: 64 rows alone vs inside 4096")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _roofline(perf, path):
    roofs = device_roofs()
    bw = measured_copy_bandwidth()
    pts = []
    for m in (1, 8, 256, 4096):
        nbytes = (H * 256 + H * H + 2 * H) * 2 + m * H * 2 * 3
        for k, lab in (("det", "det"), ("fused", "fused"), ("torch", "torch eager")):
            pts.append(
                RooflinePoint(
                    f"{lab} fwd M={m}",
                    2 * m * H * (256 + H),
                    nbytes,
                    perf["lat"][k][m]["cold_us"] / 1e6,
                    "BF16 tensor",
                )
            )
    plot_roofline(
        pts,
        path,
        roofs=roofs,
        measured_bw=bw,
        title="Timestep embedding roofline (cold HBM; BF16 tensor-core roof; ideal bytes)",
    )
    return roofline_markdown(roofline_rows(pts, roofs, bw)), bw, roofs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="docs/assets/validation/vidu-s3-timestep-embedding")
    ap.add_argument(
        "--weights",
        action="append",
        default=[],
        help="name:task:path to a safetensors with timestep_embed.* (e.g. avatar-mini:avatar:/path)",
    )
    ap.add_argument("--baseline-json", help="(internal) write the torch eager baseline and exit")
    args = ap.parse_args()
    if args.baseline_json:
        w_cuda = [p.cuda() for p in _synthetic()]
        pathlib.Path(args.baseline_json).write_text(json.dumps(_baseline(w_cuda)))
        return
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sets = {"synthetic": (_synthetic(), "avatar")}
    for spec in args.weights:
        n, task, p = spec.split(":", 2)
        sets[n] = (_load(p), task)
    w_cpu = next(iter(sets.values()))[0]
    w_cuda = [p.cuda() for p in w_cpu]
    # torch eager baseline in a clean process: the det_gemm env (no-split-K cuBLASLt) would slow
    # the native baseline down and make the comparison unfair.
    import os
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        bj = pathlib.Path(tmp) / "baseline.json"
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")
        }
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.benchmark_vidu_s3_timestep_embedding",
                "--baseline-json",
                str(bj),
            ],
            check=True,
            env=env,
        )
        raw = json.loads(bj.read_text())
    baseline = {
        "lat": {int(k): v for k, v in raw["lat"].items()},
        "train": {int(k): v for k, v in raw["train"].items()},
    }
    perf = _perf(w_cuda, baseline)
    perf["cpu"] = _cpu_precompute(w_cpu)
    cons = {n: _consistency(n, w, task) for n, (w, task) in sets.items()}
    perf["consistency"] = cons
    perf["device"] = torch.cuda.get_device_name()
    _plot_perf(perf, out / "temb-perf.png")
    _plot_consistency(cons, out / "temb-consistency.png")
    rl, bw, roofs = _roofline(perf, out / "temb-roofline.png")
    (out / "perf.json").write_text(json.dumps(perf, indent=1))

    lines = [
        "# Vidu S3 timestep embedding (item 25) -- validation summary",
        "",
        f"Device {perf['device']}, torch {torch.__version__}; profile `{op.TEMB_PROFILE}`. "
        "Cold = L2 flushed before each call. `det` = features kernel + cuBLASLt no-split-K addmm "
        "(repo det_gemm contract, process started with the det env) + SiLU kernel; `fused` = "
        "single-kernel fixed split-K tensor-core path; torch eager measured in a process without "
        "the det env.",
        "",
        "## Forward latency, cold HBM (us), hidden 4096",
        "",
        "| M | det | fused | torch eager | det vs torch | fused vs torch |",
        "|---|---|---|---|---|---|",
    ]
    for m in MS:
        d, f, t = (perf["lat"][k][m]["cold_us"] for k in ("det", "fused", "torch"))
        lines.append(f"| {m} | {d:.1f} | {f:.1f} | {t:.1f} | {t / d:.2f}x | {t / f:.2f}x |")
    lines += [
        "",
        "L2-warm latency (us):",
        "",
        "| M | det | fused | torch eager |",
        "|---|---|---|---|",
    ]
    for m in MS:
        d, f, t = (perf["lat"][k][m]["warm_us"] for k in ("det", "fused", "torch"))
        lines.append(f"| {m} | {d:.1f} | {f:.1f} | {t:.1f} |")
    lines += [
        "",
        f"CPU precompute of the released table ({perf['cpu']['rows']} rows, one batch-1 call each): "
        f"{perf['cpu']['ms_median']:.2f} ms (once per model load).",
        "",
        "## Training step (forward + backward incl. weight/bias grads), ms",
        "",
        "| M | det | fused | torch autograd | det vs torch |",
        "|---|---|---|---|---|",
    ]
    for m in TRAIN_MS:
        r = perf["train"][m]
        lines.append(
            f"| {m} | {r['det']:.3f} | {r['fused']:.3f} | {r['torch']:.3f} | {r['torch'] / r['det']:.2f}x |"
        )
    lines += [
        "",
        f"## Roofline (measured copy BW {bw / 1e12:.2f} TB/s of {roofs.hbm_bytes_per_s / 1e12:.1f} TB/s datasheet)",
        "",
        *rl,
        "",
        "## Consistency",
        "",
    ]
    for n, c in cons.items():
        lines += [
            f"### {n} ({c['task']}, table sha256 prefix `{c['sha256_prefix']}`, {c['total']} elements)",
            "",
            "| recompute path | bitwise mismatches vs pinned CPU table | max abs diff |",
            "|---|---|---|",
        ]
        for k, v in c["vs_pinned_cpu_table"].items():
            lines.append(f"| {k} | {v} | {c['max_abs_diff'][k]:.3g} |")
        lines += [
            "",
            f"features CPU vs CUDA: {c['stage_mismatch']['features (cos/sin/exp CPU vs CUDA)']} / {c['stage_mismatch']['features total']} differ",
            "",
            "| batch invariance (4096 random t) | 64 rows alone vs in batch | 16 rows alone (M=1) vs in batch |",
            "|---|---|---|",
        ]
        for k, v in c["batch_invariance"].items():
            lines.append(
                f"| {k} | {v['rows_64_vs_4096_mismatch']} / {v['elements64']} | {v['rows_1_vs_4096_mismatch']} / {v['elements16']} |"
            )
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
