# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 39: latency of the Kimi-K3.1 KDA gated output norm (sigmoid gate).

    python3 benchmarks/benchmark_kimi_k31_kda_norm.py [--rows 49152] [--head 128] --out <json>

Times forward and forward + backward (CUDA events, median of ``--iters`` calls after
``--warmup``; this wall time includes host launch gaps, so it depends on the CPU) and reports
the GPU kernel time of one forward + backward (``torch.profiler``, sum of the kernels' device
time, mean of ``--profile-iters`` calls), of:

* ``strict-v3-tiletree``: ``rmsnorm_gated_cuda(..., dweight_tile_rows=256)`` (ARITH v3);
* ``strict-v2-rowfold``: ``rmsnorm_gated_cuda(..., dweight_tile_rows=0)`` (ARITH v2, #468's
  ascending-row left fold for dweight);
* ``fla``: ``fla.modules.fused_norm_gate.rms_norm_gated`` as Miles calls it (when fla imports).

Default shape: row 55's seam, 4096 tokens x 12 KDA heads = 49152 rows of 128, BF16 x/g/w.
"""

from __future__ import annotations

import argparse
import json
import statistics
from typing import Any, Callable

import torch


def _time(fn: Callable[[], Any], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _gpu_time(fn: Callable[[], Any], iters: int) -> float:
    """Mean GPU kernel time (ms) of one call: every kernel's device time, no launch gaps."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    total_us = sum(e.self_device_time_total for e in prof.key_averages())
    return total_us / iters / 1000.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4096 * 12)
    ap.add_argument("--head", type=int, default=128)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--profile-iters", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_gated_cuda

    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(a.rows, a.head, device="cuda", generator=gen).bfloat16()
    g = torch.randn(a.rows, a.head, device="cuda", generator=gen).bfloat16()
    w = (1 + 0.1 * torch.randn(a.head, device="cuda", generator=gen)).bfloat16()
    dy = torch.randn(a.rows, a.head, device="cuda", generator=gen).bfloat16()

    impls: dict[str, Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "strict-v3-tiletree": lambda xx, gg, ww: rmsnorm_gated_cuda(
            xx, ww, gg, eps=a.eps, activation="sigmoid", dweight_tile_rows=256
        ),
        "strict-v2-rowfold": lambda xx, gg, ww: rmsnorm_gated_cuda(
            xx, ww, gg, eps=a.eps, activation="sigmoid", dweight_tile_rows=0
        ),
    }
    fla_error = None
    try:
        from fla.modules.fused_norm_gate import rms_norm_gated

        impls["fla"] = lambda xx, gg, ww: rms_norm_gated(xx, gg, ww, None, "sigmoid", eps=a.eps)
    except Exception as exc:  # recorded: the bench still reports the strict rows
        fla_error = f"{type(exc).__name__}: {exc}"

    rows = []
    for name, fn in impls.items():
        xs, gs, ws = (t.clone().requires_grad_() for t in (x, g, w))

        def fwd() -> None:
            with torch.no_grad():
                fn(x, g, w)

        def fwd_bwd() -> None:
            for t in (xs, gs, ws):
                t.grad = None
            fn(xs, gs, ws).backward(dy)

        rows.append(
            {
                "impl": name,
                "fwd_ms": _time(fwd, a.warmup, a.iters),
                "fwd_bwd_ms": _time(fwd_bwd, a.warmup, a.iters),
                "fwd_bwd_gpu_ms": _gpu_time(fwd_bwd, a.profile_iters),
            }
        )
    by = {r["impl"]: r for r in rows}
    ratio = gpu_ratio = None
    if "fla" in by:
        ratio = {
            k: round(by[k]["fwd_bwd_ms"] / by["fla"]["fwd_bwd_ms"], 3) for k in by if k != "fla"
        }
        gpu_ratio = {
            k: round(by[k]["fwd_bwd_gpu_ms"] / by["fla"]["fwd_bwd_gpu_ms"], 3)
            for k in by
            if k != "fla"
        }
    result = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "shape": {"rows": a.rows, "head": a.head, "dtype": "bfloat16", "eps": a.eps},
        "warmup": a.warmup,
        "iters": a.iters,
        "rows": rows,
        "fwd_bwd_ratio_vs_fla": ratio,
        "fwd_bwd_gpu_ratio_vs_fla": gpu_ratio,
        "fla_error": fla_error,
    }
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
