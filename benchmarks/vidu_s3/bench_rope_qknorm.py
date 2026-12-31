# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Latency of the strict Vidu S3 RoPE tables (row 10) and fused Q/K norm + RoPE (row 09).

Compares the strict Triton kernels with the eager golden chain (and, with
``--upstream``, the released modules) at Avatar-like shapes: 32 heads of 128,
chunk / history / large-grid token counts. Median of CUDA-event timings.

usage: python benchmarks/vidu_s3/bench_rope_qknorm.py --out bench.json [--upstream DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE)]

import torch  # noqa: E402
from _rope_gate_common import import_released  # noqa: E402

from rl_engine.backends.cuda.vidu_s3 import rope_tables as tables  # noqa: E402
from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope  # noqa: E402
from rl_engine.models.vidu_s3.config import preset  # noqa: E402
from rl_engine.reference.vidu_s3 import ops as golden_ops  # noqa: E402
from rl_engine.reference.vidu_s3 import rope as golden  # noqa: E402

BF = torch.bfloat16
GRIDS = {
    "chunk_3x30x52": (3, 30, 52),
    "history_16x30x52": (16, 30, 52),
    "chunk_3x60x104": (3, 60, 104),
}


def timed(fn, iters: int, warmup: int = 5) -> float:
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
        times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(times)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--upstream", default=None)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    dev = torch.device("cuda")
    rel = import_released(args.upstream) if args.upstream else None
    rows = []
    gen = torch.Generator().manual_seed(0)
    for name, grid in GRIDS.items():
        for mode in ("exp2", "pow", "exp"):
            entry = {"op": "video_table", "shape": name, "mode": mode}
            entry["strict_us"] = timed(
                lambda: tables.video_rotary((grid,), 0, 128, dev, mode=mode), args.iters
            )
            entry["golden_us"] = timed(
                lambda: golden.video_rotary((grid,), 0, 128, dev, mode=mode), args.iters
            )
            if rel is not None:
                entry["released_us"] = timed(
                    lambda: rel.rope.video_rotary((grid,), 0, 128, dev, mode=mode), args.iters
                )
            rows.append(entry)
            print(entry, flush=True)
        tokens = math.prod(grid)
        x = torch.randn(tokens, 32, 128, generator=gen).to(BF).to(dev)
        w = (1 + 0.1 * torch.randn(128, generator=gen)).to(BF).to(dev)
        embed = torch.randn(8, 128, generator=gen).to(BF).to(dev)
        g = torch.randn(tokens, 32, 128, generator=gen).to(BF).to(dev)
        for variant in ("mini", "pro"):
            numerics = preset(f"avatar-{variant}").numerics
            wf32 = numerics.rmsnorm_weight_in_fp32
            phases = tables.video_rotary((grid,), 0, 128, dev, mode=numerics.rope_mode)
            entry = {
                "op": "qk_norm_rope_identity",
                "shape": name,
                "variant": variant,
                "mode": numerics.rope_mode,
                "tokens": tokens,
            }

            def strict_fwd():
                return qk_norm_rope(x, w, phases, weight_in_fp32=wf32, r_embed=embed)

            def golden_fwd(xx=x, ww=w, ee=embed):
                n = golden_ops.rms_norm(xx, ww, eps=1e-6, weight_in_fp32=wf32)
                return golden.apply_rotary(n, phases) + ee[0]

            entry["strict_fwd_us"] = timed(strict_fwd, args.iters)
            entry["golden_fwd_us"] = timed(golden_fwd, args.iters)
            if rel is not None:
                norm = rel.dense.RMSNorm(128, dtype=BF) if wf32 else rel.moe.RMSNorm(128)
                norm = norm.to(dev).requires_grad_(False)  # forward only, like the other arms
                with torch.no_grad():
                    norm.weight.copy_(w)
                entry["released_fwd_us"] = timed(
                    lambda: rel.rope.apply_rotary(norm(x), phases) + embed[0], args.iters
                )
            xg, wg, eg = (t.detach().clone().requires_grad_(True) for t in (x, w, embed))

            def clear_grads():
                xg.grad = wg.grad = eg.grad = None  # time a backward, not an accumulation

            def strict_train():
                clear_grads()
                qk_norm_rope(xg, wg, phases, weight_in_fp32=wf32, r_embed=eg).backward(g)

            def golden_train():
                clear_grads()
                golden_fwd(xg, wg, eg).backward(g)

            entry["strict_fwd_bwd_us"] = timed(strict_train, max(10, args.iters // 2))
            entry["golden_fwd_bwd_us"] = timed(golden_train, max(10, args.iters // 2))
            rows.append(entry)
            print(entry, flush=True)
    meta = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "heads": 32,
        "head_dim": 128,
        "released_compared": rel is not None,
        "rows": rows,
    }
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
