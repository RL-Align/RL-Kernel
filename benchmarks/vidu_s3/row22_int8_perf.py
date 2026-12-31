# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 22 speed: our INT8 linear against the released kernel, at the released shapes.

The cases are the calls in ``shapes-rank0.json`` (``row22_int8_record.py``): layer, rows, N, K,
group and how often the rollout made each. Every repeat times ``--iters`` warm calls of each arm
back to back with CUDA events, arms interleaved, and the report keeps every repeat, so the spread
is visible. ``linear`` is the public call (quantize + GEMM); refiner QKV, projection and FC2 are
pre-quantized in the released engine, so their ``linear`` row adds the two calls. ``bf16`` is
``torch.nn.functional.linear`` with a BF16 weight of the same shape, for scale only.

Speed does not depend on the values, so the inputs are seeded random data; outputs are still
compared bitwise before timing.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

import torch
import torch.nn.functional as F

from benchmarks.vidu_s3 import _int8_common as C
from rl_engine.backends.cuda.vidu_s3 import int8_linear as K

BF = torch.bfloat16


def time_us(fn, iters: int) -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1e3


def case(ops, spec: tuple[int, int, int, int], repeats: int, iters: int) -> dict:
    m, n, k, group = spec
    g = torch.Generator("cuda").manual_seed(m + n)
    x = torch.randn(m, k, generator=g, device="cuda").to(BF)
    w = torch.randint(-127, 128, (n, k), generator=g, device="cuda", dtype=torch.int8)
    ws = torch.rand(n, k // group, generator=g, device="cuda") * 1e-3
    dense = torch.randn(n, k, generator=g, device="cuda").to(BF)
    q, s = K.quantize(x, group)
    arms = {
        "released_linear": lambda: ops.int8_linear(x, w, ws),
        "ours_linear": lambda: K.linear(x, w, ws),
        "released_quantize": lambda: ops.int8_quantize_groups(x, group),
        "ours_quantize": lambda: K.quantize(x, group),
        "released_gemm": lambda: ops.int8_linear_prequantized(q, s, w, ws, dtype=BF),
        "ours_gemm": lambda: K.linear_prequantized(q, s, w, ws, dtype=BF),
        "bf16_linear": lambda: F.linear(x, dense),
    }
    same = torch.equal(arms["released_linear"](), arms["ours_linear"]())
    for fn in arms.values():
        time_us(fn, 5)
    runs: dict[str, list[float]] = {name: [] for name in arms}
    names = list(arms)
    for r in range(repeats):
        for name in names if r % 2 == 0 else names[::-1]:
            runs[name].append(time_us(arms[name], iters))
    return {"rows": m, "n": n, "k": k, "group": group, "bitwise": same, "us": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", required=True, help="released source checkout")
    ap.add_argument("--shapes", nargs="+", required=True, help="NAME=shapes-rank0.json")
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()
    ops = C.released_ops(a.upstream)
    timed: dict[tuple[int, int, int, int], dict] = {}
    rollouts = {}
    for item in a.shapes:
        name, path = item.split("=", 1)
        calls = json.loads(pathlib.Path(path).read_text())
        total: dict[str, dict[str, float]] = {}
        for call in calls:
            spec = (call["rows"], call["n"], call["k"], call["group"])
            if spec not in timed:
                timed[spec] = case(ops, spec, a.repeats, a.iters)
                mid = {k: statistics.median(v) for k, v in timed[spec]["us"].items()}
                lo_hi = {k: f"{min(v):.0f}-{max(v):.0f}" for k, v in timed[spec]["us"].items()}
                print(
                    spec,
                    timed[spec]["bitwise"],
                    {k: (round(v), lo_hi[k]) for k, v in mid.items()},
                    flush=True,
                )
            arms = total.setdefault(call["role"], {"calls": 0})
            arms["calls"] += call["calls"]
            for arm, runs in timed[spec]["us"].items():
                ms = call["calls"] * statistics.median(runs) / 1e3
                arms[arm] = arms.get(arm, 0.0) + ms
        rollouts[name] = {"calls": calls, "total_ms": total}
        print(name, json.dumps(total), flush=True)
    import triton

    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "repeats": a.repeats,
        "iters": a.iters,
        "cases": list(timed.values()),
        "rollouts": rollouts,
    }
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(report, indent=1))
    if not all(c["bitwise"] for c in timed.values()):
        raise SystemExit("an output differs from the released kernel")


if __name__ == "__main__":
    main()
