# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Time eager TP routing consensus on a quiescent process group.

Run with torchrun, one worker per rank. Time the success path including
the blocking decision on the host, without model compute or readback I/O.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from rl_engine.integrations.common.runtime import resolve_group_preflight


def _measure(world: int, warmup: int, repeats: int) -> list[float]:
    group = dist.group.WORLD
    for _ in range(warmup):
        resolve_group_preflight(None, group, world)
    dist.barrier()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        reason = resolve_group_preflight(None, group, world)
        elapsed = time.perf_counter_ns() - start
        if reason is not None:
            raise RuntimeError(reason)
        samples.append(elapsed / 1000)
    return samples


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(values),
        "p95_us": sorted(values)[math.ceil(len(values) * 0.95) - 1],
        "mean_us": statistics.mean(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nccl", "gloo"), required=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    if args.backend == "nccl":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(args.backend)
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        if world < 2:
            parser.error("launch with torchrun and at least two ranks")
        local = {
            "tp1_bypass": _measure(1, args.warmup, args.repeats),
            "consensus": _measure(world, args.warmup, args.repeats),
        }
        # A changing decision on just one rank must still reach all peers.
        rejected = resolve_group_preflight("probe" if rank == 0 else None, dist.group.WORLD, world)
        if rejected != "probe":
            raise RuntimeError("rank-skewed rejection was lost after warmup")
        traces = [None] * world
        dist.all_gather_object(traces, local)
        if rank == 0:
            report = {
                "backend": args.backend,
                "device": torch.cuda.get_device_name() if args.backend == "nccl" else "cpu",
                "torch": torch.__version__,
                "world_size": world,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "rank_max": {
                    route: _summary(
                        [max(pair) for pair in zip(*(t[route] for t in traces), strict=True)]
                    )
                    for route in local
                },
            }
            print(json.dumps(report, indent=2))
            if args.output is not None:
                args.output.write_text(json.dumps({**report, "per_rank_us": traces}) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
