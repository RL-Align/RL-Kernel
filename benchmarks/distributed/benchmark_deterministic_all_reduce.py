# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark the CUDA IPC fixed-tree all-reduce schedules against NCCL.

Example (one node, TP4):

    torchrun --standalone --nproc-per-node=4 \
      benchmarks/distributed/benchmark_deterministic_all_reduce.py \
      --size-bytes 1048576 16777216 134217728 --output all_reduce_tp4.json

Rows:

- ``one_shot``: every rank reads every peer's whole payload (the schedule
  used before the two-shot schedule existed).
- ``two_shot``: fixed-tree reduce of one 16-byte-aligned slice per rank, then
  a gather of the reduced slices. Checked bitwise against ``one_shot`` on
  every rank and size before timing.
- ``nccl_all_reduce`` and ``nccl_rs_ag`` (reduce-scatter + all-gather, the
  pair Megatron sequence parallelism runs) are performance references only;
  their reduction order is not part of the strict contract.

Times are per call, from CUDA events around ``--iterations`` back-to-back
calls, median over ``--samples`` samples, maximum over ranks.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
import torch.distributed as dist

from rl_engine.distributed import create_deterministic_collective

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--size-bytes",
        type=int,
        nargs="+",
        default=[
            512 * 1024,
            1024 * 1024,
            2 * 1024 * 1024,
            4 * 1024 * 1024,
            16 * 1024 * 1024,
            64 * 1024 * 1024,
            128 * 1024 * 1024,
        ],
    )
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--skip-nccl", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def _time_call(call: Callable[[], object], *, warmup: int, iterations: int, samples: int) -> float:
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    per_call: list[float] = []
    for _ in range(samples):
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            call()
        end.record()
        end.synchronize()
        per_call.append(start.elapsed_time(end) * 1000.0 / iterations)
    local = torch.tensor([statistics.median(per_call)], dtype=torch.float64, device="cuda")
    dist.all_reduce(local, op=dist.ReduceOp.MAX)
    return float(local.item())


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    dtype = _DTYPES[args.dtype]
    element_size = torch.tensor([], dtype=dtype).element_size()
    capacity = max(args.size_bytes)
    rows: list[dict[str, object]] = []
    try:
        collective = create_deterministic_collective(max_size_bytes=capacity)
        default_threshold = collective.two_shot_min_bytes
        for size in args.size_bytes:
            numel = size // element_size
            generator = torch.Generator().manual_seed(1234 + rank)
            source = torch.randn(numel, generator=generator).to("cuda", dtype)
            out = torch.empty_like(source)

            collective.set_two_shot_min_bytes(-1)
            one_shot = collective.all_reduce(source).clone()
            collective.set_two_shot_min_bytes(0)
            two_shot = collective.all_reduce(source).clone()
            bitwise = bool(torch.equal(one_shot.view(torch.uint8), two_shot.view(torch.uint8)))
            flag = torch.tensor([int(bitwise)], device="cuda")
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            bitwise = bool(flag.item())

            timings: dict[str, float] = {}
            for name, threshold in (("one_shot", -1), ("two_shot", 0)):
                collective.set_two_shot_min_bytes(threshold)
                timings[name] = _time_call(
                    lambda: collective.all_reduce(source, out=out, validate_signature=False),
                    warmup=args.warmup,
                    iterations=args.iterations,
                    samples=args.samples,
                )
            if not args.skip_nccl:
                nccl_buffer = source.clone()
                timings["nccl_all_reduce"] = _time_call(
                    lambda: dist.all_reduce(nccl_buffer),
                    warmup=args.warmup,
                    iterations=args.iterations,
                    samples=args.samples,
                )
                shard = torch.empty(numel // world, dtype=dtype, device="cuda")
                gathered = torch.empty(shard.numel() * world, dtype=dtype, device="cuda")
                scatter_input = source[: shard.numel() * world]

                def rs_ag() -> None:
                    dist.reduce_scatter_tensor(shard, scatter_input)
                    dist.all_gather_into_tensor(gathered, shard)

                timings["nccl_rs_ag"] = _time_call(
                    rs_ag,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    samples=args.samples,
                )
            row = {
                "size_bytes": size,
                "bitwise_two_shot_equals_one_shot": bitwise,
                "us": timings,
                "two_shot_speedup": timings["one_shot"] / timings["two_shot"],
            }
            rows.append(row)
            if rank == 0:
                cells = "  ".join(f"{name} {value:9.1f} us" for name, value in timings.items())
                print(f"[w{world}] {size:>11d} B  bitwise={bitwise}  {cells}", flush=True)
        collective.set_two_shot_min_bytes(
            default_threshold if default_threshold is not None else -1
        )
        collective.close()
    finally:
        result = {
            "world_size": world,
            "dtype": args.dtype,
            "device": torch.cuda.get_device_name(),
            "default_two_shot_min_bytes": locals().get("default_threshold"),
            "rows": rows,
        }
        if rank == 0 and args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        dist.destroy_process_group()
    return result


if __name__ == "__main__":
    main()
