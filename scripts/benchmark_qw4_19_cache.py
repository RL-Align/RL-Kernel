# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark eager GDN cache overhead against direct physical PyTorch copies.

This is not a vLLM-native or numerical-kernel benchmark. Run correctness and
memcheck first. Reports synchronized wall latency and CUDA event latency,
including the eager adapter's host checks, allocations and index transfers.
"""

import argparse
import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_engine.contracts.operators.gdn import GDNContract  # noqa: E402
from rl_engine.integrations.engines.rollout.vllm.gdn_cache import EagerGDNCacheAdapter  # noqa: E402


def measure(fn, warmups, repeats):
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    wall, events = [], []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        torch.cuda.synchronize()
        before = time.perf_counter()
        start.record()
        fn()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - before) * 1000)
        events.append(start.elapsed_time(end))
    return {
        "wall_ms": wall,
        "cuda_event_ms": events,
        "median_wall_ms": statistics.median(wall),
        "median_cuda_event_ms": statistics.median(events),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def direct_fork(recurrent, conv, source, destination):
    r, c = recurrent.index_select(0, source), conv.index_select(0, source)
    recurrent.index_copy_(0, destination, r)
    conv.index_copy_(0, destination, c)


def direct_reset(recurrent, conv, destination):
    recurrent.index_fill_(0, destination, 0)
    conv.index_fill_(0, destination, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16, 128])
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1 or any(b < 1 for b in args.batches):
        parser.error("batch counts, warmups and repeats must be positive")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        parser.error("NVIDIA CUDA required; no CPU performance substitute")
    if args.output.exists():
        parser.error("output already exists; use a new path")
    results = []
    contract = GDNContract(16, 32, 128, 128, scale=128**-0.5)
    for dtype in (torch.float32, torch.bfloat16):
        for layout in ("SD", "DS"):
            for batch in args.batches:
                slots = 2 * batch + 1
                recurrent = torch.ones(slots, 32, 128, 128, dtype=dtype, device="cuda")
                shape = (slots, 3, 8192) if layout == "SD" else (slots, 8192, 3)
                conv = torch.ones(shape, dtype=torch.bfloat16, device="cuda")
                adapter = EagerGDNCacheAdapter(
                    recurrent, conv, contract=contract, conv_layout=layout
                )
                source = torch.arange(1, batch + 1)
                destination = torch.arange(batch + 1, 2 * batch + 1)
                source_gpu, destination_gpu = source.cuda(), destination.cuda()

                for operation, baseline, candidate in (
                    (
                        "fork",
                        partial(direct_fork, recurrent, conv, source_gpu, destination_gpu),
                        partial(adapter.fork, source, destination),
                    ),
                    (
                        "reset",
                        partial(direct_reset, recurrent, conv, destination_gpu),
                        partial(adapter.reset, destination),
                    ),
                ):
                    native = measure(baseline, args.warmups, args.repeats)
                    eager = measure(candidate, args.warmups, args.repeats)
                    results.append(
                        {
                            "operation": operation,
                            "batch": batch,
                            "layout": layout,
                            "state_dtype": str(dtype),
                            "direct_pytorch": native,
                            "eager_adapter": eager,
                            "wall_speedup": native["median_wall_ms"] / eager["median_wall_ms"],
                        }
                    )
                del baseline, candidate, adapter, recurrent, conv
    payload = {
        "scope": "eager cache overhead, not native vLLM or full-model latency",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "warmups": args.warmups,
        "repeats": args.repeats,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Recorded {len(results)} comparisons to {args.output}")


if __name__ == "__main__":
    main()
