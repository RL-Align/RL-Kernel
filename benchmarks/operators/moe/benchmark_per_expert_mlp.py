# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Measure one prepacked BF16 expert or a loop over pre-dispatched slices on Hopper."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.per_expert_mlp import BACKEND_ID
from rl_engine.ops.moe import per_expert_mlp

HIDDEN, INTERMEDIATE = 2048, 512
CASES = [(m,) for m in (0, 1, 2, 31, 32, 33, 127, 128, 129, 1024)] + [(0, 1, 33, 0, 129)]


def native(x, weight, down):
    gate, up = F.linear(x, weight).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


def inputs(counts):
    def sample(m, n, scale):
        return (torch.randn(m, n, device="cuda") * scale).bfloat16()

    return [
        (
            sample(m, HIDDEN, 1),
            sample(2 * INTERMEDIATE, HIDDEN, 0.02),
            sample(HIDDEN, INTERMEDIATE, 0.02),
            sample(m, HIDDEN, 0.02),
        )
        for m in counts
    ]


def measure(op, batch, train, warmup, samples):
    weights_and_rows = tuple(t.detach().requires_grad_(train) for *args, _ in batch for t in args)
    upstream = tuple(row[-1] for row in batch)
    slices = [weights_and_rows[i : i + 3] for i in range(0, len(weights_and_rows), 3)]

    def step():
        out = tuple(op(*args) for args in slices)
        if train:
            return out, torch.autograd.grad(out, weights_and_rows, upstream)
        return out

    with torch.set_grad_enabled(train):
        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        output = step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - allocated
        pool = torch.cuda.max_memory_reserved() - reserved
        del output
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(samples):
            start.record()
            output = step()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
            del output
    return {
        "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * samples) - 1],
        "peak_allocated_delta_bytes": peak,
        "peak_reserved_delta_bytes": pool,
        "samples_ms": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=25)
    args = parser.parse_args()
    if min(args.warmup, args.samples) <= 0:
        parser.error("--warmup and --samples must be positive")
    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        parser.error("requires a CUDA Hopper device")

    import triton

    torch.manual_seed(64231)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "seed": torch.initial_seed(),
        "dtype": "bfloat16",
        "hidden": HIDDEN,
        "intermediate": INTERMEDIATE,
        "warmup": args.warmup,
        "samples": args.samples,
        "results": [],
    }
    for counts in CASES:
        batch = inputs(counts)
        for name, op in (("native", native), (BACKEND_ID, per_expert_mlp)):
            for train in (False, True):
                record = measure(op, batch, train, args.warmup, args.samples)
                record.update(counts=counts, backend=name, backward=train)
                report["results"].append(record)
                print(counts, name, "fwd+bwd" if train else "fwd", record["median_ms"], "ms")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
