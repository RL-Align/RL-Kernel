# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Checked eager lookup latency, including allocation, bounds checks and synchronization."""

import argparse
import json
import statistics
import time

import torch

from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_lookup_cuda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=50)
    args = parser.parse_args()
    if min(args.tokens, args.rows, args.repetitions) < 1 or args.warmup < 1:
        parser.error("all arguments must be positive")
    if not torch.cuda.is_available() or torch.version.hip:
        parser.error("NVIDIA CUDA is required")
    import triton

    torch.manual_seed(11)
    table = torch.randn(args.rows, 128, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(args.rows, (args.tokens, 16), device="cuda")

    def native():
        # Match the checked wrapper's validation cost, rather than hiding its CPU sync.
        if int(ids.min()) < 0 or int(ids.max()) >= table.shape[0]:
            raise ValueError("invalid row")
        return table[ids].flatten(1)

    functions = {"pytorch_checked": native, "triton_checked": lambda: ple_lookup_cuda(table, ids)}
    expected, actual = native(), functions["triton_checked"]()
    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
        raise RuntimeError("lookup mismatch; refusing to benchmark")
    for _ in range(args.warmup):
        for function in functions.values():
            function()
    samples = {name: [] for name in functions}
    for repetition in range(args.repetitions):
        order = list(functions.items())
        if repetition % 2:
            order.reverse()
        for name, function in order:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            function()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter_ns() - start) / 1000)
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "capability": torch.cuda.get_device_capability(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "triton": triton.__version__,
                "config": vars(args),
                "heads": 16,
                "head_dim": 128,
                "seed": 11,
                "scope": "checked eager lookup including allocation/submission; not kernel-only",
                "median_us": {name: statistics.median(values) for name, values in samples.items()},
                "samples_us": samples,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
