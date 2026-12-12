# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Checked end-to-end timing and native drift for QW4-11 local CUDA components."""

import argparse
import json
import statistics
import time

import torch

from rl_engine.kernels.ops.cuda.engram.qwen4_ple import (
    ple_conv_cuda,
    ple_forward_cuda,
    ple_gate_cuda,
)
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import (
    PLEWeights,
    dilated_conv,
    ple_forward,
    ple_gate_reference,
)


def measure(function, warmup, samples):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    durations = []
    for _ in range(samples):
        begin = time.perf_counter_ns()
        function()
        torch.cuda.synchronize()
        durations.append((time.perf_counter_ns() - begin) / 1000)
    return {"median_us": statistics.median(durations), "samples_us": durations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    if min(args.tokens, args.width, args.samples) < 1 or args.warmup < 0:
        parser.error("tokens, width and samples must be positive; warmup must be nonnegative")
    if not torch.cuda.is_available() or torch.version.hip:
        parser.error("NVIDIA CUDA is required")
    import triton

    torch.manual_seed(92311)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.2

    t, c, h = args.tokens, 4, args.width
    x, k, v = rand(t, c, h), rand(t, c, h), rand(t, h)
    nk, nq, nc, cw = rand(c, h), rand(c, h), rand(c, h), rand(c, h, 4)
    state = rand(1, 9, c, h)
    weights = PLEWeights(rand(256, 128), rand(c * h, 2048), rand(h, 2048), nk, nq, nc, cw)
    indices = torch.randint(0, 256, (t, 16), device="cuda")
    cases = {
        "gate": (
            lambda: ple_gate_reference(k, v, x, nk, nq, nc),
            lambda: ple_gate_cuda(k, v, x, nk, nq, nc),
        ),
        "conv": (
            lambda: dilated_conv(x, cw, (t,), state=state),
            lambda: ple_conv_cuda(x, cw, (t,), state=state),
        ),
        "pipeline": (
            lambda: ple_forward(x, indices, weights, (t,), state=state),
            lambda: ple_forward_cuda(x, indices, weights, (t,), state=state),
        ),
    }
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "config": vars(args),
        "cases": {},
    }
    with torch.no_grad():
        for name, (native, candidate) in cases.items():
            baseline, actual = native(), candidate()
            drift = []
            for ref, got in zip(baseline, actual, strict=True):
                drift.append(
                    {
                        "elements": got.numel(),
                        "bit_mismatches": int(
                            (ref.view(torch.int16) != got.view(torch.int16)).sum()
                        ),
                        "max_abs": float((ref.float() - got.float()).abs().max()),
                    }
                )
            report["cases"][name] = {
                "native_drift": drift,
                "native_checked": measure(native, args.warmup, args.samples),
                "cuda_checked": measure(candidate, args.warmup, args.samples),
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
