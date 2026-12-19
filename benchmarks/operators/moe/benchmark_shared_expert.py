# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Paired CUDA timings of the gated shared branch, excluding routing and residuals."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.shared_expert import BACKEND_ID, HIDDEN_SIZE, INTERMEDIATE_SIZE
from rl_engine.ops.moe.shared_expert import shared_expert


def _native(x, gate, up, down, scalar):
    branch = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
    return F.linear(x, scalar).sigmoid() * branch


def _compare(steps, warmup, samples):
    # Alternate the first entry in each pair to limit clock and thermal bias.
    for _ in range(warmup):
        for step in steps.values():
            step()
    torch.cuda.synchronize()
    result = {}
    for name, step in steps.items():
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        out = step()
        torch.cuda.synchronize()
        result[name] = {
            "peak_allocated_delta_bytes": torch.cuda.max_memory_allocated() - allocated,
            "peak_reserved_delta_bytes": torch.cuda.max_memory_reserved() - reserved,
            "samples_ms": [],
        }
        del out

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = list(steps)
    for i in range(samples):
        for name in names[::-1] if i % 2 else names:
            start.record()
            out = steps[name]()
            end.record()
            end.synchronize()
            result[name]["samples_ms"].append(start.elapsed_time(end))
            del out
    for record in result.values():
        times = record["samples_ms"]
        record["median_ms"] = statistics.median(times)
        record["p95_ms"] = sorted(times)[math.ceil(0.95 * len(times)) - 1]
    return result


def _step(op, args, dy, train):
    def invoke():
        y = op(*args)
        if train:
            return y, torch.autograd.grad(y, args, dy)
        return y

    return invoke


def _case(tokens, warmup, samples):
    h, i = HIDDEN_SIZE, INTERMEDIATE_SIZE

    def rand(m, n, std):
        return (torch.randn(m, n, device="cuda") * std).bfloat16()

    inputs = (
        rand(tokens, h, 1),
        rand(i, h, 0.02),
        rand(i, h, 0.02),
        rand(h, i, 0.02),
        rand(1, h, 0.02),
    )
    dy = rand(tokens, h, 0.02)
    row = {"tokens": tokens}
    for training in (False, True):
        args = [t.detach().requires_grad_(training) for t in inputs]
        steps = {
            "native_bf16": _step(_native, args, dy, training),
            BACKEND_ID: _step(shared_expert, args, dy, training),
        }
        with torch.set_grad_enabled(training):
            row["forward_backward" if training else "forward"] = _compare(steps, warmup, samples)

    if tokens:
        from rl_engine.backends.cuda.moe.shared_expert_gate import gate_forward
        from rl_engine.backends.extension import _C
        from rl_engine.backends.shared.triton.gemm import TritonDetGemmOp

        x, gate, up, down, scalar = inputs
        project = TritonDetGemmOp().forward_fp32

        def mlp():
            gu = project(x, torch.cat((gate.T, up.T), dim=1))
            return project(_C.swiglu_packed_forward(gu), down.T)

        with torch.no_grad():
            branch = mlp()
            row["stages"] = _compare(
                {
                    "mlp": mlp,
                    "projection_sigmoid_multiply": lambda: gate_forward(x, scalar, branch),
                },
                warmup,
                samples,
            )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[0, 1, 2, 31, 32, 33, 127, 128, 129, 1024]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if min(args.tokens) < 0 or min(args.samples, args.warmup) < 1:
        parser.error("tokens must be nonnegative and samples and warmup must be positive")
    if (
        torch.version.hip
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        parser.error("requires an NVIDIA Hopper GPU")

    import triton

    torch.manual_seed(64233)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "seed": torch.initial_seed(),
        "warmup": args.warmup,
        "samples": args.samples,
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "dtype": "bfloat16",
        "includes_weight_packing": True,
        "rows": [],
    }
    for tokens in args.tokens:
        row = _case(tokens, args.warmup, args.samples)
        report["rows"].append(row)
        print(
            tokens,
            row["forward"][BACKEND_ID]["median_ms"],
            row["forward_backward"][BACKEND_ID]["median_ms"],
            "ms",
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
