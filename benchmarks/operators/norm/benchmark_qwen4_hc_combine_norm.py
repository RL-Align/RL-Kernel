# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Measure eager QW4-12 forward and joint backward latency."""

import argparse
import json
from contextlib import nullcontext
from functools import partial
from statistics import median
from time import perf_counter

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.models.qwen4.hc import _resolve_provider, hc_combine_norm


def measure(call, synchronize, args, tokens):
    for _ in range(args.warmup):
        call()
    synchronize()
    elapsed = []
    for _ in range(args.samples):
        start = perf_counter()
        for _ in range(args.iterations):
            call()
        synchronize()
        elapsed.append((perf_counter() - start) * 1e6 / args.iterations)
    throughput = [tokens * 1e6 / duration for duration in elapsed]
    memory = None
    if args.device == "cuda":
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = call()
        synchronize()
        peak = torch.cuda.max_memory_allocated()
        memory = {
            "baseline_allocated_bytes": baseline,
            "peak_allocated_bytes": peak,
            "peak_extra_allocated_bytes": peak - baseline,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        del result
    return {
        "median_us": median(elapsed),
        "samples_us": elapsed,
        "median_tokens_per_s": median(throughput),
        "samples_tokens_per_s": throughput,
        "vram": memory,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 32, 256, 1024])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if min(*args.tokens, args.warmup, args.iterations, args.samples) <= 0:
        parser.error("tokens, warmup, iterations and samples must be positive")

    gpu = args.device == "cuda"
    if gpu and not torch.cuda.is_available():
        parser.error("CUDA or ROCm device required")
    stream = torch.cuda.Stream() if gpu else None
    context = torch.cuda.stream(stream) if stream is not None else nullcontext()
    providers = ("unfused", "fused") if gpu else ("unfused",)
    extension_fold = (
        gpu
        and torch.version.hip is None
        and _EXT_AVAILABLE
        and hasattr(_C, "reduce_rows_fp32_left_fold")
    )
    generator = torch.Generator().manual_seed(923)
    report = {
        "device": str(torch.cuda.get_device_properties(torch.cuda.current_device()))
        if gpu
        else "cpu",
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "stream": "dedicated" if gpu else None,
        "row_fold": "cuda_extension" if extension_fold else "torch_left_fold",
        "extension_path": getattr(_C, "__file__", None) if extension_fold else None,
        "timing": "synchronized eager wall clock; backward reuses a saved forward graph",
        "memory": (
            "PyTorch allocator peaks for one separate warmed call; backward includes saved graph"
        ),
        "workload": {"streams": 4, "hidden": 2048, "data_dtype": "bf16", "alpha_dtype": "fp32"},
        "warmup_calls": args.warmup,
        "calls_per_sample": args.iterations,
        "seed": 923,
        "cases": [],
    }

    def synchronize():
        if stream is not None:
            stream.synchronize()

    with context:
        for index, tokens in enumerate(args.tokens):
            residual = torch.randn(tokens, 4, 2048, generator=generator).bfloat16()
            pending = torch.randn(tokens, 2048, generator=generator).bfloat16()
            alpha = torch.rand(tokens, 4, generator=generator, dtype=torch.float32)
            weight = (torch.randn(4, 2048, generator=generator) / 8).bfloat16()
            inputs = tuple(
                x.to(args.device).requires_grad_() for x in (residual, pending, alpha, weight)
            )
            cotangents = tuple(
                torch.randn(residual.shape, generator=generator).bfloat16().to(args.device)
                for _ in range(2)
            )
            for provider in providers[:: (-1 if index % 2 else 1)]:
                selected = _resolve_provider(inputs[0], provider)
                if gpu and selected != provider:
                    raise RuntimeError(f"unexpected HC provider {selected!r}")

                forward = partial(hc_combine_norm, *inputs, provider=provider)
                forward_result = measure(forward, synchronize, args, tokens)
                outputs = forward()
                backward = partial(
                    torch.autograd.grad, outputs, inputs, cotangents, retain_graph=True
                )

                report["cases"].append(
                    {
                        "tokens": tokens,
                        "provider": selected,
                        "forward": forward_result,
                        "backward": measure(backward, synchronize, args, tokens),
                    }
                )
                del backward, outputs
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
