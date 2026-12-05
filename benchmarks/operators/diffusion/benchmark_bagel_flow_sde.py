# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Measure the isolated CUDA SDE step against the eager FP32 reference."""

import argparse
import json

import torch

from benchmarks.common.profiler import PerformanceProfiler
from rl_engine.ops.diffusion import BagelSDEStep, bagel_flow_sde_step_logp, bagel_shifted_schedule


def _measure(profiler, operation, backend):
    def run():
        operation(backend)  # Release outputs between timed calls.

    _, median_ms, _ = profiler._time_kernel(run)
    return {
        "median_us": round(median_ms * 1000.0, 3),
        "peak_extra_bytes": torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated(),
    }


def _case(batch, tokens, step, profiler):
    generator = torch.Generator(device="cuda").manual_seed(435)
    shape = (batch, tokens, 64)
    sample = torch.randn(shape, device="cuda", generator=generator).requires_grad_()
    velocity = torch.randn(
        shape, device="cuda", dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    noise = torch.randn(shape, device="cuda", generator=generator)
    upstream = torch.ones(batch, device="cuda")

    @torch.no_grad()
    def rollout(backend):
        return bagel_flow_sde_step_logp(sample, velocity, step, noise=noise, backend=backend)

    def replay(backend):
        return bagel_flow_sde_step_logp(
            sample, velocity, step, observed_next=observed, backend=backend
        )[1]

    def train(backend):
        return torch.autograd.grad(replay(backend), (sample, velocity), upstream)

    observed, cuda_logp = rollout("cuda")
    torch_action, torch_logp = rollout("pytorch")
    torch.testing.assert_close(observed, torch_action, rtol=3e-6, atol=3e-6)
    torch.testing.assert_close(cuda_logp, torch_logp, rtol=5e-5, atol=1e-3)
    with torch.no_grad():
        assert torch.equal(cuda_logp.view(torch.int32), replay("cuda").view(torch.int32))
    del torch_action, torch_logp, cuda_logp

    results = {"batch": batch, "tokens": tokens}
    for name, operation in (("rollout", rollout), ("replay_and_backward", train)):
        results[name] = {
            backend: _measure(profiler, operation, backend) for backend in ("pytorch", "cuda")
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--tokens", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()
    if args.warmup < 1 or args.iters < 1:
        parser.error("--warmup and --iters must be positive")

    profiler = PerformanceProfiler(torch.device("cuda"), warmup=args.warmup, repeat=args.iters)
    schedule = bagel_shifted_schedule(50, 3.0).tolist()
    step = BagelSDEStep(schedule[21], schedule[22], 0.7)
    report = {
        "gpu": profiler.gpu_info.name,
        "compute_capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "sample_dtype": "float32",
        "velocity_dtype": "bfloat16",
        "step": vars(step),
        "warmup": args.warmup,
        "iterations": args.iters,
        "cases": [
            _case(batch, tokens, step, profiler) for batch in args.batch for tokens in args.tokens
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
