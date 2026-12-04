# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Measure BAGEL's isolated CUDA SDE step against the eager FP32 reference."""

import argparse
import json
import statistics

import torch

from rl_engine.ops.diffusion import BagelSDEStep, bagel_flow_sde_step_logp, bagel_shifted_schedule


def _measure(function, warmup, iters):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for start, end in events:
        start.record()
        function()
        end.record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) * 1000.0 for start, end in events]
    return {
        "median_us": round(statistics.median(times), 3),
        "peak_extra_bytes": torch.cuda.max_memory_allocated() - baseline,
    }


def _case(batch, tokens, step, warmup, iters):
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

    observed, cuda_logp = rollout("cuda")
    torch_action, torch_logp = rollout("pytorch")
    torch.testing.assert_close(observed, torch_action, rtol=3e-6, atol=3e-6)
    torch.testing.assert_close(cuda_logp, torch_logp, rtol=5e-5, atol=1e-3)
    _, replay = bagel_flow_sde_step_logp(sample, velocity, step, observed_next=observed)
    assert torch.equal(cuda_logp.view(torch.int32), replay.detach().view(torch.int32))
    del torch_action, torch_logp, cuda_logp, replay

    def train(backend):
        _, logp = bagel_flow_sde_step_logp(
            sample, velocity, step, observed_next=observed, backend=backend
        )
        return torch.autograd.grad(logp, (sample, velocity), upstream)

    return {
        "batch": batch,
        "tokens": tokens,
        "rollout": {
            backend: _measure(lambda: rollout(backend), warmup, iters)
            for backend in ("pytorch", "cuda")
        },
        "replay_and_backward": {
            backend: _measure(lambda: train(backend), warmup, iters)
            for backend in ("pytorch", "cuda")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--tokens", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()
    if args.warmup < 1 or args.iters < 1:
        parser.error("--warmup and --iters must be positive")

    schedule = bagel_shifted_schedule(50, 3.0)
    step = BagelSDEStep(schedule[21].item(), schedule[22].item(), 0.7)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "sample_dtype": "float32",
        "velocity_dtype": "bfloat16",
        "step": vars(step),
        "warmup": args.warmup,
        "iterations": args.iters,
        "cases": [
            _case(batch, tokens, step, args.warmup, args.iters)
            for batch in args.batch
            for tokens in args.tokens
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
