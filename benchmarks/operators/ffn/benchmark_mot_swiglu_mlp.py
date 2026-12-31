# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Measure eager routed BAGEL SwiGLU latency and peak CUDA allocations."""

import argparse
import statistics
import sys
import time
from collections.abc import Callable
from contextlib import redirect_stdout

import torch
from torch import Tensor

from rl_engine.backends.cuda.ffn.mot_swiglu_mlp import mot_swiglu_mlp_backend
from rl_engine.contracts.operators.mot_swiglu_mlp import BAGEL_HIDDEN_SIZE, BAGEL_INTERMEDIATE_SIZE
from rl_engine.ops.ffn import MotRoutes, mot_swiglu_mlp
from rl_engine.reference.ffn import native_mot_swiglu_mlp

WORKLOADS = (
    ("512px", 128, 1024),
    ("1024px", 128, 4096),
    ("1024px-3-CFG", 3 * 128, 3 * 4096),
)


def _random_bf16(shape: tuple[int, ...], rng: torch.Generator, scale: float = 1.0) -> Tensor:
    return (
        torch.randn(shape, device=rng.device, dtype=torch.float32, generator=rng)
        .mul_(scale)
        .to(torch.bfloat16)
    )


def _measure(step: Callable[[], None], warmup: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()

    resident_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        step()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - start) * 1000)
    peak_bytes = torch.cuda.max_memory_allocated() - resident_bytes
    return statistics.median(times_ms), peak_bytes / (1024**2)


def _benchmark(
    label: str,
    op: Callable[..., Tensor],
    weights: tuple[Tensor, ...],
    warmup: int,
    repeats: int,
    seed: int,
) -> None:
    for workload, t_und, t_gen in WORKLOADS:
        rng = torch.Generator(device="cuda").manual_seed(seed)
        tokens = t_und + t_gen
        x = _random_bf16((tokens, BAGEL_HIDDEN_SIZE), rng).requires_grad_()
        rows = torch.randperm(tokens, device=rng.device, generator=rng)
        und, gen = rows.split((t_und, t_gen))
        g = torch.randn(x.shape, device=rng.device, dtype=torch.float32, generator=rng)
        dy = (g.float() / tokens).to(torch.bfloat16)
        del g
        routes = MotRoutes(und, gen)
        operands = (x, *weights)

        @torch.no_grad()
        def forward(operands=operands, routes=routes) -> None:
            op(*operands, routes=routes)

        def train(operands=operands, routes=routes, dy=dy) -> None:
            y = op(*operands, routes=routes)
            torch.autograd.grad(y, (operands[0], *weights[2:]), dy)

        for phase, step in (("forward", forward), ("forward+backward", train)):
            # det_gemm prints its first-use route. Keep it out of the CSV rows.
            with redirect_stdout(sys.stderr):
                ms, mib = _measure(step, warmup, repeats)
            print(
                f"{label},{workload},{t_und},{t_gen},{phase},{ms:.4f},{mib:.2f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--seed", type=int, default=435)
    parser.add_argument("--implementation", choices=("both", "native", "strict"), default="both")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("--warmup and --repeats must be positive")
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 8
    ):
        parser.error("this benchmark requires NVIDIA CUDA SM80+")

    hidden = BAGEL_HIDDEN_SIZE
    intermediate = BAGEL_INTERMEDIATE_SIZE
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    weights = (
        _random_bf16((2 * intermediate, hidden), rng, hidden**-0.5),
        _random_bf16((hidden, intermediate), rng, intermediate**-0.5),
        _random_bf16((2 * intermediate, hidden), rng, hidden**-0.5).requires_grad_(),
        _random_bf16((hidden, intermediate), rng, intermediate**-0.5).requires_grad_(),
    )
    print(
        f"# {torch.cuda.get_device_name()} torch={torch.__version__} H={hidden} I={intermediate} "
        f"seed={args.seed} warmup={args.warmup} repeats={args.repeats}"
    )
    print("# Eager synchronized wall time, incremental peak MiB, frozen und, prevalidated routes")
    print("implementation,workload,T_und,T_gen,phase,median_ms,peak_MiB")
    # Finish every native measurement before strict cuBLASLt can change process-wide settings.
    if args.implementation in ("both", "native"):
        _benchmark("native", native_mot_swiglu_mlp, weights, args.warmup, args.repeats, args.seed)
    if args.implementation in ("both", "strict"):
        _benchmark(
            label=mot_swiglu_mlp_backend(rng.device),
            op=mot_swiglu_mlp,
            weights=weights,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
