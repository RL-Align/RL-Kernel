# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark a prepared workload across ordered reductions and native sum baselines."""

import argparse
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial
from time import perf_counter_ns

import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

_OPERATIONS = ("sum", "add", "mul", "sub")


def benchmark_inputs(
    operation: str = "sum", *, device: str | torch.device = "cpu"
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield (source length, padded rows). Bind all providers to the same tensor before timing."""
    if operation not in _OPERATIONS:
        raise ValueError(f"No benchmark inputs defined for {operation!r}")
    generator = torch.Generator(device="cpu").manual_seed(0)
    batch_size = 32
    for length in (255, 256, 257, 513, 4096):
        width = 1 << (length - 1).bit_length()
        values = torch.randn(
            batch_size, length, device="cpu", dtype=torch.float32, generator=generator
        )
        if operation == "mul":
            # Keep long products in range while varying factors on both sides of one.
            values = 1 + values.clamp(-1, 1) / 128
        padded = torch.nn.functional.pad(
            values.to(torch.bfloat16), (0, width - length), value=1 if operation == "mul" else 0
        ).to(device)
        for dtype in (torch.bfloat16, torch.float32):
            contiguous = padded.to(dtype)
            strided = contiguous.new_full((batch_size, 2 * width), torch.nan)[:, ::2]
            strided.copy_(contiguous)
            for batch in (contiguous, strided):
                yield length, batch[:1]
                yield length, batch


def benchmark_cases(
    operation: str, orderings: Iterable[ReductionOrdering] = ReductionOrdering
) -> Iterator[tuple[str, str | None]]:
    """Yield each baseline once and both backends for every ordering."""
    orderings = tuple(orderings)
    if operation in ("sum", "add"):
        yield "tl.sum", None
        yield "torch.sum", None
    elif not orderings:
        raise ValueError(f"No benchmark cases for {operation!r} without a reduction ordering.")
    for order in orderings:
        yield "triton", order.value
        yield "pytorch", order.value


def run_benchmark(
    operation: str,
    providers: Mapping[str, Callable],
    *,
    synchronize: Callable[[], None],
    orderings: Iterable[ReductionOrdering] = ReductionOrdering,
    warmup: int = 3,
    repeats: int = 10,
) -> dict[tuple[str, str | None], list[float]]:
    """Return raw end-to-end samples in microseconds for one input configuration.

    Providers have the workload arguments bound. Ordered providers additionally accept
    reduction_ordering. The caller supplies the completion barrier for its workload.
    """
    if warmup < 1 or repeats < 1:
        raise ValueError("warmup and repeats must be positive")
    samples = {}
    for provider, order in benchmark_cases(operation, orderings):
        call = providers[provider]
        if order is not None:
            call = partial(call, reduction_ordering=order)
        for _ in range(warmup):
            call()
        synchronize()
        times = []
        for _ in range(repeats):
            start = perf_counter_ns()
            call()
            synchronize()
            times.append((perf_counter_ns() - start) / 1000)
        samples[provider, order] = times
    return samples


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="List the benchmark cases for one workload.")
    parser.add_argument("--operation", choices=_OPERATIONS, default="sum")
    parser.add_argument(
        "--list-inputs", action="store_true", help="Show the prepared input matrix."
    )
    args = parser.parse_args(argv)
    if args.list_inputs:
        print("rows source_length padded_width dtype column_stride")
        for length, x in benchmark_inputs(args.operation):
            print(x.shape[0], length, x.shape[1], x.dtype, x.stride(1))
        return
    try:
        cases = list(benchmark_cases(args.operation))
    except ValueError as exc:
        parser.error(str(exc))
    if all(order is None for _, order in cases):
        print(
            "No ordered strategies are registered. Listing native baselines only.", file=sys.stderr
        )
    for provider, order in cases:
        print(provider, order or "-")


if __name__ == "__main__":
    main()
