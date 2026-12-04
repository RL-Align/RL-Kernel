# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark a prepared workload across ordered reductions and native sum baselines."""

import argparse
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial
from time import perf_counter_ns

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering


def benchmark_cases(
    operation: str, orderings: Iterable[ReductionOrdering] = ReductionOrdering
) -> Iterator[tuple[str, str | None]]:
    """Yield each baseline once and both backends for every ordering."""
    if operation in ("sum", "add"):
        yield "tl.sum", None
        yield "torch.sum", None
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="List the benchmark cases for one workload.")
    parser.add_argument("--operation", default="sum")
    for provider, order in benchmark_cases(parser.parse_args().operation):
        print(provider, order or "-")
