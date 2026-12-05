# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark a prepared workload across ordered reductions and native sum baselines."""

import argparse
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial
from statistics import median
from time import perf_counter_ns

import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering


def benchmark_inputs(
    operation: str = "sum", *, device: str | torch.device = "cpu"
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield (source length, padded rows). Bind all providers to the same tensor before timing."""
    if operation not in ("sum", "add", "mul", "sub"):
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


def measure(operation, device, warmup, repeats):
    from benchmarks.operators.reduction.workload import torch_rows, triton_rows

    for length, x in benchmark_inputs(operation, device=device):
        providers = {
            "tl.sum": partial(triton_rows, x, "native"),
            "torch.sum": partial(torch.sum, x, dim=-1),
            "triton": partial(triton_rows, x, operation),
            "pytorch": partial(torch_rows, x, operation),
        }
        for order in ReductionOrdering:
            actual = providers["triton"](reduction_ordering=order.value)
            expected = providers["pytorch"](reduction_ordering=order.value)
            if (
                actual.dtype != expected.dtype
                or actual.shape != expected.shape
                or not torch.equal(
                    actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
                )
            ):
                raise ValueError(
                    f"Bit mismatch for {operation}, {order.value}, {length=}, "
                    f"shape={x.shape}, dtype={x.dtype}, strides={x.stride()}"
                )
        timings = run_benchmark(
            operation,
            providers,
            synchronize=partial(torch.cuda.synchronize, x.device),
            warmup=warmup,
            repeats=repeats,
        )
        for (provider, order_name), times in timings.items():
            yield dict(
                operation=operation,
                source_length=length,
                width=x.shape[1],
                rows=x.shape[0],
                dtype=str(x.dtype),
                stride=x.stride(1),
                provider=provider,
                ordering=order_name,
                median_us=median(times),
                samples_us=times,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", default="sum", choices=("sum", "add", "mul", "sub"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-inputs", action="store_true", help="Show the prepared input matrix.")
    mode.add_argument(
        "--measure", action="store_true", help="Time all providers and emit JSON lines."
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.list_inputs:
        print("rows source_length padded_width dtype column_stride")
        for length, x in benchmark_inputs(args.operation):
            print(x.shape[0], length, x.shape[1], x.dtype, x.stride(1))
    elif args.measure:
        import triton

        print(
            json.dumps(
                dict(
                    gpu=torch.cuda.get_device_name(args.device),
                    torch=torch.__version__,
                    triton=triton.__version__,
                    cuda=torch.version.cuda,
                    hip=torch.version.hip,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
            )
        )
        for result in measure(args.operation, args.device, args.warmup, args.repeats):
            print(json.dumps(result))
    else:
        for provider, order in benchmark_cases(args.operation):
            print(provider, order or "-")
