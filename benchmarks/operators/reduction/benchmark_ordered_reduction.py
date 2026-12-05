# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Compare ordered Triton and PyTorch reductions on the same prepared tensor.

Use ``benchmark_inputs`` to create workloads and ``run_benchmark`` to time the
callables supplied by the caller. Running this module as a CLI lists the
providers for one operation. Pass ``--list-inputs`` to inspect its shapes or
``--measure`` to compare output bits and time the providers on a GPU.
"""

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial
from statistics import median
from time import perf_counter_ns

import torch

from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering

_OPERATIONS = ("sum", "add", "mul", "sub")


def benchmark_inputs(
    operation: str = "sum", *, device: str | torch.device = "cpu"
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield ``(source_length, rows)`` on ``device`` for one benchmark operation.

    Choose ``sum``, ``add``, ``mul`` or ``sub``. Each row contains ``source_length``
    values, padded to the smallest power-of-two width that fits them. The
    padding is one for multiplication and zero for the other operations.
    Reduce the full padded width and pass the same tensor to every provider.

    Each source length has one-row and 32-row batches, column strides of 1
    and 2, and BF16 values paired with their exact FP32 casts.

    >>> length, rows = next(benchmark_inputs())
    >>> length, tuple(rows.shape), rows.dtype
    (255, (1, 256), torch.bfloat16)
    """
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
    """Yield ``(provider_name, ordering_value)`` keys for one operation.

    Pass an iterable of enum members to select strategies. The default
    visits all registered members and yields ``triton`` and ``pytorch`` for
    each. The addition workloads (``sum``, ``add``) also yield each native
    baseline once, with ordering ``None``. An empty selection for an operation
    without a native baseline raises ``ValueError``.

    >>> list(benchmark_cases("sum", orderings=()))
    [('tl.sum', None), ('torch.sum', None)]
    """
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
    """Time the selected providers on one prepared workload.

    ``operation`` and ``orderings`` select cases as in ``benchmark_cases``.
    Map each selected provider name to a host callable in ``providers``. Bind
    the input, axis, combiner and any launch arguments in advance. Native
    baselines take no arguments. The ``triton`` and ``pytorch`` callables accept
    the keyword ``reduction_ordering``. The ``tl.sum`` provider launches the
    caller's native Triton kernel.

    Before timing a new workload, compare the two ordered outputs for each
    selected strategy on that input. This timer records elapsed time even if
    a callable returns an incorrect result.

    For each case, run ``warmup`` calls and wait once. Then time ``repeats``
    individual calls, including ``synchronize()`` in each wall-clock sample.
    Supply a zero-argument function that waits for the workload to finish
    on its device. Synchronous CPU workloads can use ``lambda: None``.

    Return a dict keyed by ``(provider_name, ordering_value)``, with a list
    of elapsed times in microseconds per key. Both counts must be positive.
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


def measure(operation: str, device: str, warmup: int, repeats: int):
    """Verify each ordered provider pair, then yield per-workload timings in microseconds."""
    from benchmarks.operators.reduction.workload import torch_rows, triton_rows

    for length, x in benchmark_inputs(operation, device=device):
        providers = {
            "tl.sum": partial(triton_rows, x, "native"),
            "torch.sum": partial(torch.sum, x, dim=-1, dtype=x.dtype),
            "triton": partial(triton_rows, x, operation),
            "pytorch": partial(torch_rows, x, operation),
        }
        bits = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
        for order in ReductionOrdering:
            actual = providers["triton"](reduction_ordering=order.value)
            expected = providers["pytorch"](reduction_ordering=order.value)
            if (
                actual.shape != expected.shape
                or actual.dtype != x.dtype
                or expected.dtype != x.dtype
                or not torch.equal(actual.view(bits), expected.view(bits))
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


def main(argv: list[str] | None = None) -> None:
    """List benchmark cases or input shapes, or measure all configurations on a GPU.

    Pass ``--list-inputs`` for the input matrix. With an empty registry, the
    addition case listing identifies the native baselines on stderr.
    Omitting ``argv`` reads the command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=_OPERATIONS, default="sum")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-inputs", action="store_true", help="Show the prepared input matrix.")
    mode.add_argument(
        "--measure",
        action="store_true",
        help="Verify outputs and emit timing samples as JSON lines.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args(argv)
    if args.list_inputs:
        print("rows source_length padded_width dtype column_stride")
        for length, x in benchmark_inputs(args.operation):
            print(x.shape[0], length, x.shape[1], x.dtype, x.stride(1))
        return
    if args.measure:
        if min(args.warmup, args.repeats) < 1:
            parser.error("warmup and repeats must be positive")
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
