# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Measure INNER_TREE against identical prepared tiles on CUDA or ROCm."""

import argparse
import json
from functools import partial
from statistics import median

import torch
import triton
import triton.language as tl

from benchmarks.operators.reduction.benchmark_ordered_reduction import (
    benchmark_inputs,
    run_benchmark,
)
from rl_engine.backends.shared.triton.reduction import ordered as triton_ordered
from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering
from rl_engine.reference.reduction import ordered as torch_ordered


@triton.jit
def _subtract(left, right):
    return (left - right).to(left.dtype)


@triton.jit
def _row_sum(
    X,
    Y,
    STRIDE_ROW: tl.constexpr,
    STRIDE_COL: tl.constexpr,
    BLOCK: tl.constexpr,
    ORDER: tl.constexpr,
    NATIVE: tl.constexpr,
    OP: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(X + row * STRIDE_ROW + col * STRIDE_COL)
    if NATIVE:
        result = tl.sum(values, axis=0)
    elif OP == "sum":
        result = triton_ordered.sum(values, axis=0, reduction_ordering=ORDER)
    elif OP == "add":
        result = triton_ordered.reduce(values, 0, triton_ordered.add, reduction_ordering=ORDER)
    elif OP == "mul":
        result = triton_ordered.reduce(values, 0, triton_ordered.mul, reduction_ordering=ORDER)
    else:
        result = triton_ordered.reduce(values, 0, _subtract, reduction_ordering=ORDER)
    tl.store(Y + row, result)


def _launch(x, *, operation, native=False, reduction_ordering=None):
    out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
    _row_sum[(x.shape[0],)](
        x, out, x.stride(0), x.stride(1), x.shape[1], reduction_ordering, native, operation
    )
    return out


def _measure(operation, source_length, x, warmup, repeats):
    order = ReductionOrdering.INNER_TREE
    combine = {"add": torch.add, "mul": torch.mul, "sub": torch.sub}
    reference = (
        partial(torch_ordered.sum, x, axis=-1)
        if operation == "sum"
        else partial(torch_ordered.reduce, x, axis=-1, combine_fn=combine[operation])
    )
    providers = {"triton": partial(_launch, x, operation=operation), "pytorch": reference}
    if operation in ("sum", "add"):
        providers["tl.sum"] = partial(_launch, x, operation=operation, native=True)
        providers["torch.sum"] = partial(torch.sum, x, dim=-1, dtype=x.dtype)

    actual = providers["triton"](reduction_ordering=order.value)
    expected = reference(reduction_ordering=order.value)
    int_dtype = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
    workload = {
        "operation": operation,
        "source_length": source_length,
        "padded_width": x.shape[1],
        "rows": x.shape[0],
        "column_stride": x.stride(1),
        "dtype": str(x.dtype),
    }
    if (
        actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or not torch.equal(
            actual.contiguous().view(int_dtype), expected.contiguous().view(int_dtype)
        )
    ):
        raise AssertionError(f"Ordered reduction differs for {workload}")

    samples = run_benchmark(
        operation,
        providers,
        synchronize=lambda: torch.cuda.synchronize(x.device),
        orderings=(order,),
        warmup=warmup,
        repeats=repeats,
    )
    return {
        **workload,
        "bitwise_match": True,
        "timings": {
            provider: {"median_us": median(times), "samples_us": times}
            for (provider, _), times in samples.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = ("sum", "add", "mul", "sub")
    parser.add_argument("--operation", choices=(*operations, "all"), default="all")
    parser.add_argument("--source-length", type=int, choices=(255, 256, 257, 513, 4096))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    if torch.cuda.device_count() != 1:
        parser.error("expose exactly one CUDA or ROCm device")
    cases = [
        _measure(operation, length, x, args.warmup, args.repeats)
        for operation in operations
        if args.operation in (operation, "all")
        for length, x in benchmark_inputs(operation, device="cuda:0")
        if args.source_length in (None, length)
    ]
    result = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "triton": triton.__version__,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": cases,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
