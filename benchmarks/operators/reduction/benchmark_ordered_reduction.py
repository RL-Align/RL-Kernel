# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Measure synchronized end-to-end latency for the ordered reductions and native baselines."""

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path

import torch
import triton
from triton.compiler.errors import CompilationError

from benchmarks.operators.reduction.workload import make_rows, torch_rows, triton_rows
from rl_engine.contracts.operators.ordered_reduction import ReductionOrdering


def measurements(x, operation):
    """Emit both native sum baselines once, followed by both backends for every tree."""
    if operation in ("sum", "add"):
        yield "tl.sum", None, partial(triton_rows, x, "native")
        yield "torch.sum", None, partial(torch_rows, x, "native")
    for order in ReductionOrdering:
        yield "triton", order.value, partial(triton_rows, x, operation, order.value)
        yield "pytorch", order.value, partial(torch_rows, x, operation, order.value)


def time_call(call, warmup, repeats, device):
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        call()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter_ns() - start) / 1000)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 32])
    parser.add_argument("--lengths", nargs="+", type=int, default=[255, 256, 257, 1024])
    parser.add_argument(
        "--layouts", nargs="+", choices=("contiguous", "strided"), default=["contiguous", "strided"]
    )
    parser.add_argument("--operation", choices=("sum", "add", "mul", "sub"), default="sum")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", type=Path, help="Also save metadata and all raw samples.")
    args = parser.parse_args()
    if min(*args.rows, *args.lengths, args.warmup, args.repeats) < 1:
        parser.error("rows, lengths, warmup and repeats must be positive")
    device = torch.device("cuda", torch.cuda.current_device())
    metadata = dict(
        gpu=torch.cuda.get_device_name(device),
        torch=str(torch.__version__),
        triton=triton.__version__,
        cuda=torch.version.cuda,
        rocm=torch.version.hip,
        dtype="float32",
        operation=args.operation,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    print(json.dumps(metadata))
    print("rows length width layout provider ordering median_us")
    results = []
    for rows in args.rows:
        for length in args.lengths:
            for layout in args.layouts:
                x = make_rows(rows, length, layout, args.operation, device=device)
                for provider, ordering, call in measurements(x, args.operation):
                    record = dict(
                        rows=rows,
                        length=length,
                        width=x.shape[1],
                        layout=layout,
                        strides=x.stride(),
                        provider=provider,
                        ordering=ordering,
                    )
                    try:
                        samples = time_call(call, args.warmup, args.repeats, device)
                    except (CompilationError, NotImplementedError) as error:
                        # Finish the matrix so the available providers still have raw samples.
                        cause = error
                        while cause.__cause__ is not None:
                            cause = cause.__cause__
                        record["error"] = str(cause)
                        display = "ERROR"
                    else:
                        record.update(samples_us=samples, median_us=statistics.median(samples))
                        display = f"{record['median_us']:.2f}"
                    print(rows, length, x.shape[1], layout, provider, ordering or "-", display)
                    if "error" in record:
                        print(record["error"].splitlines()[-1])
                    results.append(record)
    if args.json:
        args.json.write_text(
            json.dumps(dict(environment=metadata, results=results), indent=2) + "\n"
        )
    return int(any("error" in record for record in results))


if __name__ == "__main__":
    raise SystemExit(main())
