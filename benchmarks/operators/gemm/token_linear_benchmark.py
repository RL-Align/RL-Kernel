# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Time BF16 token projections against cuBLAS. Backward measures the operator in isolation."""

import argparse
from functools import partial
from itertools import chain, pairwise, product
from statistics import median

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.token_linear import token_linear


def _measure_decode(op, inputs):
    """Use 20 warm-ups and 200 timed calls for short decode projections."""
    for _ in range(20):
        op(*inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(201)]
    events[0].record()
    for end in events[1:]:
        op(*inputs)
        end.record()
    events[-1].synchronize()
    ms = median(a.elapsed_time(b) for a, b in pairwise(events))
    return ms, torch.cuda.max_memory_allocated() / 2**20


def run(shapes, *, decode_rows=()):
    """Each shape gives the projection name, input/output widths, bias and row counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quack", action="store_true", help="also measure Quack on SM90/SM100")
    args = parser.parse_args()

    import triton

    from benchmarks.operators.gemm.benchmark_token_linear import _measure

    torch.manual_seed(1476)
    ops = {"cublas": F.linear, "triton": token_linear}
    if args.quack:
        ops["quack"] = partial(token_linear, backend="quack")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, triton.__version__)
    print("projection,M,K,N,mode,backend,median_ms,over_cublas,peak_MiB")
    for label, k, n, bias, rows in shapes:
        for m, backward in product(rows, (False, True)):
            opts = dict(device="cuda", dtype=torch.bfloat16, requires_grad=backward)
            inputs = [torch.randn(m, k, **opts), torch.randn(n, k, **opts)]
            if bias:
                inputs.append(torch.randn(n, **opts))
            dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) if backward else None
            decode = not backward and m in decode_rows
            timings = {name: [] for name in ops}
            for name in chain(ops, reversed(ops), ops):
                op = ops[name]
                trial = _measure_decode(op, inputs) if decode else _measure(op, inputs, dy)
                timings[name].append(trial)
            baseline = median(t for t, _ in timings["cublas"])
            mode = "fwd+bwd" if backward else "fwd"
            for name, runs in timings.items():
                ms = median(t for t, _ in runs)
                peak = max(p for _, p in runs)
                print(f"{label},{m},{k},{n},{mode},{name},{ms:.6f},{ms/baseline:.3f},{peak:.2f}")
