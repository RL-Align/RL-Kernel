# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare strict token projections with PyTorch/cuBLAS on Cosmos3-Edge (#1476)."""

import argparse
from functools import partial
from statistics import median

import torch
import torch.nn.functional as F
import triton

from rl_engine.backends.cuda.gemm.token_linear import token_linear

# (projection, input width, output width, bias)
SHAPES = (
    ("proj_in", 192, 2048, True),
    ("qkv", 2048, 4096, False),
    ("k_or_v", 2048, 1024, False),
    ("out", 2048, 2048, False),
    ("ffn_up", 2048, 9216, False),
    ("ffn_down", 9216, 2048, False),
    ("proj_out", 2048, 192, True),
)


def _measure(op, inputs, dy):
    def step():
        y = op(*inputs)
        if dy is not None:
            torch.autograd.grad(y, inputs, dy)

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(21)]
    events[0].record()
    for end in events[1:]:
        step()
        end.record()
    events[-1].synchronize()
    elapsed = median(
        start.elapsed_time(end) for start, end in zip(events[:-1], events[1:], strict=True)
    )
    return elapsed, (torch.cuda.max_memory_allocated() - base) / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quack", action="store_true", help="also measure Quack on SM90/SM100")
    args = parser.parse_args()
    torch.manual_seed(1476)
    torch.autograd.set_multithreading_enabled(False)
    ops = {"cublas": F.linear, "triton": token_linear}
    if args.quack:
        ops["quack"] = partial(token_linear, backend="quack")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, triton.__version__)
    print("projection,M,K,N,mode,backend,median_ms,over_cublas,peak_extra_MiB")
    for label, k, n, bias in SHAPES:
        for m in (256, 390, 2730):
            for backward in (False, True):
                opts = dict(device="cuda", dtype=torch.bfloat16, requires_grad=backward)
                inputs = [torch.randn(m, k, **opts), torch.randn(n, k, **opts)]
                if bias:
                    inputs.append(torch.randn(n, **opts))
                dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) if backward else None
                timings = {name: [] for name in ops}
                for order in (ops, reversed(ops), ops):
                    for name in order:
                        timings[name].append(_measure(ops[name], inputs, dy))
                baseline = median(t for t, _ in timings["cublas"])
                mode = "fwd+bwd" if backward else "fwd"
                for name, runs in timings.items():
                    ms = median(t for t, _ in runs)
                    peak = max(p for _, p in runs)
                    print(
                        f"{label},{m},{k},{n},{mode},{name},{ms:.6f},{ms/baseline:.3f},{peak:.2f}"
                    )


if __name__ == "__main__":
    main()
