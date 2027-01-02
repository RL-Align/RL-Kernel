# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark the Hy4.1-flash Top-16 plan and fan-in (latent 1536, 512 experts).

Plan: the golden (stable sort + searchsorted) against the CUDA counting sort, both without
the value checks. Combine (FP32 rows, BF16 out) and backward fan-in (FP32 out): the
slot-ordered kernel against ``index_add_`` (native PyTorch, atomic adds, not batch invariant)
and, for the combine, the eager golden. Every row first checks that the kernels equal the
golden byte for byte. CUDA-graph replay, median, microseconds.
"""

from __future__ import annotations

import torch

from benchmarks.benchmark_dsv4_moe_combine import _graph_us
from rl_engine.kernels.ops.cuda.moe.hy41_route_plan import (
    build_plan_cuda,
    combine_cuda,
    dispatch_backward_cuda,
)
from rl_engine.kernels.ops.pytorch.moe.hy41_route_plan import (
    NUM_EXPERTS,
    TOP_K,
    build_plan,
    combine,
    dispatch_backward,
)

H = 1536
TOKENS = (1, 64, 256, 1024, 4096, 16384)


def main():
    g = torch.Generator(device="cuda").manual_seed(0)
    print(torch.cuda.get_device_name(), torch.__version__)
    print(
        f"{'T':>6} | {'plan':>7} {'plan cu':>7} | "
        f"{'combine':>8} {'index_add':>9} {'ratio':>5} {'eager':>8} | "
        f"{'fan-in':>7} {'index_add':>9} {'ratio':>5}"
    )
    for t in TOKENS:
        ids = torch.rand(t, NUM_EXPERTS, generator=g, device="cuda").topk(TOP_K, -1).indices.int()
        rows = torch.randn(t * TOP_K, H, generator=g, device="cuda")
        plan, want = build_plan_cuda(ids), build_plan(ids)
        for name in ("perm", "token", "inv", "expert_offsets"):
            assert torch.equal(getattr(plan, name), getattr(want, name)), name
        a, b = combine_cuda(rows, plan), combine(rows, plan)
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        a, b = dispatch_backward_cuda(rows, plan), dispatch_backward(rows, plan)
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        acc = torch.zeros(t, H, device="cuda")

        def scatter():
            acc.zero_()
            return acc.index_add_(0, plan.token, rows)

        p = _graph_us(lambda: build_plan(ids, validate=False))
        pc = _graph_us(lambda: build_plan_cuda(ids, validate=False))
        c = _graph_us(lambda: combine_cuda(rows, plan))
        cb = _graph_us(lambda: scatter().bfloat16())
        ce = _graph_us(lambda: combine(rows, plan))
        f = _graph_us(lambda: dispatch_backward_cuda(rows, plan))
        fb = _graph_us(scatter)
        print(
            f"{t:>6} | {p:7.1f} {pc:7.1f} | {c:8.1f} {cb:9.1f} {c / cb:5.2f} {ce:8.1f} | "
            f"{f:7.1f} {fb:9.1f} {f / fb:5.2f}"
        )


if __name__ == "__main__":
    main()
