# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark the Hy4.1-flash latent projections (3072 <-> 1536) against native PyTorch.

Native is what vLLM runs: ``x @ W.T`` for the down-projection and ``shared.addmm_(routed, W.T)``
for the up-projection with the shared merge (cuBLAS, not batch invariant). CUDA-graph replay,
median, microseconds. ``--sweep`` times other tile shapes; the shape is part of the bytes, so
change ``TILE`` only together with every consumer.
"""

from __future__ import annotations

import argparse

import torch

from benchmarks.benchmark_dsv4_moe_combine import _graph_us
from rl_engine.kernels.ops.cuda.moe import hy41_latent_proj as op
from rl_engine.kernels.ops.pytorch.moe.hy41_latent_proj import HIDDEN, LATENT

TOKENS = (1, 64, 256, 1024, 4096, 16384)
SWEEP = [
    (m, n, k, warps, stages)
    for m, n, k, warps in (
        (64, 64, 64, 4),
        (64, 128, 64, 4),
        (128, 64, 64, 4),
        (128, 128, 32, 8),
        (128, 128, 64, 4),
        (128, 128, 64, 8),
        (128, 256, 64, 8),
        (256, 128, 64, 8),
    )
    for stages in (3, 4)
]


def _tensors(t, g):
    def rand(*shape, std=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * std).bfloat16()

    down, up = rand(LATENT, HIDDEN, std=HIDDEN**-0.5), rand(HIDDEN, LATENT, std=LATENT**-0.5)
    return rand(t, HIDDEN), down, rand(t, LATENT), up, rand(t, HIDDEN)


def sweep(g):
    print(f"{'tile m,n,k,warps,stages':>26} | " + " ".join(f"{t:>8}" for t in TOKENS))
    for m, n, k, warps, stages in SWEEP:
        tile = dict(BLOCK_M=m, BLOCK_N=n, BLOCK_K=k, num_warps=warps, num_stages=stages)
        times = []
        for t in TOKENS:
            _, _, routed, up, shared = _tensors(t, g)

            def run():
                return op.gemm_cuda(routed, up.t(), shared, torch.bfloat16, tile)

            run()
            times.append(_graph_us(run))
        print(f"{str((m, n, k, warps, stages)):>26} | " + " ".join(f"{u:8.1f}" for u in times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    g = torch.Generator(device="cuda").manual_seed(0)
    print(torch.cuda.get_device_name(), torch.__version__)
    if args.sweep:
        sweep(g)
        return
    names = ("down", "up+shared", "dx up", "dx down", "dW up")
    print(f"{'T':>6} | " + " | ".join(f"{n:>9} {'native':>8} {'ratio':>5}" for n in names))
    for t in TOKENS:
        x, down, routed, up, shared = _tensors(t, g)
        acc = shared.clone()
        pairs = (
            (lambda: op.down_proj_cuda(x, down), lambda: x @ down.t()),
            (lambda: op.up_proj_cuda(routed, up, shared), lambda: acc.addmm_(routed, up.t())),
            (lambda: op.up_backward_cuda(x, up), lambda: x @ up),
            (lambda: op.down_backward_cuda(routed, down, shared), lambda: acc.addmm_(routed, down)),
            (lambda: op.weight_grad_cuda(routed, x, torch.bfloat16), lambda: x.t() @ routed),
        )
        cells = []
        for ours, native in pairs:
            ours(), native()  # compile before the capture
            a, b = _graph_us(ours), _graph_us(native)
            cells.append(f"{a:9.1f} {b:8.1f} {a / b:5.2f}")
        print(f"{t:>6} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
