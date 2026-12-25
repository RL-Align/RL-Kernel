# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark the Hy4.1-flash latent projections (3072 <-> 1536) against native PyTorch.

Native is what vLLM runs: ``x @ W.T`` for the down-projection and ``shared.addmm_(routed, W.T)``
for the up-projection with the shared merge (cuBLAS, not batch invariant). CUDA-graph replay,
median, microseconds. ``--sweep`` times other tile shapes and says whether their bytes equal those
of ``TILE``; only such a shape may replace ``TILE`` or ``WIDE_TILE``.
"""

from __future__ import annotations

import argparse

import torch
from triton.runtime.errors import OutOfResources

from benchmarks.benchmark_dsv4_moe_combine import _graph_us
from rl_engine.kernels.ops.cuda.moe import hy41_latent_proj as op
from rl_engine.kernels.ops.pytorch.moe.hy41_latent_proj import HIDDEN, LATENT

TOKENS = (1, 64, 256, 1024, 4096, 16384)
SWEEP_TOKENS = (1, 1024, 2048, 4096, 8192, 16384)
SWEEP = [  # BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, GROUP_M
    (128, 128, 64, 8, 3, 8),  # TILE
    (128, 256, 64, 8, 4, 8),  # WIDE_TILE
    (64, 128, 64, 4, 3, 8),
    (128, 256, 64, 8, 3, 8),
    (256, 128, 64, 8, 3, 8),
    (256, 128, 64, 8, 4, 8),
    (256, 256, 64, 16, 3, 8),
    (128, 256, 128, 8, 2, 8),
]


def _tensors(t, g):
    def rand(*shape, std=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * std).bfloat16()

    down, up = rand(LATENT, HIDDEN, std=HIDDEN**-0.5), rand(HIDDEN, LATENT, std=LATENT**-0.5)
    return rand(t, HIDDEN), down, rand(t, LATENT), up, rand(t, HIDDEN)


def _bytes(x):
    return x.contiguous().view(torch.uint8)


def sweep(g):
    """Times of ``up+shared / down / dW up``, and whether the bytes equal those of ``TILE``."""
    names = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages", "GROUP_M")
    print(
        f"{'m, n, k, warps, stages, group':>30} | {'bytes':>5} | "
        + " | ".join(f"{f'T={t}: up, down, dW':>23}" for t in SWEEP_TOKENS)
    )
    data = {t: _tensors(t, g) for t in SWEEP_TOKENS}
    for shape in SWEEP:
        tile, same, cells = dict(zip(names, shape)), True, []
        try:  # shared memory depends on the shape only, so one small call tells
            x, down, *_ = data[1]
            op.gemm_cuda(x, down.t(), None, torch.float32, tile)
        except OutOfResources as exc:
            print(f"{str(shape):>30} | does not fit: {exc}", flush=True)
            continue
        for x, down, routed, up, shared in data.values():
            calls = (
                (routed, up.t(), shared, torch.bfloat16),
                (x, down.t(), None, torch.bfloat16),
                (x.t(), routed, None, torch.float32),
            )
            times = []
            for a, b, residual, dtype in calls:
                # FP32 bytes: a BF16 output could hide a different sum.
                got = op.gemm_cuda(a, b, residual, torch.float32, tile)
                want = op.gemm_cuda(a, b, residual, torch.float32, op.TILE)
                same &= torch.equal(_bytes(got), _bytes(want))

                def run():
                    return op.gemm_cuda(a, b, residual, dtype, tile)

                run()
                times.append(_graph_us(run))
            cells.append(" ".join(f"{u:7.1f}" for u in times))
        print(f"{str(shape):>30} | {str(same):>5} | " + " | ".join(cells), flush=True)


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
