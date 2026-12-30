# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Matched PLE pipeline benchmark. Run in an isolated process on one CUDA GPU."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import triton

from benchmarks.operators.embedding.profile_qwen4_ple import paired, require_same_bytes
from benchmarks.operators.embedding.qualify_qwen4_ple import controlled, fixture
from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32
from rl_engine.kernels.ops.cuda.engram import qwen4_ple as ple
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import PLEWeights, ple_forward


class Baseline(ple._WideProjection):
    @staticmethod
    def forward(ctx, embed, weight):
        ctx.save_for_backward(embed)
        return _triton_gemm_fp32(embed, weight.t())

    @staticmethod
    def backward(ctx, dy):
        return None, _triton_gemm_fp32(dy.t(), ctx.saved_tensors[0]).bfloat16()


def measure(t, seed, backward):
    table, ids, params = fixture("cuda", t, 2048, seed)
    x, wk, wv, nk, nq, nc, w, s = params
    lengths = (t // 2, t - t // 2) if backward else (t,)
    mask = torch.arange(t, device="cuda") % 5 != 3 if backward else None
    if backward:
        s = s.repeat(2, 1, 1, 1)
    inputs = (x, wk, wv, nk, nq, nc, w, s)
    for v in inputs:
        v.requires_grad_(backward)
    weights = PLEWeights(table, wk, wv, nk, nq, nc, w)
    optimized = ple._WideProjection

    def run(cls):
        ple._WideProjection = cls
        try:
            fn = ple_forward if cls is None else ple.ple_forward_cuda
            return fn(x, ids, weights, lengths, state=s, mask=mask)
        finally:
            ple._WideProjection = optimized

    cases = {
        "native": partial(run, None),
        "baseline": partial(run, Baseline),
        "optimized": partial(run, optimized),
    }
    graphs = {k: fn() for k, fn in cases.items()}
    require_same_bytes("outputs", graphs["optimized"], graphs["baseline"])
    if backward:
        rng = torch.Generator(device="cuda").manual_seed(seed + 101)
        dy = tuple(
            torch.randn(y.shape, device="cuda", generator=rng).bfloat16()
            for y in graphs["optimized"]
        )
        cases = {
            k: partial(torch.autograd.grad, y, inputs, dy, retain_graph=True)
            for k, y in graphs.items()
        }
        require_same_bytes("gradients", cases["optimized"](), cases["baseline"]())
    if not all(torch.isfinite(v).all() for v in cases["native"]()):
        raise ValueError("nonfinite eager result")
    return paired(cases, 6, 36)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        warmups=6,
        samples=36,
        rows=[],
    )
    with controlled("cuda"):
        for phase, ts in [
            ("forward", [1, 2, 8, 15, 16, 17, 128, 2048]),
            ("backward", [1, 16, 63, 65, 128, 512, 2048]),
        ]:
            for seed in range(92314, 92317):
                for t in ts:
                    with torch.set_grad_enabled(phase == "backward"):
                        times = measure(t, seed, phase == "backward")
                    report["rows"].append(dict(phase=phase, tokens=t, seed=seed, times=times))
                    print(
                        phase,
                        seed,
                        t,
                        [round(v["median"]["wall_us"]) for v in times.values()],
                        flush=True,
                    )
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
