# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA timings for the BF16 Qwen4 low-rank HC mix."""

import argparse
import json
from functools import partial

import torch
import triton
from triton.testing import do_bench_cudagraph

from rl_engine.backends.cuda.mhc.qwen4_hc import linear_cuda
from rl_engine.ops.mhc.qwen4_hc import qwen4_hc_lowrank_mix
from rl_engine.reference.mhc.qwen4_hc import RANK, WIDTH, lowrank_mix


def _latency(fn, inputs, rep):
    with torch.no_grad():
        forward = do_bench_cudagraph(lambda: fn(*inputs), rep=rep, return_mode="median")

    saved = None

    def backward():
        nonlocal saved
        if saved is None:
            # The first call prepares autograd on Triton's benchmark stream.
            outputs = fn(*inputs)
            saved = outputs, tuple(torch.ones_like(t) for t in outputs)
        outputs, gradients = saved
        return torch.autograd.grad(outputs, inputs, gradients, retain_graph=True)

    backward_us = do_bench_cudagraph(backward, rep=rep, return_mode="median") * 1000
    return {"forward_us": round(forward * 1000, 3), "backward_us": round(backward_us, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 8, 32, 256, 1024])
    parser.add_argument("--rep-ms", type=int, default=20)
    args = parser.parse_args()
    if args.rep_ms <= 0 or min(args.tokens) <= 0:
        parser.error("tokens and rep-ms must be positive")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        parser.error("an NVIDIA CUDA device is required")

    torch.manual_seed(26)
    env = {
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "pytorch": torch.__version__,
        "triton": triton.__version__,
    }
    print(json.dumps(env), flush=True)

    def rand(shape, scale=1.0):
        return (torch.randn(shape, device="cuda") * scale).bfloat16().requires_grad_()

    down = rand((RANK + 16, WIDTH), WIDTH**-0.5)
    up = rand((WIDTH, RANK), RANK**-0.5)
    variants = {
        "torch": lowrank_mix,
        "split_gate": partial(lowrank_mix, linear=linear_cuda),
        "fused_gate": qwen4_hc_lowrank_mix,
    }
    for tokens in args.tokens:
        inputs = (rand((tokens, WIDTH)), down, up)
        torch.cuda.synchronize()
        timings = {name: _latency(fn, inputs, args.rep_ms) for name, fn in variants.items()}
        print(json.dumps({"tokens": tokens, **timings}), flush=True)


if __name__ == "__main__":
    main()
