# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA timings for the BF16 Qwen4 low-rank HC mix and write-back."""

import argparse
import json
from functools import partial
from statistics import median

import torch
import triton

from rl_engine.backends.cuda.mhc.qwen4_hc import down_silu_cuda, linear_cuda
from rl_engine.ops.mhc.qwen4_hc import qwen4_hc_lowrank_mix, qwen4_hc_write_back
from rl_engine.reference.mhc.qwen4_hc import (
    HIDDEN,
    RANK,
    STREAMS,
    WIDTH,
    injection_alpha,
    lowrank_mix,
    write_back,
)

CALLS_PER_REPLAY = 8
WARMUP_REPLAYS = 5
TRIALS = 30


def _median_us(variants, stream):
    with torch.cuda.stream(stream):
        graphs = {}
        for name, run in variants.items():
            run()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(CALLS_PER_REPLAY):
                    run()
            graphs[name] = graph

        # Warm up the captured graphs themselves before recording any samples.
        for _ in range(WARMUP_REPLAYS):
            for graph in graphs.values():
                graph.replay()
        stream.synchronize()

        names = tuple(graphs)
        events = {name: [torch.cuda.Event(enable_timing=True) for _ in range(2)] for name in names}
        samples = {name: [] for name in names}
        for trial in range(TRIALS):
            shift = trial % len(names)
            for name in names[shift:] + names[:shift]:
                start, end = events[name]
                start.record()
                graphs[name].replay()
                end.record()
            stream.synchronize()
            for name, (start, end) in events.items():
                samples[name].append(start.elapsed_time(end) * 1000 / CALLS_PER_REPLAY)
    return {name: round(median(times), 3) for name, times in samples.items()}


def _backward(forward, inputs, stream):
    with torch.cuda.stream(stream):
        outputs = tuple(t for t in forward() if t is not None)
        gradients = tuple(torch.ones_like(t) for t in outputs)
        stream.synchronize()
    return partial(torch.autograd.grad, outputs, inputs, gradients, retain_graph=True)


def _rand(shape, scale=1.0):
    return (torch.randn(shape, device="cuda") * scale).bfloat16().requires_grad_()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 8, 32, 256, 1024])
    args = parser.parse_args()
    if min(args.tokens) <= 0:
        parser.error("tokens must be positive")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        parser.error("an NVIDIA CUDA device is required")

    torch.manual_seed(26)
    env = {
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "pytorch": torch.__version__,
        "triton": triton.__version__,
        "trials": TRIALS,
        "warmup_replays": WARMUP_REPLAYS,
        "calls_per_replay": CALLS_PER_REPLAY,
    }
    print(json.dumps(env), flush=True)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        down = _rand((RANK + 16, WIDTH), WIDTH**-0.5)
        up = _rand((WIDTH, RANK), RANK**-0.5)
        for tokens in args.tokens:
            inputs = (_rand((tokens, WIDTH)), down, up)
            block = _rand((tokens, HIDDEN))
            alpha = injection_alpha(_rand((tokens, STREAMS)))
            mix = {
                "torch": partial(lowrank_mix, *inputs),
                "split_gate": partial(
                    lowrank_mix, *inputs, linear=linear_cuda, down_silu=down_silu_cuda
                ),
                "fused_gate": partial(qwen4_hc_lowrank_mix, *inputs),
            }
            write = {
                "torch": partial(write_back, inputs[0], block, alpha),
                "fused": partial(qwen4_hc_write_back, inputs[0], block, alpha=alpha),
            }
            with torch.no_grad():
                forward = _median_us(mix, stream)
                write_forward = _median_us(write, stream)
            backward = _median_us(
                {n: _backward(run, inputs, stream) for n, run in mix.items()}, stream
            )
            result = {
                "tokens": tokens,
                "mix_forward_us": forward,
                "mix_backward_us": backward,
                "write_back_forward_us": write_forward,
            }
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
