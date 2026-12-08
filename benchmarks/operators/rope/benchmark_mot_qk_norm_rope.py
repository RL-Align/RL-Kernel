# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark the strict CUDA BAGEL routed Q/K RMSNorm + RoPE against BAGEL's eager path.

BAGEL-7B-MoT geometry: 28 query heads, 4 key heads, head_dim 128. Rows are
und text rows plus gen latent rows; every latent row of one image shares one
position id. Reports the median CUDA-event time, median wall time and the
peak extra memory for forward and for forward + backward.

Usage:
    python benchmarks/operators/rope/benchmark_mot_qk_norm_rope.py
    python benchmarks/operators/rope/benchmark_mot_qk_norm_rope.py --warmup 20 --iters 100
"""

import argparse
import statistics
import time

import torch

from rl_engine.contracts.operators.mot_qk_norm_rope import BAGEL_KEY_HEADS, BAGEL_QUERY_HEADS
from rl_engine.ops.rope import mot_qk_norm_rope
from rl_engine.reference.rope import NativeMotQkNormRopeOp

# (name, und rows, gen rows, images); latent rows are split evenly across images.
WORKLOADS = (
    ("512px", 2, 1024, 1),
    ("1024px", 2, 4096, 1),
    ("1024px-3CFG", 6, 12288, 3),
    ("und-4k", 4096, 0, 0),
    ("interleaved-8k", 4096, 4096, 4),
)


def _make_inputs(t_und, t_gen, images):
    if t_gen and (not images or t_gen % images):
        raise ValueError("latent rows must split evenly across images")
    generator = torch.Generator(device="cuda").manual_seed(435)
    tokens = t_und + t_gen
    is_gen = torch.zeros(tokens, dtype=torch.bool)
    positions = torch.zeros(tokens, dtype=torch.int64)
    text_per_block = t_und // (images + 1) if images else t_und
    latent_per_image = t_gen // images if images else 0
    row = position = 0
    for block in range(images + 1):
        text = t_und - text_per_block * images if block == images else text_per_block
        positions[row : row + text] = torch.arange(position, position + text)
        row, position = row + text, position + text
        if block < images:
            is_gen[row : row + latent_per_image] = True
            positions[row : row + latent_per_image] = position
            row, position = row + latent_per_image, position + 1
    rows = torch.arange(tokens, device="cuda")
    is_gen = is_gen.cuda()

    def normal(shape, scale=1.0):
        return (torch.randn(shape, device="cuda", generator=generator) * scale).bfloat16()

    inputs = {
        "query": normal((tokens, BAGEL_QUERY_HEADS, 128)),
        "key": normal((tokens, BAGEL_KEY_HEADS, 128)),
        "und_query_weight": 1 + normal((128,), 0.1),
        "gen_query_weight": 1 + normal((128,), 0.1),
        "und_key_weight": 1 + normal((128,), 0.1),
        "gen_key_weight": 1 + normal((128,), 0.1),
        "positions": positions.cuda(),
        "und_indices": rows[~is_gen],
        "gen_indices": rows[is_gen],
    }
    grads = (normal(inputs["query"].shape), normal(inputs["key"].shape))
    return inputs, grads


def _measure(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    base_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    gpu_ms, wall_ms = [], []
    for _ in range(iters):
        wall_start = time.perf_counter()
        start.record()
        fn()
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - wall_start) * 1000)
        gpu_ms.append(start.elapsed_time(end))
    peak_mib = (torch.cuda.max_memory_allocated() - base_bytes) / 2**20
    return statistics.median(gpu_ms), statistics.median(wall_ms), peak_mib


def _step(op, inputs, grads, backward):
    names = ("query", "key", "und_query_weight", "gen_query_weight", "und_key_weight")
    names += ("gen_key_weight",)
    leaves = {
        name: (inputs[name].detach().clone().requires_grad_(backward) if name in names else value)
        for name, value in inputs.items()
    }

    def run():
        out = op(**leaves)
        if backward:
            torch.autograd.backward(out, grads)
            for name in names:
                leaves[name].grad = None

    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    implementations = (
        ("strict-cuda", mot_qk_norm_rope),
        ("native-bf16", NativeMotQkNormRopeOp()),
    )
    print(
        f"mot_qk_norm_rope on {torch.cuda.get_device_name()}, "
        f"warmup={args.warmup}, iterations={args.iters}",
        flush=True,
    )
    print(
        "implementation,workload,T_und,T_gen,mode,gpu_ms,wall_ms,peak_extra_mib",
        flush=True,
    )
    for workload, t_und, t_gen, images in WORKLOADS:
        inputs, grads = _make_inputs(t_und, t_gen, images)
        for name, op in implementations:
            for mode, backward in (("fwd", False), ("fwd+bwd", True)):
                gpu_ms, wall_ms, peak = _measure(
                    _step(op, inputs, grads, backward), args.warmup, args.iters
                )
                print(
                    f"{name},{workload},{t_und},{t_gen},{mode},"
                    f"{gpu_ms:.4f},{wall_ms:.4f},{peak:.1f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
