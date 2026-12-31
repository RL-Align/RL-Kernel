# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Synchronized eager BAGEL GQA latency and incremental peak CUDA memory."""

from __future__ import annotations

import argparse
import statistics
import time
from functools import partial

import torch

from rl_engine.ops.attention import gen_joint_attention, pack_bagel_joint_branches
from rl_engine.reference.attention.gen_joint_attention import native_gen_joint_attention

# Workload entries are query length, prompt/cache lengths and causal mode.
_WORKLOADS = {
    "512px": (1026, (128,), False),
    "512px-3cfg": (1026, (128, 32, 0), False),
    "1024px": (4098, (128,), False),
    "1024px-3cfg": (4098, (128, 32, 0), False),
    "cached-prefill": (257, (768,), True),
}
_HOPPER_BACKENDS = ("cuda_det_varlen_ref", "fa4_cute_varlen")
_BACKENDS = ("native", "triton_det_varlen", *_HOPPER_BACKENDS)


def _inputs(sq, prompts, seed=435):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(tokens, heads):
        return torch.randn(
            (tokens, heads, 128), generator=generator, device="cuda", dtype=torch.bfloat16
        )

    return pack_bagel_joint_branches(
        [
            (randn(prompt, 4), randn(prompt, 4), randn(sq, 28), randn(sq, 4), randn(sq, 4))
            for prompt in prompts
        ]
    )


def _measure(fn, inputs, backward, warmup, repeats):
    tensors = tuple(t.detach().requires_grad_(backward) for t in inputs[:3])
    dy = None
    if backward:
        generator = torch.Generator(device="cuda").manual_seed(539)
        dy = (
            torch.randn(tensors[0].shape, device="cuda", generator=generator) / tensors[0].size(0)
        ).bfloat16()

    def run():
        out = fn(*tensors, *inputs[3:])
        if dy is not None:
            torch.autograd.grad(out, tensors, dy)

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    peak_mib = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    return statistics.median(samples), peak_mib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=_BACKENDS, action="append")
    parser.add_argument("--workload", choices=_WORKLOADS, action="append")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("--warmup and --repeats must be positive")

    major, minor = torch.cuda.get_device_capability()
    backends = args.backend or (
        ("native", *_HOPPER_BACKENDS) if major == 9 else ("native", "triton_det_varlen")
    )
    if major < 8 or torch.version.hip is not None:
        parser.error("requires NVIDIA CUDA SM80+")
    if major != 9 and any(backend in _HOPPER_BACKENDS for backend in backends):
        parser.error("cuda_det_varlen_ref and fa4_cute_varlen require Hopper SM90")

    print(
        f"{torch.cuda.get_device_name()} (SM{major}{minor}), torch={torch.__version__}, "
        f"BF16 GQA 28/4/128, warmup={args.warmup}, repeats={args.repeats}",
        flush=True,
    )
    print("workload,backend,phase,median_ms,incremental_peak_mib", flush=True)
    for workload in args.workload or _WORKLOADS:
        sq, prompts, causal = _WORKLOADS[workload]
        inputs = _inputs(sq, prompts)
        for backend in backends:
            fn = (
                partial(native_gen_joint_attention, causal=causal)
                if backend == "native"
                else partial(
                    gen_joint_attention,
                    causal=causal,
                    backend=backend,
                    allow_fa4_fastmath=backend == "fa4_cute_varlen",
                )
            )
            for backward, phase in ((False, "forward"), (True, "forward+backward")):
                latency, peak_mib = _measure(fn, inputs, backward, args.warmup, args.repeats)
                print(
                    f"{workload},{backend},{phase},{latency:.4f},{peak_mib:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
