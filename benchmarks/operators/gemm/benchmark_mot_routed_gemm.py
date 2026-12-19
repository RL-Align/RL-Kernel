# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark strict and native BF16 BAGEL routed projections on CUDA SM80+."""

import argparse
import os
import statistics
import subprocess
import sys
import time
from contextlib import redirect_stdout

import torch

K = 3584
WORKLOADS = (("512px", 2, 1024), ("1024px", 2, 4096), ("1024px-3CFG", 6, 12288))
PROJECTIONS = (("QKV", 4608, True), ("O", 3584, False))


def _make_inputs(t_und, t_gen, n, bias):
    generator = torch.Generator(device="cuda").manual_seed(435)

    def normal(shape, fan_in=1):
        return (torch.randn(shape, device="cuda", generator=generator) / fan_in**0.5).bfloat16()

    tokens = t_und + t_gen
    route = torch.randperm(tokens, device="cuda", generator=generator)
    inputs = {
        "x": normal((tokens, K)),
        "und_indices": route[:t_und],
        "gen_indices": route[t_und:],
        "und_weight": normal((n, K), K),
        "gen_weight": normal((n, K), K),
        "und_bias": normal((n,), K) if bias else None,
        "gen_bias": normal((n,), K) if bias else None,
    }
    dy = (torch.randn((tokens, n), device="cuda", generator=generator) / tokens).bfloat16()
    return inputs, dy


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


def _benchmark(op, name, warmup, iters, *, output):
    print(
        f"{name} on {torch.cuda.get_device_name()}, warmup={warmup}, iterations={iters}", flush=True
    )
    for workload, t_und, t_gen in WORKLOADS:
        for projection, n, bias in PROJECTIONS:
            inputs, dy = _make_inputs(t_und, t_gen, n, bias)

            @torch.inference_mode()
            def forward(inputs=inputs):
                return op(**inputs)

            # Phase A keeps the understanding expert frozen while retaining dX for all rows.
            training = inputs.copy()
            names = ("x", "gen_weight", "gen_bias")
            leaves = tuple(
                training[key].detach().requires_grad_()
                for key in names
                if training[key] is not None
            )
            training.update(
                zip((key for key in names if inputs[key] is not None), leaves, strict=True)
            )

            def forward_backward(training=training, leaves=leaves, dy=dy):
                return torch.autograd.grad(op(**training), leaves, dy)

            for mode, fn in (("forward", forward), ("forward_backward", forward_backward)):
                gpu, wall, peak = _measure(fn, warmup, iters)
                print(
                    f"{name},{workload},{projection},{t_und},{t_gen},{K},{n},{mode},"
                    f"{gpu:.3f},{wall:.3f},{peak:.1f}",
                    file=output,
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=("all", "strict", "native"), default="all")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.iters < 1:
        parser.error("--warmup and --iters must be positive")
    if torch.version.hip is not None or not torch.cuda.is_available():
        parser.error("benchmark requires NVIDIA CUDA")
    if torch.cuda.get_device_capability()[0] < 8:
        parser.error("benchmark requires CUDA SM80+")

    if args.implementation == "all":
        # Measure the native baseline before strict initialization can set process BLAS flags.
        env = os.environ.copy()
        for variable in (
            "RL_KERNEL_BAGEL_GEMM_BACKEND",
            "RL_KERNEL_DET_GEMM_BACKEND",
            "CUBLAS_WORKSPACE_CONFIG",
            "CUBLASLT_WORKSPACE_SIZE",
        ):
            env.pop(variable, None)
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--implementation",
                "native",
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.iters),
            ],
            env=env,
            check=True,
        )
    else:
        # In combined mode the native subprocess already wrote the header.
        print(
            "implementation,workload,projection,T_und,T_gen,K,N,mode,gpu_ms,wall_ms,peak_extra_mib",
            flush=True,
        )

    # Keep initialization logs and backend reports out of the CSV stream.
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        from rl_engine.backends.cuda.gemm.mot_routed_gemm import mot_routed_gemm_backend_id
        from rl_engine.ops.gemm import mot_routed_gemm
        from rl_engine.reference.gemm import NativeMotRoutedGemmOp

        if args.implementation == "native":
            op, name = NativeMotRoutedGemmOp(), "native_f_linear"
        else:
            op, name = mot_routed_gemm, mot_routed_gemm_backend_id()
        _benchmark(op, name, args.warmup, args.iters, output=output)


if __name__ == "__main__":
    main()
