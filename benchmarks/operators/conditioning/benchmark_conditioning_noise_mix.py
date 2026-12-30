# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare the public native and CUDA conditioning-noise-mix wrappers."""

from __future__ import annotations

import argparse
from functools import partial

import torch

from benchmarks.common import native_vs_cuda as harness
from rl_engine.backends.cuda.conditioning.conditioning_noise_mix import ConditioningNoiseMixCudaOp
from rl_engine.reference.conditioning.conditioning_noise_mix import NativeConditioningNoiseMixOp

DEFAULT_SHAPES = ("3x257", "1x32x400", "1x24x1x48x80", "1x24x17x48x80")
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _make_workload(op, sample, timestep, noise, grad_y, mode):
    """Prepare leaves/graphs outside timing; discard outputs and avoid .grad accumulation."""
    if mode == "forward":

        @torch.no_grad()
        def forward():
            op(sample, timestep, noise)

        return forward

    leaves = (sample.detach().requires_grad_(True), noise.detach().requires_grad_(True))
    if mode == "backward":
        y = op(leaves[0], timestep, leaves[1])

        def backward():
            torch.autograd.grad(y, leaves, grad_outputs=grad_y, retain_graph=True)

        return backward
    if mode == "forward_backward":

        def forward_backward():
            torch.autograd.grad(op(leaves[0], timestep, leaves[1]), leaves, grad_outputs=grad_y)

        return forward_backward
    raise ValueError(f"unknown mode: {mode}")


def _check_accuracy(native, candidate, sample, timestep, noise, grad_y):
    def evaluate(op):
        leaves = (sample.detach().requires_grad_(True), noise.detach().requires_grad_(True))
        y = op(leaves[0], timestep, leaves[1])
        gradients = torch.autograd.grad(y, leaves, grad_outputs=grad_y)
        with torch.no_grad():
            inference = op(sample, timestep, noise)
        return (y.detach(), *gradients, inference)

    expected, actual = evaluate(native), evaluate(candidate)
    labels = ("output", "d_sample", "d_noise", "inference_output")
    return harness.compare_bitwise(labels, expected, actual)


def build_arg_parser() -> argparse.ArgumentParser:
    return harness.add_arguments(
        argparse.ArgumentParser(description=__doc__),
        dtypes=DTYPES,
        default_dtypes=["fp16", "bf16", "fp32"],
        shape=partial(harness.parse_shape, expected="dimensions, e.g. 1x24x17x48x80"),
        default_shapes=DEFAULT_SHAPES,
        warmup=10,
        repeat=50,
        name="conditioning-noise-mix",
    )


def _make_case(native, candidate, dtype_name, shape, generator):
    device, dtype = generator.device, DTYPES[dtype_name]
    sample, noise, grad_y = [
        torch.randn(shape, device=device, generator=generator, dtype=dtype) for _ in range(3)
    ]
    timestep = torch.full((shape[0],), 0.37, device=device, dtype=dtype)
    inputs = (sample, timestep, noise, grad_y)
    accuracy = _check_accuracy(native, candidate, *inputs)
    return accuracy, sample.numel(), lambda op, mode: _make_workload(op, *inputs, mode), {}


def run_benchmark(args):
    return harness.run(
        args,
        module="benchmarks.operators.conditioning.benchmark_conditioning_noise_mix",
        make_ops=lambda: (NativeConditioningNoiseMixOp(), ConditioningNoiseMixCudaOp()),
        native_method="_mix",
        kernels=(
            "rl_engine._C.conditioning_noise_mix_forward+"
            "rl_engine._C.conditioning_noise_mix_backward"
        ),
        methodology={
            "cast_policy": "input dtype after subtraction, each product, and final addition",
            "compute_dtype": "fp32",
            "layout": "contiguous",
            "reduction_order": "none; independent elements",
            "split_policy": "none",
            "timestep": 0.37,
        },
        make_case=_make_case,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    report = run_benchmark(args)
    text = harness.markdown(
        report,
        title="Conditioning noise mix benchmark",
        shape_header="Shape",
        inputs="; per-sample timestep 0.37 rounded to the input dtype. Outputs and both input "
        "gradients pass bitwise checks against eager PyTorch before timing.",
        timing="Public wrappers are timed, including allocation and autograd dispatch. "
        "Forward uses no_grad; backward reuses a prebuilt retained graph; "
        "forward+backward builds a fresh graph. Both input gradients are computed.",
        extra_note="",
        contents="backend paths, arithmetic policy",
    )
    harness.write_report(args, report, text)


if __name__ == "__main__":
    main()
