# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Single-GPU Qwen-Image MLP controls and shared measurement helpers."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.operators.gemm.benchmark_tp_attn_out_bias_gemm import measure
from rl_engine.backends.cuda.model_specific.qwenimage.tp_mlp_gemm_gelu import (
    QwenImageTPMlpGemmGeluCudaOp,
)
from rl_engine.validation.common.bitwise import tensor_bytes_equal
from rl_engine.validation.fixtures.qwenimage_mlp import make_inputs
from rl_engine.validation.operators.qwenimage_mlp import mlp_calls, native_mlp


def pytorch_mlp_calls(x, parameters, grad, cuts):
    up_weight, up_bias, down_weight, down_bias = parameters

    def project():
        return tuple(
            F.linear(
                F.gelu(F.linear(x[start:stop], up_weight, up_bias), approximate="tanh"),
                down_weight,
                down_bias,
            )
            for start, stop in cuts
        )

    def forward_backward():
        ys = project()
        return ys, *torch.autograd.grad(
            ys, (x, *parameters), [grad[start:stop] for start, stop in cuts]
        )

    return torch.no_grad()(project), forward_backward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 129, 4096, 6032, 6889])
    parser.add_argument("--seed", type=int, default=386)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows) < 1 or args.warmup < 0 or args.samples < 1:
        parser.error("rows and samples must be positive, and warmup nonnegative")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    op = QwenImageTPMlpGemmGeluCudaOp()
    results = []
    for rows in args.rows:
        x, parameters, grad, keys = make_inputs(rows, args.seed)
        expected = native_mlp(x, *parameters, grad, keys)
        x = x.requires_grad_()
        parameters = tuple(p.requires_grad_() for p in parameters)
        f, fb = mlp_calls(op, x, parameters, grad, keys, [(0, rows)])
        actual = fb()
        assert all(
            tensor_bytes_equal(a, b) for a, b in zip((torch.cat(actual[0]), *actual[1:]), expected)
        )
        del actual, expected
        for backend, pair in (
            ("tp1", (f, fb)),
            ("pytorch", pytorch_mlp_calls(x, parameters, grad, [(0, rows)])),
        ):
            forward, total = [measure(call, args.warmup, args.samples) for call in pair]
            results.append(
                {"backend": backend, "rows": rows, "forward": forward, "forward_backward": total}
            )
            print(backend, rows, total["median_ms"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": args.seed,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "cpu_threads": torch.get_num_threads(),
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
