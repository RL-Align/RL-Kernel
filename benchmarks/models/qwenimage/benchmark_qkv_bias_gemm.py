# SPDX-License-Identifier: Apache-2.0
"""Single-stream forward and training-step CUDA event timings."""

import argparse
import json
import statistics

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.model_specific.qwenimage.qkv_bias_gemm import (
    QwenImageQKVBiasGemmCudaOp,
)
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[128, 4096, 6032, 6889])
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    if args.iters < 1 or min(args.rows) < 1:
        parser.error("rows and iters must be positive")
    torch.manual_seed(386)
    torch.backends.cuda.matmul.allow_tf32 = False
    op = QwenImageQKVBiasGemmCudaOp()

    def rand(*shape):
        return (
            torch.randn(*shape, device="cuda", dtype=getattr(torch, args.dtype)) * 0.02
        ).requires_grad_()

    w, b = rand(9216, 3072), rand(9216)

    def measure(m):
        x = rand(m, 3072)
        g = rand(m, 9216).detach()
        keys = torch.stack(
            [torch.zeros(m, device="cuda", dtype=torch.long), torch.arange(m, device="cuda")], 1
        )

        def step(strict, training):
            x.grad = w.grad = b.grad = None
            with torch.set_grad_enabled(training):
                if strict and training:
                    with canonical_backward_session() as session:
                        op(x, w, b, logical_keys=keys, parameter_id="image.qkv").backward(g)
                    session.validate_complete()
                elif strict:
                    op(x, w, b)
                else:
                    y = F.linear(x, w, b)
                    if training:
                        y.backward(g)

        for training in (False, True):
            for strict in (False, True):
                for _ in range(5):
                    step(strict, training)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                samples = []
                for _ in range(args.iters):
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record()
                    step(strict, training)
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end))
                print(
                    json.dumps(
                        dict(
                            rows=m,
                            dtype=args.dtype,
                            training=training,
                            backend="ws1" if strict else "F.linear",
                            median_ms=statistics.median(samples),
                            peak_bytes=torch.cuda.max_memory_allocated(),
                            samples_ms=samples,
                            gpu=torch.cuda.get_device_name(),
                            torch=torch.__version__,
                            cuda=torch.version.cuda,
                        )
                    )
                )

    for m in args.rows:
        measure(m)


if __name__ == "__main__":
    main()
