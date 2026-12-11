# SPDX-License-Identifier: Apache-2.0
"""Single-sequence experimental QW4-18 latency/memory; no baseline speedup claim."""

import json
import time

import torch
import triton

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn


def measure(tokens, interval):
    torch.manual_seed(18)
    c = GDNContract(16, 32, 128, 128, 128**-0.5)
    shapes = [(tokens, 8192), (tokens, 32), (tokens, 32), (32,), (32,), (1, 32, 128, 128)]
    args = [
        (torch.randn(s, device="cuda", dtype=torch.float32) * 0.1)
        .to(torch.float32 if i in (3, 4) else torch.bfloat16)
        .requires_grad_()
        for i, s in enumerate(shapes)
    ]
    slots = torch.tensor([0], device="cuda")
    bounds = torch.tensor([0, tokens])
    dy = torch.ones((tokens, 32, 128), device="cuda", dtype=torch.bfloat16)
    ds = torch.ones_like(args[-1])

    def forward():
        return qwen4_gdn(
            *args, slots, bounds, contract=c, gradient_policy=POLICY, checkpoint_interval=interval
        )

    for _ in range(3):
        out = forward()
        torch.autograd.grad(out, args, (dy, ds))
    del out
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    forward_ms, backward_ms, wall_ms = [], [], []
    for _ in range(10):
        start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        wall = time.perf_counter()
        start.record()
        out = forward()
        middle.record()
        grads = torch.autograd.grad(out, args, (dy, ds))
        end.record()
        torch.cuda.synchronize()
        wall_ms.append((time.perf_counter() - wall) * 1000)
        forward_ms.append(start.elapsed_time(middle))
        backward_ms.append(middle.elapsed_time(end))
        del out, grads
    return dict(
        tokens=tokens,
        checkpoint_interval=interval,
        forward_ms=sum(forward_ms) / 10,
        backward_ms=sum(backward_ms) / 10,
        wall_ms=sum(wall_ms) / 10,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        incremental_peak_mib=(torch.cuda.max_memory_allocated() - baseline) / 2**20,
    )


if __name__ == "__main__":
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise SystemExit("NVIDIA CUDA required")
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                triton=triton.__version__,
                gpu=torch.cuda.get_device_name(),
                policy=POLICY,
            )
        ),
        flush=True,
    )
    for tokens in (128, 512, 2048):
        for interval in (8, 32):
            print(json.dumps(measure(tokens, interval)), flush=True)
