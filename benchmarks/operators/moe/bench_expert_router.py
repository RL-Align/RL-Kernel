# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Single-GPU router comparison, RFC #1539 sections 3 and 6."""

import hashlib
import json
import statistics
import subprocess

import torch
import triton

from rl_engine.ops.moe.expert_router import expert_router
from rl_engine.reference.moe.expert_router import rlinf_router


def _measure(call):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    times = []
    for _ in range(20):
        start.record()
        call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    return times, torch.cuda.max_memory_allocated() - baseline


def _compare(x, w, bias, grad, training):
    x = x.detach().requires_grad_(training)

    def run(strict):
        if strict:
            weights = expert_router(x, w, bias).weights
        else:
            weights = rlinf_router(x, w, bias)[2].bfloat16()
        if training:
            torch.autograd.grad(weights, x, grad)

    times = {False: [], True: []}
    peaks = {False: 0, True: 0}
    for order in ((False, True), (True, False), (False, True)):
        for strict in order:
            samples, peak = _measure(lambda strict=strict: run(strict))
            times[strict].extend(samples)
            peaks[strict] = max(peaks[strict], peak)
    native, strict = (statistics.median(times[k]) for k in (False, True))
    return dict(
        native_us=native,
        strict_us=strict,
        ratio=strict / native,
        native_peak_bytes=peaks[False],
        strict_peak_bytes=peaks[True],
    )


def main():
    torch.backends.cuda.matmul.allow_tf32 = True  # RLinf policy. Strict GEMMs ignore it.
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    report = dict(
        gpu=torch.cuda.get_device_name(),
        sm=torch.cuda.get_device_capability(),
        driver=driver,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        topology="1 GPU, TP=EP=1",
        native_tf32=True,
        backend="differentiable (router only)",
        seed=1539,
        chunks={},
    )
    rng = torch.Generator().manual_seed(1539)
    x = torch.randn(16 * 51, 768, generator=rng).bfloat16().cuda()
    w = (torch.randn(32, 768, generator=rng) * 768**-0.5).bfloat16().cuda()
    bias = x.new_zeros(32)
    grad = (torch.randn(16 * 51, 4, generator=rng) * 96).bfloat16().cuda()
    report["input_sha256"] = hashlib.sha256(
        b"".join(t.cpu().view(torch.uint8).numpy().tobytes() for t in (x, w, bias, grad))
    ).hexdigest()
    for size in (1, 4, 16):
        args = x[: size * 51], w, bias, grad[: size * 51]
        report["chunks"][size] = dict(
            forward=_compare(*args, False), forward_backward=_compare(*args, True)
        )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
