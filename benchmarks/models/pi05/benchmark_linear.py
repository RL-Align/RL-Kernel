# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run with the RLinf 926e01daf04e batch_invariant module on PYTHONPATH."""
import json
from statistics import median

import torch
import torch.nn.functional as F
from batch_invariant import batch_invariant_linear

from rl_engine.models.pi05.linear import project

# Input width, output width, bias. Include fused and split QKV projections.
SHAPES = [
    (1152, 1152, True),
    (1152, 3456, True),
    (1152, 4304, True),
    (4304, 1152, True),
    (1152, 2048, True),
    (2048, 2048, False),
    (2048, 256, False),
    (2048, 2560, False),
    (2048, 16384, False),
    (16384, 2048, False),
    (1024, 2048, False),
    (1024, 256, False),
    (1024, 2560, False),
    (2048, 1024, False),
    (1024, 4096, False),
    (4096, 1024, False),
]


def benchmark(m, k, n, bias, backward):
    def draw(*s):
        return torch.randn(*s, device="cuda", dtype=torch.bfloat16, requires_grad=backward)

    x, w = draw(m, k), draw(n, k)
    args = (x, w, draw(n)) if bias else (x, w)
    dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

    def step(fn):
        out = fn(*args)
        if backward:
            torch.autograd.grad(out, args, dy)

    ops = {"fixed": project, "cublas": F.linear, "rlinf": batch_invariant_linear}
    times = {name: [] for name in ops}
    peaks = dict.fromkeys(ops, 0)
    names = list(ops)
    for _ in range(3):
        for name in names:
            fn = ops[name]
            for _ in range(5):
                step(fn)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            events = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(20)
            ]
            for start, end in events:
                start.record()
                step(fn)
                end.record()
            torch.cuda.synchronize()
            peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated() - base)
            times[name].extend(a.elapsed_time(b) for a, b in events)
        names = names[1:] + names[:1]
    return dict(
        shape=[m, k, n],
        bias=bias,
        backward=backward,
        median_ms={k: median(v) for k, v in times.items()},
        peak_extra=peaks,
    )


if __name__ == "__main__":
    torch.manual_seed(153805)
    torch.autograd.set_multithreading_enabled(False)
    for args in SHAPES:
        for m in (10, 256, 968):
            for backward in (False, True):
                print(json.dumps(benchmark(m, *args, backward)), flush=True)
