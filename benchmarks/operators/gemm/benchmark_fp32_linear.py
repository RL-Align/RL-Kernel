# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Time and peak memory of ``fp32_linear`` against ``F.linear`` on the pi0.5 layers (RFC #1538).

The baselines are ``F.linear`` with TF32 allowed and not allowed. Each time is the median of
three alternating rounds of 5 warm-up and 20 timed calls, and each ratio is one of medians.
Backward runs on the calling thread: waking the autograd worker can take longer than the layer.
"""

from statistics import median

import torch
import torch.nn.functional as F
import triton

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear

# (layer, rows of a sample, input width, output width)
LAYERS = (
    ("time_mlp", 1, 1024, 1024),
    ("modulation", 1, 1024, 3072),
    ("action_in_proj", 10, 32, 1024),
    ("action_out_proj", 10, 1024, 32),
)
# name -> (operator, float32 matmul precision)
OPS = {
    "native_tf32": (F.linear, "high"),
    "native_ieee": (F.linear, "highest"),
    "strict": (fp32_linear, "highest"),
}


def _measure(name, inputs, dy):
    """Median time of a call in us and peak memory above the inputs in MiB."""
    op, precision = OPS[name]
    torch.set_float32_matmul_precision(precision)

    def step():
        y = op(*inputs)
        if dy is not None:
            torch.autograd.grad(y, inputs, dy)

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(21)]
    events[0].record()
    for event in events[1:]:
        step()
        event.record()
    events[-1].synchronize()
    elapsed = median(a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True))
    return elapsed * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**20


def main():
    torch.manual_seed(1538)
    torch.autograd.set_multithreading_enabled(False)
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, triton.__version__)
    print("layer,samples,rows,mode,op,median_us,over_tf32,over_ieee,peak_MiB,peak_over_ieee")
    for layer, rows, k, n in LAYERS:
        for samples in (1, 8, 64, 128):
            m = samples * rows
            for backward in (False, True):
                shapes = ((m, k), (n, k), (n,))
                inputs = [torch.randn(s, device="cuda", requires_grad=backward) for s in shapes]
                dy = torch.randn(m, n, device="cuda") if backward else None
                runs = {name: [] for name in OPS}
                for order in (OPS, reversed(OPS), OPS):
                    for name in order:
                        runs[name].append(_measure(name, inputs, dy))
                time = {name: median(t for t, _ in r) for name, r in runs.items()}
                peak = {name: max(p for _, p in r) for name, r in runs.items()}
                mode = "fwd+bwd" if backward else "fwd"
                for name in OPS:
                    print(
                        f"{layer},{samples},{m},{mode},{name},{time[name]:.1f},"
                        f"{time[name] / time['native_tf32']:.2f},"
                        f"{time[name] / time['native_ieee']:.2f},"
                        f"{peak[name]:.2f},{peak[name] / peak['native_ieee']:.2f}"
                    )


if __name__ == "__main__":
    main()
