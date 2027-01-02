# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare BF16 two-round SwiGLU and the complete Qwen-Image 2.1 FFN with eager PyTorch."""

import argparse
import sys
from functools import partial
from itertools import chain, product
from statistics import median

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.activation.swiglu_two_roundings import swiglu_two_roundings
from rl_engine.models.qwen_image21.swiglu_ffn import HIDDEN, INTERMEDIATE, swiglu_ffn


def _native(gate, up):
    return F.silu(gate) * up


def _native_ffn(x, gate, proj, out):
    return F.linear(_native(F.linear(x, gate), F.linear(x, proj)), out)


def _run(name, rows, backward, ops):
    from benchmarks.operators.gemm.token_linear_benchmark import _measure

    def draw(m, n, scale=1.0):
        return (torch.randn(m, n, device="cuda") * scale).bfloat16()

    if name == "activation":
        inputs = [draw(rows, INTERMEDIATE), draw(rows, INTERMEDIATE)]
    else:
        inputs = [
            draw(rows, HIDDEN),
            draw(INTERMEDIATE, HIDDEN, HIDDEN**-0.5),
            draw(INTERMEDIATE, HIDDEN, HIDDEN**-0.5),
            draw(HIDDEN, INTERMEDIATE, INTERMEDIATE**-0.5),
        ]
    for t in inputs:
        t.requires_grad_(backward)
    dy = torch.randn_like(inputs[0]) if backward else None
    timings = {key: [] for key in ops}
    for key in chain(ops, reversed(ops), ops):
        ms, peak = _measure(ops[key], inputs, dy)
        # _measure frees outputs and gradients after each call. Inputs and dy remain live.
        extra = peak - torch.cuda.memory_allocated() / 2**20
        timings[key].append((ms, peak, extra))
    baseline = median(t for t, _, _ in timings["native"])
    mode = "fwd+bwd" if backward else "fwd"
    for key, runs in timings.items():
        ms = median(t for t, _, _ in runs)
        peak = max(p for _, p, _ in runs)
        extra = max(e for _, _, e in runs)
        print(
            f"{name},{rows},{mode},{key},{ms:.6f},{baseline / ms:.3f},"
            f"{1000 * rows / ms:.0f},{peak:.2f},{extra:.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quack", action="store_true", help="also time Quack FFN on SM90/SM100")
    args = parser.parse_args()

    if args.quack:
        if not torch.cuda.is_available() or torch.version.hip is not None:
            parser.error("--quack requires NVIDIA CUDA")
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
            parser.error("--quack requires SM90 or SM100")

    import triton
    from torch.utils.collect_env import get_nvidia_driver_version, run

    torch.manual_seed(1475)
    activation = {"native": _native, "triton": partial(swiglu_two_roundings, width=INTERMEDIATE)}
    ffn = {"native": _native_ffn, "triton": swiglu_ffn}
    if args.quack:
        ffn["quack"] = partial(swiglu_ffn, backend="quack")
    print(
        f"1 x {torch.cuda.get_device_name()}, driver={get_nvidia_driver_version(run)}, "
        f"torch={torch.__version__}, cuda={torch.version.cuda}, triton={triton.__version__}",
        file=sys.stderr,
    )
    print("op,rows,mode,backend,median_ms,speedup_vs_native,rows_per_s,peak_MiB,extra_peak_MiB")
    for rows, backward in product((1024, 4096), (False, True)):
        _run("activation", rows, backward, activation)
        _run("ffn", rows, backward, ffn)


if __name__ == "__main__":
    main()
