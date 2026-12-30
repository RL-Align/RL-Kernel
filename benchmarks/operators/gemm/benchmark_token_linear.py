# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare strict token projections with PyTorch/cuBLAS on Cosmos3-Edge or LingBot-VLA 2.0."""

import argparse
import time
from functools import partial
from statistics import median

import torch
import torch.nn.functional as F
import triton

from rl_engine.backends.cuda.gemm.token_linear import token_linear

# (projection, input width, output width, bias)
SHAPES = (
    ("proj_in", 192, 2048, True),
    ("qkv", 2048, 4096, False),
    ("k_or_v", 2048, 1024, False),
    ("out", 2048, 2048, False),
    ("ffn_up", 2048, 9216, False),
    ("ffn_down", 9216, 2048, False),
    ("proj_out", 2048, 192, True),
)

LINGBOT_SHAPES = (
    ("vision_patch", 1536, 1024, True),
    ("vision_qkv", 1024, 3072, True),
    ("vision_out", 1024, 1024, True),
    ("vision_up", 1024, 4096, True),
    ("vision_down", 4096, 1024, True),
    ("merger_in", 4096, 4096, True),
    ("merger_out", 4096, 2560, True),
    ("prefix_q", 2560, 4096, False),
    ("prefix_kv", 2560, 1024, False),
    ("prefix_up", 2560, 9728, False),
    ("prefix_down", 9728, 2560, False),
    ("prefix_out", 4096, 2560, False),
    ("expert_q", 768, 4096, True),
    ("expert_kv", 768, 1024, True),
    ("scale_or_shift", 768, 768, True),
    ("expert_out", 4096, 768, False),
    ("shared_up", 768, 704, False),
    ("shared_down", 704, 768, False),
    ("state_or_action_in", 55, 768, True),
    ("action_out", 768, 55, True),
    ("action_time_in", 1536, 768, True),
    ("depth_queries", 5120, 2560, True),
    ("value_1", 2615, 512, True),
    ("value_2", 512, 128, True),
    ("value_3", 128, 1, True),
)

PROFILES = {
    "cosmos3": (SHAPES, (256, 390, 2730)),
    "lingbot-vla2": (
        LINGBOT_SHAPES,
        tuple(rows * samples for rows in (1, 51, 286, 768) for samples in (1, 4, 16)),
    ),
}


def _measure(op, inputs, dy):
    def step():
        y = op(*inputs)
        if dy is not None:
            torch.autograd.grad(y, inputs, dy)
        torch.cuda.synchronize()

    def peak():
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        step()
        return (torch.cuda.max_memory_allocated() - before) / 2**20

    # After clearing, the first step also allocates what cuBLAS keeps as its workspace.
    torch._C._cuda_clearCublasWorkspaces()
    with_workspace = peak()
    for _ in range(5):
        step()
    elapsed = []
    for _ in range(20):
        start = time.perf_counter()
        step()
        elapsed.append((time.perf_counter() - start) * 1e3)
    return median(elapsed), peak(), with_workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="cosmos3")
    parser.add_argument("--quack", action="store_true", help="also measure Quack on SM90/SM100")
    args = parser.parse_args()
    torch.manual_seed(1476)
    ops = {"cublas": F.linear, "triton": token_linear}
    if args.profile == "lingbot-vla2":
        ops["triton_fixed"] = partial(token_linear, fixed_tile=True)
    if args.quack:
        ops["quack"] = partial(token_linear, backend="quack")
    tf32 = f"tf32={torch.backends.cuda.matmul.allow_tf32}"
    name = torch.cuda.get_device_name()
    print(name, torch.__version__, torch.version.cuda, triton.__version__, tf32)
    print("projection,M,K,N,mode,backend,median_ms,over_cublas,peak_MiB,with_workspace_MiB")
    shapes, row_counts = PROFILES[args.profile]
    for label, k, n, bias in shapes:
        for m in row_counts:
            for backward in (False, True):
                opts = dict(device="cuda", dtype=torch.bfloat16, requires_grad=backward)
                inputs = [torch.randn(m, k, **opts), torch.randn(n, k, **opts)]
                if bias:
                    inputs.append(torch.randn(n, **opts))
                dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) if backward else None
                timings = {name: [] for name in ops}
                for order in (ops, reversed(ops), ops):
                    for name in order:
                        timings[name].append(_measure(ops[name], inputs, dy))
                baseline = median(t for t, _, _ in timings["cublas"])
                mode = "fwd+bwd" if backward else "fwd"
                for name, runs in timings.items():
                    ms = median(t for t, _, _ in runs)
                    peak = max(p for _, p, _ in runs)
                    with_workspace = max(w for _, _, w in runs)
                    print(
                        f"{label},{m},{k},{n},{mode},{name},{ms:.6f},{ms/baseline:.3f},"
                        f"{peak:.2f},{with_workspace:.2f}"
                    )


if __name__ == "__main__":
    main()
