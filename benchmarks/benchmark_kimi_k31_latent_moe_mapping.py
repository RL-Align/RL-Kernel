# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Synchronized forward and optional gather backward measurements on Hopper SM90."""

from __future__ import annotations

import argparse
import json
import platform
import socket
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
import triton
from torch import Tensor

from rl_engine.contracts.operators.latent_moe import (
    DENSE_INTERMEDIATE_SIZE,
    HIDDEN_SIZE,
    LATENT_SIZE,
    NUM_EXPERTS,
    SHARED_INTERMEDIATE_SIZE,
    TOP_K,
)
from rl_engine.ops.moe.latent_expert_mapping import (
    K31ExpertDispatchMap,
    build_k31_expert_dispatch_map,
    k31_dense_mlp,
    k31_latent_down_proj,
    k31_latent_moe_provenance,
    k31_latent_norm_up_proj,
    k31_shared_experts_mlp,
)
from rl_engine.reference.moe.latent_expert_mapping import reference_rmsnorm, reference_situ_glu

Case = Callable[[], object]
TOKENS = (1, 8, 64, 512, 2048, 4096)
SEED = 92421


def _native_mlp(x: Tensor, gate: Tensor, up: Tensor, down: Tensor) -> Tensor:
    packed = torch.cat((F.linear(x, gate), F.linear(x, up)), dim=-1)
    hidden = reference_situ_glu(packed, dtype=torch.float32).bfloat16()
    return F.linear(hidden, down)


def _native_norm_up(comb: Tensor, gamma: Tensor, weight: Tensor) -> Tensor:
    normed = reference_rmsnorm(comb, gamma, hf=True).bfloat16()
    return F.linear(normed, weight)


def _native_dispatch(ids: Tensor, weights: Tensor) -> K31ExpertDispatchMap:
    """Stable PyTorch sort over row-major slots with implicit contiguous token IDs."""
    ids_flat = ids.flatten()
    experts, output_slot = ids_flat.sort(stable=True)
    tokens = output_slot // TOP_K
    local_experts = experts.int()
    counts = torch.bincount(experts, minlength=NUM_EXPERTS)
    offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    return K31ExpertDispatchMap(
        expert_offsets=offsets,
        local_expert_ids=local_experts,
        global_expert_ids=local_experts,
        token_indices=tokens.int(),
        global_token_ids=tokens,
        slot_indices=(output_slot % TOP_K).int(),
        route_weights=weights.flatten()[output_slot],
        global_slot_keys=output_slot,
        output_slot=output_slot.int(),
        num_tokens=ids.shape[0],
    )


def _measure(fn: Case, warmup: int, samples: int) -> dict[str, float | list[float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    gpu_ms, wall_ms = [], []
    peak_bytes = 0
    for _ in range(samples):
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        wall_start = perf_counter()
        start.record()
        output = fn()
        stop.record()
        stop.synchronize()
        wall_ms.append((perf_counter() - wall_start) * 1000)
        gpu_ms.append(start.elapsed_time(stop))
        peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated() - baseline)
        del output
    return {
        "gpu_ms_median": median(gpu_ms),
        "wall_ms_median": median(wall_ms),
        "incremental_peak_mib": peak_bytes / (1 << 20),
        "gpu_ms_samples": gpu_ms,
        "wall_ms_samples": wall_ms,
    }


def _cases(name: str, sizes: list[int], gen: torch.Generator) -> Iterator[tuple[int, Case, Case]]:
    def matrix(out_features: int, in_features: int) -> Tensor:
        return torch.randn(
            out_features, in_features, device="cuda", dtype=torch.bfloat16, generator=gen
        ).mul_(in_features**-0.5)

    if name == "down":
        w = matrix(LATENT_SIZE, HIDDEN_SIZE)
        for tokens in sizes:
            x = matrix(tokens, HIDDEN_SIZE)
            yield tokens, partial(k31_latent_down_proj, x, w), partial(F.linear, x, w)
    elif name == "norm_up":
        w = matrix(HIDDEN_SIZE, LATENT_SIZE)
        gamma = torch.ones(LATENT_SIZE, device="cuda", dtype=torch.bfloat16)
        for tokens in sizes:
            comb = matrix(tokens, LATENT_SIZE)
            yield (
                tokens,
                partial(k31_latent_norm_up_proj, comb, gamma, w),
                partial(_native_norm_up, comb, gamma, w),
            )
    elif name == "dispatch":
        for tokens in sizes:
            scores = torch.rand(tokens, NUM_EXPERTS, device="cuda", generator=gen)
            weights, ids = scores.topk(TOP_K)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            yield (
                tokens,
                partial(build_k31_expert_dispatch_map, ids, weights),
                partial(_native_dispatch, ids, weights),
            )
    else:
        is_dense = name == "dense"
        intermediate = DENSE_INTERMEDIATE_SIZE if is_dense else SHARED_INTERMEDIATE_SIZE
        gate, up = matrix(intermediate, HIDDEN_SIZE), matrix(intermediate, HIDDEN_SIZE)
        down = matrix(HIDDEN_SIZE, intermediate)
        mlp = k31_dense_mlp if is_dense else k31_shared_experts_mlp
        for tokens in sizes:
            x = matrix(tokens, HIDDEN_SIZE)
            yield tokens, partial(mlp, x, gate, up, down), partial(_native_mlp, x, gate, up, down)


@torch.inference_mode(False)
def _gather_backward(tokens: int, warmup: int, samples: int) -> dict[str, object]:
    """Measure the public VJP and its previous materialized FP32 implementation."""
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    ids = torch.arange(TOP_K, device="cuda").flip(0).repeat(tokens, 1)
    plan = build_k31_expert_dispatch_map(ids, torch.ones_like(ids, dtype=torch.float32))
    x = torch.zeros((tokens, LATENT_SIZE), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    rows = plan.gather_latent(x)
    dy = torch.randn(rows.shape, dtype=x.dtype, device=x.device, generator=gen)

    def strict() -> Tensor:
        return torch.autograd.grad(rows, x, dy, retain_graph=True)[0]

    def materialized() -> Tensor:
        slot_grads = dy.new_zeros(dy.shape, dtype=torch.float32)
        slot_grads.index_copy_(0, plan.output_slot.long(), dy.float())
        grid = slot_grads.view(tokens, TOP_K, LATENT_SIZE)
        acc = grid[:, 0]
        for slot in range(1, TOP_K):
            acc = acc + grid[:, slot]
        return acc.bfloat16()

    if not torch.equal(strict().view(torch.int16), materialized().view(torch.int16)):
        raise RuntimeError("gather backward differs from the ascending FP32 slot fold")
    return {
        "tokens": tokens,
        "bitwise_equal": True,
        "strict": _measure(strict, warmup, samples),
        "materialized_fp32": _measure(materialized, warmup, samples),
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=list(TOKENS))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument(
        "--gather-backward-tokens",
        type=int,
        default=0,
        help="also measure the EP=1 gather VJP and FP32 scatter baseline at this token count",
    )
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.gather_backward_tokens < 0:
        parser.error("gather backward token count cannot be negative")
    if min(*args.tokens, args.warmup, args.samples) <= 0:
        parser.error("token counts, warmups, and samples must be positive")
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        parser.error("benchmark requires NVIDIA Hopper SM90")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    cases: list[dict[str, object]] = []
    result = {
        "platform": {
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": torch.cuda.get_device_capability(),
            "node": socket.gethostname(),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "triton": triton.__version__,
        },
        "method": {
            "seed": SEED,
            "warmup": args.warmup,
            "samples": args.samples,
            "memory": "incremental torch.cuda.max_memory_allocated above resident inputs",
            "scope": "single-stream synchronized eager BF16 forward",
            "activation": "FP32 SiTU to BF16, fused CUDA strict vs eager PyTorch native",
        },
        "strict_provenance": k31_latent_moe_provenance(),
        "cases": cases,
    }
    for name in ("down", "norm_up", "shared", "dispatch", "dense"):
        for tokens, strict, native in _cases(name, args.tokens, gen):
            if name == "dispatch":
                strict_map, native_map = strict(), native()
                for key, value in vars(strict_map).items():
                    other = getattr(native_map, key)
                    if isinstance(value, Tensor):
                        torch.testing.assert_close(value, other, atol=0, rtol=0)
                    elif value != other:
                        raise RuntimeError(f"strict and native dispatch differ at {key}")
                del strict_map, native_map
            strict_stats = _measure(strict, args.warmup, args.samples)
            native_stats = _measure(native, args.warmup, args.samples)
            case: dict[str, object] = {
                "op": name,
                "tokens": tokens,
                "strict": strict_stats,
                "native": native_stats,
            }
            cases.append(case)
            print(
                f"{name:8} T={tokens:4} "
                f"strict {strict_stats['gpu_ms_median']:8.3f} ms "
                f"/ {strict_stats['incremental_peak_mib']:8.3f} MiB, "
                f"native {native_stats['gpu_ms_median']:8.3f} ms "
                f"/ {native_stats['incremental_peak_mib']:8.3f} MiB",
                flush=True,
            )
    if args.gather_backward_tokens:
        result["gather_backward"] = _gather_backward(
            args.gather_backward_tokens, args.warmup, args.samples
        )
        print("gather backward", result["gather_backward"], flush=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
