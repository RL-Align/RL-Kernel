# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hopper QSA packed block scoring, plus a tensor-core FP8 selection diagnostic."""

from __future__ import annotations

import argparse
import statistics

import torch

from rl_engine.kernels.ops.cuda.indexer import qsa_indexer_score_packed_cuda
from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda
from rl_engine.kernels.ops.pytorch.indexer import (
    qsa_indexer_score_packed,
    validate_qsa_packed_metadata,
)


def fixture(rows, blocks, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(rows, 4, 128, generator=gen, device="cuda") * 1.5).to(dtype)
    k = (torch.randn(blocks, 128, generator=gen, device="cuda") * 1.5).to(dtype)
    qcu = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kcu = qcu.new_tensor([0, blocks])
    return q, k, qcu, kcu, qcu.new_full((rows,), blocks)


def median_us(fn, iters):
    times = []
    for _ in range(iters):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    return statistics.median(times)


def measure(args, profile, iters):
    width = validate_qsa_packed_metadata(*args, profile=profile)
    kwargs = dict(profile=profile, validate=False, logits_width=width)

    def strict():
        return qsa_indexer_score_packed_cuda(*args, **kwargs)

    def golden():
        return qsa_indexer_score_packed(*args, **kwargs)

    strict()
    golden()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # Amortize host launch/event overhead for short decode calls.
    repeats = 8
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            strict()
    return median_us(graph.replay, iters) / repeats, median_us(golden, 3)


def diagnostic():
    args = fixture(64, 2048, torch.float8_e4m3fn, 22)
    q, k, _, _, ends = args
    strict = qsa_indexer_score_packed_cuda(*args, profile="fp8")
    one = torch.ones((), device="cuda")
    dots = (
        torch._scaled_mm(
            q.flatten(0, 1),
            k.T,
            scale_a=one,
            scale_b=one,
            out_dtype=torch.float32,
            use_fast_accum=False,
        )
        .view(len(q), 4, len(k))
        .relu()
    )
    approximate = ((dots[:, 0] + dots[:, 1]) + dots[:, 2]) + dots[:, 3]
    report_selection("SM90 _scaled_mm FP8", strict, approximate, ends)
    bf16 = qsa_indexer_score_packed_cuda(*fixture(64, 2048, torch.bfloat16, 22))
    report_selection("BF16 vs FP8 input quantization", bf16, strict, ends)


def selection_metrics(strict, approximate, ends):
    """Count rows with changed top-512 membership or order and measure visible error."""
    ends = ends.resolve_neg()
    starts = torch.zeros_like(ends)
    reference = stable_topk_per_row_cuda(strict, starts, ends, 512)
    ids = stable_topk_per_row_cuda(approximate, starts, ends, 512)
    ordered = (ids != reference).any(dim=1).sum().item()
    membership = (ids.sort().values != reference.sort().values).any(dim=1).sum().item()
    # The upstream prefill kernel leaves masked workspace cells unwritten.
    live = torch.arange(strict.shape[1], device=strict.device) < ends[:, None]
    diff = (strict[live] - approximate[live]).abs()
    error = diff.max().item() if diff.numel() else 0.0
    return membership, ordered, error


def report_selection(backend, strict, approximate, ends):
    membership, ordered, error = selection_metrics(strict, approximate, ends)
    print(
        f"{backend} seed=22 scale=1.5 candidates={strict.shape[1]} "
        f"top512_changed={membership}/{len(strict)} "
        f"top512_ordered_changed={ordered}/{len(strict)} max_abs_error={error:.8g}"
    )


def vllm_diagnostic(prefill):
    for profile, dtype in (("bf16", torch.bfloat16), ("fp8", torch.float8_e4m3fn)):
        args = fixture(64, 2048, dtype, 22)
        q, k, qcu, _, ends = args
        strict = qsa_indexer_score_packed_cuda(*args, profile=profile)
        cache = k.reshape(-1, 64, 1, 128)
        pages = torch.arange(len(cache), device=q.device, dtype=torch.int32)[None]
        other = prefill(
            q,
            cache,
            pages,
            qcu,
            ends,
            torch.empty_like(strict).flatten(),
            len(q),
            len(k),
            0,
            len(q),
        )
        report_selection(f"vLLM Triton prefill {profile}", strict, other, ends)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--vllm", action="store_true", help="also probe the installed vLLM prefill")
    args = parser.parse_args()
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("This benchmark and its _scaled_mm diagnostic require Hopper")
    print(f"{torch.cuda.get_device_name()} torch={torch.__version__} CUDA={torch.version.cuda}")
    print("profile rows blocks strict_graph_us pytorch_eager_us")
    for profile, dtype in (("bf16", torch.bfloat16), ("fp8", torch.float8_e4m3fn)):
        for rows in (1, 16, 128, 1024, 4096):
            for blocks in (64, 512, 2048, 8192):
                strict, eager = measure(fixture(rows, blocks, dtype, 22), profile, args.iters)
                print(f"{profile} {rows} {blocks} {strict:.2f} {eager:.2f}", flush=True)
    diagnostic()
    if args.vllm:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _prefill_logits

        vllm_diagnostic(_prefill_logits)


if __name__ == "__main__":
    main()
