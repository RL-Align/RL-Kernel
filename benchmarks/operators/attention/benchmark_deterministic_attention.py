# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark for CUDA deterministic standard-softmax attention (issue #147).

Reports latency and peak memory for Qwen3-8B representative shapes,
including the cost of full scores/P materialization. ``--dtype fp32`` instead compares the
operator with a mask for each query to eager PyTorch at the LingBot-VLA 2.0 action shape.
"""

import argparse
import statistics
import time

import torch


def benchmark_attention(
    B: int, Hq: int, Hkv: int, Sq: int, Skv: int, D: int, dtype, warmup: int = 5, iters: int = 20
):
    from rl_engine.backends.cuda.attention.deterministic_attn import DeterministicAttentionOp

    op = DeterministicAttentionOp()
    device = "cuda"

    q = torch.randn(B, Hq, Sq, D, device=device, dtype=dtype)
    k = torch.randn(B, Hkv, Skv, D, device=device, dtype=dtype)
    v = torch.randn(B, Hkv, Skv, D, device=device, dtype=dtype)

    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for _ in range(warmup):
            op.forward(q, k, v, causal=True)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(iters):
            op.forward(q, k, v, causal=True)
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters

    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    scores_mem_mb = (B * Hq * Sq * Skv * 4) / (1024 * 1024)

    return {
        "latency_ms": elapsed * 1000,
        "peak_memory_mb": peak_mem_mb,
        "scores_materialization_mb": scores_mem_mb,
    }


QWEN3_8B_SHAPES = [
    {"B": 1, "Hq": 32, "Hkv": 8, "Sq": 1, "Skv": 128, "D": 128, "label": "decode-128"},
    {"B": 1, "Hq": 32, "Hkv": 8, "Sq": 1, "Skv": 1024, "D": 128, "label": "decode-1k"},
    {"B": 1, "Hq": 32, "Hkv": 8, "Sq": 128, "Skv": 128, "D": 128, "label": "prefill-128"},
    {"B": 1, "Hq": 32, "Hkv": 8, "Sq": 512, "Skv": 512, "D": 128, "label": "prefill-512"},
    {"B": 1, "Hq": 32, "Hkv": 8, "Sq": 1024, "Skv": 1024, "D": 128, "label": "prefill-1k"},
    {"B": 4, "Hq": 32, "Hkv": 8, "Sq": 128, "Skv": 128, "D": 128, "label": "batch4-prefill-128"},
    {"B": 8, "Hq": 32, "Hkv": 8, "Sq": 64, "Skv": 64, "D": 128, "label": "batch8-prefill-64"},
]


ACTION_SHAPE = {"Hq": 32, "Hkv": 8, "Sq": 51, "Skv": 337, "D": 128}
ROUNDS = 3


def _eager_attention(q, k, v, mask):
    groups = q.shape[1] // k.shape[1]
    k, v = (x.repeat_interleave(groups, dim=1) for x in (k, v))
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * q.shape[-1] ** -0.5
    probs = scores.masked_fill(~mask[:, None], torch.finfo(q.dtype).min).softmax(dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", probs, v)


def _time_calls(attend, inputs, grad_out, warmup, iters):
    """Return the time of each timed call in ms and the peak memory in MB."""
    # The matmuls of the eager arm leave cuBLAS workspaces; do not count them for the next arm.
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(warmup + iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = attend(*inputs)
        if grad_out is not None:
            torch.autograd.grad(out, inputs, grad_out)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        del out
    return times[warmup:], torch.cuda.max_memory_allocated() / (1024 * 1024)


def benchmark_query_mask(B: int, backward: bool, warmup: int, iters: int):
    """Return (median ms, peak MB) of the operator and of eager PyTorch over alternating rounds."""
    from rl_engine.backends.cuda.attention.deterministic_attn import DeterministicAttentionOp

    op = DeterministicAttentionOp()
    Hq, Hkv, Sq, Skv, D = ACTION_SHAPE.values()
    q, k, v = (
        torch.randn(B, heads, tokens, D, device="cuda", requires_grad=backward)
        for heads, tokens in ((Hq, Sq), (Hkv, Skv), (Hkv, Skv))
    )
    grad_out = torch.randn_like(q) if backward else None
    mask = torch.ones(B, Sq, Skv, dtype=torch.bool, device="cuda")
    mask[:, :, 230 : Skv - Sq] = False
    mask[:, 0, Skv - Sq + 1 :] = False

    arms = {
        "deterministic": lambda q, k, v: op.forward(q, k, v, causal=False, attention_mask=mask),
        "eager": lambda q, k, v: _eager_attention(q, k, v, mask),
    }
    times = {name: [] for name in arms}
    peaks = dict.fromkeys(arms, 0.0)
    for _ in range(ROUNDS):
        for name, attend in arms.items():
            measured, peak = _time_calls(attend, (q, k, v), grad_out, warmup, iters)
            times[name] += measured
            peaks[name] = max(peaks[name], peak)
    return {name: (statistics.median(times[name]), peaks[name]) for name in arms}


def print_query_mask_table(warmup: int, iters: int):
    times = f"{'Op(ms)':>8} {'Eager(ms)':>10} {'Ratio':>6}"
    print(f"{'Shape':<25} {times} {'Op(MB)':>8} {'Eager(MB)':>10}")
    print("-" * 72)
    for B in (1, 16):
        for backward in (False, True):
            result = benchmark_query_mask(B, backward, warmup, iters)
            (op_ms, op_mb), (eager_ms, eager_mb) = result["deterministic"], result["eager"]
            label = f"action-batch{B}" + ("-backward" if backward else "")
            print(
                f"{label:<25} {op_ms:>8.3f} {eager_ms:>10.3f} {op_ms / eager_ms:>6.2f} "
                f"{op_mb:>8.1f} {eager_mb:>10.1f}"
            )


def main():
    parser = argparse.ArgumentParser(description="Benchmark deterministic attention")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    if args.dtype == "fp32":
        print_query_mask_table(args.warmup, args.iters)
        return

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    print(f"{'Shape':<25} {'Latency(ms)':>12} {'PeakMem(MB)':>12} {'Scores(MB)':>11}")
    print("-" * 65)

    for shape in QWEN3_8B_SHAPES:
        kwargs = shape.copy()
        label = kwargs.pop("label")
        try:
            result = benchmark_attention(
                **kwargs,
                dtype=dtype,
                warmup=args.warmup,
                iters=args.iters,
            )
            print(
                f"{label:<25} {result['latency_ms']:>12.3f} "
                f"{result['peak_memory_mb']:>12.1f} "
                f"{result['scores_materialization_mb']:>11.1f}"
            )
        except RuntimeError as exc:
            print(f"{label:<25} {'OOM' if 'out of memory' in str(exc) else 'ERROR':>12}")
            if "out of memory" in str(exc):
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
