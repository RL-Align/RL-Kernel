# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Eager BF16 QSA latency for a packed query chunk and its last token per request."""

import argparse
import json
import statistics
import time

import torch

from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
from rl_engine.ops.attention.qsa_block_select import expand_qsa_selected_tokens, qsa_select_blocks
from rl_engine.ops.attention.qsa_sparse_attention import (
    qwen4_qsa_paged_decode,
    qwen4_qsa_sparse_attention,
)


def measure(fn, rows, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    elapsed = statistics.median(samples)
    return {
        "median_ms": round(elapsed * 1000, 4),
        "queries_per_s": round(rows / elapsed, 1),
        "peak_extra_bytes": torch.cuda.max_memory_allocated() - baseline,
    }


def _eager_indices(blocks, positions, starts, context):
    ids = expand_qsa_selected_tokens(
        blocks, positions, contract=QSABlockSelectContract(512, 4), seq_starts=starts
    )[:, :context]
    valid = ids >= 0
    # A single padding index serializes the gather backward on that KV row.
    padding = starts[:, None] + torch.arange(ids.size(1), device=ids.device)
    return torch.where(valid, ids, padding), valid


def eager_attention(q, k, v, gate, blocks, positions, starts, context):
    """FP32 grouped attention with explicitly gathered KV and a BF16 gate boundary."""
    idx, valid = _eager_indices(blocks, positions, starts, context)

    def gather(x):
        # Accumulate repeated indices in FP32 during training.
        return (x.float()[idx] if torch.is_grad_enabled() else x[idx].float()).transpose(1, 2)

    query = q.float().reshape(len(q), 2, 8, 256)
    scores = (query @ gather(k).transpose(-2, -1)) / 16
    scores.masked_fill_(~valid[:, None, None, :], -torch.inf)
    raw = (scores.softmax(-1) @ gather(v)).reshape_as(q)
    out = (raw.bfloat16().float() * gate.float().sigmoid()).bfloat16()
    return out, scores.detach().logsumexp(-1).reshape(len(q), 16)


def make_inputs(batch, context, chunk):
    torch.manual_seed(24)
    rows = batch * chunk
    positions = torch.arange(context - chunk, context, dtype=torch.int32).repeat(batch)
    blocks = qsa_select_blocks(
        torch.rand(rows, context // 4),
        positions,
        contract=QSABlockSelectContract(512, 4),
        impl="golden",
    )
    positions, blocks = positions.cuda(), blocks.cuda()
    requests = torch.arange(batch, device="cuda", dtype=torch.int32)
    starts = requests.repeat_interleave(chunk) * context

    def rand(n, heads):
        return torch.randn(n, heads, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    q, gate = rand(rows, 16), rand(rows, 16)
    k, v = rand(batch * context, 2), rand(batch * context, 2)
    dout = torch.randn_like(q)

    return (q, k, v, gate), blocks, positions, starts, dout


def benchmark(batch, context, chunk, page_size, warmup, iters, compare=False):
    inputs, blocks, positions, starts, dout = make_inputs(batch, context, chunk)
    q, k, v, gate = inputs
    rows = batch * chunk
    requests = torch.arange(batch, device=q.device, dtype=torch.int32)

    def packed():
        return qwen4_qsa_sparse_attention(q, k, v, gate, blocks, positions, seq_starts=starts)

    def train(fn):
        out, _ = fn()
        return torch.autograd.grad(out, inputs, dout)

    pages = (context + page_size - 1) // page_size
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).view(batch, pages)

    @torch.no_grad()
    def paginate(x):
        cache = x.new_full((batch * pages, page_size, 2, 256), torch.nan)
        tokens = torch.arange(context, device="cuda")
        cache[table[:, tokens // page_size], tokens % page_size] = x.view(batch, context, 2, 256)
        return cache

    last = slice(chunk - 1, None, chunk)
    args = (
        q[last].contiguous(),
        paginate(k),
        paginate(v),
        gate[last],
        blocks[last],
        positions[last],
    )

    def decode():
        return qwen4_qsa_paged_decode(*args, page_table=table, request_ids=requests)

    prefill = torch.no_grad()(packed)
    for full, step in zip(prefill(), decode(), strict=True):
        if not step.isfinite().all() or not torch.equal(
            full[last].view(torch.uint8), step.view(torch.uint8)
        ):
            raise RuntimeError("packed and paged outputs must be finite and bitwise equal")
    result = {
        "prefill": measure(prefill, rows, warmup, iters),
        "train_fwd_bwd": measure(lambda: train(packed), rows, warmup, iters),
        "paged_decode": measure(decode, batch, warmup, iters),
    }
    if compare:

        def eager():
            return eager_attention(*inputs, blocks, positions, starts, context)

        with torch.no_grad():
            for actual, expected in zip(packed(), eager(), strict=True):
                atol, rtol = (1e-4, 1e-4) if actual.dtype == torch.float32 else (0.05, 0.02)
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        for actual, expected in zip(train(packed), train(eager), strict=True):
            torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)
        result["torch_eager"] = {
            "prefill": measure(torch.no_grad()(eager), rows, warmup, iters),
            "train_fwd_bwd": measure(lambda: train(eager), rows, warmup, iters),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, default=4099, help="KV tokens per request")
    parser.add_argument("--chunk", type=int, default=256, help="query tokens per request")
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--compare", action="store_true", help="check and time eager packed attention"
    )
    args = parser.parse_args()
    if (
        min(args.batch, args.context, args.chunk, args.page_size, args.warmup, args.iters) < 1
        or args.chunk > args.context
        or args.page_size % 4
    ):
        parser.error("require positive sizes, chunk <= context and page size divisible by four")
    torch.backends.cuda.matmul.allow_tf32 = False
    result = benchmark(**vars(args))
    print(json.dumps({"device": torch.cuda.get_device_name(), **vars(args), **result}))


if __name__ == "__main__":
    main()
