# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark for Muse Glimmer global gated attention (RFC #501 F4) at Muse Glimmer shapes.

Compares the strict CUDA and Triton kernels with the native path a runtime would otherwise
use: ``torch.nn.functional.scaled_dot_product_attention`` (GQA, causal, default backend
selection) followed by ``attn * torch.sigmoid(gate)``. Roles: prefill (one packed sequence),
decode (one token per sequence over a cache) and training forward + backward.

    python benchmarks/operators/attention/benchmark_global_gated_attention.py --out r.json
    python ... --shard 0/8      # run every 8th case (one process per GPU)
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
import torch.nn.functional as F

from rl_engine.ops.attention import gated_attention as ops

DEV = "cuda"
CASES = (
    [("prefill", {"tokens": t}) for t in (2048, 8192, 32768, 131072)]
    + [("decode", {"batch": b, "context": c}) for b in (1, 8, 64) for c in (2048, 32768, 131072)]
    + [("train", {"tokens": t}) for t in (8192, 32768)]
)


def _timed(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _qkvg(tokens, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(tokens, 32, 128, generator=g, device=DEV)
    q = (q / q.pow(2).mean(-1, keepdim=True).sqrt() * 3.87).to(torch.bfloat16)
    k = torch.randn(tokens, 2, 128, generator=g, device=DEV)
    k = (k / k.pow(2).mean(-1, keepdim=True).sqrt()).to(torch.bfloat16)
    v = torch.randn(tokens, 2, 128, generator=g, device=DEV).to(torch.bfloat16)
    gate = torch.randn(tokens, 4096, generator=g, device=DEV).to(torch.bfloat16)
    return q, k, v, gate


def _native_prefill(q, k, v, gate):
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        is_causal=True,
        enable_gqa=True,
    )
    return out[0].transpose(0, 1).reshape(q.shape[0], -1) * torch.sigmoid(gate)


def bench_prefill(tokens, warmup, iters):
    q, k, v, gate = _qkvg(tokens)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=DEV)
    res = {}
    for be in ("cuda", "triton"):
        res[be] = _timed(
            lambda be=be: ops.global_gated_attention_forward(q, k, v, gate, cu, tokens, backend=be),
            warmup,
            iters,
        )
    res["native"] = _timed(lambda: _native_prefill(q, k, v, gate), warmup, iters)
    return res


def bench_decode(batch, context, warmup, iters):
    pages_per_seq = context // 16
    pages = batch * pages_per_seq
    g = torch.Generator(device=DEV).manual_seed(1)
    k_cache = torch.randn(pages, 16, 2, 128, generator=g, device=DEV).to(torch.bfloat16)
    v_cache = torch.randn(pages, 16, 2, 128, generator=g, device=DEV).to(torch.bfloat16)
    table = torch.arange(pages, dtype=torch.int32, device=DEV).view(batch, pages_per_seq)
    q, _, _, gate = _qkvg(batch, seed=2)
    cu = torch.arange(batch + 1, dtype=torch.int32, device=DEV)
    seq_lens = torch.full((batch,), context, dtype=torch.int32, device=DEV)
    res = {}
    for be in ("cuda", "triton"):
        res[be] = _timed(
            lambda be=be: ops.global_gated_attention_paged(
                q,
                gate,
                k_cache,
                v_cache,
                cu_seqlens_q=cu,
                block_table=table,
                seq_lens=seq_lens,
                max_seqlen_q=1,
                backend=be,
            ),
            warmup,
            iters,
        )
    kd = k_cache.view(batch, context, 2, 128).transpose(1, 2)
    vd = v_cache.view(batch, context, 2, 128).transpose(1, 2)
    qd = q.view(batch, 32, 1, 128)

    def native():
        out = F.scaled_dot_product_attention(qd, kd, vd, enable_gqa=True)
        return out.reshape(batch, -1) * torch.sigmoid(gate)

    res["native"] = _timed(native, warmup, iters)
    return res


def bench_train(tokens, warmup, iters):
    q, k, v, gate = _qkvg(tokens)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=DEV)
    dy = torch.randn(tokens, 4096, device=DEV).to(torch.bfloat16)
    res = {}
    for be in ("cuda", "triton"):

        def step(be=be):
            leaves = [t.clone().requires_grad_() for t in (q, k, v, gate)]
            ops.global_gated_attention(*leaves, cu, tokens, backend=be).backward(dy)

        res[be] = _timed(step, warmup, iters)

    def native():
        leaves = [t.clone().requires_grad_() for t in (q, k, v, gate)]
        _native_prefill(*leaves).backward(dy)

    res["native"] = _timed(native, warmup, iters)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    index, count = (int(x) for x in args.shard.split("/"))
    rows = []
    for i, (role, shape) in enumerate(CASES):
        if i % count != index:
            continue
        fn = {"prefill": bench_prefill, "decode": bench_decode, "train": bench_train}[role]
        large = shape.get("tokens", 0) >= 32768 or shape.get("context", 0) >= 131072
        warmup, iters = (1, 3) if large else (args.warmup, args.iters)
        try:
            times = fn(**shape, warmup=warmup, iters=iters)
            row = {
                "role": role,
                **shape,
                "iters": iters,
                **{f"{k}_ms": round(v, 4) for k, v in times.items()},
            }
            row["cuda_vs_native"] = round(times["cuda"] / times["native"], 3)
            row["triton_vs_native"] = round(times["triton"] / times["native"], 3)
        except torch.cuda.OutOfMemoryError as exc:
            row = {"role": role, **shape, "error": f"OOM: {exc}"[:200]}
        torch.cuda.empty_cache()
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"device": torch.cuda.get_device_name(), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
