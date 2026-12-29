# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark MAGI-2 482B mHC (RFC #1654 row 11): Triton vs eager PyTorch FP32 reference."""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F

from rl_engine.backends.shared.triton.model_specific.magi2 import magi2_mhc as tr
from rl_engine.kernels.ops.pytorch.mhc import magi2_mhc as g


def _bench_ms(fn, *, warmup: int, rep: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends, strict=True))
    return times[len(times) // 2]


def _eager_v2_pre_post(streams, sub, proj_weight, bias, modality_ids):
    """Eager Miles/SGLang-exact FP32 reference."""
    t, n, h = streams.shape
    k = n * h
    x = streams.reshape(t, k).float()
    normed = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + g.V2_NORM_EPS)
    m = proj_weight.shape[0] // g.V2_NUM_LOGITS
    if m == 1:
        logits = F.linear(normed, proj_weight) + bias
    else:
        w3 = proj_weight.view(m, g.V2_NUM_LOGITS, k)
        logits = torch.empty((t, g.V2_NUM_LOGITS), dtype=torch.float32, device=streams.device)
        for mod in range(m):
            mask = modality_ids == mod
            if bool(mask.any()):
                logits[mask] = F.linear(normed[mask], w3[mod]) + bias
    pre, post, mix = logits.split((n, n, n * n), dim=-1)
    mix = mix.unflatten(-1, (n, n)).softmax(dim=-1) + g.SK_EPS
    for _ in range(g.SK_ITERS):
        mix = mix / (mix.sum(dim=-2, keepdim=True) + g.SK_EPS)
        mix = mix / (mix.sum(dim=-1, keepdim=True) + g.SK_EPS)
    hp = pre.sigmoid().to(streams.dtype).float()
    hpo = (2.0 * post.sigmoid()).to(streams.dtype).float()
    hr = mix.to(streams.dtype).float()
    wide = streams.float()
    bi = torch.bmm(hp[:, None, :], wide)[:, 0].to(streams.dtype)
    new = (torch.bmm(hr, wide) + hpo[:, :, None] * sub.float()[:, None, :]).to(streams.dtype)
    return bi, new


def _triton_v2_pre_post(streams, sub, proj_weight, bias, modality_ids):
    bi, hpo, hr = tr.mhc_v2_pre_triton(streams, proj_weight, bias, modality_ids)
    new = tr.mhc_v2_post_triton(streams, sub, hpo, hr)
    return bi, new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 512, 1024, 2048])
    parser.add_argument("--hidden", type=int, default=6144)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rep", type=int, default=30)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(device)} | H={args.hidden} | K={4 * args.hidden}")
    print(f"{'T':>6} {'M':>3} {'eager_ms':>10} {'triton_ms':>10} {'speedup':>9} {'tr_bw_GBs':>11}")
    for m in (1, 3):
        k = 4 * args.hidden
        w = (torch.randn(m * g.V2_NUM_LOGITS, k, device=device) / math.sqrt(k)).float()
        b = (torch.randn(g.V2_NUM_LOGITS, device=device) * 0.25).float()
        for t in args.tokens:
            streams = torch.randn(t, 4, args.hidden, device=device, dtype=torch.bfloat16)
            sub = torch.randn(t, args.hidden, device=device, dtype=torch.bfloat16)
            ids = None if m == 1 else torch.randint(0, m, (t,), device=device, dtype=torch.int64)
            # Effective HBM traffic: pre reads streams (1x), writes branch_in; post reads streams+sub, writes new.
            bytes_moved = (t * (4 * args.hidden * 3 + args.hidden * 2)) * 2
            t_eager = _bench_ms(
                lambda: _eager_v2_pre_post(streams, sub, w, b, ids),
                warmup=args.warmup,
                rep=args.rep,
            )
            t_triton = _bench_ms(
                lambda: _triton_v2_pre_post(streams, sub, w, b, ids),
                warmup=args.warmup,
                rep=args.rep,
            )
            bw = bytes_moved / (t_triton * 1e-3) / 1e9
            print(
                f"{t:6d} {m:3d} {t_eager:10.3f} {t_triton:10.3f} "
                f"{t_eager / t_triton:8.2f}x {bw:11.1f}"
            )


if __name__ == "__main__":
    main()
