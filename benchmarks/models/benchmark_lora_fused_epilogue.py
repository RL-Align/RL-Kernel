# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark the fused dense-LoRA forward epilogue against the materialized path.

The fused path computes ``bf16(base + scale * h @ B^T)`` in one deterministic Triton epilogue;
the baseline materializes a full ``[T, out]`` delta and adds it.

Baseline fidelity: the baseline materializes the same ``[T, out]`` FP32 delta + add using a
cuBLAS FP32 matmul (``allow_tf32`` pinned off), an ideal FP32 reference. It is not the shipped
SM12x fallback, which now routes through the deterministic Triton GEMM (fixed K order, no
split-K) and may be slower than cuBLAS; on SM90 the fallback uses DeepGEMM and is not comparable
to this GPU run either. The saving measured is the removed ``[T, out]`` FP32 delta tensor and
the separate add pass; treat the speedup as a conservative reference against a fast cuBLAS
materialized baseline, not as an exact measurement of the deployed fallback path.

Run::

    python benchmarks/models/benchmark_lora_fused_epilogue.py \
      --tokens 512,2048,4096 --out-features 8192,32768 --rank 16,64
"""

from __future__ import annotations

import argparse

import torch

from rl_engine.backends.shared.triton.gemm.lora_epilogue import fused_lora_apply


def _time(fn, warmup, samples):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(samples):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / samples


def _peak_mb(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - before) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="512,2048,4096,8192")
    parser.add_argument("--out-features", default="4096,8192,16384,32768")
    parser.add_argument("--rank", default="16,64,128")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--scale", type=float, default=0.37)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is required for this benchmark")
        return

    # Pin FP32 matmul precision so the reference and accuracy error are reproducible.
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    print("device:", torch.cuda.get_device_name(device))
    tokens = [int(x) for x in args.tokens.split(",")]
    outs = [int(x) for x in args.out_features.split(",")]
    ranks = [int(x) for x in args.rank.split(",")]

    for t in tokens:
        for n in outs:
            for r in ranks:
                gen = torch.Generator(device=device).manual_seed(0)
                h = torch.randn(t, r, generator=gen, device=device, dtype=torch.bfloat16)
                b = torch.randn(n, r, generator=gen, device=device, dtype=torch.bfloat16)
                base = torch.randn(t, n, generator=gen, device=device, dtype=torch.bfloat16)

                hf, bf = h.float(), b.float()

                def base_fn(hf=hf, bf=bf, base=base, scale=args.scale):
                    # Portable FP32-accumulate materialized path (see module docstring).
                    delta = hf @ bf.t()
                    return (base.float() + scale * delta).to(torch.bfloat16)

                def fused_fn(base=base, h=h, b=b, scale=args.scale):
                    return fused_lora_apply(base, h, b, scale)

                fused = fused_fn()
                if fused is None:
                    print(f"T={t} N={n} R={r} not eligible (fallback)")
                    continue
                err = (base_fn().float() - fused.float()).abs().max().item()
                base_ms = _time(base_fn, args.warmup, args.samples)
                fused_ms = _time(fused_fn, args.warmup, args.samples)
                base_mb = _peak_mb(base_fn)
                fused_mb = _peak_mb(fused_fn)
                print(
                    f"T={t} N={n} R={r} | base={base_ms:.4f}->fused={fused_ms:.4f} ms "
                    f"({base_ms / fused_ms:.2f}x) | mem {base_mb:.0f}->{fused_mb:.0f} MB "
                    f"| err {err:.3f}"
                )


if __name__ == "__main__":
    main()
