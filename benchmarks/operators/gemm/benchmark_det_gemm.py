# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Overhead of batch-invariant det_gemm vs cuBLAS + Triton (WS1 #146).

det_gemm (CUDA: SM90 TMA + mma.sync tensor cores; naive scalar fallback below
SM90) and the Triton path are batch-invariant and SLOWER than cuBLAS by design
(no split-K/stream-K, fixed accumulation order, FP32 accum, no TF32). Reports
overhead vs the fair baseline (cuBLAS, TF32 disabled), not a speedup. This is a
correctness-and-invariance-first milestone.  The CUDA Triton schedule now
fuses canonical leaf groups to cut the materialized K-tree; the legacy column
keeps the previous one-node-per-program schedule for an A/B measurement.
"""
import argparse

import torch

from rl_engine.backends.cuda.gemm import deterministic_gemm
from rl_engine.reference.gemm import native_gemm

try:
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_tree_gemm
    from rl_engine.backends.shared.triton.gemm.det_gemm_fused import fused_tree_gemm_eligible

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

DEV = "cuda"
WARMUP, ITERS = 10, 50

SHAPES = [
    ("qkv", 4096, 4096, 12288),
    ("o_proj", 4096, 4096, 4096),
    ("mlp_up", 4096, 4096, 14336),
    ("mlp_dn", 4096, 14336, 4096),
    ("lm_head", 4096, 4096, 32000),
    ("lm_head_decode", 16, 2048, 151936),
]


def _time(fn, a, b):
    for _ in range(WARMUP):
        fn(a, b)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(ITERS):
        fn(a, b)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / ITERS


def run():
    rows = []
    for name, M, K, N in SHAPES:
        a = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
        b = torch.randn(K, N, device=DEV, dtype=torch.bfloat16)
        torch.backends.cuda.matmul.allow_tf32 = True
        t_tf32 = _time(lambda x, y: torch.matmul(x, y), a, b)
        torch.backends.cuda.matmul.allow_tf32 = False
        t_fp32 = _time(native_gemm, a, b)
        t_cuda = _time(deterministic_gemm, a, b)
        if _HAS_TRITON:
            fused_active = fused_tree_gemm_eligible(a, b)
            t_tri_legacy = _time(lambda x, y: _triton_tree_gemm(x, y, fused=False), a, b)
            t_tri = _time(lambda x, y: _triton_tree_gemm(x, y, fused=True), a, b)
        else:
            fused_active = False
            t_tri_legacy = t_tri = float("nan")
        rows.append(
            (
                name,
                M,
                K,
                N,
                t_tf32,
                t_fp32,
                t_cuda,
                t_tri_legacy,
                t_tri,
                fused_active,
                t_cuda / t_fp32,
            )
        )
    return rows


def to_markdown(rows, dev, cap):
    out = [
        f"## det_gemm overhead — {dev} (SM{cap[0]}{cap[1]})",
        "",
        "| shape | M | K | N | cuBLAS tf32 | cuBLAS fp32 | det CUDA | "
        "det Triton legacy | det Triton fused | fused active | overhead |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n, M, K, N, t1, t2, t3, t4, t5, active, ov in rows:
        out.append(
            f"| {n} | {M} | {K} | {N} | {t1:.3f} | {t2:.3f} | {t3:.3f} | "
            f"{t4:.3f} | {t5:.3f} | {'yes' if active else 'no'} | {ov:.1f}x |"
        )
    out += [
        "",
        "_Overhead = det CUDA vs cuBLAS (TF32 disabled). The det CUDA path uses "
        "SM90 TMA + mma.sync tensor cores with a fixed single-CTA-per-tile "
        "schedule (no split-K) for bitwise batch-invariance; both det paths "
        "trade speed for invariance. Both Triton columns call the same "
        "_triton_tree_gemm entry point; the fused-active column records whether "
        "the fused schedule was selected for that shape/device._",
    ]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    name, cap = torch.cuda.get_device_name(), torch.cuda.get_device_capability()
    print(name, cap)
    md = to_markdown(run(), name, cap)
    print("\n" + md)
    if args.out:
        with open(args.out, "w") as f:
            f.write(md + "\n")


if __name__ == "__main__":
    main()
