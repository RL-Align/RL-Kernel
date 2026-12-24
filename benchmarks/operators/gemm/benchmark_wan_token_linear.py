# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark Wan 2.1/2.2 token_linear_bias (quack, triton) vs cuBLAS (RFC #1352 row 07)."""

from __future__ import annotations

import os
import platform
import statistics

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm import wan_token_linear as wtl

SHAPES = [
    ("1.3B_qkv", 1536, 4608),
    ("1.3B_o", 1536, 1536),
    ("1.3B_ffn_down", 8960, 1536),
    ("1.3B_proj_out", 1536, 64),
    ("5B_qkv", 3072, 9216),
    ("5B_ffn_down", 14336, 3072),
]
TOKEN_COUNTS = [2640, 9360, 32760]


def _measure_fwd_bwd(fn, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return statistics.median(times), peak_mb


def main() -> None:
    import triton

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} (SM{props.major}{props.minor})")
    print(
        f"Software: Python {platform.python_version()}, torch {torch.__version__}, "
        f"CUDA {torch.version.cuda}, triton {triton.__version__}, "
        f"readback={wtl.readback()}"
    )
    print(
        f"{'shape':<14} {'M':>6} {'K':>5} {'N':>5} | "
        f"{'cublas_ms':>9} {'quack_ms':>9} {'q/cb':>6} {'triton_ms':>9} {'t/cb':>6} | "
        f"{'cb_MB':>7} {'q_MB':>7} {'q==t':>5}"
    )
    print("-" * 118)

    for label, k, n in SHAPES:
        for m in TOKEN_COUNTS:
            x0 = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * (k**-0.5)
            w0 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
            b0 = torch.randn((n,), device="cuda", dtype=torch.bfloat16) * 0.1
            dy = torch.randn((m, n), device="cuda", dtype=torch.bfloat16) * (n**-0.5)

            def run_cublas():
                x = x0.detach().requires_grad_(True)
                w = w0.detach().requires_grad_(True)
                b = b0.detach().requires_grad_(True)
                y = F.linear(x, w, b)
                y.backward(dy)
                return y, x.grad, w.grad, b.grad

            def run_strict(mode: str):
                os.environ[wtl.ENV] = mode
                wtl._resolve.cache_clear()
                x = x0.detach().requires_grad_(True)
                w = w0.detach().requires_grad_(True)
                b = b0.detach().requires_grad_(True)
                y = wtl.wan_token_linear(x, w, b)
                y.backward(dy)
                return y, x.grad, w.grad, b.grad

            # Bit-exact check between quack and triton on this shape.
            yq, dxq, dwq, dbq = run_strict("quack")
            yt, dxt, dwt, dbt = run_strict("triton")
            eq = (
                torch.equal(yq, yt)
                and torch.equal(dxq, dxt)
                and torch.equal(dwq, dwt)
                and torch.equal(dbq, dbt)
            )

            # Reduce iterations on the huge 32760 x 14336 shape to keep runtime bounded.
            iters = 10 if (m == 32760 and k >= 8960) else 20
            cb_ms, cb_mb = _measure_fwd_bwd(run_cublas, iters=iters)
            q_ms, q_mb = _measure_fwd_bwd(lambda: run_strict("quack"), iters=iters)
            t_ms, _ = _measure_fwd_bwd(lambda: run_strict("triton"), iters=iters)
            print(
                f"{label:<14} {m:>6} {k:>5} {n:>5} | "
                f"{cb_ms:>9.3f} {q_ms:>9.3f} {q_ms / cb_ms:>6.2f} "
                f"{t_ms:>9.3f} {t_ms / cb_ms:>6.2f} | "
                f"{cb_mb:>7.1f} {q_mb:>7.1f} {str(eq):>5}"
            )


if __name__ == "__main__":
    main()
