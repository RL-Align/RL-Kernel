# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark Wan 2.1/2.2 fused FFN up + tanh GELU vs cuBLAS + F.gelu (RFC #1352 row 08).

Each of three rounds times 20 forward calls after 5 warm-ups, or 10 forward
and backward calls after 3 warm-ups. Peak MiB counts allocations above the
live baseline, including the saved FP32 pre-activation during training.
"""

from __future__ import annotations

import statistics

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.wan_ffn_up_gelu import wan_ffn_up_gelu

_SHAPES = (
    ("wan13-short", 9360, 1536, 8960),
    ("wan13-long", 32760, 1536, 8960),
    ("wan5-recipe", 2640, 3072, 14336),
)


def _time_ms(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _measure_peak_mib(fn) -> float:
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / (1024**2)


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    sm_tag = f"SM{cc[0]}{cc[1]}"
    print(f"GPU: {gpu_name} ({sm_tag}, CC {cc})")
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
    print(
        f"{'fixture':<12} {'shape':<20} {'mode':<8} {'gpu':<7} "
        f"{'native_ms':>10} {'strict_ms':>10} {'ratio':>7} "
        f"{'nat_MiB':>9} {'str_MiB':>9} {'pre_GiB':>8}"
    )
    for name, m, k, n in _SHAPES:
        g = torch.Generator(device="cuda").manual_seed(42)
        x = (torch.randn(m, k, device="cuda", generator=g) / (k**0.5)).bfloat16()
        # The same trainable parameters are used for no_grad rollout and training.
        w = torch.randn(n, k, device="cuda", generator=g).bfloat16().requires_grad_()
        b = (torch.randn(n, device="cuda", generator=g) * 0.05).bfloat16().requires_grad_()
        pre_gib = m * n * 4 / (1024**3)

        def native_fwd(x=x, w=w, b=b):
            with torch.no_grad():
                return F.gelu(F.linear(x, w, b), approximate="tanh")

        def strict_fwd(x=x, w=w, b=b):
            with torch.no_grad():
                return wan_ffn_up_gelu(x, w, b)

        nat_r, str_r = [], []
        for _ in range(3):
            nat_r.append(_time_ms(native_fwd))
            str_r.append(_time_ms(strict_fwd))
        nat_med, str_med = statistics.median(nat_r), statistics.median(str_r)
        nat_mem = _measure_peak_mib(native_fwd)
        str_mem = _measure_peak_mib(strict_fwd)
        print(
            f"{name:<12} {f'{m}x{k}->{n}':<20} {'fwd':<8} {sm_tag:<7} "
            f"{nat_med:10.3f} {str_med:10.3f} {str_med / nat_med:7.3f} "
            f"{nat_mem:9.1f} {str_mem:9.1f} {0.0:8.3f}"
        )

        # Forward + backward (reports FP32 pre-activation saved for backward).
        dy = (torch.randn(m, n, device="cuda", generator=g) / (n**0.5)).bfloat16()

        def native_fwdbwd(x=x, w=w, b=b, dy=dy):
            xg = x.detach().requires_grad_(True)
            wg = w.detach().requires_grad_(True)
            bg = b.detach().requires_grad_(True)
            y = F.gelu(F.linear(xg, wg, bg), approximate="tanh")
            y.backward(dy)

        def strict_fwdbwd(x=x, w=w, b=b, dy=dy):
            xg = x.detach().requires_grad_(True)
            wg = w.detach().requires_grad_(True)
            bg = b.detach().requires_grad_(True)
            y = wan_ffn_up_gelu(xg, wg, bg)
            y.backward(dy)

        nat_r, str_r = [], []
        for _ in range(3):
            nat_r.append(_time_ms(native_fwdbwd, warmup=3, iters=10))
            str_r.append(_time_ms(strict_fwdbwd, warmup=3, iters=10))
        nat_med, str_med = statistics.median(nat_r), statistics.median(str_r)
        nat_mem = _measure_peak_mib(native_fwdbwd)
        str_mem = _measure_peak_mib(strict_fwdbwd)
        print(
            f"{name:<12} {f'{m}x{k}->{n}':<20} {'fwd+bwd':<8} {sm_tag:<7} "
            f"{nat_med:10.3f} {str_med:10.3f} {str_med / nat_med:7.3f} "
            f"{nat_mem:9.1f} {str_mem:9.1f} {pre_gib:8.3f}"
        )


if __name__ == "__main__":
    main()
