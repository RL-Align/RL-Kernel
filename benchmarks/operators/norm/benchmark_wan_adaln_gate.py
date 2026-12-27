# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Benchmark Wan 2.1/2.2 AdaLN, gated residual & final norm vs eager PyTorch (RFC #1352 row 11)."""

from __future__ import annotations

import platform
import statistics

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.norm import wan_adaln_gate as wag

CONFIGS = [
    ("1.3B", 1536),
    ("5B", 3072),
]
TOKEN_COUNTS = [2640, 9360, 32760]


def _measure(fn, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times: list[float] = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times), torch.cuda.max_memory_allocated() / (1024 * 1024)


def main() -> None:
    import triton

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} (SM{props.major}{props.minor})")
    print(
        f"Software: Python {platform.python_version()}, torch {torch.__version__}, "
        f"CUDA {torch.version.cuda}, triton {triton.__version__}"
    )
    print(
        f"{'op':<16} {'model':<5} {'S':>6} {'H':>5} | "
        f"{'eager_ms':>9} {'triton_ms':>9} {'ratio':>6} | "
        f"{'eager_MB':>8} {'trit_MB':>8}"
    )
    print("-" * 88)

    for label, h in CONFIGS:
        for s in TOKEN_COUNTS:
            x0 = torch.randn((1, s, h), device="cuda", dtype=torch.bfloat16)
            br0 = torch.randn((1, s, h), device="cuda", dtype=torch.bfloat16)
            tp0 = torch.randn((1, 6, h), device="cuda", dtype=torch.float32) * 0.25
            tbl0 = torch.randn((1, 6, h), device="cuda", dtype=torch.float32) * 0.25
            gate0 = torch.randn((1, 1, h), device="cuda", dtype=torch.float32) * 0.25
            dy = torch.randn((1, s, h), device="cuda", dtype=torch.bfloat16)
            iters = 10 if (s == 32760 and h == 3072) else 20

            def adaln_eager():
                x = x0.detach().requires_grad_(True)
                tp = tp0.detach().requires_grad_(True)
                tbl = tbl0.detach().requires_grad_(True)
                mod = (tbl + tp).chunk(6, dim=1)
                y = (F.layer_norm(x.float(), (h,), eps=1e-6) * (1.0 + mod[1]) + mod[0]).to(
                    torch.bfloat16
                )
                y.backward(dy)

            def adaln_triton():
                x = x0.detach().requires_grad_(True)
                tp = tp0.detach().requires_grad_(True)
                tbl = tbl0.detach().requires_grad_(True)
                y, _ = wag.wan_adaln_modulate(x, tp, tbl, slot=0)
                y.backward(dy)

            e_ms, e_mb = _measure(adaln_eager, iters=iters)
            t_ms, t_mb = _measure(adaln_triton, iters=iters)
            print(
                f"{'adaln_modulate':<16} {label:<5} {s:>6} {h:>5} | "
                f"{e_ms:>9.3f} {t_ms:>9.3f} {t_ms / e_ms:>6.2f} | {e_mb:>8.1f} {t_mb:>8.1f}"
            )

            def gate_eager():
                r = x0.detach().requires_grad_(True)
                br = br0.detach().requires_grad_(True)
                g = gate0.detach().requires_grad_(True)
                out = (r.float() + br.float() * g).to(torch.bfloat16)
                out.backward(dy)

            def gate_triton():
                r = x0.detach().requires_grad_(True)
                br = br0.detach().requires_grad_(True)
                g = gate0.detach().requires_grad_(True)
                out = wag.wan_gated_residual(r, br, g)
                out.backward(dy)

            e_ms, e_mb = _measure(gate_eager, iters=iters)
            t_ms, t_mb = _measure(gate_triton, iters=iters)
            print(
                f"{'gated_residual':<16} {label:<5} {s:>6} {h:>5} | "
                f"{e_ms:>9.3f} {t_ms:>9.3f} {t_ms / e_ms:>6.2f} | {e_mb:>8.1f} {t_mb:>8.1f}"
            )


if __name__ == "__main__":
    main()
