# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The PyTorch statement of SageAttention's quantisers against a naive loop (RFC #1015 row 23)."""

from __future__ import annotations

import pytest
import torch

from benchmarks.vidu_s3 import row23_sage_audit as audit
from benchmarks.vidu_s3 import sage_reference as ref

H, D = 3, 16


def _x(n: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, n, H, D, generator=g) * scale).to(torch.bfloat16)


def _naive(
    x: torch.Tensor, window: int, threads: int, rows_of
) -> tuple[torch.Tensor, torch.Tensor]:
    n = x.shape[1]
    nw = -(-n // window)
    codes = torch.zeros(1, n, H, D, dtype=torch.int8)
    scales = torch.zeros(1, H, nw * threads)
    for h in range(H):
        for w in range(nw):
            for t in range(threads):
                rows = [r for r in rows_of(w, t) if r < n]
                vals = x[0, rows, h].float() if rows else torch.zeros(1, D)
                s = ref.int8_scale(vals.abs().max())
                scales[0, h, w * threads + t] = s
                for r in rows:
                    y = x[0, r, h].float() / s
                    y = y + 0.5 * torch.where(y >= 0, 1.0, -1.0)
                    codes[0, r, h] = y.to(torch.int8)
    return codes, scales


@pytest.mark.parametrize("n", [1, 16, 17, 50, 128, 131])
def test_q_quantiser_matches_naive_loop(n):
    x = _x(n, n)
    codes, scales = ref.quant_q_per_thread(x)
    want_c, want_s = _naive(x, 16, 8, lambda w, t: [16 * w + 8 * j + t for j in (0, 1)])
    assert torch.equal(scales, want_s) and torch.equal(codes, want_c)


@pytest.mark.parametrize("n", [1, 100, 128, 129, 300])
def test_k_quantiser_matches_naive_loop(n):
    x = _x(n, n + 7, 5.0)
    codes, scales = ref.quant_k_per_thread(x)
    want_c, want_s = _naive(
        x,
        128,
        4,
        lambda w, t: [128 * w + 8 * j + 2 * t + e for j in range(16) for e in (0, 1)],
    )
    assert torch.equal(scales, want_s) and torch.equal(codes, want_c)


def test_codes_stay_in_int8_range_and_scales_positive():
    x = _x(70, 1, 100.0)
    for fn in (ref.quant_q_per_thread, ref.quant_k_per_thread):
        codes, scales = fn(x)
        assert codes.abs().max() <= 127 and (scales > 0).all()


def test_row_sharing_rules():
    x = _x(64, 2)
    c0, _ = ref.quant_q_per_thread(x)
    y = x.clone()
    y[0, 20] = y[0, 20] * 8  # window 1 (rows 16..31), thread 4
    c1, _ = ref.quant_q_per_thread(y)
    moved = {int(r) for r in (c1 != c0).any(-1).any(-1).nonzero()[:, 1]}
    assert 20 in moved and moved <= {rr for rr in range(16, 32) if rr % 8 == 20 % 8}


def test_dequantised_attention_is_close_to_exact():
    q, k, v = _x(40, 1), _x(70, 2), _x(70, 3)
    exact = ref.attention_fp64(q, k, v)
    approx = ref.attention_quantised(q, k, v)
    assert ((approx - exact).norm() / exact.norm()).item() < 0.05
    # smoothing K does not change exact attention
    a = ref.attention_fp64(q, k, v)
    b = ref.attention_fp64(q, ref.smooth_k(k).float().to(torch.bfloat16), v)
    assert ((a - b).norm() / a.norm()).item() < 1e-2


def test_fp8_value_quantiser_roundtrip():
    v = _x(33, 5, 3.0)
    codes, scale = ref.quant_v_per_channel(v)
    back = codes.float() * scale[:, None]
    assert ((back - v.float()).norm() / v.float().norm()).item() < 0.08
    assert codes.dtype == torch.float8_e4m3fn and scale.shape == (1, H, D)


def test_fp8_value_quantiser_handles_an_all_zero_channel():
    v = _x(40, 3)
    want_codes, want_scale = ref.quant_v_per_channel(v)
    v0 = v.clone()
    v0[:, :, 1, 5] = 0
    codes, scale = ref.quant_v_per_channel(v0)
    assert scale[0, 1, 5] == 0 and torch.all(codes.float()[:, :, 1, 5] == 0)
    assert torch.isfinite(codes.float()).all()
    keep = torch.ones(H, D, dtype=torch.bool)
    keep[1, 5] = False  # every other channel keeps its bits
    assert torch.equal(codes.float()[:, :, keep], want_codes.float()[:, :, keep])
    assert torch.equal(scale[:, keep], want_scale[:, keep])


def test_one_sequence_per_call_reads_the_call_sites():
    good = "out = sage_attention(q[None], torch.cat(k)[None], v[None])[0]\n"
    assert audit.one_sequence_per_call(good)
    assert not audit.one_sequence_per_call(good + "o = flash_attn_func(q, k[None], v[None])\n")
    assert not audit.one_sequence_per_call("x = 1\n")  # no call found is not a pass
