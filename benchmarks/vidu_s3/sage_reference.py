# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent PyTorch statement of the SageAttention quantisers the Vidu S3 engine uses.

RFC #1015 row 23. The released engine (``engine/transformer/modules/attention.py``) calls
``sageattn_qk_int8_pv_fp8_cuda_sm90`` on compute capability 9.0 with ``qk_quant_gran=
"per_thread"``, ``pv_accum_dtype="fp32+fp32"``, ``smooth_k=True``, one call per
sequence (batch 1). That call quantises with these rules, which this module restates
from the quantiser kernels the pinned SageAttention 2.2.0 wheel ships, with no import of
SageAttention:

* ``smooth_k``: ``k <- k - mean_seq(k)`` in the input dtype (BF16 mean, BF16 subtract).
* **Q, INT8, per thread.** The sequence is cut in windows of 16 rows (``WARPQ``). Thread
  ``t`` in 0..7 of window ``w`` owns rows ``16 w + 8 j + t`` for ``j`` in {0, 1}. One scale
  per ``(w, t)`` and head: ``fma(max|x|, fp32(1/127), fp32(1e-7))`` over those two rows and
  all channels (the Triton kernel writes ``max/127. + 1e-7``; the compiler turns the division
  by a constant into a multiplication by its FP32 reciprocal and contracts the add into one
  FMA: that is what the B200 bytes show and a plain ``max / 127 + 1e-7`` does not; the H100
  run confirms it on SM90). ``q_int8 = trunc(x / scale + 0.5 * sign(x))`` (round half away
  from zero).
* **K, INT8, per thread.** Windows of 128 rows (``WARPK``). Thread ``t`` in 0..3 owns rows
  ``128 w + 8 j + 2 t + e`` for ``j`` in 0..15, ``e`` in {0, 1}; same scale and rounding.
* **V, FP8.** Per channel over the whole sequence: ``scale = max|v| / 448``;
  ``v_fp8 = float8_e4m3fn(v / scale)``.

Because scales are shared by rows of a window, one row's INT8 codes depend on the other
rows of its window, and the K scales and the K mean depend on the whole sequence: SageAttention
is not row- or length-invariant, which is why it is an audit and performance arm, never
the strict profile.

Layout of every function here is NHD, ``[batch, seq, heads, head_dim]``.
"""

from __future__ import annotations

import torch
from torch import Tensor

QMAX = 127.0
EPS = 0.0000001
_RECIP = float(torch.tensor(1.0 / QMAX, dtype=torch.float32))
_EPS32 = float(torch.tensor(EPS, dtype=torch.float32))
FP8_MAX = 448.0
WARPQ = 16
WARPK = 128
Q_THREADS = 8
K_THREADS = 4


def int8_scale(amax: Tensor) -> Tensor:
    """``fma(amax, fp32(1/127), fp32(1e-7))`` in FP32 (single rounding).

    The FP32 x FP32 product is exact in FP64 and the FP64 sum rounds once more only in
    vanishingly rare ties, so the FP64 detour reproduces the hardware FMA.
    """
    return (amax.double() * _RECIP + _EPS32).float()


def _round_half_away(x: Tensor) -> Tensor:
    return (x + 0.5 * torch.where(x >= 0, 1.0, -1.0)).to(torch.int8)


def smooth_k(k: Tensor) -> Tensor:
    """``k - mean over the sequence`` in the input dtype, as ``sageattn_..._sm90`` does."""
    return k - k.mean(dim=1, keepdim=True)


def quant_q_per_thread(q: Tensor) -> tuple[Tensor, Tensor]:
    """INT8 Q codes ``[B, L, H, D]`` and scales ``[B, H, ceil(L/16) * 8]`` (index ``8 w + t``)."""
    b, n, h, d = q.shape
    nw = -(-n // WARPQ)
    x = torch.zeros(b, nw * WARPQ, h, d, dtype=torch.float32, device=q.device)
    x[:, :n] = q.float()
    # rows of window w: index 8 j + t  ->  [B, nw, j=2, t=8, H, D]
    xw = x.view(b, nw, 2, Q_THREADS, h, d)
    amax = xw.abs().amax(dim=(2, 5))  # [B, nw, t, H]
    scale = int8_scale(amax)
    codes = _round_half_away(xw / scale[:, :, None, :, :, None])
    return codes.reshape(b, nw * WARPQ, h, d)[:, :n], scale.permute(0, 3, 1, 2).reshape(
        b, h, nw * Q_THREADS
    )


def quant_k_per_thread(k: Tensor) -> tuple[Tensor, Tensor]:
    """INT8 K codes ``[B, L, H, D]`` and scales ``[B, H, ceil(L/128) * 4]`` (index ``4 w + t``)."""
    b, n, h, d = k.shape
    nw = -(-n // WARPK)
    x = torch.zeros(b, nw * WARPK, h, d, dtype=torch.float32, device=k.device)
    x[:, :n] = k.float()
    # rows of window w: index 8 j + 2 t + e  ->  [B, nw, j=16, t=4, e=2, H, D]
    xw = x.view(b, nw, WARPK // 8, K_THREADS, 2, h, d)
    amax = xw.abs().amax(dim=(2, 4, 6))  # [B, nw, t, H]
    scale = int8_scale(amax)
    codes = _round_half_away(xw / scale[:, :, None, :, None, :, None])
    return codes.reshape(b, nw * WARPK, h, d)[:, :n], scale.permute(0, 3, 1, 2).reshape(
        b, h, nw * K_THREADS
    )


def quant_v_per_channel(v: Tensor) -> tuple[Tensor, Tensor]:
    """FP8 (e4m3) V codes ``[B, L, H, D]`` and per-channel scales ``[B, H, D]``.

    An all-zero channel keeps its zero scale and gets zero codes instead of ``0 / 0``.
    """
    scale = v.float().abs().amax(dim=1) / FP8_MAX  # [B, H, D]
    divisor = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = (v.float() / divisor[:, None]).to(torch.float8_e4m3fn)
    return codes, scale


def dequant_q(codes: Tensor, scale: Tensor) -> Tensor:
    b, n, h, d = codes.shape
    nw = -(-n // WARPQ)
    s = scale.view(b, h, nw, Q_THREADS).permute(0, 2, 3, 1)  # [B, nw, t, H]
    x = torch.zeros(b, nw * WARPQ, h, d, dtype=torch.float32, device=codes.device)
    x[:, :n] = codes.float()
    return (x.view(b, nw, 2, Q_THREADS, h, d) * s[:, :, None, :, :, None]).reshape(
        b, nw * WARPQ, h, d
    )[:, :n]


def dequant_k(codes: Tensor, scale: Tensor) -> Tensor:
    b, n, h, d = codes.shape
    nw = -(-n // WARPK)
    s = scale.view(b, h, nw, K_THREADS).permute(0, 2, 3, 1)
    x = torch.zeros(b, nw * WARPK, h, d, dtype=torch.float32, device=codes.device)
    x[:, :n] = codes.float()
    return (
        x.view(b, nw, WARPK // 8, K_THREADS, 2, h, d) * s[:, :, None, :, None, :, None]
    ).reshape(b, nw * WARPK, h, d)[:, :n]


def attention_fp64(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Exact (fp64) non-causal attention, ``[B, L, H, D]``, scale ``D ** -0.5``."""
    qd, kd, vd = q.double(), k.double(), v.double()
    s = torch.einsum("blhd,bshd->bhls", qd, kd) * (q.shape[-1] ** -0.5)
    return torch.einsum("bhls,bshd->blhd", s.softmax(-1), vd)


def attention_quantised(q: Tensor, k: Tensor, v: Tensor, *, smooth: bool = True) -> Tensor:
    """What the quantisers alone do to attention: dequantised Q, K, V in fp64 attention.

    This isolates quantisation error from the kernel's own accumulation order: the real
    kernel's error is compared against this and against the BF16 backend.
    """
    kk = smooth_k(k) if smooth else k
    qc, qs = quant_q_per_thread(q)
    kc, ks = quant_k_per_thread(kk)
    vc, vs = quant_v_per_channel(v)
    return attention_fp64(dequant_q(qc, qs), dequant_k(kc, ks), vc.float() * vs[:, None])
