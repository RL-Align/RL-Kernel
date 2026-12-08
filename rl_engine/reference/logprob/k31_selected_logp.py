# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Golden of the ``k31-selected-logp-v1`` statistics (RFC #924 item 26).

Replays, from the kernel's FP32 logits, every step after the LM-head GEMM of
``csrc/cuda/logprob/fused_linear_logp_sm90.cu``: the per-split online softmax, the
ascending split fold and the epilogue. Run it on CUDA: ``torch.exp`` / ``torch.log`` there
are libdevice ``expf`` / ``logf``, the functions the kernel calls (CPU differs in the last
bit). The GEMM itself (tensor-core MMA) is not replayed; its logits are checked against an
FP64 reference and for batch/TP invariance instead.

Per row, with ``z' = z * fp32(1 / T)`` when a temperature is given::

    tile k (64 columns), in a split's ascending order:
        m_k = max(z'),  e_c = expf(z'_c - m_k),  s_k = halving sum of e (o = 32, 16, ..., 1)
        M'  = max(M, m_k)
        S   = fma(S, expf(M - M'), s_k * expf(m_k - M'))   (first tile: S = s_k)
    split partials: (M, S, z'_target if the split holds the target else 0)
    fold, splits ascending:
        M   = max over splits
        S   = fma(S_j, expf(M_j - M), S)
        lse = M + logf(S),  logp = min(z'_target - lse, 0)

The two ``fma`` are written with ``__fmaf_rn`` / ``__fmul_rn`` in the kernel. They are what
nvcc (CUDA 13.0, ``-fmad=true``) had contracted the original ``S * e_old + s * e_new`` /
``S += s_j * e_j`` into (measured on H200; the other orders mismatch on 15-37 % of the split
sums), so spelling them out did not change the bytes. They are emulated in FP64: the product
is exact, and a double rounding of the sum would need it to fall within 2^-53 of an FP32
midpoint.

Backward (``g = dL/dlogp``; lse carries no gradient)::

    p_c  = expf(z'_c - lse)
    d_c  = g * (1 - p_c) at the target, g * (-p_c) elsewhere   (0 rows for inactive tokens)
    dz_c = bf16(d_c [* fp32(1 / T)])
"""

from __future__ import annotations

import torch
from torch import Tensor

TILE = 64
NUM_SPLITS = 64


def _fma(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    return (a.double() * b.double() + c.double()).float()


def _halve(x: Tensor) -> Tensor:
    while x.shape[-1] > 1:
        o = x.shape[-1] // 2
        x = x[..., :o] + x[..., o:]
    return x[..., 0]


def inverse_temperature(temperature: Tensor | None, n: int, device) -> Tensor | None:
    if temperature is None:
        return None
    t = temperature.to(device=device, dtype=torch.float32).reshape(-1)
    if t.numel() == 1:
        t = t.expand(n)
    return 1.0 / t


def scaled_logits(z: Tensor, inv_t: Tensor | None) -> Tensor:
    z = z.float()
    return z if inv_t is None else z * inv_t[:, None]


def split_partials(
    z: Tensor,
    targets: Tensor,
    *,
    n_split: int,
    vocab_start: int = 0,
    temperature: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(m, s, zt)`` FP32 ``[n_split, n]`` of a shard's logits ``z [n, V_shard]``."""
    n, v = z.shape
    if v % (n_split * TILE):
        raise ValueError(f"{v} columns do not form {n_split} splits of whole {TILE}-column tiles")
    tiles = v // (n_split * TILE)
    zp = scaled_logits(z, inverse_temperature(temperature, n, z.device))
    x = zp.view(n, n_split, tiles, TILE)
    tmax = x.amax(-1)  # [n, split, tile]
    tsum = _halve(torch.exp(x - tmax[..., None]))
    m = torch.full((n, n_split), float("-inf"), dtype=torch.float32, device=z.device)
    s = torch.zeros((n, n_split), dtype=torch.float32, device=z.device)
    for k in range(tiles):
        tm, ts = tmax[:, :, k], tsum[:, :, k]
        new = torch.maximum(m, tm)
        e_old = torch.exp(m - new)
        e_new = torch.exp(tm - new)
        s = _fma(s, e_old, ts * e_new)
        m = new
    local = targets.long() - vocab_start
    owned = (local >= 0) & (local < v)
    zt_val = zp.gather(1, local.clamp(0, v - 1)[:, None]).squeeze(1)
    zt = torch.zeros((n, n_split), dtype=torch.float32, device=z.device)
    split_of = local.clamp(0, v - 1) // (tiles * TILE)
    zt.scatter_(1, split_of[:, None], torch.where(owned, zt_val, 0.0)[:, None])
    return m.T.contiguous(), s.T.contiguous(), zt.T.contiguous()


def combine(m: Tensor, s: Tensor, zt: Tensor) -> tuple[Tensor, Tensor]:
    """``(logp, lse)`` from ``[n_split, n]`` partials folded in ascending split order."""
    big_m = m.amax(0)
    acc = torch.zeros_like(big_m)
    z = torch.zeros_like(big_m)
    for j in range(m.shape[0]):
        e = torch.exp(m[j] - big_m)
        acc = _fma(s[j], e, acc)
        z = z + zt[j]
    lse = big_m + torch.log(acc)
    return torch.minimum(z - lse, torch.zeros_like(z)), lse


def selected_logp(
    z: Tensor,
    targets: Tensor,
    *,
    temperature: Tensor | None = None,
    tp_size: int = 1,
) -> tuple[Tensor, Tensor]:
    """Golden ``(logp, lse)`` from full FP32 logits, computed as ``tp_size`` vocab shards."""
    n, v = z.shape
    width = v // tp_size
    parts = [
        split_partials(
            z[:, r * width : (r + 1) * width],
            targets,
            n_split=NUM_SPLITS // tp_size,
            vocab_start=r * width,
            temperature=temperature,
        )
        for r in range(tp_size)
    ]
    m, s, zt = (torch.cat([p[i] for p in parts], 0) for i in range(3))
    return combine(m, s, zt)


def backward_dz(
    z: Tensor,
    targets: Tensor,
    lse: Tensor,
    grad: Tensor,
    *,
    temperature: Tensor | None = None,
    vocab_start: int = 0,
) -> Tensor:
    """BF16 ``dL/dz`` of a shard ``z [n, V_shard]`` (unscaled FP32 logits)."""
    n, v = z.shape
    inv_t = inverse_temperature(temperature, n, z.device)
    p = torch.exp(scaled_logits(z, inv_t) - lse.float()[:, None])
    g = grad.float()
    d = p * (-g)[:, None]
    local = targets.long() - vocab_start
    owned = (local >= 0) & (local < v)
    rows = torch.nonzero(owned).squeeze(1)
    cols = local[rows]
    d[rows, cols] = g[rows] * (1.0 - p[rows, cols])
    if inv_t is not None:
        d = d * inv_t[:, None]
    return d.to(torch.bfloat16)


__all__ = ["NUM_SPLITS", "TILE", "backward_dz", "combine", "selected_logp", "split_partials"]
