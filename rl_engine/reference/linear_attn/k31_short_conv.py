# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch golden of the Kimi-K3.1 KDA q/k/v short convolution (``k31-kda-short-conv-v1``).

Depthwise causal conv1d (kernel size K, no bias) + SiLU over packed sequences. Every FP32 step
is a separate torch op, so each result is rounded exactly like the CUDA kernel's explicit
``__fmul_rn`` / ``__fadd_rn`` / ``__fdiv_rn`` chain; ``tests/ops/linear_attn`` compares the
kernel against this module bytewise.

Forward, per channel, with ``window[j] = x[t - (K-1) + j]`` (positions before the sequence come
from the conv state, zero without one)::

    acc = 0;  acc = acc + w[j] * window[j]  for j = 0 .. K-1
    y   = bf16(acc / (1 + exp2(acc * -log2e)))

Backward (``e = exp2(acc * -log2e)``, ``s = 1 / (1 + e)``)::

    dacc[t] = dy[t] * (s * (1 + acc * (1 - s)))
    dx[t]   = sum_k w[k] * dacc[t + K-1-k]          (k ascending, nothing past the sequence end)
    dW[c,k] = sum_t dacc[t] * window_t[k]

``dW`` is summed per tile of :data:`BWD_TILE` tokens (tiles restart at every sequence, tokens
ascending), then over all tiles in order with :func:`tree_sum_tiles`.
"""

from __future__ import annotations

import torch

__all__ = [
    "BWD_TILE",
    "short_conv_bwd_reference",
    "short_conv_decode_reference",
    "short_conv_reference",
    "tree_sum_tiles",
]

#: Tokens per dW partial tile (kBwdTile in k31_kda_short_conv.cu).
BWD_TILE = 256
_NEG_LOG2E = -1.44269504088896340736


def _bounds(cu_seqlens) -> list[int]:
    return [int(v) for v in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)]


def _exp_neg(acc: torch.Tensor) -> torch.Tensor:
    """exp(-acc) as exp2(acc * -log2(e)): one rounded FP32 product, then exp2."""
    return torch.exp2(acc * _NEG_LOG2E)


def _silu(acc: torch.Tensor) -> torch.Tensor:
    return acc / (1.0 + _exp_neg(acc))


def _acc(raw: torch.Tensor, wf: torch.Tensor, length: int) -> torch.Tensor:
    """``raw`` [K-1+L, C] FP32 window source -> acc [L, C], taps in ascending order."""
    acc = torch.zeros(length, raw.shape[1], dtype=torch.float32, device=raw.device)
    for k in range(wf.shape[1]):
        acc = acc + wf[:, k] * raw[k : k + length]
    return acc


def _raw(x_seq: torch.Tensor, state_seq: torch.Tensor | None, K: int) -> torch.Tensor:
    """Raw inputs [K-1+L, C] (BF16): the sequence's conv state followed by its tokens."""
    C = x_seq.shape[1]
    if state_seq is None:
        hist = torch.zeros(K - 1, C, dtype=x_seq.dtype, device=x_seq.device)
    else:
        hist = state_seq.transpose(0, 1)
    return torch.cat([hist, x_seq], dim=0)


def short_conv_reference(x, weight, cu_seqlens, initial_state=None):
    """Packed prefill golden: ``(y [T, C], final_state [N, C, K-1])``."""
    bounds = _bounds(cu_seqlens)
    N, K = len(bounds) - 1, weight.shape[1]
    wf = weight.float()
    y = torch.empty_like(x)
    fin = torch.empty(N, x.shape[1], K - 1, dtype=x.dtype, device=x.device)
    for s in range(N):
        a, b = bounds[s], bounds[s + 1]
        raw = _raw(x[a:b], None if initial_state is None else initial_state[s], K)
        y[a:b] = _silu(_acc(raw.float(), wf, b - a)).to(x.dtype)
        fin[s] = raw[raw.shape[0] - (K - 1) :].transpose(0, 1)
    return y, fin


def short_conv_decode_reference(x, weight, state_pool, slots):
    """One token per sequence; ``state_pool`` [S, C, K-1] is updated in place; returns y [N, C]."""
    K = weight.shape[1]
    wf = weight.float()
    win = torch.cat([state_pool[slots], x[:, :, None]], dim=2)  # [N, C, K] raw
    winf = win.float()
    acc = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for k in range(K):
        acc = acc + wf[None, :, k] * winf[:, :, k]
    state_pool[slots] = win[:, :, 1:]
    return _silu(acc).to(x.dtype)


def tree_sum_tiles(parts: torch.Tensor) -> torch.Tensor:
    """Adjacent-pair tree over axis 0: ``n -> ceil(n / 2)``, an odd last element is carried."""
    while parts.shape[0] > 1:
        n = parts.shape[0]
        h = n // 2
        merged = parts[0 : 2 * h : 2] + parts[1 : 2 * h : 2]
        parts = torch.cat([merged, parts[n - 1 :]], dim=0) if n % 2 else merged
    return parts[0]


def short_conv_bwd_reference(x, weight, cu_seqlens, dy, initial_state=None):
    """Backward golden of the packed prefill: ``(dx [T, C], dw [C, K])`` (dw in weight dtype)."""
    bounds = _bounds(cu_seqlens)
    N, K = len(bounds) - 1, weight.shape[1]
    C, dev = x.shape[1], x.device
    wf = weight.float()
    dx = torch.zeros_like(x)
    tiles = []
    for s in range(N):
        a, b = bounds[s], bounds[s + 1]
        L = b - a
        if L == 0:
            continue
        raw = _raw(x[a:b], None if initial_state is None else initial_state[s], K).float()
        acc = _acc(raw, wf, L)
        e = _exp_neg(acc)
        sg = 1.0 / (1.0 + e)
        dacc = dy[a:b].float() * (sg * (1.0 + acc * (1.0 - sg)))
        dpad = torch.cat([dacc, torch.zeros(K - 1, C, dtype=torch.float32, device=dev)], dim=0)
        dxa = torch.zeros(L, C, dtype=torch.float32, device=dev)
        for k in range(K):
            dxa = dxa + wf[:, k] * dpad[K - 1 - k : K - 1 - k + L]
        dx[a:b] = dxa.to(x.dtype)
        nt = (L + BWD_TILE - 1) // BWD_TILE
        part = torch.zeros(nt, C, K, dtype=torch.float32, device=dev)
        base = torch.arange(nt, device=dev) * BWD_TILE
        taps = torch.arange(K, device=dev)
        for j in range(BWD_TILE):
            idx = base + j
            valid = idx < L
            ic = idx.clamp(max=L - 1)
            win = raw[ic[:, None] + taps[None, :]]  # [nt, K, C]: x[t - (K-1) + k]
            prod = dacc[ic][:, :, None] * win.transpose(1, 2)
            part = torch.where(valid[:, None, None], part + prod, part)
        tiles.append(part)
    if not tiles:
        return dx, torch.zeros_like(weight)
    dw = tree_sum_tiles(torch.cat(tiles, dim=0)).to(weight.dtype)
    return dx, dw
