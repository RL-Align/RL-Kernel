# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1-Pro strict DSA sparse attention forward (RFC #924 item 17).

Gathers exactly the key/value rows that the top-2048 selection (item 16) names and runs a
fixed-order FP32 sparse MLA forward, numeric profile ``k31-sparse-attn-tree-fp32-v1``:
fold-halves trees over the head dimension and over the slot axis in top-k slot order, one
IEEE division at the end. The full operation order is documented in
``rl_engine/reference/attention/dsa_sparse_attention.py`` and
``csrc/cuda/attention/k31_dsa_sparse_fwd.cu``.

Inputs: ``q [T, H, Dq]``, ``k [S, Hkv, Dq]``, ``v [S, Hkv, Dv]`` (BF16, FP16 or FP32; last
dim contiguous), ``topk_indices [T, K]`` integer ids in slot order with ``-1`` padding.
Outputs: pre-gate ``o`` FP32 ``[T, H, Dv]`` and ``lse`` FP32 ``[T, H]``, the pair the item 18
backward (``k31_dsa_sparse_bwd``) takes as ``pre_gate_o`` and ``lse``. The output gate and
the BF16 cast belong to the gated MLA output (item 14).

Two MLA layouts: non-absorbed (``Hkv == H``, ``k [S, H, 192]``, ``v [S, H, 128]``) and
absorbed latent (``Hkv == 1``, :func:`latent_kv` views of the ``[S, 576]`` latent cache).
The softmax scale is always passed explicitly (K3.1: ``192 ** -0.5`` in both layouts).

This is the forward only: it records no autograd graph and refuses inputs that require grad
while grad mode is on; training uses the item 18 autograd function. The top-k ids are a
frozen discrete decision (no gradient), matching the item 18 frozen-indexer policy.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from rl_engine.reference.attention.dsa_sparse_attention import (
    SPARSE_ATTN_PROFILE,
    dsa_sparse_attention_golden,
)

__all__ = [
    "SPARSE_ATTN_PROFILE",
    "SPARSE_ATTN_IMPLS",
    "dsa_sparse_attention_fwd",
    "latent_kv",
]

SPARSE_ATTN_IMPLS = ("cuda", "golden")
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def latent_kv(latent: Tensor, kv_lora_rank: int = 512) -> tuple[Tensor, Tensor]:
    """Absorbed-MLA ``(k, v)`` views of a latent cache ``[S, kv_lora_rank + rope]``.

    ``k = latent[:, None, :]`` (``[S, 1, 576]`` for K3.1) and ``v = latent[:, None,
    :kv_lora_rank]``; no copy, the kernel reads the selected latent rows in place.
    """
    if latent.dim() != 2 or latent.shape[1] <= kv_lora_rank:
        raise ValueError(f"latent must be [S, {kv_lora_rank} + rope], got {tuple(latent.shape)}")
    if latent.stride(1) != 1:
        raise ValueError("latent rows must be contiguous")
    k = latent.unsqueeze(1)
    return k, k[..., :kv_lora_rank]


def _check(q: Tensor, k: Tensor, v: Tensor, idx: Tensor, scale: float, impl: str) -> None:
    if impl not in SPARSE_ATTN_IMPLS:
        raise ValueError(f"unknown impl {impl!r}; expected one of {SPARSE_ATTN_IMPLS}")
    if not (isinstance(scale, (int, float)) and math.isfinite(float(scale))):
        raise ValueError(f"scale must be a finite float, got {scale!r}")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3 or idx.dim() != 2:
        raise ValueError("expected q [T, H, Dq], k [S, Hkv, Dq], v [S, Hkv, Dv], idx [T, K]")
    if q.dtype not in _DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"q, k, v must share one of {_DTYPES}, got {q.dtype}/{k.dtype}/{v.dtype}")
    if idx.is_floating_point() or idx.dtype == torch.bool:
        raise ValueError("topk_indices must be an integer tensor (a frozen discrete selection)")
    if idx.requires_grad:
        raise ValueError("topk_indices must not require grad (frozen indexer policy)")
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        raise RuntimeError(
            "dsa_sparse_attention_fwd is forward-only; use the item 18 autograd function for "
            "training or call it under torch.no_grad()"
        )
    if idx.shape[0] != q.shape[0]:
        raise ValueError("topk_indices must have one row per query row")
    h, hkv = q.shape[1], k.shape[1]
    if k.shape[0] != v.shape[0] or v.shape[1] != hkv or k.shape[2] != q.shape[2]:
        raise ValueError("k/v shapes do not match q")
    if hkv < 1 or h % hkv:
        raise ValueError(f"H={h} must be a multiple of Hkv={hkv}")
    devices = {q.device, k.device, v.device, idx.device}
    if len(devices) != 1:
        raise ValueError(f"all inputs must be on one device, got {devices}")


def _check_ids(idx: Tensor, s_kv: int) -> None:
    """Fail closed on ids that are neither a key of the table nor ``-1`` padding, and on a
    key id repeated within one row (it would be counted twice in the softmax)."""
    if idx.numel() == 0:
        return
    bad = (idx < -1) | (idx >= s_kv)
    if bool(bad.any()):
        raise ValueError(f"topk_indices holds ids outside [-1, {s_kv}) (key table size {s_kv})")
    if idx.shape[-1] > 1:
        ids = idx.sort(dim=-1).values
        dup = (ids[:, 1:] == ids[:, :-1]) & (ids[:, 1:] >= 0)
        if bool(dup.any()):
            raise ValueError("topk_indices repeats a key id within one row")


def dsa_sparse_attention_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    topk_indices: Tensor,
    *,
    scale: float,
    impl: str = "cuda",
    check_indices: bool = True,
) -> tuple[Tensor, Tensor]:
    """Strict sparse attention over the selected keys: ``(o FP32 [T, H, Dv], lse FP32 [T, H])``.

    ``impl="cuda"`` runs the CUDA kernel, ``impl="golden"`` the PyTorch golden (any device);
    on one GPU the two are bitwise equal. ``check_indices`` (default on) rejects ids outside
    ``[-1, S)`` and key ids repeated within a row, with device syncs; with it off out-of-range
    slots are treated as padding.
    """
    _check(q, k, v, topk_indices, scale, impl)
    if check_indices:
        _check_ids(topk_indices, k.shape[0])
    if impl == "golden":
        with torch.no_grad():
            return dsa_sparse_attention_golden(q, k, v, topk_indices, scale=float(scale))
    if not q.is_cuda:
        raise ValueError("impl='cuda' requires CUDA tensors")
    if torch.version.hip is not None:
        raise ValueError(f"{SPARSE_ATTN_PROFILE} has no ROCm build")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must have a contiguous last dim")
    from rl_engine.backends.cuda.attention.k31_dsa_sparse_fwd import backend

    idx32 = topk_indices.to(torch.int32).contiguous()
    o, lse = backend().k31_dsa_sparse_fwd(q, k, v, idx32, float(scale))
    return o, lse
