# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1-Pro strict DSA sparse attention forward (RFC #924 item 17).

Gathers exactly the key/value rows that the top-2048 selection (item 16) names and runs a
fixed-order FP32 sparse MLA forward, numeric profile ``k31-sparse-attn-tree-fp32-v2``: the
selected ids are put in canonical ascending order first, then a fold-halves tree over the
head dimension, an adjacent-pair tree over the ``max(32, next_pow2(n_valid))`` canonical
slots, and one IEEE division at the end. The bits depend on the set of selected ids, not on
their order or on the padding width. The full operation order is documented in
``rl_engine/reference/attention/dsa_sparse_attention.py`` and
``csrc/cuda/attention/k31_dsa_sparse_fwd.cu``.

Inputs: ``q [T, H, Dq]``, ``k [S, Hkv, Dq]``, ``v [S, Hkv, Dv]`` (BF16, FP16 or FP32; last
dim contiguous), ``topk_indices [T, K]`` integer ids in any order with ``-1`` padding.
:func:`dsa_sparse_attention_fwd_paged` reads a paged latent cache
``[num_blocks, block_size, 576]`` through ``block_table`` without a gather copy.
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
    canonicalize_paged_ids,
    dsa_sparse_attention_golden,
    dsa_sparse_attention_golden_canonical,
    paged_slot_ids,
)

__all__ = [
    "SPARSE_ATTN_PROFILE",
    "SPARSE_ATTN_IMPLS",
    "dsa_sparse_attention_fwd",
    "dsa_sparse_attention_fwd_paged",
    "latent_kv",
    "paged_latent_view",
    "sparse_attention_workspace",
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


def paged_latent_view(kv_cache: Tensor) -> tuple[Tensor, int]:
    """Flat ``[num_blocks * block_size, D]`` view of a paged cache, and ``block_size``.

    ``kv_cache`` is ``[num_blocks, block_size, D]`` or ``[num_blocks, block_size, 1, D]``
    with contiguous rows; blocks must be evenly spaced by ``block_size`` rows (true for any
    allocated cache, and for a ``[..., :D]`` slice of a wider one). No copy.
    """
    if kv_cache.dim() == 4:
        if kv_cache.shape[2] != 1:
            raise ValueError(f"4-D kv_cache must be [N, B, 1, D], got {tuple(kv_cache.shape)}")
        kv_cache = kv_cache.squeeze(2)
    if kv_cache.dim() != 3:
        raise ValueError(f"kv_cache must be [N, B, D], got {tuple(kv_cache.shape)}")
    nb, bs, d = kv_cache.shape
    st0, st1, st2 = kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)
    if st2 != 1:
        raise ValueError("kv_cache rows must be contiguous")
    if nb > 1 and st0 != bs * st1:
        raise ValueError(
            f"kv_cache blocks are not evenly spaced (stride {st0} != block_size {bs} x row "
            f"stride {st1}); a flat zero-copy view is impossible"
        )
    flat = kv_cache.as_strided((nb * bs, d), (st1, 1), kv_cache.storage_offset())
    return flat, bs


def sparse_attention_workspace(
    tokens: int, heads: int, kv_heads: int, topk: int, dv: int, device: torch.device
) -> Tensor:
    """Preallocated workspace for :func:`dsa_sparse_attention_fwd` (CUDA graphs).

    Sized for these shapes on ``device``; a call with these shapes (or fewer tokens) and
    ``workspace=`` allocates nothing but its outputs (nothing at all with ``out=``).
    """
    from rl_engine.backends.cuda.attention.k31_dsa_sparse_fwd import backend

    with torch.cuda.device(device):
        nbytes = backend().k31_dsa_sparse_fwd_workspace_bytes(tokens, heads, kv_heads, topk, dv)
    return torch.empty(nbytes, dtype=torch.uint8, device=device)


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


def _check_paged_ids(
    idx: Tensor, block_table: Tensor, token_req: Tensor, block_size: int, total_slots: int
) -> None:
    """Fail closed on logical ids that are not ``-1`` and have no legal physical row, on bad
    request ids and on a logical id repeated within one row."""
    if idx.numel() == 0:
        return
    if bool(((token_req < 0) | (token_req >= block_table.shape[0])).any()):
        raise ValueError("token_req holds request ids outside the block_table")
    rows = paged_slot_ids(idx, block_table, token_req, block_size, total_slots)
    if bool(((idx < -1) | ((idx >= 0) & (rows < 0))).any()):
        raise ValueError(
            "topk_indices holds logical ids with no physical row (past the block_table, a "
            "negative block entry or outside the cache)"
        )
    _check_ids(idx, torch.iinfo(torch.int32).max)


def _run_cuda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    idx: Tensor,
    scale: float,
    block_table: Tensor | None,
    token_req: Tensor | None,
    block_size: int,
    workspace: Tensor | None,
    out: tuple[Tensor, Tensor] | None,
) -> tuple[Tensor, Tensor]:
    if not q.is_cuda:
        raise ValueError("impl='cuda' requires CUDA tensors")
    if torch.version.hip is not None:
        raise ValueError(f"{SPARSE_ATTN_PROFILE} has no ROCm build")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must have a contiguous last dim")
    from rl_engine.backends.cuda.attention.k31_dsa_sparse_fwd import backend

    def i32(t: Tensor | None) -> Tensor | None:
        return None if t is None else t.to(torch.int32).contiguous()

    o_out, lse_out = out if out is not None else (None, None)
    o, lse = backend().k31_dsa_sparse_fwd(
        q,
        k,
        v,
        i32(idx),
        float(scale),
        None if block_table is None else block_table.to(torch.int32),
        i32(token_req),
        int(block_size),
        workspace,
        o_out,
        lse_out,
    )
    return o, lse


def dsa_sparse_attention_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    topk_indices: Tensor,
    *,
    scale: float,
    impl: str = "cuda",
    check_indices: bool = True,
    workspace: Tensor | None = None,
    out: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Strict sparse attention over the selected keys: ``(o FP32 [T, H, Dv], lse FP32 [T, H])``.

    ``impl="cuda"`` runs the CUDA kernel, ``impl="golden"`` the PyTorch golden (any device);
    on one GPU the two are bitwise equal. ``check_indices`` (default on) rejects ids outside
    ``[-1, S)`` and key ids repeated within a row, with device syncs; with it off, out-of-range
    ids are padding. CUDA graphs: pass ``check_indices=False``, int32 contiguous
    ``topk_indices``, a :func:`sparse_attention_workspace` and ``out=(o, lse)``; the call
    then neither allocates nor synchronizes.
    """
    _check(q, k, v, topk_indices, scale, impl)
    if check_indices:
        _check_ids(topk_indices, k.shape[0])
    if impl == "golden":
        with torch.no_grad():
            return dsa_sparse_attention_golden(q, k, v, topk_indices, scale=float(scale))
    return _run_cuda(q, k, v, topk_indices, scale, None, None, 1, workspace, out)


def dsa_sparse_attention_fwd_paged(
    q: Tensor,
    kv_cache: Tensor,
    topk_indices: Tensor,
    block_table: Tensor,
    token_req: Tensor,
    *,
    scale: float,
    kv_lora_rank: int = 512,
    impl: str = "cuda",
    check_indices: bool = True,
    workspace: Tensor | None = None,
    out: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Absorbed-MLA sparse attention over a paged latent cache, without a gather copy.

    ``kv_cache [num_blocks, block_size, 576]`` (or ``[..., 1, 576]``), ``block_table
    [R, max_blocks]`` int physical block ids, ``token_req [T]`` the request of each query
    row, ``topk_indices [T, K]`` logical ids (positions in that request's sequence) with
    ``-1`` padding. Logical ids are sorted before the block lookup, so the bits equal the
    packed layout with the same keys whatever the block placement.
    """
    flat, block_size = paged_latent_view(kv_cache)
    k, v = latent_kv(flat, kv_lora_rank)
    _check(q, k, v, topk_indices, scale, impl)
    if block_table.dim() != 2 or block_table.is_floating_point():
        raise ValueError("block_table must be an integer [R, max_blocks] tensor")
    if token_req.dim() != 1 or token_req.shape[0] != q.shape[0] or token_req.is_floating_point():
        raise ValueError("token_req must be an integer [T] tensor")
    if check_indices:
        _check_paged_ids(topk_indices, block_table, token_req, block_size, flat.shape[0])
    if impl == "golden":
        with torch.no_grad():
            rows, _ = canonicalize_paged_ids(
                topk_indices, block_table, token_req, block_size, flat.shape[0]
            )
            return dsa_sparse_attention_golden_canonical(q, k, v, rows, scale=float(scale))
    return _run_cuda(
        q, k, v, topk_indices, scale, block_table, token_req, block_size, workspace, out
    )
