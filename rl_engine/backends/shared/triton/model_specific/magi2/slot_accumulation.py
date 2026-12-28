# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic zero-atomic Triton kernels for MAGI-2 slot accumulation (RFC #1114 row 16)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_BLOCK_D = 256

if HAS_TRITON:

    @triton.jit
    def _token_gather_fwd_kernel(
        X_HEADS,
        GATHER_IDS,
        PERM,
        X_SORTED,
        SEQ_LEN,
        NUM_HEADS,
        TOP_K,
        D_HEAD,
        BLOCK_D: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        flat = tl.load(PERM + r).to(tl.int64)
        head = flat // (SEQ_LEN * TOP_K)
        src_tok = tl.load(GATHER_IDS + r).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D_HEAD
        src_off = (src_tok * NUM_HEADS + head) * D_HEAD + cols
        vals = tl.load(X_HEADS + src_off, mask=mask, other=0.0)
        tl.store(X_SORTED + r * D_HEAD + cols, vals.to(X_SORTED.dtype.element_ty), mask=mask)

    @triton.jit
    def _token_gather_bwd_kernel(
        DX_SORTED,
        INV,
        DX_HEADS,
        SEQ_LEN,
        NUM_HEADS,
        TOP_K,
        D_HEAD,
        BLOCK_D: tl.constexpr,
    ):
        # Grid: (S * H, cdiv(D_HEAD, BLOCK_D))
        idx = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        tok = idx // NUM_HEADS
        head = idx - tok * NUM_HEADS
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D_HEAD
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        flat_base = (head * SEQ_LEN + tok) * TOP_K
        # Strict canonical ascending slot order k = 0..TOP_K-1 (zero atomics).
        for k in range(TOP_K):
            r = tl.load(INV + flat_base + k).to(tl.int64)
            vals = tl.load(DX_SORTED + r * D_HEAD + cols, mask=mask, other=0.0).to(tl.float32)
            acc += vals
        dst_off = (tok * NUM_HEADS + head) * D_HEAD + cols
        tl.store(DX_HEADS + dst_off, acc.to(DX_HEADS.dtype.element_ty), mask=mask)

    @triton.jit
    def _slot_accumulate_fwd_kernel(
        EXPERT_OUT,
        INV,
        WEIGHTS,
        OUT,
        SEQ_LEN,
        NUM_HEADS,
        TOP_K,
        D_HEAD,
        BLOCK_D: tl.constexpr,
    ):
        # Grid: (S * H, cdiv(D_HEAD, BLOCK_D))
        idx = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        tok = idx // NUM_HEADS
        head = idx - tok * NUM_HEADS
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D_HEAD
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        flat_base = (head * SEQ_LEN + tok) * TOP_K
        # Strict canonical ascending slot order k = 0..TOP_K-1 in FP32 (zero atomics).
        for k in range(TOP_K):
            r = tl.load(INV + flat_base + k).to(tl.int64)
            w = tl.load(WEIGHTS + flat_base + k).to(tl.float32)
            vals = tl.load(EXPERT_OUT + r * D_HEAD + cols, mask=mask, other=0.0).to(tl.float32)
            acc += w * vals
        dst_off = (tok * NUM_HEADS + head) * D_HEAD + cols
        tl.store(OUT + dst_off, acc.to(OUT.dtype.element_ty), mask=mask)

    @triton.jit
    def _slot_accumulate_bwd_expert_kernel(
        GRAD_OUT,
        PERM,
        WEIGHTS,
        D_EXPERT_OUT,
        SEQ_LEN,
        NUM_HEADS,
        TOP_K,
        D_HEAD,
        BLOCK_D: tl.constexpr,
    ):
        # Bijective scatter: one program per sorted row r (zero atomics).
        r = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        flat = tl.load(PERM + r).to(tl.int64)
        row_pairs = SEQ_LEN * TOP_K
        head = flat // row_pairs
        rem = flat - head * row_pairs
        tok = rem // TOP_K
        w = tl.load(WEIGHTS + flat).to(tl.float32)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D_HEAD
        go_off = (tok * NUM_HEADS + head) * D_HEAD + cols
        go = tl.load(GRAD_OUT + go_off, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            D_EXPERT_OUT + r * D_HEAD + cols,
            (w * go).to(D_EXPERT_OUT.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _slot_accumulate_bwd_weights_kernel(
        GRAD_OUT,
        EXPERT_OUT,
        INV,
        D_WEIGHTS,
        SEQ_LEN,
        NUM_HEADS,
        TOP_K,
        D_HEAD,
        BLOCK_D: tl.constexpr,
    ):
        # One program per (head, tok, slot) -> deterministic FP32 dot product (zero atomics).
        flat = tl.program_id(0).to(tl.int64)
        row_pairs = SEQ_LEN * TOP_K
        head = flat // row_pairs
        rem = flat - head * row_pairs
        tok = rem // TOP_K
        r = tl.load(INV + flat).to(tl.int64)
        go_base = (tok * NUM_HEADS + head) * D_HEAD
        eo_base = r * D_HEAD
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for d0 in range(0, D_HEAD, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D_HEAD
            go = tl.load(GRAD_OUT + go_base + cols, mask=mask, other=0.0).to(tl.float32)
            eo = tl.load(EXPERT_OUT + eo_base + cols, mask=mask, other=0.0).to(tl.float32)
            acc += go * eo
        tl.store(D_WEIGHTS + flat, tl.sum(acc, axis=0))


def _require_triton() -> None:
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for MAGI-2 slot accumulation kernels")


def token_gather_fwd(
    x_heads: torch.Tensor,
    gather_ids: torch.Tensor,
    perm: torch.Tensor,
    *,
    top_k: int,
) -> torch.Tensor:
    """Gather ``x_heads (S, H, D)`` into sorted routed rows ``(P, D)`` without atomics."""
    _require_triton()
    seq_len, num_heads, d_head = x_heads.shape
    num_rows = int(gather_ids.shape[0])
    out = torch.empty((num_rows, d_head), device=x_heads.device, dtype=x_heads.dtype)
    if num_rows == 0:
        return out
    grid = (num_rows, triton.cdiv(d_head, _BLOCK_D))
    _token_gather_fwd_kernel[grid](
        x_heads,
        gather_ids,
        perm,
        out,
        seq_len,
        num_heads,
        top_k,
        d_head,
        BLOCK_D=_BLOCK_D,
    )
    return out


def token_gather_bwd(
    dx_sorted: torch.Tensor,
    inv: torch.Tensor,
    *,
    seq_len: int,
    num_heads: int,
    top_k: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Accumulate ``dx_sorted (P, D)`` into ``dx_heads (S, H, D)`` in ascending slot order."""
    _require_triton()
    d_head = dx_sorted.shape[1]
    out = torch.empty((seq_len, num_heads, d_head), device=dx_sorted.device, dtype=out_dtype)
    if seq_len == 0 or num_heads == 0:
        return out
    grid = (seq_len * num_heads, triton.cdiv(d_head, _BLOCK_D))
    _token_gather_bwd_kernel[grid](
        dx_sorted,
        inv,
        out,
        seq_len,
        num_heads,
        top_k,
        d_head,
        BLOCK_D=_BLOCK_D,
    )
    return out


def slot_accumulate_fwd(
    expert_out: torch.Tensor,
    inv: torch.Tensor,
    weights: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Weighted FP32 accumulation of ``expert_out (P, D)`` in ascending slot order."""
    _require_triton()
    num_heads, seq_len, top_k = weights.shape
    d_head = expert_out.shape[1]
    out = torch.empty((seq_len, num_heads, d_head), device=expert_out.device, dtype=out_dtype)
    if seq_len == 0 or num_heads == 0:
        return out
    grid = (seq_len * num_heads, triton.cdiv(d_head, _BLOCK_D))
    _slot_accumulate_fwd_kernel[grid](
        expert_out,
        inv,
        weights,
        out,
        seq_len,
        num_heads,
        top_k,
        d_head,
        BLOCK_D=_BLOCK_D,
    )
    return out


def slot_accumulate_bwd(
    grad_out: torch.Tensor,
    expert_out: torch.Tensor,
    perm: torch.Tensor,
    inv: torch.Tensor,
    weights: torch.Tensor,
    *,
    need_expert: bool = True,
    need_weights: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Zero-atomic backward for ``slot_accumulate_fwd``."""
    _require_triton()
    num_heads, seq_len, top_k = weights.shape
    num_rows, d_head = expert_out.shape
    d_expert: torch.Tensor | None = None
    d_weights: torch.Tensor | None = None
    if need_expert:
        d_expert = torch.empty_like(expert_out)
        if num_rows > 0:
            grid = (num_rows, triton.cdiv(d_head, _BLOCK_D))
            _slot_accumulate_bwd_expert_kernel[grid](
                grad_out,
                perm,
                weights,
                d_expert,
                seq_len,
                num_heads,
                top_k,
                d_head,
                BLOCK_D=_BLOCK_D,
            )
    if need_weights:
        d_weights = torch.empty_like(weights, dtype=torch.float32)
        total_slots = num_heads * seq_len * top_k
        if total_slots > 0:
            _slot_accumulate_bwd_weights_kernel[(total_slots,)](
                grad_out,
                expert_out,
                inv,
                d_weights,
                seq_len,
                num_heads,
                top_k,
                d_head,
                BLOCK_D=_BLOCK_D,
            )
    return d_expert, d_weights


__all__ = [
    "HAS_TRITON",
    "slot_accumulate_bwd",
    "slot_accumulate_fwd",
    "token_gather_bwd",
    "token_gather_fwd",
]
