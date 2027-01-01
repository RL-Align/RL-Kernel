# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4 sparse attention on ROCm gfx950 behind FlashMLA's and cuDNN's call signatures.

Per token and head, over the KV rows ``k`` the token lists (``K == V``) and a sink that only
enters the normalizer::

    s_k = scale * <q, k>    lse = log(sum exp(s_k))    o = sum exp(s_k) k / (exp(lse) + exp(sink))

Contract: a token's bytes are a function of its query, its listed rows in list order and the sink,
so decode and prefill workspaces give the same bytes. One program takes a head's rows in list
order. The head tile follows the batch size, but with ``matrix_instr_nonkdim`` fixed it only
distributes the work. The backward sums the gradients of a KV row by a gather, without atomics.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

BLOCK_K = 32
# Up to here a token's heads are spread over four programs, which shortens a decode step.
DECODE_MAX_TOKENS = 128
# Tokens per backward pass: bounds the row gradients, 1 KiB per list entry.
BACKWARD_TOKENS = 2048


@triton.jit
def _listed_rows(index_ptr, token, start, rows, WIDTH: tl.constexpr, BLOCK_K: tl.constexpr):
    """The token's rows ``[start, start + BLOCK_K)`` as int64, ``-1`` past its last one."""
    col = start + tl.arange(0, BLOCK_K)
    return tl.load(index_ptr + token * WIDTH + col, mask=col < rows, other=-1).to(tl.int64)


@triton.jit
def _forward_kernel(
    q_ptr,
    kv_ptr,
    index_ptr,
    len_ptr,
    sink_ptr,
    out_ptr,
    max_ptr,
    lse_ptr,
    scale,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, DIM)
    q = tl.load(q_ptr + (token * HEADS + h[:, None]) * DIM + d[None, :])
    rows = tl.load(len_ptr + token)
    # Finite: a block without listed rows must not give inf - inf.
    top = tl.full((BLOCK_H,), -3.4e38, tl.float32)
    total = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, DIM), tl.float32)
    for start in tl.range(0, rows, BLOCK_K):
        row = _listed_rows(index_ptr, token, start, rows, WIDTH, BLOCK_K)
        listed = row >= 0
        kv = tl.load(kv_ptr + row[:, None] * DIM + d[None, :], mask=listed[:, None], other=0.0)
        s = tl.where(listed[None, :], tl.dot(q, tl.trans(kv)) * scale, float("-inf"))
        new_top = tl.maximum(top, tl.max(s, axis=1))
        rescale = tl.exp(top - new_top)
        p = tl.exp(s - new_top[:, None])
        total = total * rescale + tl.sum(p, axis=1)
        acc = acc * rescale[:, None] + tl.dot(p.to(tl.bfloat16), kv)
        top = new_top
    out = acc / (total + tl.exp(tl.load(sink_ptr + h) - top))[:, None]
    tl.store(out_ptr + (token * HEADS + h[:, None]) * DIM + d[None, :], out.to(tl.bfloat16))
    tl.store(max_ptr + token * HEADS + h, top)
    tl.store(lse_ptr + token * HEADS + h, top + tl.log(total))


@triton.jit
def _query_grad_kernel(
    q_ptr,
    kv_ptr,
    index_ptr,
    len_ptr,
    norm_ptr,
    out_ptr,
    dout_ptr,
    dq_ptr,
    p_ptr,
    dp_ptr,
    scale,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = token * HEADS + tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, DIM)
    q = tl.load(q_ptr + head[:, None] * DIM + d[None, :])
    dout = tl.load(dout_ptr + head[:, None] * DIM + d[None, :])
    out = tl.load(out_ptr + head[:, None] * DIM + d[None, :])
    mean = tl.sum(out.to(tl.float32) * dout.to(tl.float32), axis=1)
    norm = tl.load(norm_ptr + head)
    rows = tl.load(len_ptr + token)
    dq = tl.zeros((BLOCK_H, DIM), tl.float32)
    for start in tl.range(0, rows, BLOCK_K):
        row = _listed_rows(index_ptr, token, start, rows, WIDTH, BLOCK_K)
        listed = row >= 0
        kv = tl.load(kv_ptr + row[:, None] * DIM + d[None, :], mask=listed[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kv)) * scale
        p = tl.where(listed[None, :], tl.exp(s - norm[:, None]), 0.0)
        dp = p * (tl.dot(dout, tl.trans(kv)) - mean[:, None]) * scale
        dq += tl.dot(dp.to(tl.bfloat16), kv)
        at = head[:, None] * WIDTH + start + tl.arange(0, BLOCK_K)[None, :]
        tl.store(p_ptr + at, p.to(tl.bfloat16))
        tl.store(dp_ptr + at, dp.to(tl.bfloat16))
    tl.store(dq_ptr + head[:, None] * DIM + d[None, :], dq.to(tl.bfloat16))


@triton.jit
def _row_grad_kernel(
    q_ptr,
    len_ptr,
    dout_ptr,
    p_ptr,
    dp_ptr,
    grad_ptr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = token * HEADS + tl.arange(0, HEADS)
    d = tl.arange(0, DIM)
    q = tl.load(q_ptr + head[:, None] * DIM + d[None, :])
    dout = tl.load(dout_ptr + head[:, None] * DIM + d[None, :])
    for start in tl.range(0, tl.load(len_ptr + token), BLOCK_K):
        col = start + tl.arange(0, BLOCK_K)
        p = tl.load(p_ptr + head[None, :] * WIDTH + col[:, None])
        dp = tl.load(dp_ptr + head[None, :] * WIDTH + col[:, None])
        grad = tl.dot(dp, q) + tl.dot(p, dout)
        tl.store(grad_ptr + (token * WIDTH + col[:, None]) * DIM + d[None, :], grad.to(tl.bfloat16))


@triton.jit
def _gather_kernel(
    start_ptr, entry_ptr, grad_ptr, dkv_ptr, DIM: tl.constexpr, BLOCK_E: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    first = tl.load(start_ptr + row)
    end = tl.load(start_ptr + row + 1)
    if first == end:
        return
    d = tl.arange(0, DIM)
    acc = tl.load(dkv_ptr + row * DIM + d)
    for start in tl.range(first, end, BLOCK_E):
        at = start + tl.arange(0, BLOCK_E)
        entry = tl.load(entry_ptr + at, mask=at < end, other=0)
        grad = tl.load(
            grad_ptr + entry[:, None] * DIM + d[None, :], mask=(at < end)[:, None], other=0.0
        )
        acc += tl.sum(grad.to(tl.float32), axis=0)
    tl.store(dkv_ptr + row * DIM + d, acc)


def _check(
    q: Tensor, kv: Tensor, indices: Tensor, sink: Tensor, lens: Tensor, *like_q: Tensor
) -> None:
    """The kernels read raw pointers: contiguous operands of these types and sizes."""
    tokens, heads, dim = q.shape
    width = indices.shape[-1]
    if heads % 64 or width % BLOCK_K:
        raise ValueError(f"need 64 n heads and {BLOCK_K} n listed rows, got {heads} and {width}")
    operands = [(x, torch.bfloat16, q.numel()) for x in (q, *like_q)]
    operands += [
        (kv, torch.bfloat16, kv.shape[0] * dim),
        (indices, torch.int32, tokens * width),
        (sink, torch.float32, heads),
        (lens, torch.int32, tokens),
    ]
    for x, dtype, size in operands:
        if x.dtype != dtype or x.numel() != size or not x.is_contiguous():
            raise ValueError(f"need {size} contiguous {dtype}, got {x.dtype} {tuple(x.shape)}")


def flash_mla_sparse_fwd(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    scale: float,
    d_v: int,
    attn_sink: Tensor,
    topk_length: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(o BF16 [T, H, D], largest s FP32 [T, H], lse FP32 [T, H])`` of ``q`` BF16 ``[T, H, D]``
    over the rows ``indices[t, 0, :topk_length[t]]`` (INT32 ``[T, 1, W]``, ``-1`` skipped) of
    ``kv`` BF16 ``[R, 1, D]``. ``lse`` leaves the sink out; ``d_v`` is ``D``."""
    tokens, heads, dim = q.shape
    if topk_length is None:
        topk_length = torch.full((tokens,), indices.shape[-1], dtype=torch.int32, device=q.device)
    _check(q, kv, indices, attn_sink, topk_length)
    out = torch.empty_like(q)
    top = torch.empty(tokens, heads, dtype=torch.float32, device=q.device)
    lse = torch.empty_like(top)
    block_h = 16 if tokens <= DECODE_MAX_TOKENS else 64
    with torch.cuda.device(q.device):
        _forward_kernel[(tokens, heads // block_h)](
            q, kv, indices, topk_length, attn_sink, out, top, lse, scale,
            HEADS=heads, DIM=dim, WIDTH=indices.shape[-1], BLOCK_H=block_h, BLOCK_K=BLOCK_K,
            num_warps=4, num_stages=1, matrix_instr_nonkdim=16,
        )  # fmt: skip
    return out, top, lse


def sparse_attention_backward_wrapper(
    q: Tensor,
    kv: Tensor,
    o: Tensor,
    dout: Tensor,
    lse: Tensor,
    attn_sink: Tensor,
    indices: Tensor,
    softmax_scale: float,
    topk_length: Tensor,
) -> dict[str, Tensor]:
    """``{"dq": BF16 [T, H, D], "dkv": BF16 [R, D]}`` from ``dout = dL/do`` and the forward's
    ``o`` and ``lse``, over the rows ``indices[t, :topk_length[t]]`` of ``kv`` ``[R, D]``."""
    _check(q, kv, indices, attn_sink, topk_length, o, dout)
    tokens, heads, dim = q.shape
    width = indices.shape[-1]
    norm = torch.logaddexp(lse, attn_sink)
    listed = torch.arange(width, device=q.device) < topk_length.view(tokens, 1)
    row_ids = torch.where(listed, indices.view(tokens, width), -1)
    kv_rows = torch.arange(kv.shape[0] + 1, dtype=torch.int32, device=q.device)
    dq = torch.empty_like(q)
    dkv = torch.zeros(kv.shape[0], dim, dtype=torch.float32, device=q.device)
    # Per token and listed row: p and dp = dL/ds * scale of every head, and the row's gradient.
    held = min(tokens, BACKWARD_TOKENS)
    p = torch.empty(held, heads, width, dtype=torch.bfloat16, device=q.device)
    dp = torch.empty_like(p)
    grad = torch.empty(held, width, dim, dtype=torch.bfloat16, device=q.device)
    shape = dict(HEADS=heads, DIM=dim, WIDTH=width, BLOCK_K=BLOCK_K)
    with torch.cuda.device(q.device):
        for first in range(0, tokens, BACKWARD_TOKENS):
            t = min(BACKWARD_TOKENS, tokens - first)
            part = slice(first, first + t)
            _query_grad_kernel[(t, heads // 64)](
                q[part], kv, indices[part], topk_length[part], norm[part], o[part], dout[part],
                dq[part], p, dp, softmax_scale,
                **shape, BLOCK_H=64, num_warps=4, num_stages=1, matrix_instr_nonkdim=16,
            )  # fmt: skip
            _row_grad_kernel[(t,)](
                q[part], topk_length[part], dout[part], p, dp, grad,
                **shape, num_warps=4, num_stages=1,
            )  # fmt: skip
            rows, entries = torch.sort(row_ids[part].reshape(-1), stable=True)
            starts = torch.searchsorted(rows, kv_rows)
            _gather_kernel[(kv.shape[0],)](
                starts, entries, grad, dkv, DIM=dim, BLOCK_E=32, num_warps=4, num_stages=1
            )
    return {"dq": dq, "dkv": dkv.to(torch.bfloat16)}
