# SPDX-License-Identifier: Apache-2.0
"""INK-06 token embedding: row gather and a sorted, atomic-free backward.

Forward copies ``weight[id]`` verbatim (any architecture, no extension build).
Backward stable-sorts the token ids, then one program per distinct id (and
hidden block) left-folds that id's gradient rows in ascending token order in
FP32 and casts once, the order of ``csrc/rocm/inkling2/token_embedding.hip``.
The result depends only on which tokens carry the id, never on the launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import ELEMENTWISE_OPTS, require_cuda

KERNEL_ID = "rl_engine.triton.inkling2_ws1.embedding[gather,sorted-segment-bwd]"
_FWD_BLOCK_H = 512
_BWD_BLOCK_H = 256


@triton.jit(do_not_specialize=["T"])
def _embedding_fwd_kernel(
    ids_ptr,
    weight_ptr,
    out_ptr,
    T,
    V,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    token = tl.load(ids_ptr + row).to(tl.int64)
    inside = (token >= 0) & (token < V)
    safe = tl.where(inside, token, 0)
    mask = (cols < H) & inside
    values = tl.load(weight_ptr + safe * H + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row.to(tl.int64) * H + cols, values, mask=cols < H)


@triton.jit(do_not_specialize=["T"])
def _embedding_bwd_kernel(
    sorted_ids_ptr,
    sorted_pos_ptr,
    grad_ptr,
    grad_weight_ptr,
    T,
    V,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    first = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    cmask = cols < H
    token = tl.load(sorted_ids_ptr + first)
    previous = tl.load(sorted_ids_ptr + first - 1, mask=first > 0, other=-1)
    head = (first == 0) | (previous != token)
    if head & (token >= 0) & (token < V):
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        k = first
        more = True
        while more:
            pos = tl.load(sorted_pos_ptr + k)
            acc += tl.load(grad_ptr + pos * H + cols, mask=cmask, other=0.0).to(tl.float32)
            k += 1
            following = tl.load(sorted_ids_ptr + k, mask=k < T, other=-1)
            more = (k < T) & (following == token)
        tl.store(
            grad_weight_ptr + token * H + cols,
            acc.to(grad_weight_ptr.dtype.element_ty),
            mask=cmask,
        )


def embedding_forward(ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``weight[ids]`` for a flat id vector; out-of-range ids give zero rows."""
    require_cuda(ids, weight)
    weight = weight.contiguous()
    ids = ids.reshape(-1).contiguous()
    tokens = ids.numel()
    vocab, hidden = weight.shape
    out = torch.empty((tokens, hidden), device=weight.device, dtype=weight.dtype)
    if tokens and hidden:
        _embedding_fwd_kernel[(tokens, triton.cdiv(hidden, _FWD_BLOCK_H))](
            ids,
            weight,
            out,
            tokens,
            vocab,
            H=hidden,
            BLOCK_H=_FWD_BLOCK_H,
            num_warps=4,
        )
    return out


def embedding_backward(ids: torch.Tensor, grad: torch.Tensor, vocab: int) -> torch.Tensor:
    """Dense ``[vocab, hidden]`` weight gradient in ``grad.dtype``; rows absent from ids are 0."""
    require_cuda(ids, grad)
    ids = ids.reshape(-1).to(torch.int64)
    hidden = grad.shape[-1]
    grad = grad.reshape(-1, hidden).contiguous()
    tokens = ids.numel()
    if grad.shape[0] != tokens:
        raise ValueError("embedding gradient rows must match the token ids")
    grad_weight = torch.zeros((vocab, hidden), device=grad.device, dtype=grad.dtype)
    if tokens and hidden:
        sorted_ids, sorted_pos = torch.sort(ids, stable=True)
        _embedding_bwd_kernel[(tokens, triton.cdiv(hidden, _BWD_BLOCK_H))](
            sorted_ids.contiguous(),
            sorted_pos.contiguous(),
            grad,
            grad_weight,
            tokens,
            vocab,
            H=hidden,
            BLOCK_H=_BWD_BLOCK_H,
            num_warps=4,
            **ELEMENTWISE_OPTS,
        )
    return grad_weight
