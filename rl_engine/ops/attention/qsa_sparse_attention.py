# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 block-sparse attention for packed training and paged decode."""

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

BACKEND_ID = "rlkernel.cuda.triton.qsa_gqa_d256"
SCHEDULE_ID = "qsa.short64.fp64sum.gqa8.split2.qk4.pv32.v4"


def _check(x: Tensor, like: Tensor, shape: tuple[int, ...], dtype: torch.dtype, name: str):
    if x.shape != shape or x.dtype != dtype or x.device != like.device:
        raise ValueError(f"{name} must be {dtype} {shape} on {like.device}")


def _blocks(block_ids: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    """Return request-local block starts and the number of visible selected tokens."""
    length = (positions.long() + 1).clamp_min(0)
    length = length.masked_fill(length >= 2**31, 0)
    visible = length // 4
    full = visible.clamp_max(512)
    columns = torch.arange(513, device=positions.device)
    ids = torch.nn.functional.pad(block_ids, (0, 1), value=-1)
    valid = (columns < full[:, None]) & (ids >= 0) & (ids < visible[:, None])
    starts = torch.where(valid, ids * 4, -1)
    tail = (columns == full[:, None]) & ((length % 4)[:, None] != 0)
    return torch.where(tail, (visible * 4).int()[:, None], starts), (full * 4 + length % 4).int()


def _packed(starts: Tensor, positions: Tensor, seq_starts: Tensor, tokens: int) -> Tensor:
    valid = (seq_starts >= 0) & (seq_starts.long() + positions < tokens)
    return torch.where(valid[:, None] & (starts >= 0), starts + seq_starts[:, None], -1)


def _paged(starts: Tensor, table: Tensor, requests: Tensor, pages: int, size: int) -> Tensor:
    logical = starts // size
    valid = (requests >= 0) & (requests < table.size(0))
    physical = table[
        requests.clamp(0, table.size(0) - 1).long()[:, None],
        logical.clamp(0, table.size(1) - 1).long(),
    ]
    mapped = valid[:, None] & (logical < table.size(1)) & (physical >= 0) & (physical < pages)
    selected = starts >= 0
    if starts.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("QSA page validation requires eager execution")
    if (selected & ~mapped).any().item():
        raise ValueError("missing or invalid page mapping for a selected QSA block")
    return torch.where(selected, physical * size + starts % size, -1)


def _reverse(starts: Tensor, tokens: int, ends: Tensor) -> tuple[Tensor, Tensor]:
    """Index queries by block start. Token t can occur in blocks starting in [t-3, t]."""
    # Stable sorting preserves packed query order for dK and dV across row permutations.
    logical_rows = ends.argsort(stable=True)
    blocks = starts.index_select(0, logical_rows).flatten()
    blocks.masked_fill_(blocks < 0, tokens)
    keys, order = blocks.sort(stable=True)
    bounds = torch.arange(-3, tokens + 1, dtype=torch.int32, device=starts.device)
    return logical_rows.index_select(0, order // 513), torch.searchsorted(keys, bounds)


def _inputs(q, k, v, gate, block_ids, positions, *, paged=False):
    n = q.size(0)
    _check(q, q, (n, 16, 256), torch.bfloat16, "q")
    _check(gate, q, q.shape, q.dtype, "gate")
    prefix = k.shape[:2] if paged else k.shape[:1]
    _check(k, q, (*prefix, 2, 256), q.dtype, "k")
    _check(v, q, k.shape, q.dtype, "v")
    _check(block_ids, q, (n, 512), torch.int32, "block_ids")
    _check(positions, q, (n,), torch.int32, "query_positions")
    if not q.is_cuda or torch.version.hip is not None:
        raise ValueError("Qwen4 QSA requires CUDA")
    if k.numel() // 512 >= 2**31:
        raise ValueError("KV token offsets must fit in int32")
    return _blocks(block_ids, positions)


def _gate(raw: Tensor, gate: Tensor) -> Tensor:
    # vLLM QSA rounds attention to BF16 before applying the gate in FP32.
    rounded = raw.to(gate.dtype).float()
    return (rounded * gate.float().sigmoid()).to(gate.dtype)


def _gate_backward(raw: Tensor, gate: Tensor, dout: Tensor) -> tuple[Tensor, Tensor]:
    sigmoid = gate.float().sigmoid()
    dy = (dout.float() * sigmoid).to(gate.dtype).float().contiguous()
    dg = dout.float() * raw.to(gate.dtype).float() * sigmoid * (1.0 - sigmoid)
    return dy, dg.to(gate.dtype)


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gate, starts, counts, ends):
        from rl_engine.backends.cuda.attention.qsa import forward

        raw, lse = forward(q, k, v, starts, counts)
        ctx.save_for_backward(q, k, v, gate, starts, counts, ends, lse, raw)
        ctx.mark_non_differentiable(lse)
        return _gate(raw, gate), lse

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, _dlse):
        from rl_engine.backends.cuda.attention.qsa import backward

        q, k, v, gate, starts, counts, ends, lse, raw = ctx.saved_tensors
        rows, bounds = _reverse(starts, k.size(0), ends)
        dy, dg = _gate_backward(raw, gate, dout)
        dq, dk, dv = backward(q, k, v, starts, counts, ends, lse, raw, dy, rows, bounds)
        return dq, dk, dv, dg, None, None, None


def qwen4_qsa_sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    block_ids: Tensor,
    query_positions: Tensor,
    *,
    seq_starts: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return gated output and LSE for queries with document offsets in seq_starts."""
    _check(seq_starts, q, (q.size(0),), torch.int32, "seq_starts")
    starts, counts = _inputs(q, k, v, gate, block_ids, query_positions)
    packed = _packed(starts, query_positions, seq_starts, k.size(0))
    return _Attention.apply(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        gate,
        packed,
        counts,
        seq_starts + query_positions,
    )


@torch.no_grad()
def qwen4_qsa_paged_decode(
    q: Tensor,
    k_pages: Tensor,
    v_pages: Tensor,
    gate: Tensor,
    block_ids: Tensor,
    query_positions: Tensor,
    *,
    page_table: Tensor,
    request_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return gated output and LSE from dequantized BF16 pages in eager mode."""
    if k_pages.ndim != 4 or k_pages.shape != v_pages.shape:
        raise ValueError("K/V pages must have matching [pages,page_size,2,256] shapes")
    pages, size = k_pages.shape[:2]
    if not size or size % 4 or page_table.ndim != 2 or not all(page_table.shape):
        raise ValueError("expected four-token aligned pages and a nonempty 2-D page table")
    _check(request_ids, q, (q.size(0),), torch.int32, "request_ids")
    _check(page_table, q, page_table.shape, torch.int32, "page_table")
    starts, counts = _inputs(q, k_pages, v_pages, gate, block_ids, query_positions, paged=True)
    physical = _paged(starts, page_table, request_ids, pages, size)
    from rl_engine.backends.cuda.attention.qsa import forward

    raw, lse = forward(q.contiguous(), k_pages, v_pages, physical, counts)
    return _gate(raw, gate), lse
