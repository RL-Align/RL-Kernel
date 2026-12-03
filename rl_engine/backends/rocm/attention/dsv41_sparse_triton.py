# SPDX-License-Identifier: Apache-2.0
"""CUDA development path for the ROCm DeepSeek-V4.1 sparse attention (Triton).

This module lets the DSv4.1 model, whose production path is the AITER kernel in
``native_sparse.py``, run on an NVIDIA GPU so toy models can be developed there.
It is NOT the ROCm production profile and makes no claim of bitwise equality with it.

Semantics (MQA over latent rows): ``q[M,H,D]``, ``kv[N,D]`` (each row is both key and value),
``sink[H]`` FP32, ``indices[M,K]`` (-1 marks an invalid slot, valid slots may appear anywhere),
``scale``. Per row and head the softmax runs over the valid logits plus one sink logit; the
sink has no value. A row without valid slots gives ``out = 0`` and ``lse = sink``.

Numerics contract:
  * Forward and the dq backward are row-local: one program per (row, head block), online softmax
    over the K slots in fixed ascending slot order, FP32 accumulation, no split over K and no
    atomics. A row's bytes depend only on that row's inputs (batch invariant).
  * dkv is deterministic without atomics: a CSR (per kv row, the (m, slot) pairs referencing it,
    sorted ascending by (m, slot)) is built with stable torch sorts, and one program per kv row
    accumulates over its CSR list in that fixed order and over heads in fixed blocks.
  * dsink is a per-row partial followed by one ``torch.sum`` over rows (fixed reduction order).
  * FP fusion is disabled on every launch so FMA contraction cannot change rounding.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(
    q_ptr,
    kv_ptr,
    sink_ptr,
    ind_ptr,
    out_ptr,
    lse_ptr,
    scale,
    H: tl.constexpr,
    D: tl.constexpr,
    K,
    BH: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    offs_h = tl.program_id(1) * BH + tl.arange(0, BH)
    hmask = offs_h < H
    offs_d = tl.arange(0, D)
    qmask = hmask[:, None]
    row = m * H * D + offs_h[:, None] * D + offs_d[None, :]
    q = tl.load(q_ptr + row, mask=qmask, other=0.0).to(tl.float32)
    m_i = tl.load(sink_ptr + offs_h, mask=hmask, other=0.0)
    l_i = tl.full([BH], 1.0, tl.float32)
    acc = tl.zeros([BH, D], tl.float32)
    for k in range(0, K):
        idx = tl.load(ind_ptr + m * K + k).to(tl.int64)
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)
        kvr = tl.load(kv_ptr + safe * D + offs_d, mask=(offs_d < D) & valid, other=0.0)
        kvr = kvr.to(tl.float32)
        s = tl.sum(q * kvr[None, :], 1) * scale
        m_new = tl.maximum(m_i, s)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_new = l_i * alpha + p
        acc_new = acc * alpha[:, None] + p[:, None] * kvr[None, :]
        m_i = tl.where(valid, m_new, m_i)
        l_i = tl.where(valid, l_new, l_i)
        acc = tl.where(valid, acc_new, acc)
    out = acc / l_i[:, None]
    tl.store(out_ptr + row, out.to(out_ptr.dtype.element_ty), mask=qmask)
    tl.store(lse_ptr + m * H + offs_h, m_i + tl.log(l_i), mask=hmask)


@triton.jit
def _dq_kernel(
    q_ptr,
    kv_ptr,
    sink_ptr,
    ind_ptr,
    lse_ptr,
    dout_ptr,
    dq_ptr,
    delta_ptr,
    dsink_ptr,
    scale,
    H: tl.constexpr,
    D: tl.constexpr,
    K,
    BH: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    offs_h = tl.program_id(1) * BH + tl.arange(0, BH)
    hmask = offs_h < H
    offs_d = tl.arange(0, D)
    qmask = hmask[:, None]
    row = m * H * D + offs_h[:, None] * D + offs_d[None, :]
    q = tl.load(q_ptr + row, mask=qmask, other=0.0).to(tl.float32)
    do = tl.load(dout_ptr + row, mask=qmask, other=0.0).to(tl.float32)
    lse = tl.load(lse_ptr + m * H + offs_h, mask=hmask, other=0.0)
    delta = tl.zeros([BH], tl.float32)
    for k in range(0, K):
        idx = tl.load(ind_ptr + m * K + k).to(tl.int64)
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)
        kvr = tl.load(kv_ptr + safe * D + offs_d, mask=(offs_d < D) & valid, other=0.0)
        kvr = kvr.to(tl.float32)
        p = tl.exp(tl.sum(q * kvr[None, :], 1) * scale - lse)
        dp = tl.sum(do * kvr[None, :], 1)
        delta += tl.where(valid, p * dp, 0.0)
    acc = tl.zeros([BH, D], tl.float32)
    for k in range(0, K):
        idx = tl.load(ind_ptr + m * K + k).to(tl.int64)
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)
        kvr = tl.load(kv_ptr + safe * D + offs_d, mask=(offs_d < D) & valid, other=0.0)
        kvr = kvr.to(tl.float32)
        p = tl.exp(tl.sum(q * kvr[None, :], 1) * scale - lse)
        dp = tl.sum(do * kvr[None, :], 1)
        ds = tl.where(valid, p * (dp - delta), 0.0)
        acc += ds[:, None] * kvr[None, :]
    tl.store(dq_ptr + row, (acc * scale).to(dq_ptr.dtype.element_ty), mask=qmask)
    tl.store(delta_ptr + m * H + offs_h, delta, mask=hmask)
    sink = tl.load(sink_ptr + offs_h, mask=hmask, other=0.0)
    tl.store(dsink_ptr + m * H + offs_h, -tl.exp(sink - lse) * delta, mask=hmask)


@triton.jit
def _dkv_kernel(
    q_ptr,
    kv_ptr,
    lse_ptr,
    dout_ptr,
    delta_ptr,
    ptr_ptr,
    data_ptr,
    dkv_ptr,
    scale,
    H: tl.constexpr,
    D: tl.constexpr,
    K,
    BH: tl.constexpr,
):
    j = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, D)
    kvr = tl.load(kv_ptr + j * D + offs_d).to(tl.float32)
    start = tl.load(ptr_ptr + j)
    end = tl.load(ptr_ptr + j + 1)
    acc = tl.zeros([D], tl.float32)
    for e in range(start, end):
        m = (tl.load(data_ptr + e).to(tl.int64)) // K
        for h0 in range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            hmask = offs_h < H
            row = m * H * D + offs_h[:, None] * D + offs_d[None, :]
            q = tl.load(q_ptr + row, mask=hmask[:, None], other=0.0).to(tl.float32)
            do = tl.load(dout_ptr + row, mask=hmask[:, None], other=0.0).to(tl.float32)
            lse = tl.load(lse_ptr + m * H + offs_h, mask=hmask, other=0.0)
            delta = tl.load(delta_ptr + m * H + offs_h, mask=hmask, other=0.0)
            p = tl.exp(tl.sum(q * kvr[None, :], 1) * scale - lse)
            dp = tl.sum(do * kvr[None, :], 1)
            ds = tl.where(hmask, p * (dp - delta), 0.0)
            p = tl.where(hmask, p, 0.0)
            contrib = p[:, None] * do + (ds * scale)[:, None] * q
            acc += tl.sum(contrib, 0)
    tl.store(dkv_ptr + j * D + offs_d, acc)


_LAUNCH = {"enable_fp_fusion": False}


def _head_block(h: int) -> int:
    return max(2, min(8, triton.next_power_of_2(h)))


def _build_csr(indices: torch.Tensor, n_kv: int):
    """CSR over kv rows; entries are flat (m * K + slot) positions ascending per row."""
    flat = indices.reshape(-1)
    pos = torch.nonzero(flat >= 0, as_tuple=False).reshape(-1)
    keys = flat[pos]
    keys, order = torch.sort(keys, stable=True)
    data = pos[order].to(torch.int32)
    bounds = torch.arange(n_kv + 1, device=indices.device, dtype=keys.dtype)
    ptr = torch.searchsorted(keys, bounds).to(torch.int32)
    return ptr, data


def _forward(q, kv, sink, indices, scale):
    """Launch the forward kernel; returns (out, lse). Inputs must be contiguous."""
    m, h, d = q.shape
    k = indices.shape[1]
    out = torch.empty_like(q)
    lse = torch.empty((m, h), device=q.device, dtype=torch.float32)
    if m > 0:
        bh = _head_block(h)
        _fwd_kernel[(m, triton.cdiv(h, bh))](
            q, kv, sink, indices, out, lse, scale, H=h, D=d, K=k, BH=bh, **_LAUNCH
        )
    return out, lse


class _TritonSparse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, sink, indices, scale):
        out, lse = _forward(q, kv, sink, indices, scale)
        ctx.save_for_backward(q, kv, sink, indices, out, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, kv, sink, indices, _out, lse = ctx.saved_tensors
        m, h, d = q.shape
        n, k = kv.shape[0], indices.shape[1]
        dout = dout.contiguous()
        dq = torch.zeros_like(q)
        dkv = torch.zeros((n, d), device=q.device, dtype=torch.float32)
        if m == 0:
            return dq, dkv.to(kv.dtype), torch.zeros_like(sink), None, None
        bh = _head_block(h)
        delta = torch.empty((m, h), device=q.device, dtype=torch.float32)
        dsink_rows = torch.empty((m, h), device=q.device, dtype=torch.float32)
        _dq_kernel[(m, triton.cdiv(h, bh))](
            q, kv, sink, indices, lse, dout, dq, delta, dsink_rows, ctx.scale,
            H=h, D=d, K=k, BH=bh, **_LAUNCH,
        )  # fmt: skip
        if n > 0 and k > 0:
            ptr, data = _build_csr(indices, n)
            _dkv_kernel[(n,)](
                q, kv, lse, dout, delta, ptr, data, dkv, ctx.scale,
                H=h, D=d, K=k, BH=bh, **_LAUNCH,
            )  # fmt: skip
        return dq, dkv.to(kv.dtype), dsink_rows.sum(0), None, None


class TritonSparseAttention:
    """Drop-in for ``NativeSparseAttention`` on CUDA (development only)."""

    def __call__(self, q, kv, sink, indices, scale):
        if q.ndim != 3 or kv.ndim != 2 or indices.ndim != 2:
            raise ValueError("sparse boundary requires Q[M,H,D], KV[N,D], indices[M,K]")
        if not q.is_cuda or not (q.device == kv.device == sink.device == indices.device):
            raise ValueError("q, kv, sink and indices must be on the same CUDA device")
        if q.shape[2] != kv.shape[1] or q.shape[0] != indices.shape[0]:
            raise ValueError("inconsistent Q/KV/indices shapes")
        d = q.shape[2]
        if d & (d - 1) or d < 16:
            raise ValueError("head dim must be a power of two >= 16")
        if q.dtype != kv.dtype or q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("q and kv must share a BF16/FP16/FP32 dtype")
        if sink.shape != (q.shape[1],) or sink.dtype != torch.float32:
            raise ValueError("sink must be FP32 [H]")
        if indices.dtype.is_floating_point or indices.dtype == torch.bool:
            raise ValueError("indices must be an integer tensor")
        indices = indices.to(torch.int32).contiguous()
        return _TritonSparse.apply(
            q.contiguous(), kv.contiguous(), sink.contiguous(), indices, float(scale)
        )
