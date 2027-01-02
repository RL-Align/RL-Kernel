# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton port of the strict D256 paged attention core (RFC #954 row 14, section 4 item 13).

Same contract as ``csrc/cuda/attention/deterministic_attention_d256.cu``: one FP32
accumulator per sum, ``d`` ascending in the QK dot, keys by ascending logical position in
blocks of 64 with the online softmax rescale at block starts, ``P = exp(s - m) / Z`` and
``delta`` in the backward, queries then heads ascending in dK/dV, one rounding to the input
dtype per output. It is equivalent in contract, not bit-identical to CUDA: the exponential
and the compiler's FMA contraction of the rescaled sums differ.

One program handles one (query token, query head), or in dK/dV one (request, key tile,
KV head); heads are not tiled together because 6 is not a power of two.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.attention_d256 import (
    DeterministicAttentionD256Base,
    LaunchMetadata,
    PagedKVLayout,
)

_DKV_TILE = 16  # keys per dK/dV program, as spelled out in _dkv_kernel


@triton.jit
def _key_offsets(
    table_ptr,
    request,
    max_pages,
    page_size,
    position,
    valid,
    kv_head,
    page_stride,
    head_stride,
    token_stride,
):
    """Element offset of each key row inside the page tensor."""
    index = request * max_pages + position // page_size
    page = tl.load(table_ptr + index, mask=valid, other=0).to(tl.int64)
    return (
        page * page_stride
        + kv_head * head_stride
        + (position % page_size).to(tl.int64) * token_stride
    )


@triton.jit
def _ordered_dots(row_ptr, keys_ptr, offsets, valid):
    """sum_{d ascending} row_d * key_d for every key of the tile."""
    acc = tl.zeros_like(offsets).to(tl.float32)
    for d in range(0, 256):
        x = tl.load(row_ptr + d).to(tl.float32)
        y = tl.load(keys_ptr + offsets + d, mask=valid, other=0.0).to(tl.float32)
        acc = tl.fma(x, y, acc)
    return acc


@triton.jit
def _forward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    table_ptr,
    req_ptr,
    pos_ptr,
    out_ptr,
    state_ptr,
    num_heads,
    max_pages,
    page_size,
    k_page_stride,
    k_head_stride,
    k_token_stride,
    v_page_stride,
    v_head_stride,
    v_token_stride,
    OUTPUT_FP32: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // 6
    request = tl.load(req_ptr + token)
    n_keys = tl.load(pos_ptr + token) + 1
    row = token.to(tl.int64) * num_heads + head
    keys = tl.arange(0, 64)
    dims = tl.arange(0, 256)

    m = tl.full((), float("-inf"), tl.float32)
    z = tl.full((), 0.0, tl.float32)
    acc = tl.zeros((256,), dtype=tl.float32)
    for lo in range(0, n_keys, 64):
        position = lo + keys
        valid = position < n_keys
        k_offsets = _key_offsets(
            table_ptr,
            request,
            max_pages,
            page_size,
            position,
            valid,
            kv_head,
            k_page_stride,
            k_head_stride,
            k_token_stride,
        )
        scores = _ordered_dots(q_ptr + row * 256, k_ptr, k_offsets, valid) * 0.0625
        m_new = tl.maximum(m, tl.max(tl.where(valid, scores, float("-inf")), axis=0))
        alpha = tl.math.exp(m - m_new)
        m = m_new
        e = tl.where(valid, tl.math.exp(scores - m), 0.0)

        z = z * alpha
        acc = acc * alpha
        v_offsets = _key_offsets(
            table_ptr,
            request,
            max_pages,
            page_size,
            position,
            valid,
            kv_head,
            v_page_stride,
            v_head_stride,
            v_token_stride,
        )
        for j in range(0, tl.minimum(64, n_keys - lo)):
            e_j = tl.sum(tl.where(keys == j, e, 0.0), axis=0)
            offset = tl.sum(tl.where(keys == j, v_offsets, 0), axis=0)
            value = tl.load(v_ptr + offset + dims).to(tl.float32)
            z = z + e_j
            acc = tl.fma(e_j, value, acc)

    tl.store(state_ptr + row * 2, m)
    tl.store(state_ptr + row * 2 + 1, z)
    out = acc / z
    if OUTPUT_FP32:
        tl.store(out_ptr + row * 256 + dims, out)
    else:
        tl.store(out_ptr + row * 256 + dims, out.to(tl.bfloat16))


@triton.jit
def _dq_kernel(
    grad_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    table_ptr,
    req_ptr,
    pos_ptr,
    state_ptr,
    dq_ptr,
    delta_ptr,
    num_heads,
    max_pages,
    page_size,
    k_page_stride,
    k_head_stride,
    k_token_stride,
    v_page_stride,
    v_head_stride,
    v_token_stride,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // 6
    request = tl.load(req_ptr + token)
    n_keys = tl.load(pos_ptr + token) + 1
    row = token.to(tl.int64) * num_heads + head
    keys = tl.arange(0, 32)
    dims = tl.arange(0, 256)
    m = tl.load(state_ptr + row * 2)
    z = tl.load(state_ptr + row * 2 + 1)

    delta = tl.full((), 0.0, tl.float32)
    a = tl.zeros((256,), dtype=tl.float32)
    b = tl.zeros((256,), dtype=tl.float32)
    for lo in range(0, n_keys, 32):
        position = lo + keys
        valid = position < n_keys
        k_offsets = _key_offsets(
            table_ptr,
            request,
            max_pages,
            page_size,
            position,
            valid,
            kv_head,
            k_page_stride,
            k_head_stride,
            k_token_stride,
        )
        v_offsets = _key_offsets(
            table_ptr,
            request,
            max_pages,
            page_size,
            position,
            valid,
            kv_head,
            v_page_stride,
            v_head_stride,
            v_token_stride,
        )
        scores = _ordered_dots(q_ptr + row * 256, k_ptr, k_offsets, valid) * 0.0625
        p = tl.where(valid, tl.math.exp(scores - m) / z, 0.0)
        dp = _ordered_dots(grad_ptr + row * 256, v_ptr, v_offsets, valid)
        for j in range(0, tl.minimum(32, n_keys - lo)):
            p_j = tl.sum(tl.where(keys == j, p, 0.0), axis=0)
            dp_j = tl.sum(tl.where(keys == j, dp, 0.0), axis=0)
            offset = tl.sum(tl.where(keys == j, k_offsets, 0), axis=0)
            key_row = tl.load(k_ptr + offset + dims).to(tl.float32)
            delta = tl.fma(p_j, dp_j, delta)
            a = tl.fma(p_j * dp_j, key_row, a)
            b = tl.fma(p_j, key_row, b)

    tl.store(delta_ptr + row, delta)
    tl.store(dq_ptr + row * 256 + dims, (0.0625 * tl.fma(-delta, b, a)).to(tl.bfloat16))


@triton.jit
def _dkv_kernel(
    grad_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    table_ptr,
    jobs_ptr,
    query_start_ptr,
    seq_lens_ptr,
    state_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    num_heads,
    num_kv_heads,
    max_pages,
    page_size,
    k_page_stride,
    k_head_stride,
    k_token_stride,
    v_page_stride,
    v_head_stride,
    v_token_stride,
):
    job = tl.program_id(0)
    kv_head = tl.program_id(1)
    request = tl.load(jobs_ptr + job * 2)
    lo = tl.load(jobs_ptr + job * 2 + 1)
    length = tl.load(seq_lens_ptr + request)
    q_begin = tl.load(query_start_ptr + request)
    q_end = tl.load(query_start_ptr + request + 1)
    first_pos = length - (q_end - q_begin)

    keys = tl.arange(0, 16)
    dims = tl.arange(0, 256)
    position = lo + keys
    in_range = position < length
    k_offsets = _key_offsets(
        table_ptr,
        request,
        max_pages,
        page_size,
        position,
        in_range,
        kv_head,
        k_page_stride,
        k_head_stride,
        k_token_stride,
    )
    v_offsets = _key_offsets(
        table_ptr,
        request,
        max_pages,
        page_size,
        position,
        in_range,
        kv_head,
        v_page_stride,
        v_head_stride,
        v_token_stride,
    )

    dk_acc = tl.zeros((16, 256), dtype=tl.float32)
    dv_acc = tl.zeros((16, 256), dtype=tl.float32)
    for token in range(q_begin + tl.maximum(0, lo - first_pos), q_end):
        valid = in_range & (position <= first_pos + (token - q_begin))
        for h in range(0, 6):
            row = token.to(tl.int64) * num_heads + kv_head * 6 + h
            m = tl.load(state_ptr + row * 2)
            z = tl.load(state_ptr + row * 2 + 1)
            scores = _ordered_dots(q_ptr + row * 256, k_ptr, k_offsets, valid) * 0.0625
            p = tl.where(valid, tl.math.exp(scores - m) / z, 0.0)
            dp = _ordered_dots(grad_ptr + row * 256, v_ptr, v_offsets, valid)
            ds = p * (dp - tl.load(delta_ptr + row))
            q_row = tl.load(q_ptr + row * 256 + dims).to(tl.float32)
            g_row = tl.load(grad_ptr + row * 256 + dims).to(tl.float32)
            dk_acc = tl.fma(ds[:, None], q_row[None, :], dk_acc)
            dv_acc = tl.fma(p[:, None], g_row[None, :], dv_acc)

    out_offsets = _key_offsets(
        table_ptr,
        request,
        max_pages,
        page_size,
        position,
        in_range,
        kv_head,
        num_kv_heads * page_size * 256,
        page_size * 256,
        256,
    )
    dst = out_offsets[:, None] + dims[None, :]
    mask = in_range[:, None] & (dims[None, :] < 256)
    tl.store(dk_ptr + dst, (0.0625 * dk_acc).to(tl.bfloat16), mask=mask)
    tl.store(dv_ptr + dst, dv_acc.to(tl.bfloat16), mask=mask)


def _strides(pages: torch.Tensor) -> tuple[int, int, int]:
    if pages.stride(3) != 1:
        raise ValueError("k/v pages need a contiguous head dim")
    return pages.stride(0), pages.stride(1), pages.stride(2)


class TritonDeterministicAttentionD256Op(DeterministicAttentionD256Base):
    """Triton path of the strict D256 core. Compare its bits with itself, not with CUDA."""

    backend_id = "rlkernel.triton.deterministic_attention_d256"

    def _forward_impl(self, q, k_pages, v_pages, meta: LaunchMetadata, output_fp32: bool):
        tokens, heads = q.size(0), q.size(1)
        out = torch.empty_like(q, dtype=torch.float32 if output_fp32 else torch.bfloat16)
        state = torch.empty((tokens, heads, 2), dtype=torch.float32, device=q.device)
        if tokens:
            _forward_kernel[(tokens, heads)](
                q,
                k_pages,
                v_pages,
                meta.page_table,
                meta.token_req,
                meta.token_pos,
                out,
                state,
                heads,
                meta.page_table.size(1),
                meta.page_size,
                *_strides(k_pages),
                *_strides(v_pages),
                OUTPUT_FP32=output_fp32,
                num_warps=4,
            )
        return out, state

    def _backward_impl(self, grad_out, q, k_pages, v_pages, meta: LaunchMetadata, state):
        tokens, heads = q.size(0), q.size(1)
        dq = torch.empty_like(q)
        dk = torch.zeros(k_pages.shape, dtype=k_pages.dtype, device=q.device)
        dv = torch.zeros(v_pages.shape, dtype=v_pages.dtype, device=q.device)
        if not tokens:
            return dq, dk, dv
        delta = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
        _dq_kernel[(tokens, heads)](
            grad_out,
            q,
            k_pages,
            v_pages,
            meta.page_table,
            meta.token_req,
            meta.token_pos,
            state,
            dq,
            delta,
            heads,
            meta.page_table.size(1),
            meta.page_size,
            *_strides(k_pages),
            *_strides(v_pages),
            num_warps=4,
        )
        jobs = meta.jobs(_DKV_TILE)
        _dkv_kernel[(jobs.size(0), k_pages.size(1))](
            grad_out,
            q,
            k_pages,
            v_pages,
            meta.page_table,
            jobs,
            meta.query_start,
            meta.seq_lens,
            state,
            delta,
            dk,
            dv,
            heads,
            k_pages.size(1),
            meta.page_table.size(1),
            meta.page_size,
            *_strides(k_pages),
            *_strides(v_pages),
            num_warps=8,
        )
        return dq, dk, dv


__all__ = ["TritonDeterministicAttentionD256Op", "PagedKVLayout"]
