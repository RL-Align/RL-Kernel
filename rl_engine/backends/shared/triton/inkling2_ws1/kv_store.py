# SPDX-License-Identifier: Apache-2.0
"""Write the K and V rows of one visit into the paged KV buffers in one launch.

The strict decode wrote the cache with ``k_buf[slots] = k`` and ``v_buf[slots] = v``: two
``index_put`` launches per visit, each a small single-purpose kernel. This copies the same rows
with one kernel. It is a pure copy (no arithmetic), so the stored bytes are the ones the
indexed assignment stores. It applies when the rows are dense and the buffers share the dtype and
row layout; otherwise the caller keeps the indexed assignment.
"""

from __future__ import annotations

import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _kv_store_kernel(K, V, K_BUF, V_BUF, SLOTS, ROW, k_stride, v_stride, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < ROW
    slot = tl.load(SLOTS + t).to(tl.int64)
    t64 = t.to(tl.int64)
    k = tl.load(K + t64 * k_stride + cols, mask=mask)
    v = tl.load(V + t64 * v_stride + cols, mask=mask)
    tl.store(K_BUF + slot * ROW + cols, k, mask=mask)
    tl.store(V_BUF + slot * ROW + cols, v, mask=mask)


def can_store(k_buf, v_buf, slots, k, v) -> bool:
    if not (k.is_cuda and k.dim() == 3 and k.shape == v.shape and k.dtype == v.dtype):
        return False
    if k_buf.dtype != k.dtype or v_buf.dtype != k.dtype or k_buf.dim() != 3 or v_buf.dim() != 3:
        return False
    if k_buf.shape[1:] != k.shape[1:] or v_buf.shape[1:] != k.shape[1:]:
        return False
    row = k.shape[1] * k.shape[2]
    for t in (k, v):  # rows dense inside, any row stride
        if t.stride(2) != 1 or t.stride(1) != k.shape[2]:
            return False
    for b in (k_buf, v_buf):  # dense rows, row stride = row size
        if not b.is_contiguous() or b.stride(0) != row:
            return False
    return slots.dim() == 1 and slots.numel() == k.shape[0] and slots.is_cuda


def kv_store(k_buf, v_buf, slots, k, v) -> bool:
    """Store ``k`` / ``v`` rows at ``slots``; False (nothing written) when it does not apply."""
    if not can_store(k_buf, v_buf, slots, k, v):
        return False
    tokens = k.shape[0]
    if tokens == 0:
        return True
    row = k.shape[1] * k.shape[2]
    _kv_store_kernel[(tokens, triton.cdiv(row, _BLOCK))](
        k, v, k_buf, v_buf, slots, row, k.stride(0), v.stride(0), BLOCK=_BLOCK
    )
    return True
