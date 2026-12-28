# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic SM90 Triton kernels for Hy4.1-flash Engram host ownership (RFC #1408 row 30b).

Provides:
- ``hy41_engram_canonical_fanin_triton``: single-launch zero-atomic fan-in
  assembling ``[T, total_heads, head_dim]`` in canonical ``(token, order, head)``
  order with strict ``ple_mask`` zeroing.
- ``hy41_engram_canonical_shard_sum_triton``: single-launch canonical ascending
  shard-order FP32 summation across row-sharded rank partials
  (``enable_fp_fusion=False``, zero atomics).
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only import fallback
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

KERNEL_ENGRAM_FANIN_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram_owner"
    "._hy41_engram_canonical_fanin_kernel"
)
KERNEL_ENGRAM_SHARD_SUM_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram_owner"
    "._hy41_engram_canonical_shard_sum_kernel"
)

_SUM_BLOCK = 1024

if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_engram_canonical_fanin_kernel(
        slots_ptr,  # [num_tokens, num_slots, head_dim]
        ple_mask_ptr,  # [num_tokens] bool/int8
        out_ptr,  # [num_tokens, num_slots, head_dim]
        num_tokens,
        num_slots,
        head_dim,
        stride_st,
        stride_ss,
        stride_sd,
        stride_ot,
        stride_os,
        stride_od,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        slot = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < head_dim
        active = tl.load(ple_mask_ptr + tok) != 0
        vals = tl.load(
            slots_ptr + tok * stride_st + slot * stride_ss + offs_d * stride_sd,
            mask=mask_d,
            other=0.0,
        )
        zero = tl.zeros((BLOCK_D,), dtype=vals.dtype)
        out = tl.where(active, vals, zero)
        tl.store(
            out_ptr + tok * stride_ot + slot * stride_os + offs_d * stride_od,
            out,
            mask=mask_d,
        )

    @triton.jit
    def _hy41_engram_canonical_shard_sum_kernel(
        partials_ptr,  # [num_shards, total_elems] fp32
        out_ptr,  # [total_elems] fp32
        num_shards,
        total_elems,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elems
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in range(0, num_shards):
            v = tl.load(partials_ptr + s * total_elems + offs, mask=mask, other=0.0).to(tl.float32)
            acc = acc + v
        tl.store(out_ptr + offs, acc, mask=mask)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash Engram ownership kernels.")


def hy41_engram_canonical_fanin_triton(
    slots: Tensor,
    ple_mask: Tensor,
) -> Tensor:
    """Assemble ``[T, num_slots, head_dim]`` in canonical slot order with ``ple_mask`` zeroing."""
    _require_triton()
    slots_c = slots.contiguous()
    mask_u8 = ple_mask.to(torch.uint8).contiguous()
    num_tokens, num_slots, head_dim = slots_c.shape
    out = torch.empty_like(slots_c)
    if num_tokens == 0 or num_slots == 0 or head_dim == 0:
        return out
    block_d = max(16, triton.next_power_of_2(head_dim))
    if block_d > 4096:
        raise ValueError(f"head_dim={head_dim} exceeds single-block limit 4096.")
    _hy41_engram_canonical_fanin_kernel[(num_tokens, num_slots)](
        slots_c,
        mask_u8,
        out,
        num_tokens,
        num_slots,
        head_dim,
        slots_c.stride(0),
        slots_c.stride(1),
        slots_c.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 256 else 8,
    )
    return out


def hy41_engram_canonical_shard_sum_triton(partials: Tensor) -> Tensor:
    """Sum ``[num_shards, ...]`` FP32 partials in canonical ascending shard order."""
    _require_triton()
    p_c = partials.float().contiguous()
    num_shards = p_c.shape[0]
    out_shape = p_c.shape[1:]
    total_elems = p_c.numel() // max(1, num_shards)
    out = torch.empty(out_shape, device=p_c.device, dtype=torch.float32)
    if total_elems == 0:
        return out
    grid = (triton.cdiv(total_elems, _SUM_BLOCK),)
    _hy41_engram_canonical_shard_sum_kernel[grid](
        p_c.view(num_shards, total_elems),
        out.view(total_elems),
        num_shards,
        total_elems,
        BLOCK=_SUM_BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


__all__ = [
    "KERNEL_ENGRAM_FANIN_ID",
    "KERNEL_ENGRAM_SHARD_SUM_ID",
    "_TRITON_AVAILABLE",
    "hy41_engram_canonical_fanin_triton",
    "hy41_engram_canonical_shard_sum_triton",
]
