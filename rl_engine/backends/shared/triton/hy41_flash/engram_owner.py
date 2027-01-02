# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic SM90 Triton kernels for Hy4.1-flash Engram host ownership (RFC #1408 row 30b).

Provides:
- ``hy41_engram_canonical_scatter_fanin_triton``: single-launch zero-atomic
  unique-owner scatter assembling compact ``(flat_indices, values)`` directly
  into ``[T, num_slots, head_dim]`` according to ``slot_map`` with strict
  ``ple_mask`` zeroing and zero floating-point arithmetic (preserving ``-0.0``
  bit-for-bit).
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

KERNEL_ENGRAM_SCATTER_FANIN_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram_owner"
    "._hy41_engram_canonical_scatter_fanin_kernel"
)

if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_engram_canonical_scatter_fanin_kernel(
        flat_indices_ptr,  # [num_rows] int64
        vals_ptr,  # [num_rows, head_dim]
        ple_mask_ptr,  # [num_tokens] uint8
        slot_map_ptr,  # [num_slots] int64: maps source canonical slot -> output slot
        out_ptr,  # [num_tokens, num_slots, head_dim] pre-zeroed
        num_rows,
        num_slots,
        head_dim,
        stride_vr,
        stride_vd,
        stride_ot,
        stride_os,
        stride_od,
        BLOCK_D: tl.constexpr,
    ):
        idx = tl.program_id(0).to(tl.int64)
        if idx >= num_rows:
            return
        flat = tl.load(flat_indices_ptr + idx).to(tl.int64)
        tok = flat // num_slots
        slot = flat - tok * num_slots
        active = tl.load(ple_mask_ptr + tok) != 0
        if active:
            out_slot = tl.load(slot_map_ptr + slot).to(tl.int64)
            offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
            mask_d = offs_d < head_dim
            vals = tl.load(
                vals_ptr + idx * stride_vr + offs_d * stride_vd,
                mask=mask_d,
            )
            tl.store(
                out_ptr + tok * stride_ot + out_slot * stride_os + offs_d * stride_od,
                vals,
                mask=mask_d,
            )


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash Engram ownership kernels.")


def hy41_engram_canonical_scatter_fanin_triton(
    flat_indices: Tensor,
    values: Tensor,
    ple_mask: Tensor,
    slot_map: Tensor,
    *,
    num_tokens: int,
    num_slots: int,
    head_dim: int,
) -> Tensor:
    """Scatter unique-owner rows into ``[T, num_slots, head_dim]`` with ``ple_mask`` zeroing.

    Performs pure bit-copy (zero floating-point arithmetic, zero atomics) so
    signed ``-0.0`` values in active owned rows are preserved bit-for-bit.
    """
    _require_triton()
    vals_c = values.contiguous()
    dev = vals_c.device
    idx_c = flat_indices.to(device=dev, dtype=torch.int64).contiguous()
    mask_u8 = ple_mask.to(device=dev, dtype=torch.uint8).contiguous()
    smap_c = slot_map.to(device=dev, dtype=torch.int64).contiguous()

    out = torch.zeros((num_tokens, num_slots, head_dim), device=vals_c.device, dtype=vals_c.dtype)
    num_rows = int(idx_c.shape[0])
    if num_tokens == 0 or num_slots == 0 or head_dim == 0 or num_rows == 0:
        return out
    block_d = max(16, triton.next_power_of_2(head_dim))
    if block_d > 4096:
        raise ValueError(f"head_dim={head_dim} exceeds single-block limit 4096.")
    _hy41_engram_canonical_scatter_fanin_kernel[(num_rows,)](
        idx_c,
        vals_c,
        mask_u8,
        smap_c,
        out,
        num_rows,
        num_slots,
        head_dim,
        vals_c.stride(0),
        vals_c.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 256 else 8,
    )
    return out


__all__ = [
    "KERNEL_ENGRAM_SCATTER_FANIN_ID",
    "_TRITON_AVAILABLE",
    "hy41_engram_canonical_scatter_fanin_triton",
]
