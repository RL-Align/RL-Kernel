# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic SM90 Triton kernels for Hy4.1-flash Engram host ownership (RFC #1408 row 30b).

Provides:
- ``hy41_engram_canonical_scatter_fanin_triton``: single-launch zero-atomic
  unique-owner scatter assembling compact ``(flat_indices, values)`` directly
  into ``[T, num_slots, head_dim]`` according to ``slot_map`` with strict
  ``ple_mask`` zeroing and zero floating-point arithmetic (preserving ``-0.0``
  bit-for-bit).
- ``hy41_engram_canonical_fanin_triton``: dense ``[T, num_slots, head_dim]``
  fan-in applying ``slot_map`` and ``ple_mask`` zeroing with bit-exact copy.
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
KERNEL_ENGRAM_FANIN_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.engram_owner"
    "._hy41_engram_canonical_fanin_kernel"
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

    @triton.jit
    def _hy41_engram_canonical_fanin_kernel(
        slots_ptr,  # [num_tokens, num_slots, head_dim]
        ple_mask_ptr,  # [num_tokens] uint8
        slot_map_ptr,  # [num_slots] int64: maps source canonical slot -> output slot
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
        out_slot = tl.load(slot_map_ptr + slot).to(tl.int64)
        if active:
            vals = tl.load(
                slots_ptr + tok * stride_st + slot * stride_ss + offs_d * stride_sd,
                mask=mask_d,
            )
            tl.store(
                out_ptr + tok * stride_ot + out_slot * stride_os + offs_d * stride_od,
                vals,
                mask=mask_d,
            )
        else:
            zero = tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty)
            tl.store(
                out_ptr + tok * stride_ot + out_slot * stride_os + offs_d * stride_od,
                zero,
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
    idx_c = flat_indices.to(dtype=torch.int64).contiguous()
    vals_c = values.contiguous()
    mask_u8 = ple_mask.to(dtype=torch.uint8).contiguous()
    smap_c = slot_map.to(dtype=torch.int64).contiguous()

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


def hy41_engram_canonical_fanin_triton(
    slots: Tensor,
    ple_mask: Tensor,
    slot_map: Tensor | None = None,
) -> Tensor:
    """Assemble ``[T, num_slots, head_dim]`` via ``slot_map`` with ``ple_mask`` zeroing."""
    _require_triton()
    slots_c = slots.contiguous()
    mask_u8 = ple_mask.to(torch.uint8).contiguous()
    num_tokens, num_slots, head_dim = slots_c.shape
    out = torch.empty_like(slots_c)
    if num_tokens == 0 or num_slots == 0 or head_dim == 0:
        return out
    smap_c = (
        torch.arange(num_slots, device=slots_c.device, dtype=torch.int64)
        if slot_map is None
        else slot_map.to(device=slots_c.device, dtype=torch.int64).contiguous()
    )
    block_d = max(16, triton.next_power_of_2(head_dim))
    if block_d > 4096:
        raise ValueError(f"head_dim={head_dim} exceeds single-block limit 4096.")
    _hy41_engram_canonical_fanin_kernel[(num_tokens, num_slots)](
        slots_c,
        mask_u8,
        smap_c,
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


__all__ = [
    "KERNEL_ENGRAM_FANIN_ID",
    "KERNEL_ENGRAM_SCATTER_FANIN_ID",
    "_TRITON_AVAILABLE",
    "hy41_engram_canonical_fanin_triton",
    "hy41_engram_canonical_scatter_fanin_triton",
]
