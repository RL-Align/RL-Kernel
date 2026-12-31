# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton kernels for Hy4.1-flash asymmetric Clamp-SwiGLU (RFC #1408 row 15).

Matches upstream ``HYV4FlashExperts._apply_gate`` (Transformers #50903):

    g = min(gate, limit)                # asymmetric: NO lower bound on gate
    u = clamp(up, -limit, limit)        # symmetric clamp on up
    out = silu(g) * u                   # FP32 math, rounded on store

Implicit FP fusion is disabled on all launches so FP32 products and adds round
separately and deterministically. BF16/FP16 stores preserve zero sign, matching
the repo's elementwise activation contract.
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

KERNEL_FWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.asymmetric_clamp_swiglu"
    "._asymmetric_clamp_swiglu_fwd_kernel"
)
KERNEL_BWD_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.asymmetric_clamp_swiglu"
    "._asymmetric_clamp_swiglu_bwd_kernel"
)

_BLOCK_SIZE = 1024
_PACKED_BLOCK_SIZE = 512
_NUM_WARPS = 4

if _TRITON_AVAILABLE:

    @triton.jit
    def _cast_preserving_zero_sign(value, dtype: tl.constexpr):
        rounded = value.to(dtype)
        if dtype == tl.float16 or dtype == tl.bfloat16:
            rounded_bits = rounded.to(tl.uint16, bitcast=True)
            is_zero = (rounded_bits & 0x7FFF) == 0
            fp32_bits = value.to(tl.uint32, bitcast=True)
            signed_zero = ((fp32_bits >> 16) & 0x8000).to(tl.uint16)
            return tl.where(is_zero, signed_zero, rounded_bits).to(dtype, bitcast=True)
        return rounded

    @triton.jit
    def _asymmetric_clamp_swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        limit,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # Asymmetric clamp: cap gate from above only; preserve gate < -limit.
        g = tl.minimum(gate, limit)
        # Symmetric clamp on up branch.
        u = tl.maximum(tl.minimum(up, limit), -limit)
        sig = tl.div_rn(1.0, 1.0 + tl.exp(-g))
        silu_g = g * sig
        out = silu_g * u
        tl.store(
            out_ptr + offs,
            _cast_preserving_zero_sign(out, out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _asymmetric_clamp_swiglu_bwd_kernel(
        dout_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        n_elements,
        limit,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.minimum(gate, limit)
        u = tl.maximum(tl.minimum(up, limit), -limit)
        sig = tl.div_rn(1.0, 1.0 + tl.exp(-g))
        silu_g = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        # Boundary derivatives are strictly zero at clamped regions:
        # gate >= limit -> dgate = 0 (gate < -limit stays active!)
        # up <= -limit or up >= limit -> dup = 0.
        dgate = tl.where(gate < limit, (dout * u) * dsilu, 0.0)
        dup = tl.where((up > -limit) & (up < limit), dout * silu_g, 0.0)
        tl.store(
            dgate_ptr + offs,
            _cast_preserving_zero_sign(dgate, dgate_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            dup_ptr + offs,
            _cast_preserving_zero_sign(dup, dup_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _asymmetric_clamp_swiglu_packed_fwd_kernel(
        packed_ptr,
        out_ptr,
        rows,
        half_width,
        limit,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        cols = col_block * BLOCK + tl.arange(0, BLOCK)
        mask = (row < rows) & (cols < half_width)
        row_base = row * (2 * half_width)
        gate = tl.load(packed_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(packed_ptr + row_base + half_width + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.minimum(gate, limit)
        u = tl.maximum(tl.minimum(up, limit), -limit)
        sig = tl.div_rn(1.0, 1.0 + tl.exp(-g))
        out = (g * sig) * u
        out_base = row * half_width
        tl.store(
            out_ptr + out_base + cols,
            _cast_preserving_zero_sign(out, out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _asymmetric_clamp_swiglu_packed_bwd_kernel(
        dout_ptr,
        packed_ptr,
        dpacked_ptr,
        rows,
        half_width,
        limit,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        cols = col_block * BLOCK + tl.arange(0, BLOCK)
        mask = (row < rows) & (cols < half_width)
        out_base = row * half_width
        row_base = row * (2 * half_width)
        dout = tl.load(dout_ptr + out_base + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(packed_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(packed_ptr + row_base + half_width + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.minimum(gate, limit)
        u = tl.maximum(tl.minimum(up, limit), -limit)
        sig = tl.div_rn(1.0, 1.0 + tl.exp(-g))
        silu_g = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        dgate = tl.where(gate < limit, (dout * u) * dsilu, 0.0)
        dup = tl.where((up > -limit) & (up < limit), dout * silu_g, 0.0)
        tl.store(
            dpacked_ptr + row_base + cols,
            _cast_preserving_zero_sign(dgate, dpacked_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            dpacked_ptr + row_base + half_width + cols,
            _cast_preserving_zero_sign(dup, dpacked_ptr.dtype.element_ty),
            mask=mask,
        )


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash asymmetric Clamp-SwiGLU")


def asymmetric_clamp_swiglu_fwd_triton(gate: Tensor, up: Tensor, limit: float) -> Tensor:
    """Launch Triton forward for separate ``(gate, up)`` tensors."""
    _require_triton()
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.empty_like(gate_c)
    n_elements = gate_c.numel()
    if n_elements == 0:
        return out
    grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
    _asymmetric_clamp_swiglu_fwd_kernel[grid](
        gate_c,
        up_c,
        out,
        n_elements,
        float(limit),
        BLOCK=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


def asymmetric_clamp_swiglu_bwd_triton(
    dout: Tensor, gate: Tensor, up: Tensor, limit: float
) -> tuple[Tensor, Tensor]:
    """Launch Triton backward for separate ``(gate, up)`` tensors."""
    _require_triton()
    dout_c = dout.contiguous()
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    dgate = torch.empty_like(gate_c)
    dup = torch.empty_like(up_c)
    n_elements = gate_c.numel()
    if n_elements == 0:
        return dgate, dup
    grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
    _asymmetric_clamp_swiglu_bwd_kernel[grid](
        dout_c,
        gate_c,
        up_c,
        dgate,
        dup,
        n_elements,
        float(limit),
        BLOCK=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return dgate, dup


def asymmetric_clamp_swiglu_packed_fwd_triton(gate_up: Tensor, limit: float) -> Tensor:
    """Launch Triton forward for packed ``[..., 2 * H]`` ``[gate | up]`` input."""
    _require_triton()
    packed_c = gate_up.contiguous()
    half_width = packed_c.shape[-1] // 2
    out_shape = packed_c.shape[:-1] + (half_width,)
    out = torch.empty(out_shape, device=packed_c.device, dtype=packed_c.dtype)
    rows = packed_c.numel() // (2 * half_width)
    if rows == 0:
        return out
    grid = (rows, triton.cdiv(half_width, _PACKED_BLOCK_SIZE))
    _asymmetric_clamp_swiglu_packed_fwd_kernel[grid](
        packed_c.view(rows, 2 * half_width),
        out.view(rows, half_width),
        rows,
        half_width,
        float(limit),
        BLOCK=_PACKED_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


def asymmetric_clamp_swiglu_packed_bwd_triton(
    dout: Tensor, gate_up: Tensor, limit: float
) -> Tensor:
    """Launch Triton backward for packed ``[..., 2 * H]`` ``[gate | up]`` input."""
    _require_triton()
    dout_c = dout.contiguous()
    packed_c = gate_up.contiguous()
    half_width = packed_c.shape[-1] // 2
    dpacked = torch.empty_like(packed_c)
    rows = packed_c.numel() // (2 * half_width)
    if rows == 0:
        return dpacked
    grid = (rows, triton.cdiv(half_width, _PACKED_BLOCK_SIZE))
    _asymmetric_clamp_swiglu_packed_bwd_kernel[grid](
        dout_c.view(rows, half_width),
        packed_c.view(rows, 2 * half_width),
        dpacked.view(rows, 2 * half_width),
        rows,
        half_width,
        float(limit),
        BLOCK=_PACKED_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return dpacked


__all__ = [
    "KERNEL_BWD_ID",
    "KERNEL_FWD_ID",
    "_TRITON_AVAILABLE",
    "asymmetric_clamp_swiglu_bwd_triton",
    "asymmetric_clamp_swiglu_fwd_triton",
    "asymmetric_clamp_swiglu_packed_bwd_triton",
    "asymmetric_clamp_swiglu_packed_fwd_triton",
]
