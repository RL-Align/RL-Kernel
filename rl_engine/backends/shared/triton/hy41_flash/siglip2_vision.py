# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic SM90 Triton kernels for Hy4.1-flash SigLIP2 vision align (RFC #1408 row 42).

Provides:
- ``hy41_siglip2_2d_rope_triton``: deterministic FP32 2D RoPE over patch
  ``(row_pos, col_pos)`` coordinates splitting ``head_dim=72`` into height (36)
  and width (36) halves (``enable_fp_fusion=False``).
- ``hy41_siglip2_merge_2x2_rmsnorm_triton``: fused 2x2 spatial patch merge
  ``[gh*gw, C] -> [(gh//2)*(gw//2), 4*C]`` + FP32 RMSNorm (``eps=1e-5``).
- ``hy41_engram_ple_mask_zero_triton``: strict ``ple_mask`` zeroing guaranteeing
  exact positive zero (``+0.0``) on every visual token position.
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

KERNEL_SIGLIP2_2D_ROPE_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.siglip2_vision" "._hy41_siglip2_2d_rope_kernel"
)
KERNEL_SIGLIP2_MERGE_NORM_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.siglip2_vision"
    "._hy41_siglip2_merge_2x2_rmsnorm_kernel"
)
KERNEL_PLE_MASK_ZERO_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.siglip2_vision"
    "._hy41_engram_ple_mask_zero_kernel"
)

if _TRITON_AVAILABLE:

    @triton.jit
    def _hy41_siglip2_2d_rope_kernel(
        x_ptr,  # [num_tokens, num_heads, head_dim]
        cos_h_ptr,  # [num_tokens, half_axis] fp32
        sin_h_ptr,  # [num_tokens, half_axis] fp32
        cos_w_ptr,  # [num_tokens, half_axis] fp32
        sin_w_ptr,  # [num_tokens, half_axis] fp32
        out_ptr,  # [num_tokens, num_heads, head_dim]
        num_heads,
        stride_xt,
        stride_xh,
        stride_xd,
        stride_ot,
        stride_oh,
        stride_od,
        HALF_AXIS: tl.constexpr,  # head_dim // 4 (18 for head_dim=72)
        BLOCK_A: tl.constexpr,
        INVERSE: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        offs = tl.arange(0, BLOCK_A).to(tl.int64)
        mask = offs < HALF_AXIS

        axis_dim = HALF_AXIS * 2
        x_base = x_ptr + tok * stride_xt + head * stride_xh
        o_base = out_ptr + tok * stride_ot + head * stride_oh
        c_base = tok * HALF_AXIS

        # Height half: [0, axis_dim)
        x_h0 = tl.load(x_base + offs * stride_xd, mask=mask, other=0.0).to(tl.float32)
        x_h1 = tl.load(x_base + (offs + HALF_AXIS) * stride_xd, mask=mask, other=0.0).to(tl.float32)
        ch = tl.load(cos_h_ptr + c_base + offs, mask=mask, other=1.0).to(tl.float32)
        sh = tl.load(sin_h_ptr + c_base + offs, mask=mask, other=0.0).to(tl.float32)
        if INVERSE:
            sh = -sh
        y_h0 = x_h0 * ch - x_h1 * sh
        y_h1 = x_h0 * sh + x_h1 * ch
        tl.store(o_base + offs * stride_od, y_h0, mask=mask)
        tl.store(o_base + (offs + HALF_AXIS) * stride_od, y_h1, mask=mask)

        # Width half: [axis_dim, 2 * axis_dim)
        x_w0 = tl.load(x_base + (axis_dim + offs) * stride_xd, mask=mask, other=0.0).to(tl.float32)
        x_w1 = tl.load(x_base + (axis_dim + offs + HALF_AXIS) * stride_xd, mask=mask, other=0.0).to(
            tl.float32
        )
        cw = tl.load(cos_w_ptr + c_base + offs, mask=mask, other=1.0).to(tl.float32)
        sw = tl.load(sin_w_ptr + c_base + offs, mask=mask, other=0.0).to(tl.float32)
        if INVERSE:
            sw = -sw
        y_w0 = x_w0 * cw - x_w1 * sw
        y_w1 = x_w0 * sw + x_w1 * cw
        tl.store(o_base + (axis_dim + offs) * stride_od, y_w0, mask=mask)
        tl.store(o_base + (axis_dim + offs + HALF_AXIS) * stride_od, y_w1, mask=mask)

    @triton.jit
    def _hy41_siglip2_merge_2x2_rmsnorm_kernel(
        x_ptr,  # [grid_h, grid_w, C]
        w_ptr,  # [4 * C]
        out_ptr,  # [merged_tokens, 4 * C]
        grid_w,
        C,
        EPS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        mg_w = grid_w // 2
        mr = pid // mg_w
        mc = pid % mg_w
        r0 = mr * 2
        c0 = mc * 2

        offs = tl.arange(0, BLOCK_C).to(tl.int64)
        mask = offs < C
        # 2x2 order: (0,0), (0,1), (1,0), (1,1)
        x00 = tl.load(x_ptr + (r0 * grid_w + c0) * C + offs, mask=mask, other=0.0).to(tl.float32)
        x01 = tl.load(x_ptr + (r0 * grid_w + c0 + 1) * C + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        x10 = tl.load(x_ptr + ((r0 + 1) * grid_w + c0) * C + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        x11 = tl.load(x_ptr + ((r0 + 1) * grid_w + c0 + 1) * C + offs, mask=mask, other=0.0).to(
            tl.float32
        )

        ss = (
            tl.sum(x00 * x00, axis=0)
            + tl.sum(x01 * x01, axis=0)
            + tl.sum(x10 * x10, axis=0)
            + tl.sum(x11 * x11, axis=0)
        )
        rstd = tl.rsqrt(ss / (4.0 * C) + EPS)

        o_base = out_ptr + pid * (4 * C)
        w0 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + C + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * C + offs, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * C + offs, mask=mask, other=0.0).to(tl.float32)

        tl.store(o_base + offs, x00 * rstd * w0, mask=mask)
        tl.store(o_base + C + offs, x01 * rstd * w1, mask=mask)
        tl.store(o_base + 2 * C + offs, x10 * rstd * w2, mask=mask)
        tl.store(o_base + 3 * C + offs, x11 * rstd * w3, mask=mask)

    @triton.jit
    def _hy41_engram_ple_mask_zero_kernel(
        x_ptr,  # [T, D]
        mask_ptr,  # [T] uint8
        out_ptr,  # [T, D]
        D,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs = blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        valid = offs < D
        keep = tl.load(mask_ptr + tok) != 0
        val = tl.load(x_ptr + tok * D + offs, mask=valid, other=0.0)
        zero = tl.zeros((BLOCK_D,), dtype=val.dtype)
        tl.store(out_ptr + tok * D + offs, tl.where(keep, val, zero), mask=valid)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for Hy4.1-flash SigLIP2 vision kernels.")


def hy41_siglip2_2d_rope_triton(
    x: Tensor,
    cos_h: Tensor,
    sin_h: Tensor,
    cos_w: Tensor,
    sin_w: Tensor,
    *,
    inverse: bool = False,
) -> Tensor:
    """Apply deterministic FP32 2D RoPE to ``[T, num_heads, head_dim]``."""
    _require_triton()
    x_c = x.contiguous()
    ch = cos_h.float().contiguous()
    sh = sin_h.float().contiguous()
    cw = cos_w.float().contiguous()
    sw = sin_w.float().contiguous()
    num_tokens, num_heads, head_dim = x_c.shape
    half_axis = head_dim // 4
    out = torch.empty_like(x_c)
    if num_tokens == 0:
        return out
    block_a = max(16, triton.next_power_of_2(half_axis))
    _hy41_siglip2_2d_rope_kernel[(num_tokens, num_heads)](
        x_c,
        ch,
        sh,
        cw,
        sw,
        out,
        num_heads,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HALF_AXIS=half_axis,
        BLOCK_A=block_a,
        INVERSE=inverse,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


def hy41_siglip2_merge_2x2_rmsnorm_triton(
    patches: Tensor,
    norm_weight: Tensor,
    grid_h: int,
    grid_w: int,
    *,
    eps: float = 1e-5,
) -> Tensor:
    """Fused 2x2 spatial patch merge and FP32 RMSNorm."""
    _require_triton()
    p_c = patches.contiguous()
    w_c = norm_weight.contiguous()
    C = p_c.shape[-1]
    merged_tokens = (grid_h // 2) * (grid_w // 2)
    out = torch.empty((merged_tokens, 4 * C), device=p_c.device, dtype=p_c.dtype)
    if merged_tokens == 0:
        return out
    block_c = max(64, triton.next_power_of_2(C))
    _hy41_siglip2_merge_2x2_rmsnorm_kernel[(merged_tokens,)](
        p_c,
        w_c,
        out,
        grid_w,
        C,
        EPS=float(eps),
        BLOCK_C=block_c,
        num_warps=4 if block_c <= 1024 else 8,
        enable_fp_fusion=False,
    )
    return out


def hy41_engram_ple_mask_zero_triton(engram_features: Tensor, ple_mask: Tensor) -> Tensor:
    """Zero Engram features strictly to ``+0.0`` where ``~ple_mask``."""
    _require_triton()
    orig_shape = engram_features.shape
    num_tokens = orig_shape[0]
    flat_d = engram_features.numel() // max(1, num_tokens)
    x_2d = engram_features.contiguous().view(num_tokens, flat_d)
    m_u8 = ple_mask.to(torch.uint8).contiguous()
    out_2d = torch.empty_like(x_2d)
    if num_tokens == 0 or flat_d == 0:
        return out_2d.view(orig_shape)
    block_d = 512
    grid = (num_tokens, triton.cdiv(flat_d, block_d))
    _hy41_engram_ple_mask_zero_kernel[grid](
        x_2d, m_u8, out_2d, flat_d, BLOCK_D=block_d, num_warps=4
    )
    return out_2d.view(orig_shape)


__all__ = [
    "KERNEL_PLE_MASK_ZERO_ID",
    "KERNEL_SIGLIP2_2D_ROPE_ID",
    "KERNEL_SIGLIP2_MERGE_NORM_ID",
    "_TRITON_AVAILABLE",
    "hy41_engram_ple_mask_zero_triton",
    "hy41_siglip2_2d_rope_triton",
    "hy41_siglip2_merge_2x2_rmsnorm_triton",
]
