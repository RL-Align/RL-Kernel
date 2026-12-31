# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused LoRA add/scale + Row-08 tanh-GELU epilogue Triton kernel (RFC #1352 row 13).

After ``delta_fp32 = z @ B^T`` is produced by Row 07's ``wan_token_linear.gemm``
(or ``triton_ieee_gemm`` in ``ieee`` mode), this single coalesced pass computes
``pre = base_fp32 + scale * delta_fp32``, optionally saves ``pre`` for backward,
applies Row 08's exact ``_gelu_tanh_f32(pre)`` when ``apply_gelu=True`` so a
zero ``B`` matches ``wan_ffn_up_gelu`` bit-for-bit, and casts once to
``out_dtype``. Backward reuses Row 08's ``gelu_tanh_backward`` directly.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.gemm.wan_ffn_up_gelu import _gelu_tanh_f32

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_ELEM_BLOCK = 1024

if HAS_TRITON:

    @triton.jit
    def _fused_add_scale_gelu_kernel(
        BASE,
        DELTA,
        OUT,
        PRE,
        NUMEL,
        SCALE,
        APPLY_GELU: tl.constexpr,
        EMIT_PRE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < NUMEL
        base_val = tl.load(BASE + idx, mask=mask, other=0.0).to(tl.float32)
        delta_val = tl.load(DELTA + idx, mask=mask, other=0.0).to(tl.float32)
        pre = base_val + SCALE * delta_val
        if EMIT_PRE:
            tl.store(PRE + idx, pre, mask=mask)
        if APPLY_GELU:
            out = _gelu_tanh_f32(pre)
        else:
            out = pre
        tl.store(OUT + idx, out.to(OUT.dtype.element_ty), mask=mask)


def fused_add_scale_gelu(
    base_fp32: torch.Tensor,
    delta_fp32: torch.Tensor,
    scale: float,
    *,
    out_dtype: torch.dtype,
    apply_gelu: bool = False,
    emit_pre: bool = False,
    inplace_base: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``round(gelu?(base_fp32 + scale * delta_fp32))`` in one pass.

    When ``inplace_base=True`` and ``emit_pre=True``, ``pre`` reuses
    ``base_fp32`` in place (avoiding a second ``(M, N)`` FP32 allocation).
    """
    base_c = base_fp32.contiguous()
    delta_c = delta_fp32.contiguous()
    out = torch.empty(base_c.shape, device=base_c.device, dtype=out_dtype)
    if emit_pre:
        if inplace_base and base_c.dtype == torch.float32:
            pre = base_c
        else:
            pre = torch.empty(base_c.shape, device=base_c.device, dtype=torch.float32)
    else:
        pre = None
    numel = base_c.numel()
    if numel == 0:
        return out, pre
    with torch.cuda.device(base_c.device):
        _fused_add_scale_gelu_kernel[(triton.cdiv(numel, _ELEM_BLOCK),)](
            base_c,
            delta_c,
            out,
            pre if pre is not None else out,
            numel,
            float(scale),
            APPLY_GELU=apply_gelu,
            EMIT_PRE=emit_pre,
            BLOCK=_ELEM_BLOCK,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out, pre
