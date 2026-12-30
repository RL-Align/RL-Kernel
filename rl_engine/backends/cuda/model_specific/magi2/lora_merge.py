# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA/Triton MAGI-2 482B LoRA merge operator (RFC #1654 row 17).

Contract ``magi2-lora-merge-v1``:
- Single merge function ``W + s * (B @ A)`` in FP32, rounded once to BF16
  (or kept in FP32 when ``out_dtype=torch.float32`` for pre-rounding checks).
- Supports 2D linear weights ``(N, K)`` and 3D stacked expert weights ``(E, N, K)``
  at ranks ``8``, ``16``, and ``32``.
- Per-call and full-stack expert merges are bitwise equal (``torch.equal``).
- Backward computes ``dA`` and ``dB`` from ``dW`` strictly in FP32 using
  deterministic ascending tile reductions with zero atomics and no global flag.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.model_specific.magi2.lora_merge import (
    triton_magi2_lora_merge_bwd_da,
    triton_magi2_lora_merge_bwd_db,
    triton_magi2_lora_merge_fwd,
)
from rl_engine.reference.model_specific.magi2.lora_merge import (
    CONTRACT,
    SUPPORTED_RANKS,
    validate_magi2_lora_merge,
)

ROW_NUMBER = "17"
ROW_NAME = "lora_merge"
BACKEND_ID = "triton.magi2.lora_merge"


class _Magi2LoraMergeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scale: float,
        out_dtype: torch.dtype,
        is_batched: bool,
    ) -> torch.Tensor:
        w_3d = weight.detach().contiguous()
        a_3d = lora_a.detach().contiguous()
        b_3d = lora_b.detach().contiguous()
        if not is_batched:
            w_3d = w_3d.unsqueeze(0)
            a_3d = a_3d.unsqueeze(0)
            b_3d = b_3d.unsqueeze(0)

        out_3d = triton_magi2_lora_merge_fwd(w_3d, a_3d, b_3d, float(scale), out_dtype=out_dtype)
        ctx.save_for_backward(a_3d, b_3d)
        ctx.scale = float(scale)
        ctx.is_batched = is_batched
        ctx.w_dtype = weight.dtype
        return out_3d if is_batched else out_3d.squeeze(0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_3d, b_3d = ctx.saved_tensors
        need_w, need_a, need_b = ctx.needs_input_grad[:3]
        dw = grad_out.detach().contiguous()
        dw_3d = dw if ctx.is_batched else dw.unsqueeze(0)

        d_w = None
        if need_w:
            d_w = dw.to(ctx.w_dtype)

        d_a = None
        if need_a:
            da_3d = triton_magi2_lora_merge_bwd_da(dw_3d, b_3d, ctx.scale)
            da = da_3d if ctx.is_batched else da_3d.squeeze(0)
            # PyTorch autograd requires returned grad dtype to match the input tensor dtype;
            # callers needing unrounded FP32 grads for BF16 factors use
            # magi2_lora_merge_backward_fp32.
            d_a = da.to(a_3d.dtype)

        d_b = None
        if need_b:
            db_3d = triton_magi2_lora_merge_bwd_db(dw_3d, a_3d, ctx.scale)
            db = db_3d if ctx.is_batched else db_3d.squeeze(0)
            d_b = db.to(b_3d.dtype)

        return d_w, d_a, d_b, None, None, None


def magi2_lora_merge_backward_fp32(
    grad_out: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    *,
    factor_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unrounded FP32 ``(dA, dB)`` gradients from ``dW`` (for both FP32 and BF16 factors)."""
    dummy_w = torch.empty(
        (*grad_out.shape[:-2], grad_out.shape[-2], grad_out.shape[-1]),
        device=grad_out.device,
        dtype=torch.bfloat16,
    )
    is_batched, _, _, _, _ = validate_magi2_lora_merge(
        dummy_w, lora_a, lora_b, scale, factor_dtype=factor_dtype, out_dtype=torch.float32
    )
    if not grad_out.is_cuda:
        raise ValueError("magi2_lora_merge_backward_fp32: requires CUDA tensors")
    dw_3d = grad_out.detach().contiguous()
    a_3d = lora_a.detach().contiguous()
    b_3d = lora_b.detach().contiguous()
    if not is_batched:
        dw_3d = dw_3d.unsqueeze(0)
        a_3d = a_3d.unsqueeze(0)
        b_3d = b_3d.unsqueeze(0)
    da_3d = triton_magi2_lora_merge_bwd_da(dw_3d, b_3d, float(scale))
    db_3d = triton_magi2_lora_merge_bwd_db(dw_3d, a_3d, float(scale))
    if not is_batched:
        return da_3d.squeeze(0), db_3d.squeeze(0)
    return da_3d, db_3d


def magi2_lora_merge(
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    *,
    factor_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Merge ``W + s * (B @ A)`` in FP32 with a single rounding to ``out_dtype``.

    Autograd returns factor gradients ``dA`` and ``dB`` in each input factor's
    dtype (FP32 for FP32 factors, BF16 for BF16 factors); use
    :func:`magi2_lora_merge_backward_fp32` for unrounded FP32 gradients for both.
    """
    is_batched, _, _, _, _ = validate_magi2_lora_merge(
        weight, lora_a, lora_b, scale, factor_dtype=factor_dtype, out_dtype=out_dtype
    )
    if not weight.is_cuda:
        raise ValueError("magi2_lora_merge: requires CUDA tensors")
    return _Magi2LoraMergeFn.apply(weight, lora_a, lora_b, float(scale), out_dtype, is_batched)


class Magi2LoraMergeOp:
    """Operator wrapper matching the RL-Kernel contract harness."""

    op_class = "reduction"
    contract = CONTRACT
    row_number = ROW_NUMBER
    row_name = ROW_NAME
    backend_id = BACKEND_ID

    def __call__(
        self,
        weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scale: float | int,
        *,
        factor_dtype: torch.dtype = torch.float32,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        return magi2_lora_merge(
            weight,
            lora_a,
            lora_b,
            scale,
            factor_dtype=factor_dtype,
            out_dtype=out_dtype,
        )


__all__ = [
    "BACKEND_ID",
    "CONTRACT",
    "ROW_NAME",
    "ROW_NUMBER",
    "SUPPORTED_RANKS",
    "Magi2LoraMergeOp",
    "magi2_lora_merge",
    "magi2_lora_merge_backward_fp32",
]
