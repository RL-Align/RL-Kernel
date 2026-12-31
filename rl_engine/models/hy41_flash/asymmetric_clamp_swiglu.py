# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash asymmetric Clamp-SwiGLU operator (RFC #1408 row 15).

Implements ``HYV4FlashExperts._apply_gate`` from Transformers #50903 without
modifying DeepSeek-V4/V4.1 activation defaults:

- ``swiglu_limit = 10.0`` (default; must be finite and strictly positive).
- ``gate`` is clamped asymmetrically from ABOVE ONLY (``gate <= limit``);
  values ``gate < -limit`` are preserved with non-zero gradient.
- ``up`` is clamped symmetrically (``-limit <= up <= limit``).
- Forward and backward compute in FP32 with implicit FP fusion disabled inside
  the Triton kernels and round to the input dtype on store.
- Clamped boundaries have strictly zero derivative:
  ``dgate = 0`` for ``gate >= limit``, ``dup = 0`` for ``|up| >= limit``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.asymmetric_clamp_swiglu import (
    _TRITON_AVAILABLE,
    KERNEL_BWD_ID,
    asymmetric_clamp_swiglu_bwd_triton,
    asymmetric_clamp_swiglu_fwd_triton,
    asymmetric_clamp_swiglu_packed_bwd_triton,
    asymmetric_clamp_swiglu_packed_fwd_triton,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-asymmetric-clamp-swiglu-v1"
HY41_SWIGLU_LIMIT = 10.0
HY41_MOE_INTERMEDIATE_SIZE = 1536

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_limit(swiglu_limit: float) -> float:
    if isinstance(swiglu_limit, bool) or not isinstance(swiglu_limit, (int, float)):
        raise TypeError(f"swiglu_limit must be a real number, got {type(swiglu_limit).__name__}.")
    limit = float(swiglu_limit)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(f"swiglu_limit must be finite and > 0, got {swiglu_limit!r}.")
    return limit


def _validate_separate(gate: Tensor, up: Tensor) -> None:
    if gate.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"gate dtype must be in {_SUPPORTED_DTYPES}, got {gate.dtype}.")
    if up.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"up dtype must be in {_SUPPORTED_DTYPES}, got {up.dtype}.")
    if gate.dtype != up.dtype:
        raise TypeError(f"gate and up must share dtype, got {gate.dtype} and {up.dtype}.")
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must share shape, got {tuple(gate.shape)} vs {tuple(up.shape)}."
        )
    if gate.device != up.device:
        raise RuntimeError(f"gate and up must share device, got '{gate.device}' vs '{up.device}'.")


def _validate_packed(gate_up: Tensor) -> None:
    if gate_up.ndim == 0:
        raise ValueError("packed gate_up must have at least one dimension.")
    width = gate_up.shape[-1]
    if width <= 0 or width % 2 != 0:
        raise ValueError(f"packed gate_up last dim must be positive and even, got {width}.")
    if gate_up.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"packed gate_up dtype must be in {_SUPPORTED_DTYPES}, got {gate_up.dtype}."
        )


def asymmetric_clamp_swiglu_reference(
    gate: Tensor,
    up: Tensor,
    swiglu_limit: float = HY41_SWIGLU_LIMIT,
) -> Tensor:
    """Independent pure-PyTorch FP32 reference for Hy4.1-flash asymmetric Clamp-SwiGLU."""
    limit = _validate_limit(swiglu_limit)
    _validate_separate(gate, up)
    g = torch.clamp(gate.float(), min=None, max=limit)
    u = torch.clamp(up.float(), min=-limit, max=limit)
    out = F.silu(g) * u
    return out.to(gate.dtype)


def asymmetric_clamp_swiglu_bwd_reference(
    dout: Tensor,
    gate: Tensor,
    up: Tensor,
    swiglu_limit: float = HY41_SWIGLU_LIMIT,
) -> tuple[Tensor, Tensor]:
    """Independent analytical FP32 backward reference with zero boundary derivatives."""
    limit = _validate_limit(swiglu_limit)
    _validate_separate(gate, up)
    if dout.shape != gate.shape:
        raise ValueError(f"dout shape {tuple(dout.shape)} != gate shape {tuple(gate.shape)}.")
    g_raw = gate.float()
    u_raw = up.float()
    g = torch.clamp(g_raw, min=None, max=limit)
    u = torch.clamp(u_raw, min=-limit, max=limit)
    sig = torch.sigmoid(g)
    silu_g = g * sig
    dsilu = sig * (1.0 + g * (1.0 - sig))
    dout_f = dout.float()
    zero = torch.zeros_like(dout_f)
    dgate = torch.where(g_raw < limit, dout_f * u * dsilu, zero)
    dup = torch.where((u_raw > -limit) & (u_raw < limit), dout_f * silu_g, zero)
    return dgate.to(gate.dtype), dup.to(up.dtype)


class _AsymmetricClampSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: Tensor, up: Tensor, limit: float, use_triton: bool) -> Tensor:
        ctx.save_for_backward(gate, up)
        ctx.limit = limit
        ctx.use_triton = use_triton
        if use_triton:
            return asymmetric_clamp_swiglu_fwd_triton(gate, up, limit)
        return asymmetric_clamp_swiglu_reference(gate, up, limit)

    @staticmethod
    def backward(ctx, dout: Tensor):
        gate, up = ctx.saved_tensors
        if ctx.use_triton:
            dgate, dup = asymmetric_clamp_swiglu_bwd_triton(dout, gate, up, ctx.limit)
            record_backward(
                "hy41_asymmetric_clamp_swiglu",
                kernel_id=KERNEL_BWD_ID,
                impl="triton_hy41_asymmetric_clamp_swiglu",
                family="triton",
            )
        else:
            dgate, dup = asymmetric_clamp_swiglu_bwd_reference(dout, gate, up, ctx.limit)
            record_backward(
                "hy41_asymmetric_clamp_swiglu",
                kernel_id="rl_engine.models.hy41_flash.asymmetric_clamp_swiglu.reference",
                impl="pytorch_hy41_asymmetric_clamp_swiglu",
                family="pytorch",
            )
        return (
            dgate if ctx.needs_input_grad[0] else None,
            dup if ctx.needs_input_grad[1] else None,
            None,
            None,
        )


class _PackedAsymmetricClampSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: Tensor, limit: float, use_triton: bool) -> Tensor:
        ctx.save_for_backward(gate_up)
        ctx.limit = limit
        ctx.use_triton = use_triton
        if use_triton:
            return asymmetric_clamp_swiglu_packed_fwd_triton(gate_up, limit)
        gate, up = gate_up.chunk(2, dim=-1)
        return asymmetric_clamp_swiglu_reference(gate, up, limit)

    @staticmethod
    def backward(ctx, dout: Tensor):
        (gate_up,) = ctx.saved_tensors
        if ctx.use_triton:
            dpacked = asymmetric_clamp_swiglu_packed_bwd_triton(dout, gate_up, ctx.limit)
            record_backward(
                "hy41_asymmetric_clamp_swiglu",
                kernel_id=KERNEL_BWD_ID,
                impl="triton_hy41_asymmetric_clamp_swiglu_packed",
                family="triton",
            )
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            dgate, dup = asymmetric_clamp_swiglu_bwd_reference(dout, gate, up, ctx.limit)
            dpacked = torch.cat([dgate, dup], dim=-1)
            record_backward(
                "hy41_asymmetric_clamp_swiglu",
                kernel_id="rl_engine.models.hy41_flash.asymmetric_clamp_swiglu.reference",
                impl="pytorch_hy41_asymmetric_clamp_swiglu_packed",
                family="pytorch",
            )
        return dpacked if ctx.needs_input_grad[0] else None, None, None


def hy41_asymmetric_clamp_swiglu(
    *,
    gate: Tensor | None = None,
    up: Tensor | None = None,
    gate_up: Tensor | None = None,
    swiglu_limit: float = HY41_SWIGLU_LIMIT,
    use_triton: bool = True,
) -> Tensor:
    """Apply Hy4.1-flash asymmetric Clamp-SwiGLU to separate or packed inputs.

    Pass either ``(gate=..., up=...)`` or ``gate_up=...`` (keyword-only to
    prevent accidental operand swaps).
    """
    limit = _validate_limit(swiglu_limit)
    if gate_up is not None:
        if gate is not None or up is not None:
            raise ValueError("Pass either gate_up OR (gate, up), not both.")
        _validate_packed(gate_up)
        dispatch_triton = bool(use_triton and gate_up.is_cuda)
        if dispatch_triton and not _TRITON_AVAILABLE:
            raise RuntimeError("Triton is required when use_triton=True on CUDA.")
        return _PackedAsymmetricClampSwiGLUFn.apply(gate_up, limit, dispatch_triton)

    if gate is None or up is None:
        raise ValueError("Both gate and up must be provided when gate_up is None.")
    _validate_separate(gate, up)
    dispatch_triton = bool(use_triton and gate.is_cuda)
    if dispatch_triton and not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required when use_triton=True on CUDA.")
    return _AsymmetricClampSwiGLUFn.apply(gate, up, limit, dispatch_triton)


class HYV4FlashAsymmetricClampSwiGLU(nn.Module):
    """Module wrapper for Hy4.1-flash routed-expert asymmetric Clamp-SwiGLU."""

    def __init__(self, swiglu_limit: float = HY41_SWIGLU_LIMIT, *, use_triton: bool = True):
        super().__init__()
        self.swiglu_limit = _validate_limit(swiglu_limit)
        self.use_triton = bool(use_triton)

    def forward(
        self,
        *,
        gate: Tensor | None = None,
        up: Tensor | None = None,
        gate_up: Tensor | None = None,
    ) -> Tensor:
        return hy41_asymmetric_clamp_swiglu(
            gate=gate,
            up=up,
            gate_up=gate_up,
            swiglu_limit=self.swiglu_limit,
            use_triton=self.use_triton,
        )


__all__ = [
    "CONTRACT",
    "HY41_MOE_INTERMEDIATE_SIZE",
    "HY41_SWIGLU_LIMIT",
    "HYV4FlashAsymmetricClampSwiGLU",
    "asymmetric_clamp_swiglu_bwd_reference",
    "asymmetric_clamp_swiglu_reference",
    "hy41_asymmetric_clamp_swiglu",
]
