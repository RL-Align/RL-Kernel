# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA SM90 forward for the Muse soft-capped LM-head selected log-prob.

The SM90 kernel emits FP32 partials for 128-column vocabulary tiles.
Backward recomputes projections using the shared Triton GEMM; with the Muse overlay
(``RL_KERNEL_MUSE_OVERLAY`` selecting ``lmhead_logp``) a bias-free SM90 call runs the
bounded-scratch CUDA backward instead (same bytes, see ``softcap_backward_sm90``).
"""

from __future__ import annotations

import importlib.util
import os
from typing import Optional

import torch
from torch.autograd.function import once_differentiable

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.reference.logprob.softcap_linear_logp import (
    _validate_shapes,
    chunked_softcap_linear_logp_backward,
)

CONTRACT_VERSION = "cuda-fused-softcap-linear-logp-sm90-bf16-target-excluded-v3"
CANONICAL_VOCAB_TILE = 128


def _cuda_available() -> bool:
    return _EXT_AVAILABLE and hasattr(_C, "fused_softcap_linear_logp_sm90")


def softcap_forward_kernel(hidden_2d: torch.Tensor, bias: Optional[torch.Tensor], cap: float):
    """The SM90 forward entry: the reference mma.sync kernel, or the Muse overlay's TMA + WGMMA
    forward (kernel/lmhead-logp a944346a, same partials bit for bit) when
    ``RL_KERNEL_MUSE_OVERLAY`` selects ``lmhead_logp`` and the call is in its scope (bias-free,
    rows > 0, hidden size a multiple of 32, cap 20). Returns ``(kernel, overlay)``."""
    from rl_engine.runtime.muse_overlay import INTEGRATED_OPS, overlay_active

    if not overlay_active("lmhead_logp"):
        return _C.fused_softcap_linear_logp_sm90, False
    if bias is not None or hidden_2d.size(0) == 0 or hidden_2d.size(1) % 32 or float(cap) != 20.0:
        return _C.fused_softcap_linear_logp_sm90, False
    symbol = INTEGRATED_OPS["lmhead_logp"].symbol
    kernel = getattr(_C, symbol, None)
    if kernel is None:
        raise RuntimeError(
            f"RL_KERNEL_MUSE_OVERLAY selects lmhead_logp, but _C has no {symbol}; rebuild the "
            "overlay extension or drop lmhead_logp from RL_KERNEL_MUSE_OVERLAY_OPS"
        )
    return kernel, True


def softcap_backward_route(hidden_2d, weight, bias, hidden_dtype, weight_dtype) -> bool:
    """True when the Muse overlay's bounded-scratch backward runs this call: the overlay selects
    ``lmhead_logp`` and the call is in its scope (SM90, BF16, bias-free, hidden size a multiple
    of 32, contiguous aligned operands). Out of scope, or overlay off: the reference backward.
    Fails closed when the overlay is on but the extension lacks the backward kernels."""
    from rl_engine.runtime.muse_overlay import overlay_active

    if not overlay_active("lmhead_logp"):
        return False
    from rl_engine.backends.cuda.logprob import softcap_backward_sm90 as bounded

    if bounded._ext() is None:
        raise RuntimeError(
            "RL_KERNEL_MUSE_OVERLAY selects lmhead_logp, but _C lacks the bounded backward "
            f"kernels {bounded._SYMBOLS}; rebuild the overlay extension or drop lmhead_logp "
            "from RL_KERNEL_MUSE_OVERLAY_OPS"
        )
    return bounded.bounded_backward_applies(hidden_2d, weight, bias, hidden_dtype, weight_dtype)


def _reject_fast_math() -> None:
    value = os.getenv("KERNEL_ALIGN_USE_FAST_MATH", "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        raise RuntimeError("strict softcap CUDA path requires KERNEL_ALIGN_USE_FAST_MATH disabled")


def _require_triton_backward() -> None:
    if importlib.util.find_spec("triton") is None:
        raise RuntimeError("CUDA softcap requires Triton for its fixed-order shared backward")


def _check_cuda_inputs(
    hidden: torch.Tensor, weight: torch.Tensor, target_ids: torch.Tensor
) -> None:
    if not hidden.is_cuda:
        raise RuntimeError("CUDA softcap_linear_logp requires CUDA tensors")
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("CUDA softcap_linear_logp requires bfloat16 hidden and weight")
    if weight.device != hidden.device:
        raise ValueError("hidden and weight must share a device")
    if target_ids.device != hidden.device:
        raise ValueError("target_ids must share the hidden device")
    _require_triton_backward()


def cuda_softcap_linear_logp_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target_ids: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    cap: float,
    multiplier: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    logp, lse, *_ = _forward_with_inputs(
        hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier
    )
    return logp, lse


def _forward_with_inputs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target_ids: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    cap: float,
    multiplier: float,
):
    if not _cuda_available():
        raise RuntimeError(
            "fused_softcap_linear_logp_sm90 is not compiled into the extension. "
            "Rebuild the CUDA extension on an SM90 (Hopper) device."
        )
    _reject_fast_math()
    # The binding checks target IDs before narrowing them to int32.
    multiplier, cap = _validate_shapes(
        hidden, weight, target_ids, bias, multiplier, cap, check_target_range=False
    )
    _check_cuda_inputs(hidden, weight, target_ids)
    if torch.cuda.get_device_capability(hidden.device)[0] != 9:
        raise RuntimeError("CUDA softcap_linear_logp requires an SM90 (Hopper) device")
    hidden_2d = hidden.reshape(-1, hidden.size(-1)).contiguous()
    weight_c = weight.contiguous() if hidden_2d.size(0) else weight
    # A contiguous view can still start at an unaligned storage offset.
    if hidden_2d.data_ptr() % 16:
        hidden_2d = hidden_2d.clone()
    if hidden_2d.size(0) and weight_c.data_ptr() % 16:
        weight_c = weight_c.clone()
    target_1d = target_ids.reshape(-1).to(device=hidden_2d.device, dtype=torch.long).contiguous()
    bias_t = bias.contiguous() if bias is not None else None
    kernel, overlay = softcap_forward_kernel(hidden_2d, bias_t, cap)
    try:
        logp, lse = kernel(hidden_2d, weight_c, target_1d, bias_t, float(multiplier), float(cap))
    except RuntimeError as exc:
        if not str(exc).startswith("target_ids out of range:"):
            raise
        raise ValueError(
            f"{str(exc).splitlines()[0]}. Mask or filter padding / ignore-index "
            "values (e.g. -100) before this op."
        ) from exc
    if overlay:
        from rl_engine.runtime.muse_overlay import note_overlay_ran

        note_overlay_ran("lmhead_logp")
    return logp, lse, hidden_2d, weight_c, target_1d, bias_t


class _CudaSoftcapLinearLogpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, target_ids, cap, multiplier):
        logp, lse, hidden_2d, weight_c, target_1d, bias_t = _forward_with_inputs(
            hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier
        )
        ctx.save_for_backward(hidden_2d, weight_c, bias_t, target_1d, lse, logp)
        ctx.has_bias = bias is not None
        ctx.cap = float(cap)
        ctx.multiplier = float(multiplier)
        ctx.lead_shape = hidden.shape[:-1]
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return logp.reshape(hidden.shape[:-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logp):
        hidden_2d, weight, bias_t, target_1d, lse, logp = ctx.saved_tensors
        if not ctx.needs_input_grad[2] and softcap_backward_route(
            hidden_2d, weight, bias_t if ctx.has_bias else None, ctx.hidden_dtype, ctx.weight_dtype
        ):
            from rl_engine.backends.cuda.logprob.softcap_backward_sm90 import (
                bounded_softcap_backward_sm90,
            )
            from rl_engine.runtime.muse_overlay import note_overlay_backward_ran

            grad_hidden, grad_weight = bounded_softcap_backward_sm90(
                grad_logp,
                hidden_2d,
                weight,
                target_1d,
                lse,
                selected_logp=logp,
                cap=ctx.cap,
                multiplier=ctx.multiplier,
                lead_shape=ctx.lead_shape,
                compute_grad_hidden=ctx.needs_input_grad[0],
                compute_grad_weight=ctx.needs_input_grad[1],
            )
            note_overlay_backward_ran("lmhead_logp")
            return grad_hidden, grad_weight, None, None, None, None
        grad_hidden, grad_weight, grad_bias = chunked_softcap_linear_logp_backward(
            grad_logp,
            hidden_2d,
            weight,
            target_1d,
            bias_t if ctx.has_bias else None,
            lse,
            selected_logp=logp,
            cap=ctx.cap,
            multiplier=ctx.multiplier,
            lead_shape=ctx.lead_shape,
            hidden_dtype=ctx.hidden_dtype,
            weight_dtype=ctx.weight_dtype,
            bias_dtype=ctx.bias_dtype,
            compute_grad_hidden=ctx.needs_input_grad[0],
            compute_grad_weight=ctx.needs_input_grad[1],
            compute_grad_bias=ctx.needs_input_grad[2],
        )
        return grad_hidden, grad_weight, grad_bias, None, None, None


class CudaSoftcapLinearLogpOp:
    """SM90 CUDA softcap LM-head forward + shared device-following backward."""

    def __init__(self) -> None:
        if not _cuda_available():
            raise RuntimeError(
                "fused_softcap_linear_logp_sm90 is not compiled into the extension. "
                "Rebuild on an SM90 (Hopper) device with KERNEL_ALIGN_FORCE_SM90=1."
            )
        _reject_fast_math()
        _require_triton_backward()

    def __call__(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target_ids: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        cap: float,
        multiplier: float,
    ) -> torch.Tensor:
        return self.apply(hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier)

    def apply(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target_ids: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        cap: float,
        multiplier: float,
    ) -> torch.Tensor:
        return _CudaSoftcapLinearLogpFunction.apply(
            hidden, weight, bias, target_ids, cap, multiplier
        )


class RegisteredCudaSoftcapLinearLogpOp(CudaSoftcapLinearLogpOp):
    """A cached registry entry can receive inputs from different NVIDIA devices."""

    def apply(self, hidden, weight, target_ids, bias=None, *, cap, multiplier):
        if hidden.is_cuda and torch.cuda.get_device_capability(hidden.device)[0] != 9:
            from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
                triton_softcap_linear_logp,
            )

            return triton_softcap_linear_logp(
                hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier
            )
        return super().apply(hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier)


__all__ = [
    "CANONICAL_VOCAB_TILE",
    "CONTRACT_VERSION",
    "CudaSoftcapLinearLogpOp",
    "cuda_softcap_linear_logp_forward",
    "softcap_backward_route",
    "softcap_forward_kernel",
]
