# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA SM90 forward for the Muse soft-capped LM-head selected log-prob.

The SM90 kernel emits FP32 partials for 128-column vocabulary tiles.
Backward recomputes projections using the shared Triton GEMM; with the Muse overlay
(``RL_KERNEL_MUSE_OVERLAY`` selecting ``lmhead_logp``) a bias-free SM90 call runs the
bounded-scratch CUDA backward instead (same bytes, see ``softcap_backward_sm90``).

A ``KERNEL_ALIGN_SM100=1`` build has the overlay's SM100 forward and backward only: a call the
overlay does not select or cover raises. It also has the forward of a sampled step in two halves
(:func:`softcap_sample`, :func:`softcap_sampled_logp`): one projection gives the sampling logits
and, once the ids are sampled, the bits of the forward for them.
"""

from __future__ import annotations

import importlib.util
import os
from typing import NamedTuple, Optional

import torch
from torch.autograd.function import once_differentiable

from rl_engine.backends.extension import _C, _EXT_AVAILABLE, sm100_build
from rl_engine.reference.logprob.softcap_linear_logp import (
    _validate_shapes,
    chunked_softcap_linear_logp_backward,
)

CONTRACT_VERSION = "cuda-fused-softcap-linear-logp-sm90-bf16-target-excluded-v3"
CANONICAL_VOCAB_TILE = 128


def _cuda_available() -> bool:
    return sm100_build() or (_EXT_AVAILABLE and hasattr(_C, "fused_softcap_linear_logp_sm90"))


def _refuse_sm100(what: str) -> RuntimeError:
    return RuntimeError(
        f"softcap LM-head {what}: an SM100 build runs only the overlay kernels "
        "(RL_KERNEL_MUSE_OVERLAY=1 selecting lmhead_logp; bias-free BF16, hidden size a multiple "
        "of 32, cap 20, contiguous 16-byte-aligned operands); refusing any other path"
    )


def softcap_forward_kernel(hidden_2d: torch.Tensor, bias: Optional[torch.Tensor], cap: float):
    """The SM90 forward entry: the reference mma.sync kernel, or the Muse overlay's TMA + WGMMA
    forward (kernel/lmhead-logp a944346a forward instances, from 9f52c6809; same partials bit
    for bit) when
    ``RL_KERNEL_MUSE_OVERLAY`` selects ``lmhead_logp`` and the call is in its scope (bias-free,
    rows > 0, hidden size a multiple of 32, cap 20). Returns ``(kernel, overlay)``; a caller
    that runs an overlay kernel reports it with ``muse_overlay.note_ran("lmhead_logp",
    "forward")``."""
    from rl_engine.ops import muse_overlay

    in_scope = bias is None and hidden_2d.size(1) % 32 == 0 and float(cap) == 20.0
    if sm100_build():
        if not (in_scope and muse_overlay.active("lmhead_logp", "forward")):
            raise _refuse_sm100("forward")
    elif not (in_scope and hidden_2d.size(0) and muse_overlay.active("lmhead_logp", "forward")):
        return _C.fused_softcap_linear_logp_sm90, False
    muse_overlay.require("lmhead_logp", _C)
    return getattr(_C, muse_overlay.LMHEAD_LOGP.entry_points[0]), True


def softcap_backward_route(hidden_2d, weight, bias, hidden_dtype, weight_dtype) -> bool:
    """True when the Muse overlay's bounded-scratch backward runs this call: the overlay selects
    ``lmhead_logp`` and the call is in its scope (SM90, BF16, bias-free, hidden size a multiple
    of 32, contiguous aligned operands). Out of scope, or overlay off: the reference backward.
    Fails closed when the overlay is on but the extension lacks the backward kernels."""
    from rl_engine.ops import muse_overlay

    if not muse_overlay.active("lmhead_logp", "backward"):
        if sm100_build():
            raise _refuse_sm100("backward")
        return False
    from rl_engine.backends.cuda.logprob import softcap_backward_sm90 as bounded

    muse_overlay.require("lmhead_logp", _C)
    if bounded._ext() is None:
        raise RuntimeError(
            "RL_KERNEL_MUSE_OVERLAY selects lmhead_logp.backward, but _C lacks the bounded "
            f"backward kernels {bounded._SYMBOLS}; rebuild the overlay extension or drop "
            "lmhead_logp.backward from RL_KERNEL_MUSE_OVERLAY_OPS"
        )
    applies = bounded.bounded_backward_applies(hidden_2d, weight, bias, hidden_dtype, weight_dtype)
    if sm100_build() and not applies:
        raise _refuse_sm100("backward")
    return applies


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
    if sm100_build():
        if torch.cuda.get_device_capability(hidden.device)[0] != 10:
            raise RuntimeError("CUDA softcap_linear_logp of this build requires an SM100 device")
    elif torch.cuda.get_device_capability(hidden.device)[0] != 9:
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
        from rl_engine.ops import muse_overlay

        muse_overlay.note_ran("lmhead_logp", "forward")
    return logp, lse, hidden_2d, weight_c, target_1d, bias_t


class SoftcapSample(NamedTuple):
    """One projection of ``N`` sampled rows (:func:`softcap_sample`)."""

    logits: torch.Tensor  # FP32 [N, V] softcapped logits; the sampler may overwrite them
    z: torch.Tensor  # BF16 [N, V], the same values
    partials: torch.Tensor  # FP32 [tiles, 3, N]: (max, sum, 0) per canonical tile, no target

    def rows(self, n: int) -> "SoftcapSample":
        """The first ``n`` rows (views)."""
        return SoftcapSample(self.logits[:n], self.z[:n], self.partials[:, :, :n])


class SoftcapSampleBuffers:
    """Static ``z`` / ``partials`` storage of up to ``rows`` rows, shared by the CUDA graphs of all
    batch sizes (one of them runs at a time)."""

    def __init__(self, rows: int, vocab: int, device):
        self.tiles = -(-vocab // CANONICAL_VOCAB_TILE)
        self.z = torch.empty((rows, vocab), dtype=torch.bfloat16, device=device)
        self.partials = torch.empty(self.tiles * 3 * rows, dtype=torch.float32, device=device)

    def views(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        flat = self.partials[: self.tiles * 3 * rows]
        return self.z[:rows], flat.view(self.tiles, 3, rows)


def softcap_sample_active() -> bool:
    """Whether sampled steps run on one projection: an SM100 build whose overlay selects
    ``lmhead_logp.sample``. SM90 builds have no such path."""
    from rl_engine.ops import muse_overlay

    return sm100_build() and muse_overlay.active("lmhead_logp", "sample")


def softcap_sample(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    cap: float,
    multiplier: float,
    buffers: Optional[SoftcapSampleBuffers] = None,
) -> SoftcapSample:
    """The LM head of a step whose targets are not sampled yet: BF16 ``hidden [N, D]``. No autograd,
    CUDA-graph capturable (``buffers`` then holds the outputs that outlive the graph's step)."""
    from rl_engine.ops import muse_overlay

    if not (softcap_sample_active() and hidden.size(-1) % 32 == 0 and float(cap) == 20.0):
        raise _refuse_sm100("sampled step")
    muse_overlay.require("lmhead_logp", _C)
    _reject_fast_math()
    if hidden.dim() != 2 or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("softcap_sample requires bfloat16 hidden [N, D] and weight [V, D]")
    hidden = hidden.detach().contiguous()
    if hidden.data_ptr() % 16:
        hidden = hidden.clone()
    out = (None, None) if buffers is None else buffers.views(hidden.size(0))
    logits, z, partials = _C.softcap_sample_sm100(
        hidden, weight.detach(), float(multiplier), float(cap), *out
    )
    muse_overlay.note_ran("lmhead_logp", "sample")
    return SoftcapSample(logits, z, partials)


def softcap_sampled_logp(
    sample: SoftcapSample,
    target_ids: torch.Tensor,
    flag: Optional[torch.Tensor] = None,
    flag_bit: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """FP32 selected log-probabilities ``[N]`` of the sampled ids: the bits of the forward on the
    hidden rows of ``sample``, which stays valid.

    With ``flag`` (int32 ``[1]``, a step's device error bits) nothing is read back: the second
    result is int32 ``[N]``, ``flag`` plus ``flag_bit`` in the rows whose id is outside the
    vocabulary, and the caller must check it."""
    if target_ids.shape != sample.z.shape[:1]:
        raise ValueError(f"{tuple(target_ids.shape)} ids for {sample.z.size(0)} sampled rows")
    try:
        if flag is None:
            return _C.softcap_sampled_logp_sm100(sample.z, sample.partials, target_ids)[0]
        logp, _, status = _C.softcap_sampled_logp_sm100(
            sample.z, sample.partials, target_ids, flag, flag_bit
        )
        return logp, status
    except RuntimeError as exc:
        if not str(exc).startswith("target_ids out of range:"):
            raise
        raise ValueError(str(exc).splitlines()[0]) from exc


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
            from rl_engine.ops import muse_overlay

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
            muse_overlay.note_ran("lmhead_logp", "backward")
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
    "SoftcapSample",
    "SoftcapSampleBuffers",
    "cuda_softcap_linear_logp_forward",
    "softcap_backward_route",
    "softcap_forward_kernel",
    "softcap_sample",
    "softcap_sample_active",
    "softcap_sampled_logp",
]
