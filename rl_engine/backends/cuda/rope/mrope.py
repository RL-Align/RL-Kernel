# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic CUDA partial-rotary / interleaved mRoPE backend (QW4-20).

Thin fail-closed wrapper around ``_C.mrope_apply_cuda``
(``csrc/cuda/rope/mrope_cuda.cu``), matching ``NativeMRoPEOp`` bit-for-bit on
both forward and orthogonal backward passes across SM80/SM86/SM89/SM90/SM100.

Implements RL-Kernel's FP32-cache / FP32-compute strict numeric contract
(rebinds both train and rollout; not bit-identical to native BF16/FP16 vLLM or
HF). Unlike the pure PyTorch reference ``NativeMRoPEOp`` (which allows
``positions.to(x.device)``), ``mrope_cuda`` fails closed unless ``x``,
``positions``, and optional ``cos_sin_cache`` all reside on the same CUDA
device. Train and rollout must share the same cos/sin table builder and device
type because CPU and CUDA ``torch.cos``/``torch.sin`` can differ in the last
bit(s) at large arguments.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.reference.rope.mrope import (
    QWEN4_MROPE_SECTION,
    QWEN4_ROTARY_DIM,
    QWEN4_THETA,
    _build_mrope_cos_sin_validated,
    resolve_mrope_layout,
    validate_mrope_config,
)


def _require_cuda_mrope_kernel():
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("MRoPECudaOp requires NVIDIA CUDA")
    if not _EXT_AVAILABLE or _C is None or not hasattr(_C, "mrope_apply_cuda"):
        raise RuntimeError(
            "CUDA mRoPE kernel mrope_apply_cuda is not compiled into rl_engine._C. "
            "Rebuild the extension with pip install --no-build-isolation -e .."
        )
    return _C.mrope_apply_cuda


class _MRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        num_heads: int,
        seq_len: int,
        table_batch: int,
        token_major: bool,
    ) -> Tensor:
        kernel = _require_cuda_mrope_kernel()
        x_2d = x.contiguous().reshape(-1, x.shape[-1])
        out_2d = kernel(x_2d, cos, sin, num_heads, seq_len, table_batch, token_major, 1.0)
        ctx.save_for_backward(cos, sin)
        ctx.x_shape = tuple(x.shape)
        ctx.x_dtype = x.dtype
        ctx.num_heads = num_heads
        ctx.seq_len = seq_len
        ctx.table_batch = table_batch
        ctx.token_major = token_major
        return out_2d.reshape(x.shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        grad_x = None
        if ctx.needs_input_grad[0]:
            cos, sin = ctx.saved_tensors
            kernel = _require_cuda_mrope_kernel()
            g_2d = grad_out.to(dtype=ctx.x_dtype).contiguous().reshape(-1, ctx.x_shape[-1])
            dx_2d = kernel(
                g_2d,
                cos,
                sin,
                ctx.num_heads,
                ctx.seq_len,
                ctx.table_batch,
                ctx.token_major,
                -1.0,
            )
            grad_x = dx_2d.reshape(ctx.x_shape)
        return grad_x, None, None, None, None, None, None


def _require_same_cuda_device(
    name: str, tensor: Tensor, device: torch.device, *, hint: str = ""
) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_cuda or tensor.device != device:
        suffix = f" {hint}" if hint else ""
        raise RuntimeError(
            f"{name} must be on the same CUDA device as x ({device}), got {tensor.device}.{suffix}"
        )


def mrope_cuda(
    x: Tensor,
    positions: Tensor,
    *,
    rotary_dim: int = QWEN4_ROTARY_DIM,
    theta: float = QWEN4_THETA,
    mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
    interleaved: bool = True,
    cos_sin_cache: Tensor | None = None,
) -> Tensor:
    """Apply deterministic CUDA partial interleaved mRoPE, differentiable w.r.t. ``x``.

    Enforces RL-Kernel's strict FP32-cache / FP32-compute contract and fails closed
    unless ``x``, ``positions``, and optional ``cos_sin_cache`` are on the same CUDA
    device (unlike ``NativeMRoPEOp``, which allows ``positions.to(x.device)``).
    """
    kernel = _require_cuda_mrope_kernel()
    if not isinstance(x, Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.device.type != "cuda":
        raise RuntimeError(f"mrope_cuda requires a CUDA tensor, got device {x.device}")
    _require_same_cuda_device("positions", positions, x.device)
    if cos_sin_cache is not None:
        _require_same_cuda_device(
            "cos_sin_cache",
            cos_sin_cache,
            x.device,
            hint=(
                "Build it with build_mrope_cos_sin_cache(..., device=...) "
                "or move it once with .to()."
            ),
        )
    section = validate_mrope_config(
        x.shape[-1], rotary_dim, theta, mrope_section, interleaved=interleaved
    )
    token_major, num_heads, seq_len, table_batch, is_3axis = resolve_mrope_layout(x, positions)
    cos, sin = _build_mrope_cos_sin_validated(
        positions,
        rotary_dim=rotary_dim,
        theta=theta,
        section=section,
        interleaved=interleaved,
        is_3axis=is_3axis,
        cos_sin_cache=cos_sin_cache,
        device=x.device,
    )
    if not (torch.is_grad_enabled() and x.requires_grad):
        x_2d = x.contiguous().reshape(-1, x.shape[-1])
        return kernel(x_2d, cos, sin, num_heads, seq_len, table_batch, token_major, 1.0).reshape(
            x.shape
        )
    return _MRoPEFunction.apply(x, cos, sin, num_heads, seq_len, table_batch, token_major)


class MRoPECudaOp:
    """CUDA partial-rotary / interleaved mRoPE op (QW4-20); construction fails closed."""

    backend_id = "rlkernel.cuda.mrope"
    op_class = "elementwise"
    fallback = False

    def __init__(self) -> None:
        _require_cuda_mrope_kernel()

    def __call__(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        return self.forward(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
        )

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        return mrope_cuda(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
        )

    def forward_fp32(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        return mrope_cuda(
            x.float(),
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
        )


__all__ = ["MRoPECudaOp", "mrope_cuda"]
