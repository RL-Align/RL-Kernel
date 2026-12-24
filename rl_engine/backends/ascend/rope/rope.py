# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend C RoPE backend (GPT-NeoX/Hugging Face rotate-half convention)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from rl_engine.ops.rope.rope import (
    RoPELayout,
    apply_rope_2d_fp32,
    build_rope_cos_sin,
    flatten_rotary_input,
    plan_rope_layout,
    prepare_rope_inputs,
    restore_rotary_output,
)
from rl_engine.utils.logger import logger

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover - Ascend extension not built
    _NPU_EXT_AVAILABLE = False

_EXPECTED_DEVICE_TYPE = "npu"
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _check_ascend_device(x: Tensor) -> None:
    if x.device.type != _EXPECTED_DEVICE_TYPE:
        raise RuntimeError(f"RoPEAscendOp requires an NPU tensor, got device '{x.device}'.")


def _check_ascend_kernel_available() -> None:
    if not _NPU_EXT_AVAILABLE or not hasattr(_C_npu, "rope_apply_ascend"):
        raise RuntimeError(
            "rope_apply_ascend is not compiled into _C_npu. Rebuild on an Ascend host with "
            "'KERNEL_ALIGN_FORCE_ASCEND=1 pip install --no-build-isolation -e .'."
        )


def _build_cos_sin(
    positions: Tensor,
    half: int,
    theta: float,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Build fp32 [table_rows, half] caches with the canonical RoPE formula."""
    return build_rope_cos_sin(positions, half * 2, theta=theta, device=device)


def _rope_table(
    x: Tensor,
    positions: Tensor | None,
    theta: float,
    *,
    layout: RoPELayout = "auto",
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Flatten ``x[..., :rotary_dim]`` so ``row % table_rows`` selects the logical position."""
    plan, cos_t, sin_t = prepare_rope_inputs(
        x,
        positions,
        theta=theta,
        layout=layout,
        rotary_dim=rotary_dim,
        partial_rotary_factor=partial_rotary_factor,
        cos=cos,
        sin=sin,
    )
    x_rot_2d = flatten_rotary_input(x, plan)
    return x_rot_2d, cos_t, sin_t


def _restore_rope(
    out_2d: Tensor,
    x: Tensor,
    positions: Tensor | None,
    *,
    layout: RoPELayout = "auto",
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
) -> Tensor:
    """Restore ``[num_rows, rotary_dim]`` back to ``x.shape`` with any pass-through tail."""
    plan = plan_rope_layout(
        x,
        positions,
        layout=layout,
        rotary_dim=rotary_dim,
        partial_rotary_factor=partial_rotary_factor,
        cos=cos,
        sin=sin,
    )
    return restore_rotary_output(out_2d, x, plan)


class _RoPEAscendFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        positions: Tensor | None,
        theta: float,
        layout: RoPELayout,
        rotary_dim: int | None,
        partial_rotary_factor: float | None,
        cos: Tensor | None,
        sin: Tensor | None,
        validate_positions: bool | None,
    ) -> Tensor:
        plan, cos_t, sin_t = prepare_rope_inputs(
            x,
            positions,
            theta=theta,
            layout=layout,
            rotary_dim=rotary_dim,
            partial_rotary_factor=partial_rotary_factor,
            cos=cos,
            sin=sin,
            validate_positions=validate_positions,
        )
        ctx.plan = plan
        ctx.save_for_backward(cos_t, sin_t)
        if x.numel() == 0:
            ctx.is_empty = True
            return torch.empty(x.shape, dtype=x.dtype, device=x.device)

        ctx.is_empty = False
        x_rot_2d = flatten_rotary_input(x, plan)
        out_rot_2d = _C_npu.rope_apply_ascend(x_rot_2d, cos_t, sin_t, 1.0)
        return restore_rotary_output(out_rot_2d, x, plan)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        cos_t, sin_t = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            if ctx.is_empty:
                grad_x = (
                    grad_out.clone()
                    if torch.is_grad_enabled()
                    else torch.empty(
                        ctx.plan.x_shape, dtype=grad_out.dtype, device=grad_out.device
                    )
                )
            else:
                grad_rot_2d = flatten_rotary_input(grad_out, ctx.plan)
                if torch.is_grad_enabled():
                    # Keep higher-order autograd (create_graph=True) intact across both
                    # rotated [:rotary_dim] and pass-through [rotary_dim:] slices.
                    grad_x_rot_2d = apply_rope_2d_fp32(grad_rot_2d, cos_t, sin_t, sin_sign=-1.0)
                else:
                    grad_x_rot_2d = _C_npu.rope_apply_ascend(grad_rot_2d, cos_t, sin_t, -1.0)
                grad_x = restore_rotary_output(grad_x_rot_2d, grad_out, ctx.plan)
        return grad_x, None, None, None, None, None, None, None, None


def apply_rope_ascend(
    x: Tensor,
    positions: Tensor | None = None,
    *,
    theta: float = 1_000_000.0,
    layout: RoPELayout = "auto",
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
    validate_positions: bool | None = None,
) -> Tensor:
    """Validate and invoke the Ascend C RoPE kernel with autograd support."""
    _check_ascend_device(x)
    _check_ascend_kernel_available()
    if x.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"RoPEAscendOp supports fp16, bf16, and fp32, got {x.dtype}.")
    return _RoPEAscendFunction.apply(
        x,
        positions,
        theta,
        layout,
        rotary_dim,
        partial_rotary_factor,
        cos,
        sin,
        validate_positions,
    )


class RoPEAscendOp:
    """Differentiable Ascend C RoPE backend for fp16, bf16, and fp32 inputs."""

    op_class = "elementwise"

    def __init__(self) -> None:
        _check_ascend_kernel_available()
        logger.info("Successfully linked to precompiled _C_npu.rope_apply_ascend kernel.")

    def __call__(
        self,
        x: Tensor,
        positions: Tensor | None = None,
        *,
        theta: float = 1_000_000.0,
        layout: RoPELayout = "auto",
        rotary_dim: int | None = None,
        partial_rotary_factor: float | None = None,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
        validate_positions: bool | None = None,
    ) -> Tensor:
        return self.forward(
            x,
            positions,
            theta=theta,
            layout=layout,
            rotary_dim=rotary_dim,
            partial_rotary_factor=partial_rotary_factor,
            cos=cos,
            sin=sin,
            validate_positions=validate_positions,
        )

    def forward(
        self,
        x: Tensor,
        positions: Tensor | None = None,
        *,
        theta: float = 1_000_000.0,
        layout: RoPELayout = "auto",
        rotary_dim: int | None = None,
        partial_rotary_factor: float | None = None,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
        validate_positions: bool | None = None,
    ) -> Tensor:
        return apply_rope_ascend(
            x,
            positions,
            theta=theta,
            layout=layout,
            rotary_dim=rotary_dim,
            partial_rotary_factor=partial_rotary_factor,
            cos=cos,
            sin=sin,
            validate_positions=validate_positions,
        )
