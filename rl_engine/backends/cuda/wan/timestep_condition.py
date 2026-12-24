# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA Wan 2.1/2.2 timestep conditioning operators (RFC #1352 row 04).

Ported from ``origin/test-h3`` (commit ``29d453c0``) by Wenbo Ji (``@fusheng-ji``)
and adapted for Wan's ``[0, 1000]`` timestep range, BF16 parameter precision map,
and pre-rounding FP32 inspection.

Components:
- :class:`WanTimestepSinusoidCudaOp`: ``_C.wan_timestep_sinusoid_forward``
  with row-local FP32 pairwise-tree analytic backward.
- :class:`WanDetLinearCudaOp`: ``_C.wan_det_linear_{forward,backward_input,backward_weight}``
  with warp ``mma.sync`` BF16 forward (FP32 accumulate, optional FP32 output before cast),
  64-row-chunked left-fold ``d_input``, and ascending-row ``d_weight``/``d_bias``.
- :class:`WanTimestepMLPCudaOp`: ``linear_1 (SiLU) -> linear_2``.
- :class:`WanTimeProjCudaOp`: ``SiLU -> time_proj``.
- :class:`WanTimestepConditionCudaOp`: full ``timestep -> (temb, timestep_proj)``.
"""

from __future__ import annotations

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.wan.timestep_condition import (
    WAN_FREQ_DIM,
    WAN_MAX_PERIOD,
    frequencies_fp32,
    tree_sum_lastdim_fp32,
    validate_wan_det_linear,
    validate_wan_timesteps,
)

ACT_NONE = 0
ACT_SILU = 1

SINUSOID_KERNEL_ID = "rl_engine._C.wan_timestep_sinusoid_forward"
SINUSOID_BACKWARD_IMPL = "row_local_fp32_analytic_tree_sum"
DET_LINEAR_KERNEL_ID = "rl_engine._C.wan_det_linear_forward"
DET_LINEAR_BACKWARD_IMPL = "wan_det_linear_chunk64_left_fold"

_DET_LINEAR_SYMBOLS = (
    "wan_det_linear_forward",
    "wan_det_linear_backward_input",
    "wan_det_linear_backward_weight",
    "wan_det_linear_backward_input_partials",
    "wan_det_linear_fold_chunks",
)


def wan_sinusoid_cuda_available() -> bool:
    """Return whether ``_C`` exposes ``wan_timestep_sinusoid_forward``."""
    return bool(_EXT_AVAILABLE and hasattr(_C, "wan_timestep_sinusoid_forward"))


def wan_det_linear_cuda_available() -> bool:
    """Return whether ``_C`` exposes all ``wan_det_linear_*`` symbols."""
    return bool(_EXT_AVAILABLE and all(hasattr(_C, name) for name in _DET_LINEAR_SYMBOLS))


def _silu_backward_fp32(grad: torch.Tensor, pre_activation: torch.Tensor) -> torch.Tensor:
    z = pre_activation.float()
    s = torch.sigmoid(z)
    return grad.float() * (s * (1.0 + z * (1.0 - s)))


class _WanTimestepSinusoidCuda(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        timestep: torch.Tensor,
        num_channels: int,
        max_period: float,
        check_range: bool,
    ) -> torch.Tensor:
        t32 = timestep.detach().contiguous()
        out = _C.wan_timestep_sinusoid_forward(
            t32, int(num_channels), float(max_period), bool(check_range)
        )
        ctx.save_for_backward(out)
        ctx.num_channels = int(num_channels)
        ctx.max_period = float(max_period)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (out,) = ctx.saved_tensors
        half = ctx.num_channels // 2
        freq = frequencies_fp32(ctx.num_channels, out.device, max_period=ctx.max_period)
        cos_part, sin_part = out[:, :half], out[:, half:]
        g = grad_out.float()
        contrib = torch.cat(
            [-(g[:, :half] * sin_part) * freq, (g[:, half:] * cos_part) * freq], dim=-1
        )
        grad_t = tree_sum_lastdim_fp32(contrib)
        record_backward(
            "wan_timestep_sinusoid",
            kernel_id="rl_engine.reference.wan.timestep_condition.tree_sum_lastdim_fp32",
            impl=SINUSOID_BACKWARD_IMPL,
            family="cuda",
        )
        return grad_t, None, None, None


class WanTimestepSinusoidCudaOp:
    """CUDA Wan sinusoidal timestep features for ``t in [0, 1000]``."""

    op_class = "elementwise"
    kernel_id = SINUSOID_KERNEL_ID
    backward_impl = SINUSOID_BACKWARD_IMPL

    def __init__(self) -> None:
        if not wan_sinusoid_cuda_available():
            raise RuntimeError(
                "rl_engine._C.wan_timestep_sinusoid_forward is unavailable; rebuild "
                "the CUDA extension with csrc/cuda/wan/timestep_sinusoid.cu"
            )

    def __call__(
        self,
        timestep: torch.Tensor,
        *,
        num_channels: int = WAN_FREQ_DIM,
        max_period: float = WAN_MAX_PERIOD,
        check_range: bool = True,
    ) -> torch.Tensor:
        return self.forward(
            timestep,
            num_channels=num_channels,
            max_period=max_period,
            check_range=check_range,
        )

    def forward(
        self,
        timestep: torch.Tensor,
        *,
        num_channels: int = WAN_FREQ_DIM,
        max_period: float = WAN_MAX_PERIOD,
        check_range: bool = True,
    ) -> torch.Tensor:
        validate_wan_timesteps(timestep, num_channels, check_range=False)
        if not timestep.is_cuda:
            raise ValueError(f"timestep must be a CUDA tensor, got {timestep.device}")
        return _WanTimestepSinusoidCuda.apply(timestep, num_channels, max_period, check_range)


class _WanDetLinearCuda(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: int,
        out_fp32: bool,
    ) -> torch.Tensor:
        xc = x.detach().contiguous()
        wc = weight.detach().contiguous()
        bc = None if bias is None else bias.detach().contiguous()
        save_pre = activation == ACT_SILU and (
            x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
        )
        res = _C.wan_det_linear_forward(xc, wc, bc, int(activation), save_pre, bool(out_fp32))
        out = res[0]
        pre = res[1] if save_pre else None
        if pre is not None:
            ctx.save_for_backward(xc, wc, pre)
        else:
            ctx.save_for_backward(xc, wc)
        ctx.has_bias = bias is not None
        ctx.activation = int(activation)
        ctx.save_pre = save_pre
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.save_pre:
            xc, wc, pre = ctx.saved_tensors
            grad32 = _silu_backward_fp32(grad_out, pre).contiguous()
        else:
            xc, wc = ctx.saved_tensors
            grad32 = grad_out.float().contiguous()

        dx = None
        dw = None
        db = None
        if ctx.needs_input_grad[0]:
            dx = _C.wan_det_linear_backward_input(grad32, wc, ctx.x_dtype)
        need_w = ctx.needs_input_grad[1]
        need_b = ctx.has_bias and ctx.needs_input_grad[2]
        if need_w or need_b:
            bw = _C.wan_det_linear_backward_weight(grad32, xc, ctx.w_dtype, bool(need_b))
            if need_w:
                dw = bw[0]
            if need_b:
                db = bw[1].to(ctx.bias_dtype) if ctx.bias_dtype != ctx.w_dtype else bw[1]
        record_backward(
            "wan_det_linear",
            kernel_id=DET_LINEAR_KERNEL_ID,
            impl=DET_LINEAR_BACKWARD_IMPL,
            family="cuda",
        )
        return dx, dw, db, None, None


class WanDetLinearCudaOp:
    """Deterministic row-wise CUDA linear for Wan timestep conditioning."""

    op_class = "reduction"
    kernel_id = DET_LINEAR_KERNEL_ID
    backward_impl = DET_LINEAR_BACKWARD_IMPL

    def __init__(self) -> None:
        if not wan_det_linear_cuda_available():
            raise RuntimeError(
                "rl_engine._C lacks wan_det_linear_* symbols; rebuild the CUDA "
                "extension with csrc/cuda/wan/det_linear.cu"
            )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        activation: int = ACT_NONE,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        return self.forward(x, weight, bias, activation=activation, out_fp32=out_fp32)

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        activation: int = ACT_NONE,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        validate_wan_det_linear(x, weight, bias)
        if not x.is_cuda:
            raise ValueError(f"x must be a CUDA tensor, got {x.device}")
        if x.dtype == torch.bfloat16 and torch.cuda.get_device_capability(x.device)[0] < 8:
            raise RuntimeError(f"BF16 wan_det_linear requires SM80+, got {x.device}")
        if activation not in (ACT_NONE, ACT_SILU):
            raise ValueError(f"unknown activation {activation}")
        return _WanDetLinearCuda.apply(x, weight, bias, activation, out_fp32)


class _StrictSiLU(torch.autograd.Function):
    """Elementwise FP32 SiLU with single output cast (no fused GEMM)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        xf = x.detach().float()
        ctx.save_for_backward(xf)
        ctx.x_dtype = x.dtype
        return (xf / (1.0 + torch.exp(-xf))).to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (xf,) = ctx.saved_tensors
        return _silu_backward_fp32(grad_out, xf).to(ctx.x_dtype), None


def strict_silu(x: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Apply elementwise FP32 SiLU and round once to ``out_dtype`` (default ``x.dtype``)."""
    return _StrictSiLU.apply(x, x.dtype if out_dtype is None else out_dtype)


class WanTimestepMLPCudaOp:
    """Wan ``TimestepEmbedding``: ``linear_2(silu(linear_1(features)))``."""

    op_class = "reduction"

    def __init__(self) -> None:
        self.linear = WanDetLinearCudaOp()

    def __call__(
        self,
        features: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        return self.forward(features, w1, b1, w2, b2, out_fp32=out_fp32)

    def forward(
        self,
        features: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        h = self.linear(features, w1, b1, activation=ACT_SILU, out_fp32=False)
        return self.linear(h, w2, b2, activation=ACT_NONE, out_fp32=out_fp32)


class WanTimeProjCudaOp:
    """Wan ``time_proj``: ``linear(silu(temb))`` (``H -> 6 * H``)."""

    op_class = "reduction"

    def __init__(self) -> None:
        self.linear = WanDetLinearCudaOp()

    def __call__(
        self,
        temb: torch.Tensor,
        w_proj: torch.Tensor,
        b_proj: torch.Tensor | None,
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        return self.forward(temb, w_proj, b_proj, out_fp32=out_fp32)

    def forward(
        self,
        temb: torch.Tensor,
        w_proj: torch.Tensor,
        b_proj: torch.Tensor | None,
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        act = strict_silu(temb, out_dtype=w_proj.dtype)
        return self.linear(act, w_proj, b_proj, activation=ACT_NONE, out_fp32=out_fp32)


class WanTimestepConditionCudaOp:
    """Full Wan timestep conditioning: sinusoid -> cast -> MLP -> SiLU -> time_proj."""

    op_class = "reduction"

    def __init__(self) -> None:
        self.sinusoid = WanTimestepSinusoidCudaOp()
        self.mlp = WanTimestepMLPCudaOp()
        self.proj = WanTimeProjCudaOp()

    def __call__(
        self,
        timestep: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
        w_proj: torch.Tensor,
        b_proj: torch.Tensor | None,
        *,
        num_channels: int = WAN_FREQ_DIM,
        max_period: float = WAN_MAX_PERIOD,
        out_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.sinusoid(timestep, num_channels=num_channels, max_period=max_period)
        temb = self.mlp(features.to(w1.dtype), w1, b1, w2, b2, out_fp32=out_fp32)
        # Keep time_proj's input identical to the BF16 strict path so out_fp32=True
        # exposes the exact pre-rounding value for both returned tensors.
        temb_for_proj = temb.to(w_proj.dtype) if out_fp32 else temb
        proj = self.proj(temb_for_proj, w_proj, b_proj, out_fp32=out_fp32)
        return temb, proj
