# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GLM-5.4 LoopLM damp gate operator and reference contracts (RFC #1388 row 22).

Upstream reference: ``radixark/miles`` commit ``96842d30a508``,
``miles_plugins/models/glm_loop/reference.py`` and ``loop_region.py``:
- Each cycle ``c`` of the 28-layer shared loop core owns an independent
  ``Linear(hidden_size, 1, bias=True)`` module named ``loop_region_gate_1_{c}``.
- Reference initialization sets ``weight = 0`` and ``bias = -math.log(cycles - 1)``
  (for ``cycles > 1``, else ``0.0``), so every cycle starts at ``beta = 1 / cycles``
  (``0.5`` for GLM-5.4's two visits).
- Gate computation:
  ``gate_input = rms_norm(cycle_input, (H,), eps=finfo(cycle_input.dtype).eps)``
  ``beta = sigmoid(gate_input @ weight.T + bias)``
  ``out = cycle_input + beta * (cycle_output - cycle_input)``
- Rounding authority (contract ``glm54-loop-damp-gate-v1``): ``gate_input`` and
  ``beta`` round to BF16 in the default BF16 path, while the final blend
  ``x + beta * (y - x)`` executes in FP32 with a **single** cast to ``out_dtype``
  on store. This matches FP64 pre-rounding (``out_bf == out_f32.bfloat16()``) and
  lies within the BF16 reduction tier of Miles's 3-cast BF16 ``damp_blend``, rather
  than bit-matching Miles's intermediate BF16 casts on rounding boundaries.
- For cycle 0, ``out`` becomes the ``cycle_input`` of cycle 1; for cycle 1, ``out``
  enters the coda layers.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_engine.backends.cuda.model_specific.glm_loop import damp_gate as triton_dg
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "glm54-loop-damp-gate-v1"
BACKWARD_IMPL = "exact_glm54_loop_damp_gate_fp32_bwd"

GLM54_HIDDEN_SIZE = 6144
GLM54_LOOP_CYCLES = 2
ALLOWED_DTYPES = (torch.bfloat16, torch.float32)


def damp_gate_module_name(cycle: int) -> str:
    """Checkpoint module name of cycle ``cycle``'s damp gate (Miles contract)."""
    if not isinstance(cycle, int) or cycle < 0:
        raise ValueError(f"cycle must be a non-negative int, got {cycle!r}")
    return f"loop_region_gate_1_{cycle}"


def default_damp_gate_eps(dtype: torch.dtype) -> float:
    """Weightless ``F.rms_norm`` default eps for ``dtype`` (``torch.finfo(dtype).eps``)."""
    if dtype not in (torch.bfloat16, torch.float32, torch.float64):
        raise TypeError(f"unsupported dtype for damp gate eps: {dtype}")
    return float(torch.finfo(dtype).eps)


def validate_damp_gate_inputs(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    *,
    gate_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
    eps: float | None = None,
) -> tuple[float, torch.dtype, torch.dtype]:
    """Validate shapes, dtypes, devices, and eps for GLM-5.4 loop damp gate."""
    for name, t in (
        ("cycle_input", cycle_input),
        ("cycle_output", cycle_output),
        ("gate_weight", gate_weight),
    ):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
    if cycle_input.ndim < 2:
        raise ValueError(f"cycle_input must have shape (..., H), got {tuple(cycle_input.shape)}")
    if cycle_output.shape != cycle_input.shape:
        raise ValueError(
            f"cycle_output shape {tuple(cycle_output.shape)} != "
            f"cycle_input shape {tuple(cycle_input.shape)}"
        )
    hidden = cycle_input.shape[-1]
    if hidden <= 0:
        raise ValueError(f"hidden dimension must be > 0, got {hidden}")
    if gate_weight.shape != (1, hidden):
        raise ValueError(
            f"gate_weight must have shape (1, {hidden}), got {tuple(gate_weight.shape)}"
        )
    if cycle_input.dtype not in ALLOWED_DTYPES:
        raise TypeError(f"cycle_input must be bfloat16 or float32, got {cycle_input.dtype}")
    if cycle_output.dtype != cycle_input.dtype:
        raise TypeError(
            f"cycle_output dtype {cycle_output.dtype} != cycle_input dtype {cycle_input.dtype}"
        )
    if gate_weight.dtype not in ALLOWED_DTYPES:
        raise TypeError(f"gate_weight must be bfloat16 or float32, got {gate_weight.dtype}")
    if cycle_output.device != cycle_input.device or gate_weight.device != cycle_input.device:
        raise ValueError("cycle_input, cycle_output, and gate_weight must share one device")
    if gate_bias is not None:
        if not isinstance(gate_bias, torch.Tensor):
            raise TypeError("gate_bias must be a torch.Tensor or None")
        if gate_bias.shape != (1,):
            raise ValueError(f"gate_bias must have shape (1,), got {tuple(gate_bias.shape)}")
        if gate_bias.dtype not in ALLOWED_DTYPES:
            raise TypeError(f"gate_bias must be bfloat16 or float32, got {gate_bias.dtype}")
        if gate_bias.device != cycle_input.device:
            raise ValueError("gate_bias must be on the same device as cycle_input")

    resolved_eps = default_damp_gate_eps(cycle_input.dtype) if eps is None else float(eps)
    if not (math.isfinite(resolved_eps) and resolved_eps > 0.0):
        raise ValueError(f"eps must be finite and > 0, got {resolved_eps!r}")
    resolved_gate_dtype = cycle_input.dtype if gate_dtype is None else gate_dtype
    resolved_out_dtype = cycle_input.dtype if out_dtype is None else out_dtype
    if resolved_gate_dtype not in ALLOWED_DTYPES:
        raise TypeError(f"gate_dtype must be bfloat16 or float32, got {resolved_gate_dtype}")
    if resolved_out_dtype not in ALLOWED_DTYPES:
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out_dtype}")
    return resolved_eps, resolved_gate_dtype, resolved_out_dtype


class _GlmLoopDampGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        cycle_input: torch.Tensor,
        cycle_output: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor | None,
        eps: float,
        cast_gate_in_bf16: bool,
        gate_dtype: torch.dtype,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = tuple(cycle_input.shape)
        hidden = orig_shape[-1]
        x_2d = cycle_input.detach().reshape(-1, hidden).contiguous()
        y_2d = cycle_output.detach().reshape(-1, hidden).contiguous()
        w_1d = gate_weight.detach().reshape(-1).contiguous()
        b_1d = None if gate_bias is None else gate_bias.detach().reshape(-1).contiguous()

        out_2d, beta_2d, beta_f32, rstd = triton_dg.damp_gate_triton_forward(
            x_2d,
            y_2d,
            w_1d,
            b_1d,
            eps=eps,
            cast_gate_in_bf16=cast_gate_in_bf16,
            gate_dtype=gate_dtype,
            out_dtype=out_dtype,
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x_2d, y_2d, w_1d, beta_2d, beta_f32, rstd)
        ctx.orig_shape = orig_shape
        ctx.cast_gate_in_bf16 = cast_gate_in_bf16
        ctx.dx_dtype = cycle_input.dtype
        ctx.dy_dtype = cycle_output.dtype
        ctx.dw_dtype = gate_weight.dtype
        ctx.db_dtype = None if gate_bias is None else gate_bias.dtype
        ctx.has_bias = gate_bias is not None
        return (
            out_2d.reshape(orig_shape),
            beta_2d.reshape(*orig_shape[:-1], 1),
        )

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_beta: torch.Tensor | None):
        if grad_out is None and grad_beta is None:
            return None, None, None, None, None, None, None, None
        x_2d, y_2d, w_1d, beta_2d, beta_f32, rstd = ctx.saved_tensors
        hidden = ctx.orig_shape[-1]
        dout_2d = None if grad_out is None else grad_out.reshape(-1, hidden).contiguous()
        dbeta_in = None if grad_beta is None else grad_beta.reshape(-1).contiguous()

        need_dw = bool(ctx.needs_input_grad[2])
        need_db = bool(ctx.has_bias and ctx.needs_input_grad[3])
        dx_2d, dy_2d, dw, db = triton_dg.damp_gate_triton_backward(
            dout_2d,
            dbeta_in,
            x_2d,
            y_2d,
            w_1d,
            beta_2d,
            beta_f32,
            rstd,
            cast_gate_in_bf16=ctx.cast_gate_in_bf16,
            dx_dtype=ctx.dx_dtype,
            dy_dtype=ctx.dy_dtype,
            dw_dtype=ctx.dw_dtype,
            db_dtype=ctx.db_dtype,
            need_dw=need_dw,
            need_db=need_db,
        )
        if x_2d.shape[0] > 0:
            launched: list[str] = [triton_dg.BWD_DX_DY_KERNEL_ID]
            if need_dw:
                launched.extend(
                    (triton_dg.BWD_DW_STAGE1_KERNEL_ID, triton_dg.BWD_DW_STAGE2_KERNEL_ID)
                )
            if need_db and ctx.db_dtype is not None:
                launched.extend(
                    (triton_dg.BWD_DB_STAGE1_KERNEL_ID, triton_dg.BWD_DB_STAGE2_KERNEL_ID)
                )
            record_backward(
                "glm54_loop_damp_gate",
                kernel_id="+".join(launched),
                impl=BACKWARD_IMPL,
                family="triton",
            )
        dx = dx_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        dy = dy_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[1] else None
        return dx, dy, dw, db, None, None, None, None


def glm_loop_damp_gate(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    *,
    eps: float | None = None,
    gate_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
    cast_gate_input: bool | None = None,
    return_beta: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Deterministic GLM-5.4 loop damp gate ``x + beta * (y - x)`` on CUDA.

    Args:
        cycle_input: Input hidden states ``x`` of shape ``(..., H)`` (BF16 or FP32).
        cycle_output: Finished cycle output ``y`` of shape ``(..., H)``.
        gate_weight: Gate projection weight of shape ``(1, H)``.
        gate_bias: Optional gate projection bias of shape ``(1,)``.
        eps: Weightless RMSNorm epsilon. Defaults to ``torch.finfo(x.dtype).eps``
            matching Miles ``F.rms_norm(cycle_input, (H,))``.
        gate_dtype: Pinned dtype for ``beta`` (defaults to ``cycle_input.dtype``).
        out_dtype: Output dtype for blended hidden states (defaults to ``cycle_input.dtype``).
        cast_gate_input: Whether to round normalized gate input to BF16 before the
            gate linear dot product. Defaults to ``True`` when ``gate_dtype == bfloat16``
            (matching Miles) and ``False`` when ``gate_dtype == float32`` (pre-rounding).
        return_beta: When True, return ``(blended, beta)`` where ``beta`` has shape
            ``(..., 1)``.
    """
    resolved_eps, resolved_gate_dtype, resolved_out_dtype = validate_damp_gate_inputs(
        cycle_input,
        cycle_output,
        gate_weight,
        gate_bias,
        gate_dtype=gate_dtype,
        out_dtype=out_dtype,
        eps=eps,
    )
    if not cycle_input.is_cuda:
        raise ValueError(f"glm_loop_damp_gate requires CUDA tensors, got {cycle_input.device}")
    cast_in_bf16 = (
        (resolved_gate_dtype == torch.bfloat16)
        if cast_gate_input is None
        else bool(cast_gate_input)
    )
    out, beta = _GlmLoopDampGateFn.apply(
        cycle_input,
        cycle_output,
        gate_weight,
        gate_bias,
        resolved_eps,
        cast_in_bf16,
        resolved_gate_dtype,
        resolved_out_dtype,
    )
    return (out, beta) if return_beta else out


def glm_loop_damp_gate_reference_fp64(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    *,
    eps: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 golden returning ``(blended_fp64, beta_fp64)``."""
    resolved_eps = default_damp_gate_eps(cycle_input.dtype) if eps is None else float(eps)
    x = cycle_input.double()
    y = cycle_output.double()
    w = gate_weight.double()
    b = None if gate_bias is None else gate_bias.double()
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + resolved_eps)
    gate_input = x * rstd
    logit = F.linear(gate_input, w, b)
    beta = torch.sigmoid(logit)
    out = x + beta * (y - x)
    return out, beta


def miles_damp_gate_reference(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    gate: nn.Linear,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verbatim Miles ``reference.py`` (``96842d30a508``) ``damp_beta`` + ``damp_blend``."""
    gate_input = F.rms_norm(cycle_input, (cycle_input.shape[-1],))
    beta = torch.sigmoid(gate(gate_input))
    out = cycle_input + beta * (cycle_output - cycle_input)
    return out, beta


class GlmLoopDampGate(nn.Module):
    """Single-cycle GLM-5.4 damp gate (``Linear(hidden_size, 1, bias=True)``)."""

    def __init__(
        self,
        hidden_size: int = GLM54_HIDDEN_SIZE,
        *,
        cycles: int = GLM54_LOOP_CYCLES,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be > 0, got {hidden_size}")
        if cycles < 1:
            raise ValueError(f"cycles must be >= 1, got {cycles}")
        self.hidden_size = int(hidden_size)
        self.cycles = int(cycles)
        self.linear = nn.Linear(self.hidden_size, 1, bias=True, device=device, dtype=dtype)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Miles reference init: ``beta = 1 / cycles`` for ``cycles >= 2`` (``0.5`` if ``1``)."""
        nn.init.zeros_(self.linear.weight)
        init_bias = -math.log(self.cycles - 1) if self.cycles > 1 else 0.0
        nn.init.constant_(self.linear.bias, init_bias)

    def forward(
        self,
        cycle_input: torch.Tensor,
        cycle_output: torch.Tensor,
        *,
        eps: float | None = None,
        cast_gate_input: bool | None = None,
        gate_dtype: torch.dtype | None = None,
        out_dtype: torch.dtype | None = None,
        return_beta: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return glm_loop_damp_gate(
            cycle_input,
            cycle_output,
            self.linear.weight,
            self.linear.bias,
            eps=eps,
            cast_gate_input=cast_gate_input,
            gate_dtype=gate_dtype,
            out_dtype=out_dtype,
            return_beta=return_beta,
        )


class GlmLoopDampGates(nn.ModuleList):
    """Per-cycle damp gates matching Miles ``GlmLoopDampGates`` ownership & init."""

    def __init__(
        self,
        hidden_size: int = GLM54_HIDDEN_SIZE,
        cycles: int = GLM54_LOOP_CYCLES,
        *,
        sequence_parallel: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            GlmLoopDampGate(hidden_size, cycles=cycles, dtype=dtype, device=device)
            for _ in range(cycles)
        )
        self.hidden_size = int(hidden_size)
        self.cycles = int(cycles)
        for parameter in self.parameters():
            parameter.sequence_parallel = sequence_parallel

    def apply_cycle(
        self,
        cycle: int,
        cycle_input: torch.Tensor,
        cycle_output: torch.Tensor,
        *,
        eps: float | None = None,
        cast_gate_input: bool | None = None,
        gate_dtype: torch.dtype | None = None,
        out_dtype: torch.dtype | None = None,
        return_beta: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self[cycle](
            cycle_input,
            cycle_output,
            eps=eps,
            cast_gate_input=cast_gate_input,
            gate_dtype=gate_dtype,
            out_dtype=out_dtype,
            return_beta=return_beta,
        )


__all__ = [
    "BACKWARD_IMPL",
    "CONTRACT",
    "GLM54_HIDDEN_SIZE",
    "GLM54_LOOP_CYCLES",
    "GlmLoopDampGate",
    "GlmLoopDampGates",
    "damp_gate_module_name",
    "default_damp_gate_eps",
    "glm_loop_damp_gate",
    "glm_loop_damp_gate_reference_fp64",
    "miles_damp_gate_reference",
    "validate_damp_gate_inputs",
]
