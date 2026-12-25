# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA MAGI-2 routed expert SwiGLU7 (RFC #1114 row 15).

Native 3-tensor weight layout matching MAGI-2 Preview (``E = 3072``, ``H = 256``,
``I = 1280``):
- ``w_gate``: ``(E, H, I)`` BF16
- ``w_up``:   ``(E, H, I)`` BF16
- ``w_down``: ``(E, I, H)`` BF16

Every forward and backward stage launches a single Triton kernel across all
``E`` experts using binary-search tile scheduling (``BLOCK_T = 64``, B200-safe)
with FP32 accumulation straight into FP32 SwiGLU7 (no premature BF16 round)
and zero atomics. Empty experts produce no output rows and zero weight
gradients; reordering unrelated experts preserves every expert's outputs and
gradients bitwise identically.

Rounding contract:
- ``gate`` and ``up`` matmuls accumulate in FP32 and feed directly into FP32
  SwiGLU7 (matching the official kernel order; cast once to BF16 after SwiGLU7).
- ``down`` matmul accumulates in FP32 and casts once to ``out_dtype``.
- In backward, ``d_act = dy @ w_down^T`` and recomputed ``gate``/``up`` stay in
  FP32 through SwiGLU7 backward (inclusive ``±7`` boundary pass-through,
  matching RFC #1114 row 10 / PR #1390), then ``d_gate``/``d_up`` round once to
  BF16 for ``dX`` and ``dW``. Once #1390 merges, the SwiGLU7 helpers can share
  a single module.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.model_specific.magi2 import (
    routed_expert_swiglu7 as triton_ops,
)
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.model_specific.magi2.routed_expert_swiglu7 import (
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    validate_routed_expert_inputs,
)

CONTRACT = "magi2-routed-expert-swiglu7-v2"
BACKEND_ID = "cuda.magi2.routed_expert_swiglu7"


class _RoutedExpertSwiGLU7Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        expert_offsets: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        alpha: float,
        limit: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_c = x.detach().contiguous()
        offs_c = expert_offsets.detach().contiguous()
        if offs_c.dtype != torch.int64:
            offs_c = offs_c.to(torch.int64)
        wg_c = w_gate.detach().contiguous()
        wu_c = w_up.detach().contiguous()
        wd_c = w_down.detach().contiguous()
        tile_offsets, total_tiles = triton_ops.build_tile_offsets(offs_c)

        out, act = triton_ops.routed_expert_swiglu7_fwd(
            x_c,
            offs_c,
            tile_offsets,
            total_tiles,
            wg_c,
            wu_c,
            wd_c,
            alpha=alpha,
            limit=limit,
            out_dtype=out_dtype,
        )
        ctx.save_for_backward(x_c, act, offs_c, tile_offsets, wg_c, wu_c, wd_c)
        ctx.total_tiles = total_tiles
        ctx.alpha = alpha
        ctx.limit = limit
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, act, offs_c, tile_offsets, wg_c, wu_c, wd_c = ctx.saved_tensors
        need_x, _, need_gate, need_up, need_down = ctx.needs_input_grad[:5]
        dx, dw_gate, dw_up, dw_down = triton_ops.routed_expert_swiglu7_bwd(
            x_c,
            act,
            grad_out.detach().contiguous(),
            offs_c,
            tile_offsets,
            ctx.total_tiles,
            wg_c,
            wu_c,
            wd_c,
            alpha=ctx.alpha,
            limit=ctx.limit,
            need_x=bool(need_x),
            need_gate=bool(need_gate),
            need_up=bool(need_up),
            need_down=bool(need_down),
        )
        record_backward(
            "routed_expert_swiglu7",
            kernel_id=(
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".routed_expert_swiglu7._routed_gate_up_swiglu7_fwd_kernel+"
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".routed_expert_swiglu7._routed_dact_bwd_kernel+"
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".routed_expert_swiglu7._routed_dw_gate_up_bwd_kernel"
            ),
            impl="single_launch_bsearch_swiglu7_bwd",
            family="triton",
        )
        return dx, None, dw_gate, dw_up, dw_down, None, None, None


def magi2_routed_expert_swiglu7(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Execute single-launch routed expert BF16 GEMMs + FP32 SwiGLU7 across all experts."""
    validate_routed_expert_inputs(x, expert_offsets, w_gate, w_up, w_down, check_offsets=True)
    if not x.is_cuda:
        raise ValueError("magi2_routed_expert_swiglu7 requires CUDA tensors")
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    return _RoutedExpertSwiGLU7Fn.apply(
        x,
        expert_offsets,
        w_gate,
        w_up,
        w_down,
        float(alpha),
        float(limit),
        resolved_out,
    )


__all__ = ["BACKEND_ID", "CONTRACT", "magi2_routed_expert_swiglu7"]
