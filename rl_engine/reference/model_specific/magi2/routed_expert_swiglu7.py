# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contract for MAGI-2 routed expert SwiGLU7 (RFC #1114 row 15).

Matches SandAI ``MAGI-2-preview`` (commit ``073c84f2102ec3c9287623113a103c14402770ad``):
- For a supplied route plan (``expert_offsets`` of shape ``(E + 1,)`` over
  dispatched rows ``x`` of shape ``(N_routed, H)``), each expert ``e`` applies
  ``up_gate_proj(w_up[e])`` -> interleaved FP32 ``SwiGLU7(alpha=1.702, limit=7.0, linear+1.0)``
  -> ``down_proj(w_down[e])``, with no bias.
- Empty experts (``offsets[e] == offsets[e + 1]``) produce no output rows and
  receive zero weight gradients.
- Reordering unrelated experts' work produces identical results per expert row.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0
SWIGLU7_LINEAR_BIAS = 1.0


def swiglu7_reference_fp32(
    x: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
) -> torch.Tensor:
    """Exact SandAI interleaved FP32 SwiGLU7 activation."""
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"swiglu7 last dim must be even, got {x.shape[-1]}")
    xf = x.float()
    x_glu = xf[..., ::2].clamp(min=None, max=limit)
    x_lin = xf[..., 1::2].clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return out_glu * (x_lin + SWIGLU7_LINEAR_BIAS)


def validate_routed_expert_inputs(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    check_offsets: bool = True,
) -> tuple[int, int, int, int]:
    """Validate MAGI-2 routed expert SwiGLU7 inputs.

    Returns ``(n_routed, num_experts, hidden_size, intermediate_size)``.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be 2-D bfloat16 (N, H), got {tuple(x.shape)} {x.dtype}")
    n_routed, hidden = x.shape
    if up_weights.ndim != 3 or down_weights.ndim != 3:
        raise ValueError("up_weights and down_weights must be 3-D (E, out, in)")
    if up_weights.dtype != torch.bfloat16 or down_weights.dtype != torch.bfloat16:
        raise TypeError("up_weights and down_weights must be bfloat16")
    num_experts = up_weights.shape[0]
    if down_weights.shape[0] != num_experts:
        raise ValueError("expert count mismatch between up_weights and down_weights")
    if up_weights.shape[2] != hidden or up_weights.shape[1] % 2 != 0:
        raise ValueError(f"invalid up_weights shape {tuple(up_weights.shape)} for H={hidden}")
    inter = up_weights.shape[1] // 2
    if down_weights.shape[1] != hidden or down_weights.shape[2] != inter:
        raise ValueError(
            f"down_weights must have shape ({num_experts}, {hidden}, {inter}), "
            f"got {tuple(down_weights.shape)}"
        )
    if expert_offsets.ndim != 1 or expert_offsets.shape[0] != num_experts + 1:
        raise ValueError(
            f"expert_offsets must have shape ({num_experts + 1},), "
            f"got {tuple(expert_offsets.shape)}"
        )
    if expert_offsets.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"expert_offsets must be int32 or int64, got {expert_offsets.dtype}")
    if check_offsets:
        offs = expert_offsets.tolist()
        if offs[0] != 0 or offs[-1] != n_routed:
            raise ValueError(
                f"expert_offsets must start at 0 and end at {n_routed}, "
                f"got [{offs[0]}, ..., {offs[-1]}]"
            )
        for e in range(num_experts):
            if offs[e + 1] < offs[e]:
                raise ValueError(
                    "expert_offsets must be non-decreasing, "
                    f"got offs[{e}]={offs[e]} > {offs[e + 1]}"
                )
    return n_routed, num_experts, hidden, inter


def routed_expert_swiglu7_reference_fp32(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
) -> torch.Tensor:
    """Pure FP32 (no-TF32) independent per-expert loop reference."""
    n_routed, num_experts, hidden, _ = validate_routed_expert_inputs(
        x, expert_offsets, up_weights, down_weights
    )
    if n_routed == 0:
        return torch.zeros((0, hidden), device=x.device, dtype=torch.float32)
    offs = expert_offsets.tolist()
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        chunks: list[torch.Tensor] = []
        for e in range(num_experts):
            start, end = offs[e], offs[e + 1]
            if end == start:
                continue
            xe = x[start:end].float()
            up = F.linear(xe, up_weights[e].float(), None)
            act = swiglu7_reference_fp32(up, alpha=alpha, limit=limit)
            dn = F.linear(act, down_weights[e].float(), None)
            chunks.append(dn)
        return (
            torch.cat(chunks, dim=0)
            if chunks
            else torch.zeros((0, hidden), device=x.device, dtype=torch.float32)
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


__all__ = [
    "SWIGLU7_ALPHA",
    "SWIGLU7_LIMIT",
    "SWIGLU7_LINEAR_BIAS",
    "routed_expert_swiglu7_reference_fp32",
    "swiglu7_reference_fp32",
    "validate_routed_expert_inputs",
]
