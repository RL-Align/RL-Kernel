# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contract for MAGI-2 routed expert SwiGLU7 (RFC #1114 row 15).

Matches SandAI ``MAGI-2-preview`` (commit ``073c84f2102ec3c9287623113a103c14402770ad``):
- Native routed-expert layout: 12 heads × 256 experts = ``E = 3072`` experts with
  ``hidden_size = 256``, ``intermediate_size = 1280``, and three separate weight
  tensors ``w_gate`` ``(E, H, I)``, ``w_up`` ``(E, H, I)``, and ``w_down`` ``(E, I, H)``.
- For each expert ``e`` over its contiguous dispatched slice
  ``x[offs[e]:offs[e+1]]``:
  ``gate_fp32 = x_e @ w_gate[e]``, ``up_fp32 = x_e @ w_up[e]``,
  ``act_fp32 = SwiGLU7(gate_fp32, up_fp32)``, ``out = act_fp32 @ w_down[e]``.
  No intermediate BF16 rounding occurs before SwiGLU7.
- Empty experts (``offsets[e] == offsets[e + 1]``) emit no output rows and
  receive zero weight gradients.
- ``swiglu7_split_reference_fp32`` uses ``torch.where`` clamping so exact ``±7``
  boundary subgradients stay pass-through across PyTorch 2.13 and 2.14.x (aligned
  with RFC #1114 row 10 / PR #1390).
"""

from __future__ import annotations

import torch

MAGI2_NUM_EXPERTS = 3072
MAGI2_EXPERT_HIDDEN = 256
MAGI2_EXPERT_INTER = 1280
SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0
SWIGLU7_LINEAR_BIAS = 1.0


def swiglu7_split_reference_fp32(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
) -> torch.Tensor:
    """Exact SandAI FP32 SwiGLU7 on separate ``gate`` and ``up`` tensors.

    Uses ``torch.where`` clamping so the boundary subgradient is deterministically
    pass-through at ``gate == +limit`` and ``up == +/-limit`` across PyTorch
    versions (PyTorch 2.14 changed ``torch.clamp`` backward at exact boundaries
    from 1 to 0).
    """
    gf = gate.float()
    uf = up.float()
    lim = gf.new_tensor(float(limit))
    g_c = torch.where(gf <= limit, gf, lim)
    u_c = torch.where(uf < -limit, -lim, torch.where(uf > limit, lim, uf))
    return (g_c * torch.sigmoid(alpha * g_c)) * (u_c + SWIGLU7_LINEAR_BIAS)


def validate_routed_expert_inputs(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    check_offsets: bool = True,
) -> tuple[int, int, int, int]:
    """Validate MAGI-2 routed expert SwiGLU7 inputs in native 3-tensor layout.

    Returns ``(n_routed, num_experts, hidden_size, intermediate_size)``.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be 2-D bfloat16 (N, H), got {tuple(x.shape)} {x.dtype}")
    n_routed, hidden = x.shape
    if w_gate.ndim != 3 or w_up.ndim != 3 or w_down.ndim != 3:
        raise ValueError("w_gate, w_up, and w_down must be 3-D tensors")
    if (
        w_gate.dtype != torch.bfloat16
        or w_up.dtype != torch.bfloat16
        or w_down.dtype != torch.bfloat16
    ):
        raise TypeError("w_gate, w_up, and w_down must be bfloat16")
    num_experts = w_gate.shape[0]
    if w_up.shape != w_gate.shape:
        raise ValueError(
            f"w_up shape {tuple(w_up.shape)} must match w_gate shape {tuple(w_gate.shape)}"
        )
    if w_gate.shape[1] != hidden:
        raise ValueError(f"w_gate hidden dim ({w_gate.shape[1]}) must match x.shape[1] ({hidden})")
    inter = w_gate.shape[2]
    if w_down.shape != (num_experts, inter, hidden):
        raise ValueError(
            f"w_down must have shape ({num_experts}, {inter}, {hidden}), "
            f"got {tuple(w_down.shape)}"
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
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
) -> torch.Tensor:
    """Pure FP32 (no-TF32) independent per-expert loop reference."""
    n_routed, num_experts, hidden, _ = validate_routed_expert_inputs(
        x, expert_offsets, w_gate, w_up, w_down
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
            gate = torch.matmul(xe, w_gate[e].float())
            up = torch.matmul(xe, w_up[e].float())
            act = swiglu7_split_reference_fp32(gate, up, alpha=alpha, limit=limit)
            dn = torch.matmul(act, w_down[e].float())
            chunks.append(dn)
        return (
            torch.cat(chunks, dim=0)
            if chunks
            else torch.zeros((0, hidden), device=x.device, dtype=torch.float32)
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


__all__ = [
    "MAGI2_EXPERT_HIDDEN",
    "MAGI2_EXPERT_INTER",
    "MAGI2_NUM_EXPERTS",
    "SWIGLU7_ALPHA",
    "SWIGLU7_LIMIT",
    "SWIGLU7_LINEAR_BIAS",
    "routed_expert_swiglu7_reference_fp32",
    "swiglu7_split_reference_fp32",
    "validate_routed_expert_inputs",
]
