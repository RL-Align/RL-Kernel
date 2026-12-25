# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contracts for MAGI-2 modal dense SwiGLU7 MLP (RFC #1114 row 10).

Matches SandAI ``MAGI-2-preview`` (commit ``073c84f2102ec3c9287623113a103c14402770ad``):
- ``swiglu7`` computes strictly in FP32 on interleaved ``[::2]`` (gate) and
  ``[1::2]`` (linear) channels with ``alpha = 1.702``, ``limit = 7.0``
  (``gate <= limit``, ``-limit <= linear <= limit``), and linear branch ``+ 1.0``.
- Dense ``mm_layers`` (0, 1, 38, 39) apply per-modality ``MultiModalityRMSNorm``
  (``weight_bias = 1.0``, ``eps = 1e-6``) -> ``up_gate_proj`` (``3072 -> 16384``)
  -> ``swiglu7`` (``-> 8192``) -> ``down_proj`` (``8192 -> 3072``), no bias.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

HIDDEN_SIZE = 3072
INTERMEDIATE_SIZE = 8192
UP_GATE_SIZE = 16384
SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0
SWIGLU7_LINEAR_BIAS = 1.0
RMSNORM_EPS = 1e-6
RMSNORM_WEIGHT_BIAS = 1.0
NUM_MODALITIES = 3


def swiglu7_reference_fp32(
    x: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
) -> torch.Tensor:
    """Exact SandAI interleaved FP32 SwiGLU7 activation.

    Uses ``torch.where`` clamping so the boundary subgradient is deterministically
    pass-through at ``g == +limit`` and ``lin == +/-limit`` across PyTorch versions
    (PyTorch 2.14 changed ``torch.clamp`` backward at exact boundaries from 1 to 0,
    whereas MAGI-2's PyTorch <= 2.13 reference passes the gradient through).
    """
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"swiglu7 last dim must be even, got {x.shape[-1]}")
    xf = x.float()
    g = xf[..., ::2]
    lin = xf[..., 1::2]
    lim = xf.new_tensor(float(limit))
    x_glu = torch.where(g <= limit, g, lim)
    x_lin = torch.where(lin < -limit, -lim, torch.where(lin > limit, lim, lin))
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return out_glu * (x_lin + SWIGLU7_LINEAR_BIAS)


def validate_modal_dense_mlp_inputs(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    norm_weights: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    eps: float = RMSNORM_EPS,
    check_values: bool = True,
) -> tuple[int, int, int, int]:
    """Validate MAGI-2 modal dense MLP inputs.

    Returns ``(T, num_modalities, hidden_size, intermediate_size)``.
    """
    if not (eps > 0.0):
        raise ValueError(f"eps must be positive, got {eps}")
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be 2-D bfloat16 (T, H), got {tuple(x.shape)} {x.dtype}")
    t_len, h = x.shape
    if modality_ids.ndim != 1 or modality_ids.shape[0] != t_len:
        raise ValueError(
            f"modality_ids must have shape ({t_len},), got {tuple(modality_ids.shape)}"
        )
    if modality_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"modality_ids must be int32 or int64, got {modality_ids.dtype}")
    if norm_weights.ndim != 2 or norm_weights.dtype != torch.float32:
        raise TypeError(
            "norm_weights must be 2-D float32 (M, H), "
            f"got {tuple(norm_weights.shape)} {norm_weights.dtype}"
        )
    num_m = norm_weights.shape[0]
    if norm_weights.shape[1] != h:
        raise ValueError(f"norm_weights hidden dim must equal {h}, got {norm_weights.shape[1]}")
    if up_weights.ndim != 3 or down_weights.ndim != 3:
        raise ValueError("up_weights and down_weights must be 3-D (M, out, in)")
    if up_weights.dtype != torch.bfloat16 or down_weights.dtype != torch.bfloat16:
        raise TypeError("up_weights and down_weights must be bfloat16")
    if up_weights.shape[0] != num_m or down_weights.shape[0] != num_m:
        raise ValueError("modality count mismatch across norm/up/down weights")
    if up_weights.shape[2] != h or up_weights.shape[1] % 2 != 0:
        raise ValueError(f"invalid up_weights shape {tuple(up_weights.shape)} for H={h}")
    inter = up_weights.shape[1] // 2
    if down_weights.shape[1] != h or down_weights.shape[2] != inter:
        raise ValueError(
            f"down_weights must have shape ({num_m}, {h}, {inter}), got {tuple(down_weights.shape)}"
        )
    if t_len > 0 and check_values:
        min_m, max_m = torch.stack([modality_ids.min(), modality_ids.max()]).tolist()
        if min_m < 0 or max_m > num_m:
            raise ValueError(f"modality_ids out of range [0, {num_m}], got [{min_m}, {max_m}]")
    return t_len, num_m, h, inter


def magi2_modal_dense_mlp_reference_fp32(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    norm_weights: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
    eps: float = RMSNORM_EPS,
) -> torch.Tensor:
    """Pure FP32 (no-TF32) per-modality RMSNorm -> up_gate -> SwiGLU7 -> down."""
    t_len, num_m, h, _ = validate_modal_dense_mlp_inputs(
        x, modality_ids, norm_weights, up_weights, down_weights, eps=eps
    )
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        remapped = torch.where(modality_ids == num_m, num_m - 1, modality_ids)
        out = torch.zeros((t_len, h), device=x.device, dtype=torch.float32)
        for m in range(num_m):
            idx = (remapped == m).nonzero(as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            xm = x.index_select(0, idx).float()
            rstd = torch.rsqrt(xm.pow(2).mean(dim=-1, keepdim=True) + eps)
            xn = xm * rstd * (norm_weights[m] + RMSNORM_WEIGHT_BIAS)
            up = F.linear(xn, up_weights[m].float(), None)
            act = swiglu7_reference_fp32(up, alpha=alpha, limit=limit)
            dn = F.linear(act, down_weights[m].float(), None)
            out = out.index_copy(0, idx, dn)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


__all__ = [
    "HIDDEN_SIZE",
    "INTERMEDIATE_SIZE",
    "NUM_MODALITIES",
    "RMSNORM_EPS",
    "RMSNORM_WEIGHT_BIAS",
    "SWIGLU7_ALPHA",
    "SWIGLU7_LIMIT",
    "SWIGLU7_LINEAR_BIAS",
    "UP_GATE_SIZE",
    "magi2_modal_dense_mlp_reference_fp32",
    "swiglu7_reference_fp32",
    "validate_modal_dense_mlp_inputs",
]
