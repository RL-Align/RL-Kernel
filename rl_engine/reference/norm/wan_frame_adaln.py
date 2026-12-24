# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contracts for Streaming Wan per-frame timestep modulation (RFC #1354 row 04).

Extends Wan RFC #1352 rows 04 (timestep conditioning) and 11 (AdaLN, gated residual,
and Diffusers final output norm) from one timestep per sample to one timestep per
latent frame ``(B, F)``. Every reference explicitly expands per-frame values to
per-token tensors with ``repeat_interleave(P, dim=1)`` in pure FP32 (TF32 disabled).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

WAN_FREQ_DIM = 256
WAN_MAX_PERIOD = 10000.0
WAN_TIMESTEP_MIN = 0.0
WAN_TIMESTEP_MAX = 1000.0
_ALLOWED_MOD_DTYPES = (torch.bfloat16, torch.float32)


def validate_frame_timesteps(timesteps: torch.Tensor) -> tuple[int, int]:
    """Validate 2-D ``(B, F)`` per-frame timesteps in ``[0, 1000]``."""
    if timesteps.ndim != 2 or timesteps.shape[0] < 1 or timesteps.shape[1] < 1:
        raise ValueError(
            f"timesteps must be 2-D (B, F) with B,F >= 1, got {tuple(timesteps.shape)}"
        )
    if timesteps.dtype != torch.float32:
        raise TypeError(f"timesteps must be float32, got {timesteps.dtype}")
    all_finite, min_t, max_t = torch.stack(
        [torch.isfinite(timesteps).all().to(torch.float32), timesteps.min(), timesteps.max()]
    ).tolist()
    if not all_finite:
        raise ValueError("timesteps must be finite")
    if min_t < WAN_TIMESTEP_MIN or max_t > WAN_TIMESTEP_MAX:
        raise ValueError(
            f"timesteps must lie in [{WAN_TIMESTEP_MIN}, {WAN_TIMESTEP_MAX}], "
            f"got [{min_t}, {max_t}]"
        )
    return int(timesteps.shape[0]), int(timesteps.shape[1])


def wan_frame_sinusoid_fp32(
    timesteps: torch.Tensor,
    *,
    freq_dim: int = WAN_FREQ_DIM,
    max_period: float = WAN_MAX_PERIOD,
) -> torch.Tensor:
    """Diffusers/Wan ``[0, 1000]`` sinusoidal embedding (``flip_sin_to_cos=True``) in FP32."""
    validate_frame_timesteps(timesteps)
    if freq_dim < 2 or freq_dim % 2 != 0:
        raise ValueError(f"freq_dim must be an even integer >= 2, got {freq_dim}")
    half = freq_dim // 2
    exponent = (
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32, device=timesteps.device)
        / float(half)
    )
    freqs = torch.exp(exponent)
    args = timesteps.unsqueeze(-1) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def validate_frame_adaln(
    x: torch.Tensor,
    time_proj: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    num_frames: int,
    slot: int = 0,
    eps: float = 1e-6,
) -> int:
    """Validate per-frame block AdaLN inputs. Returns ``tokens_per_frame``."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if slot not in (0, 1):
        raise ValueError(f"slot must be 0 or 1, got {slot}")
    if not (eps > 0.0):
        raise ValueError(f"eps must be positive, got {eps}")
    if x.ndim != 3:
        raise ValueError(f"x must be 3-D (B, S, H), got {tuple(x.shape)}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"x must be bfloat16, got {x.dtype}")
    if time_proj.dtype not in _ALLOWED_MOD_DTYPES:
        raise TypeError(f"time_proj must be bfloat16 or float32, got {time_proj.dtype}")
    if scale_shift_table.dtype not in _ALLOWED_MOD_DTYPES:
        raise TypeError(
            f"scale_shift_table must be bfloat16 or float32, got {scale_shift_table.dtype}"
        )
    b, s, h = x.shape
    if s % num_frames != 0:
        raise ValueError(f"S={s} must be divisible by num_frames={num_frames}")
    if time_proj.shape != (b, num_frames, 6, h):
        raise ValueError(
            f"time_proj must have shape ({b}, {num_frames}, 6, {h}), got {tuple(time_proj.shape)}"
        )
    if scale_shift_table.shape != (1, 6, h):
        raise ValueError(
            f"scale_shift_table must have shape (1, 6, {h}), got {tuple(scale_shift_table.shape)}"
        )
    if x.device != time_proj.device or x.device != scale_shift_table.device:
        raise ValueError("x, time_proj, and scale_shift_table must share a device")
    return s // num_frames


def validate_frame_gated_residual(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    num_frames: int,
) -> int:
    """Validate per-frame gated residual inputs. Returns ``tokens_per_frame``."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if residual.ndim != 3 or branch_out.shape != residual.shape:
        raise ValueError("residual and branch_out must share 3-D shape (B, S, H)")
    if residual.dtype != torch.bfloat16 or branch_out.dtype != torch.bfloat16:
        raise TypeError("residual and branch_out must be bfloat16")
    if gate.dtype != torch.float32:
        raise TypeError(f"gate must be strictly float32, got {gate.dtype}")
    b, s, h = residual.shape
    if s % num_frames != 0:
        raise ValueError(f"S={s} must be divisible by num_frames={num_frames}")
    if gate.shape != (b, num_frames, h):
        raise ValueError(f"gate must have shape ({b}, {num_frames}, {h}), got {tuple(gate.shape)}")
    if residual.device != branch_out.device or residual.device != gate.device:
        raise ValueError("residual, branch_out, and gate must share a device")
    return s // num_frames


def validate_frame_final_adaln(
    x: torch.Tensor,
    temb: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    num_frames: int,
    eps: float = 1e-6,
) -> int:
    """Validate per-frame final output norm inputs. Returns ``tokens_per_frame``."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if not (eps > 0.0):
        raise ValueError(f"eps must be positive, got {eps}")
    if x.ndim != 3 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be 3-D bfloat16 (B, S, H), got {tuple(x.shape)} {x.dtype}")
    if temb.dtype != torch.bfloat16 or scale_shift_table.dtype != torch.bfloat16:
        raise TypeError("temb and scale_shift_table must be bfloat16 for Diffusers final norm")
    b, s, h = x.shape
    if s % num_frames != 0:
        raise ValueError(f"S={s} must be divisible by num_frames={num_frames}")
    if temb.shape != (b, num_frames, h):
        raise ValueError(f"temb must have shape ({b}, {num_frames}, {h}), got {tuple(temb.shape)}")
    if scale_shift_table.shape != (1, 2, h):
        raise ValueError(
            f"scale_shift_table must have shape (1, 2, {h}), got {tuple(scale_shift_table.shape)}"
        )
    if x.device != temb.device or x.device != scale_shift_table.device:
        raise ValueError("x, temb, and scale_shift_table must share a device")
    return s // num_frames


def wan_frame_timestep_condition_reference_fp32(
    timesteps: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    tp_w: torch.Tensor,
    tp_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure FP32 (no-TF32) per-frame Wan timestep conditioning reference."""
    b, f = validate_frame_timesteps(timesteps)
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        sinus = wan_frame_sinusoid_fp32(timesteps)
        h1 = F.silu(F.linear(sinus, w1.float(), b1.float()))
        temb = F.linear(h1, w2.float(), b2.float())
        tp = F.linear(F.silu(temb), tp_w.float(), tp_b.float()).view(b, f, 6, temb.shape[-1])
        return temb, tp
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


def wan_frame_adaln_modulate_reference_fp32(
    x: torch.Tensor,
    time_proj: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    num_frames: int,
    slot: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token expansion FP32 reference for per-frame block AdaLN."""
    p = validate_frame_adaln(
        x, time_proj, scale_shift_table, num_frames=num_frames, slot=slot, eps=eps
    )
    h = x.shape[-1]
    off = slot * 3
    mod = scale_shift_table.float().unsqueeze(0) + time_proj.float()
    shift = mod[:, :, off, :].repeat_interleave(p, dim=1)
    scale = mod[:, :, off + 1, :].repeat_interleave(p, dim=1)
    gate = mod[:, :, off + 2, :]
    norm = F.layer_norm(x.float(), (h,), eps=eps)
    return norm * (1.0 + scale) + shift, gate


def wan_frame_gated_residual_reference_fp32(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    num_frames: int,
) -> torch.Tensor:
    """Per-token expansion FP32 reference for per-frame gated residual."""
    p = validate_frame_gated_residual(residual, branch_out, gate, num_frames=num_frames)
    g_tok = gate.float().repeat_interleave(p, dim=1)
    return residual.float() + branch_out.float() * g_tok


def wan_frame_final_adaln_norm_reference_fp32(
    x: torch.Tensor,
    temb: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    num_frames: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-token expansion FP32 reference for Diffusers per-frame final norm."""
    p = validate_frame_final_adaln(x, temb, scale_shift_table, num_frames=num_frames, eps=eps)
    h = x.shape[-1]
    mod_f = scale_shift_table.float().unsqueeze(0) + temb.float().unsqueeze(2)
    mod_b = mod_f.to(torch.bfloat16)
    sh_f = mod_b[:, :, 0, :].float().repeat_interleave(p, dim=1)
    one_p_sc_f = (
        (torch.ones((), dtype=torch.bfloat16, device=x.device) + mod_b[:, :, 1, :])
        .float()
        .repeat_interleave(p, dim=1)
    )
    norm = F.layer_norm(x.float(), (h,), eps=eps)
    return norm * one_p_sc_f + sh_f


__all__ = [
    "WAN_FREQ_DIM",
    "WAN_MAX_PERIOD",
    "WAN_TIMESTEP_MAX",
    "WAN_TIMESTEP_MIN",
    "validate_frame_adaln",
    "validate_frame_final_adaln",
    "validate_frame_gated_residual",
    "validate_frame_timesteps",
    "wan_frame_adaln_modulate_reference_fp32",
    "wan_frame_final_adaln_norm_reference_fp32",
    "wan_frame_gated_residual_reference_fp32",
    "wan_frame_sinusoid_fp32",
    "wan_frame_timestep_condition_reference_fp32",
]
