# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contracts for MAGI-2 Preview FP32 I/O adapters (RFC #1114 row 48).

Matches SandAI ``MAGI-2-preview`` (commit ``073c84f2102ec3c9287623113a103c14402770ad``):
- ``PreAdapter``: FP32 linear projections with bias for video (48), text (5120),
  and audio (64) into ``4 * 3072 = 12288`` mHC streams, followed by overwriting
  the first ``time_channel_dim = 64`` channels of every row with
  ``sinusoidal_embedding_1d(64, timestep)`` (text and reference-image rows use
  timestep ``0``).
- ``PostAdapter``: FP32 ``MultiModalityRMSNorm`` (``weight_bias = 1.0``,
  ``eps = 1e-6``) and no-bias FP32 linear projections for video (``-> 48``) and
  audio (``-> 64``).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

VIDEO_IN_CHANNELS = 48
AUDIO_IN_CHANNELS = 64
TEXT_IN_CHANNELS = 5120
ADAPTER_DIM = 12288
TIME_CHANNEL_DIM = 64
RMSNORM_EPS = 1e-6
RMSNORM_WEIGHT_BIAS = 1.0

MODALITY_VIDEO = 0
MODALITY_AUDIO = 1
MODALITY_TEXT = 2
MODALITY_TIME = 3


def sinusoidal_embedding_1d_fp32(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Exact SandAI ``sinusoidal_embedding_1d`` in FP32."""
    if dim < 2:
        raise ValueError(f"sinusoidal_embedding_1d dim must be >= 2, got {dim}")
    pos = position.to(torch.float32) * 1000.0
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=position.device)
        / half
    )
    args = pos[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def packed_time_features(sigmas: torch.Tensor, time_ids: torch.Tensor, valid: int) -> torch.Tensor:
    """Gather video, audio and clean time features from unscaled stream sigmas."""
    _require_fp32("sigmas", sigmas)
    if (
        sigmas.shape != (2,)
        or time_ids.ndim != 1
        or time_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected two MAGI-2 stream sigmas and one integer time id per row")
    if type(valid) is not int or not 0 <= valid <= time_ids.numel():
        raise ValueError("Invalid MAGI-2 valid row count")
    if sigmas.device != time_ids.device:
        raise ValueError("MAGI-2 sigmas and time ids must share a device")
    ids = time_ids[:valid]
    if ((ids < 0) | (ids > MODALITY_TEXT)).any():
        raise ValueError("Invalid MAGI-2 time id")
    table = sinusoidal_embedding_1d_fp32(TIME_CHANNEL_DIM, torch.cat([sigmas, sigmas.new_zeros(1)]))
    return F.pad(table.index_select(0, ids), (0, 0, 0, time_ids.numel() - valid))


def _require_fp32(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype != torch.float32:
        raise TypeError(
            f"MAGI-2 fp32_io_adapters requires strictly float32 {name}, got {tensor.dtype}"
        )


def validate_pre_adapter_inputs(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    timesteps: torch.Tensor,
    video_w: torch.Tensor,
    video_b: torch.Tensor,
    audio_w: torch.Tensor,
    audio_b: torch.Tensor,
    text_w: torch.Tensor,
    text_b: torch.Tensor,
    *,
    time_channel_dim: int = TIME_CHANNEL_DIM,
    check_text_zero_timestep: bool = True,
    check_values: bool = True,
) -> tuple[int, int, int, int, int]:
    """Validate MAGI-2 PreAdapter inputs.

    Returns ``(T, adapter_dim, video_c, audio_c, text_c)``.
    """
    for name, tensor in (
        ("x", x),
        ("timesteps", timesteps),
        ("video_w", video_w),
        ("video_b", video_b),
        ("audio_w", audio_w),
        ("audio_b", audio_b),
        ("text_w", text_w),
        ("text_b", text_b),
    ):
        _require_fp32(name, tensor)
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (T, max_in_c), got {tuple(x.shape)}")
    t_len, max_c = x.shape
    if modality_ids.ndim != 1 or modality_ids.shape[0] != t_len:
        raise ValueError(
            f"modality_ids must have shape ({t_len},), got {tuple(modality_ids.shape)}"
        )
    if modality_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"modality_ids must be int32 or int64, got {modality_ids.dtype}")
    if timesteps.ndim != 1 or timesteps.shape[0] != t_len:
        raise ValueError(f"timesteps must have shape ({t_len},), got {tuple(timesteps.shape)}")
    if time_channel_dim < 2:
        raise ValueError(f"time_channel_dim must be >= 2, got {time_channel_dim}")

    adapter_dim, video_c = video_w.shape
    if audio_w.shape[0] != adapter_dim or text_w.shape[0] != adapter_dim:
        raise ValueError("video_w, audio_w, and text_w must share output adapter_dim")
    if time_channel_dim > adapter_dim:
        raise ValueError(
            f"time_channel_dim ({time_channel_dim}) exceeds adapter_dim ({adapter_dim})"
        )
    audio_c = audio_w.shape[1]
    text_c = text_w.shape[1]
    if max_c < max(video_c, audio_c, text_c):
        raise ValueError(
            f"x width {max_c} smaller than max modality channels {max(video_c, audio_c, text_c)}"
        )
    for name, b in (("video_b", video_b), ("audio_b", audio_b), ("text_b", text_b)):
        if b.ndim != 1 or b.shape[0] != adapter_dim:
            raise ValueError(f"{name} must have shape ({adapter_dim},), got {tuple(b.shape)}")

    if t_len > 0 and check_values:
        bad_ts = (
            ((modality_ids == MODALITY_TEXT) & (timesteps != 0.0)).any().to(modality_ids.dtype)
            if check_text_zero_timestep
            else modality_ids.new_zeros(())
        )
        min_m, max_m, bad_ts_val = torch.stack(
            [modality_ids.min(), modality_ids.max(), bad_ts]
        ).tolist()
        if min_m < MODALITY_VIDEO or max_m > MODALITY_TIME:
            raise ValueError(f"modality_ids must be in [0, 3], got range [{min_m}, {max_m}]")
        if check_text_zero_timestep and bad_ts_val != 0:
            raise ValueError("text modality rows must carry timestep 0.0")
    return t_len, adapter_dim, video_c, audio_c, text_c


def validate_post_adapter_inputs(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    video_norm_w: torch.Tensor | None,
    video_out_w: torch.Tensor,
    audio_norm_w: torch.Tensor | None,
    audio_out_w: torch.Tensor,
    *,
    eps: float = RMSNORM_EPS,
    check_values: bool = True,
) -> tuple[int, int, int, int]:
    """Validate MAGI-2 PostAdapter inputs.

    Returns ``(T, adapter_dim, video_c, audio_c)``.
    """
    for name, tensor in (
        ("x", x),
        ("video_out_w", video_out_w),
        ("audio_out_w", audio_out_w),
    ):
        _require_fp32(name, tensor)
    if video_norm_w is not None and audio_norm_w is not None:
        _require_fp32("video_norm_w", video_norm_w)
        _require_fp32("audio_norm_w", audio_norm_w)
    if not (eps > 0.0):
        raise ValueError(f"eps must be positive, got {eps}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (T, adapter_dim), got {tuple(x.shape)}")
    t_len, adapter_dim = x.shape
    if modality_ids.ndim != 1 or modality_ids.shape[0] != t_len:
        raise ValueError(
            f"modality_ids must have shape ({t_len},), got {tuple(modality_ids.shape)}"
        )
    if modality_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"modality_ids must be int32 or int64, got {modality_ids.dtype}")
    if (video_norm_w is None) != (audio_norm_w is None):
        raise ValueError("Provide both MAGI-2 norm weights or neither")
    if video_norm_w is not None and (
        video_norm_w.shape != (adapter_dim,) or audio_norm_w.shape != (adapter_dim,)
    ):
        raise ValueError(f"norm weights must have shape ({adapter_dim},)")
    video_c, vw_in = video_out_w.shape
    audio_c, aw_in = audio_out_w.shape
    if vw_in != adapter_dim or aw_in != adapter_dim:
        raise ValueError(f"output projection input dims must equal adapter_dim ({adapter_dim})")
    if t_len > 0 and check_values:
        min_m, max_m = torch.stack([modality_ids.min(), modality_ids.max()]).tolist()
        if min_m < MODALITY_VIDEO or max_m > MODALITY_TIME:
            raise ValueError(f"modality_ids must be in [0, 3], got range [{min_m}, {max_m}]")
    return t_len, adapter_dim, video_c, audio_c


def magi2_pre_adapter_reference_fp32(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    timesteps: torch.Tensor,
    video_w: torch.Tensor,
    video_b: torch.Tensor,
    audio_w: torch.Tensor,
    audio_b: torch.Tensor,
    text_w: torch.Tensor,
    text_b: torch.Tensor,
    *,
    time_channel_dim: int = TIME_CHANNEL_DIM,
    check_text_zero_timestep: bool = True,
    overwrite_time_channels: bool = True,
) -> torch.Tensor:
    """Pure FP32 (no-TF32) reference matching SandAI ``PreAdapter`` (+ optional time overwrite)."""
    t_len, adapter_dim, video_c, audio_c, text_c = validate_pre_adapter_inputs(
        x,
        modality_ids,
        timesteps,
        video_w,
        video_b,
        audio_w,
        audio_b,
        text_w,
        text_b,
        time_channel_dim=time_channel_dim,
        check_text_zero_timestep=check_text_zero_timestep,
    )
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        remapped = torch.where(modality_ids == MODALITY_TIME, MODALITY_TEXT, modality_ids)
        out = torch.zeros((t_len, adapter_dim), device=x.device, dtype=torch.float32)
        for mod_id, c_in, w, b in (
            (MODALITY_TEXT, text_c, text_w, text_b),
            (MODALITY_AUDIO, audio_c, audio_w, audio_b),
            (MODALITY_VIDEO, video_c, video_w, video_b),
        ):
            idx = (remapped == mod_id).nonzero(as_tuple=False).flatten()
            if idx.numel() > 0:
                proj = F.linear(x.index_select(0, idx)[:, :c_in], w, b)
                out = out.index_copy(0, idx, proj)
        if not overwrite_time_channels:
            return out
        time_emb = sinusoidal_embedding_1d_fp32(time_channel_dim, timesteps)
        return torch.cat([time_emb, out[:, time_channel_dim:]], dim=-1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


def _rmsnorm_bias1_fp32(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rstd if weight is None else x * rstd * (weight + RMSNORM_WEIGHT_BIAS)


def magi2_post_adapter_reference_fp32(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    video_norm_w: torch.Tensor | None,
    video_out_w: torch.Tensor,
    audio_norm_w: torch.Tensor | None,
    audio_out_w: torch.Tensor,
    *,
    eps: float = RMSNORM_EPS,
) -> torch.Tensor:
    """Pure FP32 (no-TF32) reference matching SandAI ``PostAdapter``."""
    t_len, _, video_c, audio_c = validate_post_adapter_inputs(
        x,
        modality_ids,
        video_norm_w,
        video_out_w,
        audio_norm_w,
        audio_out_w,
        eps=eps,
    )
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        out_dim = max(video_c, audio_c)
        out = torch.zeros((t_len, out_dim), device=x.device, dtype=torch.float32)
        v_idx = (modality_ids == MODALITY_VIDEO).nonzero(as_tuple=False).flatten()
        a_idx = (modality_ids == MODALITY_AUDIO).nonzero(as_tuple=False).flatten()
        if v_idx.numel() > 0:
            v_norm = _rmsnorm_bias1_fp32(x.index_select(0, v_idx), video_norm_w, eps)
            v_proj = F.linear(v_norm, video_out_w, None)
            if video_c < out_dim:
                v_proj = F.pad(v_proj, (0, out_dim - video_c))
            out = out.index_copy(0, v_idx, v_proj)
        if a_idx.numel() > 0:
            a_norm = _rmsnorm_bias1_fp32(x.index_select(0, a_idx), audio_norm_w, eps)
            a_proj = F.linear(a_norm, audio_out_w, None)
            if audio_c < out_dim:
                a_proj = F.pad(a_proj, (0, out_dim - audio_c))
            out = out.index_copy(0, a_idx, a_proj)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


__all__ = [
    "ADAPTER_DIM",
    "AUDIO_IN_CHANNELS",
    "MODALITY_AUDIO",
    "MODALITY_TEXT",
    "MODALITY_TIME",
    "MODALITY_VIDEO",
    "RMSNORM_EPS",
    "RMSNORM_WEIGHT_BIAS",
    "TEXT_IN_CHANNELS",
    "TIME_CHANNEL_DIM",
    "VIDEO_IN_CHANNELS",
    "magi2_post_adapter_reference_fp32",
    "magi2_pre_adapter_reference_fp32",
    "packed_time_features",
    "sinusoidal_embedding_1d_fp32",
    "validate_post_adapter_inputs",
    "validate_pre_adapter_inputs",
]
