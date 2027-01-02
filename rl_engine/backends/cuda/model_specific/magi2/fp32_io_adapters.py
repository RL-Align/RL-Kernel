# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA FP32 I/O adapters for MAGI-2 Preview (RFC #1114 row 48).

Contract ``magi2-fp32-io-adapters-v1``:
- All input/output projections, output RMSNorms (``weight_bias=1.0``), and
  sinusoidal timestep embeddings run strictly in IEEE FP32 (no BF16 cast, no
  TF32, no autotune, no nondeterministic split-K atomics (tall-K narrow
  projections use fixed-order deterministic split-K reduction), deterministic
  2-stage parameter reductions).
- ``magi2_pre_adapter`` projects video (48), text (5120), and audio (64) to
  ``4 * 3072 = 12288`` mHC streams with bias, then (when
  ``overwrite_time_channels=True``, default) overwrites the first 64 channels
  of every row with ``sinusoidal_embedding_1d(64, timestep)``
  (text/reference-image rows require timestep ``0.0``). The row 03
  ``pre_adapter`` hook captures the projection before the 64-channel overwrite,
  so pass ``overwrite_time_channels=False`` when comparing directly against that
  hook and its parameter gradients.
- ``magi2_post_adapter`` applies FP32 ``MultiModalityRMSNorm`` (``weight + 1``)
  and no-bias FP32 linear projections for video (``-> 48``) and audio (``-> 64``).
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.model_specific.magi2 import fp32_io_adapters as triton_ops
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.model_specific.magi2.fp32_io_adapters import (
    MODALITY_AUDIO,
    MODALITY_TEXT,
    MODALITY_TIME,
    MODALITY_VIDEO,
    RMSNORM_EPS,
    TIME_CHANNEL_DIM,
    packed_time_features,
    sinusoidal_embedding_1d_fp32,
    validate_post_adapter_inputs,
    validate_pre_adapter_inputs,
)

CONTRACT = "magi2-fp32-io-adapters-v1"


class _Fp32LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        x_c = x.detach().contiguous()
        w_c = weight.detach().contiguous()
        b_c = bias.detach().contiguous() if bias is not None else None
        out = triton_ops.fp32_ieee_gemm(x_c, w_c, bias=b_c, b_t=True)
        ctx.save_for_backward(x_c, w_c)
        ctx.has_bias = b_c is not None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_c, w_c = ctx.saved_tensors
        dy = grad_out.detach().contiguous()
        d_x = triton_ops.fp32_ieee_gemm(dy, w_c) if ctx.needs_input_grad[0] else None
        d_w = triton_ops.fp32_ieee_gemm(dy, x_c, a_t=True) if ctx.needs_input_grad[1] else None
        d_b = (
            triton_ops.reduce_rows_fp32(dy) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        )
        record_backward(
            "fp32_io_adapters",
            kernel_id=(
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".fp32_io_adapters._fp32_ieee_gemm_kernel"
            ),
            impl="ieee_fp32_linear_2stage_bias_bwd",
            family="cuda",
        )
        return d_x, d_w, d_b


class _Fp32RMSNormBias1Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        x_c = x.detach().contiguous()
        w_c = None if weight is None else weight.detach().contiguous()
        y, rstd = triton_ops.rmsnorm_bias1_fwd(x_c, w_c, eps)
        ctx.save_for_backward(x_c, w_c, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_c, w_c, rstd = ctx.saved_tensors
        dy = grad_y.detach().contiguous()
        need_w = ctx.needs_input_grad[1]
        dx, dw = triton_ops.rmsnorm_bias1_bwd(x_c, w_c, dy, rstd, need_dw=need_w)
        record_backward(
            "fp32_io_adapters",
            kernel_id=(
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".fp32_io_adapters._rmsnorm_bias1_bwd_rows_kernel"
            ),
            impl="tiled_fp32_rmsnorm_bias1_bwd",
            family="cuda",
        )
        return (dx if ctx.needs_input_grad[0] else None), dw, None


def magi2_pre_adapter(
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
    time_ids: torch.Tensor | None = None,
    valid: int | None = None,
) -> torch.Tensor:
    """For 482B, pass two unscaled sigmas as timesteps plus time_ids and valid."""
    packed = None
    if time_ids is not None or valid is not None:
        if time_ids is None or valid is None or time_ids.shape != modality_ids.shape:
            raise ValueError("Expected MAGI-2 time_ids and valid for the packed sequence")
        if time_channel_dim != TIME_CHANNEL_DIM or not overwrite_time_channels:
            raise ValueError("Packed MAGI-2 requires the 64-channel time overwrite")
        packed = packed_time_features(timesteps, time_ids, valid)
        # Reuse the per-row Preview checks for clean text and reference rows.
        timesteps = torch.cat([timesteps, timesteps.new_zeros(1)]).index_select(
            0,
            torch.nn.functional.pad(
                time_ids[:valid], (0, time_ids.numel() - valid), value=MODALITY_TEXT
            ),
        )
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
        check_values=False,
    )
    if not x.is_cuda:
        raise ValueError("magi2_pre_adapter requires CUDA tensors")

    if t_len == 0:
        out = torch.zeros((0, adapter_dim), device=x.device, dtype=torch.float32)
    else:
        remapped = torch.where(modality_ids == MODALITY_TIME, MODALITY_TEXT, modality_ids)
        bad_ts = (
            ((modality_ids == MODALITY_TEXT) & (timesteps != 0.0)).any().to(torch.int64)
            if check_text_zero_timestep
            else modality_ids.new_zeros(())
        )
        counts_t = torch.bincount(remapped.clamp(0, 2), minlength=3)
        meta = torch.cat(
            [modality_ids.min().view(1), modality_ids.max().view(1), bad_ts.view(1), counts_t]
        ).tolist()
        if meta[0] < MODALITY_VIDEO or meta[1] > MODALITY_TIME:
            raise ValueError(f"modality_ids must be in [0, 3], got range [{meta[0]}, {meta[1]}]")
        if check_text_zero_timestep and meta[2] != 0:
            raise ValueError("text modality rows must carry timestep 0.0")
        counts = meta[3:6]
        specs = (
            (MODALITY_VIDEO, video_c, video_w, video_b),
            (MODALITY_AUDIO, audio_c, audio_w, audio_b),
            (MODALITY_TEXT, text_c, text_w, text_b),
        )
        active = [(mid, c_in, w, b, counts[mid]) for mid, c_in, w, b in specs if counts[mid] > 0]
        if len(active) == 1:
            _, c_in, w, b, _ = active[0]
            out = _Fp32LinearFn.apply(x[:, :c_in], w, b)
        else:
            order = torch.argsort(remapped, stable=True)
            x_sorted = x.index_select(0, order)
            chunks: list[torch.Tensor] = []
            off = 0
            for _, c_in, w, b, cnt in active:
                chunks.append(_Fp32LinearFn.apply(x_sorted[off : off + cnt, :c_in], w, b))
                off += cnt
            out_sorted = torch.cat(chunks, dim=0)
            out = torch.empty_like(out_sorted).index_copy(0, order, out_sorted)
    if not overwrite_time_channels:
        return out
    time_emb = (
        packed if packed is not None else sinusoidal_embedding_1d_fp32(time_channel_dim, timesteps)
    )
    return torch.cat([time_emb, out[:, time_channel_dim:]], dim=-1)


def magi2_post_adapter(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    video_norm_w: torch.Tensor | None,
    video_out_w: torch.Tensor,
    audio_norm_w: torch.Tensor | None,
    audio_out_w: torch.Tensor,
    *,
    eps: float = RMSNORM_EPS,
) -> torch.Tensor:
    """Pass two None norm weights for 482B, or two weight tensors for Preview."""
    t_len, _, video_c, audio_c = validate_post_adapter_inputs(
        x,
        modality_ids,
        video_norm_w,
        video_out_w,
        audio_norm_w,
        audio_out_w,
        eps=eps,
        check_values=False,
    )
    if not x.is_cuda:
        raise ValueError("magi2_post_adapter requires CUDA tensors")

    out_dim = max(video_c, audio_c)
    if t_len == 0:
        return torch.zeros((0, out_dim), device=x.device, dtype=torch.float32)
    meta = torch.cat(
        [
            modality_ids.min().view(1),
            modality_ids.max().view(1),
            torch.bincount(modality_ids.clamp(0, 3), minlength=4),
        ]
    ).tolist()
    if meta[0] < MODALITY_VIDEO or meta[1] > MODALITY_TIME:
        raise ValueError(f"modality_ids must be in [0, 3], got range [{meta[0]}, {meta[1]}]")
    v_cnt = meta[2 + MODALITY_VIDEO]
    a_cnt = meta[2 + MODALITY_AUDIO]
    if v_cnt == t_len:
        v_norm = _Fp32RMSNormBias1Fn.apply(x, video_norm_w, float(eps))
        v_proj = _Fp32LinearFn.apply(v_norm, video_out_w, None)
        if video_c < out_dim:
            v_proj = torch.nn.functional.pad(v_proj, (0, out_dim - video_c))
        return v_proj
    if a_cnt == t_len:
        a_norm = _Fp32RMSNormBias1Fn.apply(x, audio_norm_w, float(eps))
        a_proj = _Fp32LinearFn.apply(a_norm, audio_out_w, None)
        if audio_c < out_dim:
            a_proj = torch.nn.functional.pad(a_proj, (0, out_dim - audio_c))
        return a_proj

    out = torch.zeros((t_len, out_dim), device=x.device, dtype=torch.float32)
    if v_cnt > 0 or a_cnt > 0:
        order = torch.argsort(modality_ids, stable=True)
        v_idx = order[:v_cnt]
        a_idx = order[v_cnt : v_cnt + a_cnt]
        if v_cnt > 0:
            v_norm = _Fp32RMSNormBias1Fn.apply(x.index_select(0, v_idx), video_norm_w, float(eps))
            v_proj = _Fp32LinearFn.apply(v_norm, video_out_w, None)
            if video_c < out_dim:
                v_proj = torch.nn.functional.pad(v_proj, (0, out_dim - video_c))
            out = out.index_copy(0, v_idx, v_proj)
        if a_cnt > 0:
            a_norm = _Fp32RMSNormBias1Fn.apply(x.index_select(0, a_idx), audio_norm_w, float(eps))
            a_proj = _Fp32LinearFn.apply(a_norm, audio_out_w, None)
            if audio_c < out_dim:
                a_proj = torch.nn.functional.pad(a_proj, (0, out_dim - audio_c))
            out = out.index_copy(0, a_idx, a_proj)
    return out


__all__ = ["CONTRACT", "magi2_post_adapter", "magi2_pre_adapter"]
