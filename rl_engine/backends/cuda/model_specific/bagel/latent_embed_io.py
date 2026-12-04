# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict BAGEL input embedding and output projection on CUDA/Hopper."""

from collections.abc import Sequence
from threading import Lock

import torch
from torch import Tensor

from rl_engine.backends.cuda.gemm.det_gemm import (
    DetGemmOp,
    det_gemm_backend,
    det_gemm_linear,
    det_gemm_linear_input_gradient,
    det_gemm_linear_weight_gradient,
)
from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.bagel_latent_embed_io import (
    FREQ_DIM,
    HIDDEN_SIZE,
    PATCH_DIM,
    GridShape,
    _timestep_features,
    build_bagel_position_ids,
    position_table_side,
    validate_position_ids,
    validate_timesteps,
)

_SPLIT_K_LOCK = Lock()


def _require_hopper(x: Tensor) -> None:
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError("BAGEL latent embedding requires NVIDIA CUDA tensors")
    if torch.cuda.get_device_capability(x.device)[0] != 9:
        raise ValueError("BAGEL latent embedding requires a Hopper (SM90) GPU")


def _validate_bf16(x: Tensor, shape: tuple[int, ...], device: torch.device, name: str) -> None:
    if x.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(x.shape)}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"{name} must have dtype torch.bfloat16")
    if x.device != device:
        raise ValueError(f"{name} must be on {device}")


def _validate_rows(x: Tensor, width: int, name: str) -> None:
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"{name} must be a nonempty [T, {width}] matrix")
    _validate_bf16(x, (x.shape[0], width), x.device, name)


def _validate_linear(
    weight: Tensor,
    bias: Tensor,
    in_features: int,
    out_features: int,
    device: torch.device,
    name: str,
) -> None:
    _validate_bf16(weight, (out_features, in_features), device, f"{name}_weight")
    _validate_bf16(bias, (out_features,), device, f"{name}_bias")


def _configure_strict_gemm(backend: str, device: torch.device) -> None:
    if backend == "cublaslt_nosplitk":
        # Finish det_gemm's lazy initialization before overriding its Split-K defaults.
        with _SPLIT_K_LOCK, torch.cuda.device(device):
            DetGemmOp()
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
            if (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
                is not False
            ):
                raise RuntimeError("strict cublaslt_nosplitk requires BF16 Split-K disabled")


class _LinearWithBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        x, weight = x.contiguous(), weight.contiguous()
        ctx.save_for_backward(x, weight)
        with torch.cuda.device(x.device), torch.autocast(device_type="cuda", enabled=False):
            ctx.backend = det_gemm_backend()
            _configure_strict_gemm(ctx.backend, x.device)
            mm = det_gemm_linear(x, weight)
            return (mm.float() + bias.float()).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        x, weight = ctx.saved_tensors
        dy = grad_output.contiguous()
        dx = dw = db = None
        with torch.cuda.device(x.device), torch.autocast(device_type="cuda", enabled=False):
            if det_gemm_backend() != ctx.backend:
                raise RuntimeError("BAGEL latent embedding GEMM backend changed between passes")
            _configure_strict_gemm(ctx.backend, x.device)
            if ctx.needs_input_grad[0]:
                dx = det_gemm_linear_input_gradient(dy, weight)
            if ctx.needs_input_grad[1]:
                dw = det_gemm_linear_weight_gradient(x, dy)
            if ctx.needs_input_grad[2]:
                db = _C.reduce_rows_fp32_left_fold(dy.float()).to(dy.dtype)
        return dx, dw, db


class _TimestepSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        with torch.cuda.device(x.device):
            return _C.silu_forward(x)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        with torch.cuda.device(x.device):
            return _C.silu_backward(grad_output.contiguous(), x)


def _validate_time_mlp(
    timesteps: Tensor, fc1_weight: Tensor, fc1_bias: Tensor, fc2_weight: Tensor, fc2_bias: Tensor
) -> None:
    _validate_linear(fc1_weight, fc1_bias, FREQ_DIM, HIDDEN_SIZE, timesteps.device, "fc1")
    _validate_linear(fc2_weight, fc2_bias, HIDDEN_SIZE, HIDDEN_SIZE, timesteps.device, "fc2")


def _time_mlp(
    timesteps: Tensor, fc1_weight: Tensor, fc1_bias: Tensor, fc2_weight: Tensor, fc2_bias: Tensor
) -> Tensor:
    features = _timestep_features(timesteps, FREQ_DIM).to(torch.bfloat16)
    h1 = _LinearWithBias.apply(features, fc1_weight, fc1_bias)
    return _LinearWithBias.apply(_TimestepSiLU.apply(h1), fc2_weight, fc2_bias)


def bagel_timestep_embed(
    timesteps: Tensor, fc1_weight: Tensor, fc1_bias: Tensor, fc2_weight: Tensor, fc2_bias: Tensor
) -> Tensor:
    """Embed one unscaled FP32 timestep per row with the BAGEL SiLU MLP."""
    validate_timesteps(timesteps)
    if timesteps.numel() == 0:
        raise ValueError("timesteps must contain at least one value")
    _validate_time_mlp(timesteps, fc1_weight, fc1_bias, fc2_weight, fc2_bias)
    _require_hopper(timesteps)
    return _time_mlp(timesteps, fc1_weight, fc1_bias, fc2_weight, fc2_bias)


def bagel_latent_embed_in(
    packed_latent: Tensor,
    timesteps: Tensor,
    vae2llm_weight: Tensor,
    vae2llm_bias: Tensor,
    fc1_weight: Tensor,
    fc1_bias: Tensor,
    fc2_weight: Tensor,
    fc2_bias: Tensor,
    pos_embed_table: Tensor,
    *,
    grid_shapes: Sequence[GridShape],
    position_ids: Tensor | None = None,
    max_latent_size: int | None = None,
) -> Tensor:
    """Project packed latents and add timestep and frozen positions in FP32."""
    device = packed_latent.device
    _validate_rows(packed_latent, PATCH_DIM, "packed_latent")
    token_count = packed_latent.shape[0]
    validate_timesteps(timesteps, token_count)
    side = position_table_side(pos_embed_table, max_latent_size)
    if pos_embed_table.shape[1] != HIDDEN_SIZE:
        raise ValueError(f"pos_embed_table must have {HIDDEN_SIZE} columns")
    if pos_embed_table.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("pos_embed_table must have dtype torch.bfloat16 or torch.float32")
    if pos_embed_table.device != device or timesteps.device != device:
        raise ValueError("packed_latent, timesteps and pos_embed_table must share a device")
    expected_ids = build_bagel_position_ids(grid_shapes, side, device=device)
    if expected_ids.numel() != token_count:
        raise ValueError("grid_shapes must describe every packed latent token")
    if position_ids is not None:
        ids = validate_position_ids(position_ids, pos_embed_table)
        if not torch.equal(ids, expected_ids):
            raise ValueError("position_ids disagree with grid_shapes and position table stride")
    _validate_linear(vae2llm_weight, vae2llm_bias, PATCH_DIM, HIDDEN_SIZE, device, "vae2llm")
    _validate_time_mlp(timesteps, fc1_weight, fc1_bias, fc2_weight, fc2_bias)
    _require_hopper(packed_latent)

    proj = _LinearWithBias.apply(packed_latent, vae2llm_weight, vae2llm_bias)
    t_emb = _time_mlp(timesteps, fc1_weight, fc1_bias, fc2_weight, fc2_bias)
    p_emb = pos_embed_table.detach().index_select(0, expected_ids)
    return ((proj.float() + t_emb.float()) + p_emb.float()).to(packed_latent.dtype)


def project_latent_out(hidden: Tensor, llm2vae_weight: Tensor, llm2vae_bias: Tensor) -> Tensor:
    _validate_rows(hidden, HIDDEN_SIZE, "hidden")
    _validate_linear(llm2vae_weight, llm2vae_bias, HIDDEN_SIZE, PATCH_DIM, hidden.device, "llm2vae")
    _require_hopper(hidden)
    return _LinearWithBias.apply(hidden, llm2vae_weight, llm2vae_bias)


class BagelLatentEmbedIOCudaOp:
    """Registry entry for the strict input embedding."""

    __call__ = staticmethod(bagel_latent_embed_in)
