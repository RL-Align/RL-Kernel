# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict BAGEL input embedding and output projection on CUDA (SM80+ / Hopper)."""

from collections.abc import Sequence

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

from rl_engine.backends.cuda.gemm import bagel_strict_gemm as gemm
from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.bagel_latent_embed_io import (
    FREQ_DIM,
    HIDDEN_SIZE,
    PATCH_DIM,
    GridShape,
    _timestep_features,
    build_bagel_position_ids,
    position_table_side,
    validate_linear_params,
    validate_matrix_rows,
    validate_position_ids,
    validate_timesteps,
)

bagel_latent_backend = gemm.bagel_gemm_backend
bagel_latent_backend_id = gemm.bagel_gemm_backend_id

_TRITON_ACT_BLOCK = 1024

if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["n_elements"])
    def _silu_fwd_triton_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
        # Match csrc/cuda/activation/activation.cu::silu_forward_kernel.
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.div_rn(1.0, 1.0 + libdevice.exp(-x))
        y = x * s
        tl.store(y_ptr + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit(do_not_specialize=["n_elements"])
    def _silu_bwd_triton_kernel(dy_ptr, x_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
        # Match csrc/cuda/activation/activation.cu::silu_backward_kernel multiplication order.
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.div_rn(1.0, 1.0 + libdevice.exp(-x))
        silu_grad = s * tl.fma(x, 1.0 - s, 1.0)
        dx = dy * silu_grad
        tl.store(dx_ptr + offs, dx.to(tl.bfloat16), mask=mask)


def _triton_silu_fwd(x: Tensor) -> Tensor:
    x_c = x.contiguous()
    y = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return y
    _silu_fwd_triton_kernel[(triton.cdiv(n, _TRITON_ACT_BLOCK),)](
        x_c, y, n, BLOCK=_TRITON_ACT_BLOCK
    )
    return y


def _triton_silu_bwd(dy: Tensor, x: Tensor) -> Tensor:
    dy_c = dy.contiguous()
    x_c = x.contiguous()
    dx = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return dx
    _silu_bwd_triton_kernel[(triton.cdiv(n, _TRITON_ACT_BLOCK),)](
        dy_c, x_c, dx, n, BLOCK=_TRITON_ACT_BLOCK
    )
    return dx


def _require_cuda_bf16(x: Tensor) -> None:
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError("BAGEL latent embedding requires NVIDIA CUDA tensors")
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        raise ValueError("BAGEL latent embedding requires an NVIDIA CUDA SM80+ GPU")


def _validate_rows(x: Tensor, width: int, name: str) -> None:
    validate_matrix_rows(x, width, name)


def _validate_linear(
    weight: Tensor,
    bias: Tensor,
    in_features: int,
    out_features: int,
    device: torch.device,
    name: str,
) -> None:
    validate_linear_params(weight, bias, in_features, out_features, device, name)


def _configure_strict_gemm(backend: str) -> None:
    if backend == "triton" and not _TRITON_AVAILABLE:
        raise RuntimeError("BAGEL latent embedding requires triton with CUDA libdevice")
    gemm.configure_strict_backend(backend, required_symbols=("reduce_rows_fp32_left_fold",))


class _LinearWithBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        x, weight = x.contiguous(), weight.contiguous()
        ctx.save_for_backward(x, weight)
        with torch.cuda.device(x.device), torch.autocast(device_type="cuda", enabled=False):
            ctx.backend = bagel_latent_backend(x.device)
            _configure_strict_gemm(ctx.backend)
            mm = gemm.linear(x, weight, ctx.backend)
            return (mm.float() + bias.float()).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        x, weight = ctx.saved_tensors
        dy = grad_output.contiguous()
        dx = dw = db = None
        with torch.cuda.device(x.device), torch.autocast(device_type="cuda", enabled=False):
            if bagel_latent_backend(x.device) != ctx.backend:
                raise RuntimeError("BAGEL latent embedding GEMM backend changed between passes")
            _configure_strict_gemm(ctx.backend)
            if ctx.needs_input_grad[0]:
                dx = gemm.input_gradient(dy, weight, ctx.backend)
            if ctx.needs_input_grad[1]:
                dw = gemm.weight_gradient(x, dy, ctx.backend)
            if ctx.needs_input_grad[2]:
                db = gemm.bias_gradient(dy, ctx.backend)
        return dx, dw, db


class _TimestepSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        with torch.cuda.device(x.device):
            ctx.backend = bagel_latent_backend(x.device)
            if ctx.backend == "triton":
                return _triton_silu_fwd(x)
            return _C.silu_forward(x)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        with torch.cuda.device(x.device):
            if ctx.backend == "triton":
                return _triton_silu_bwd(grad_output, x)
            return _C.silu_backward(grad_output.contiguous(), x)


def _validate_time_mlp(
    timesteps: Tensor,
    fc1_weight: Tensor,
    fc1_bias: Tensor,
    fc2_weight: Tensor,
    fc2_bias: Tensor,
) -> None:
    _validate_linear(fc1_weight, fc1_bias, FREQ_DIM, HIDDEN_SIZE, timesteps.device, "fc1")
    _validate_linear(fc2_weight, fc2_bias, HIDDEN_SIZE, HIDDEN_SIZE, timesteps.device, "fc2")


def _time_mlp(
    timesteps: Tensor,
    fc1_weight: Tensor,
    fc1_bias: Tensor,
    fc2_weight: Tensor,
    fc2_bias: Tensor,
) -> Tensor:
    features = _timestep_features(timesteps, FREQ_DIM).to(torch.bfloat16)
    h1 = _LinearWithBias.apply(features, fc1_weight, fc1_bias)
    return _LinearWithBias.apply(_TimestepSiLU.apply(h1), fc2_weight, fc2_bias)


def bagel_timestep_embed(
    timesteps: Tensor,
    fc1_weight: Tensor,
    fc1_bias: Tensor,
    fc2_weight: Tensor,
    fc2_bias: Tensor,
) -> Tensor:
    """Embed one unscaled FP32 timestep per row with the BAGEL SiLU MLP."""
    validate_timesteps(timesteps)
    if timesteps.numel() == 0:
        raise ValueError("timesteps must contain at least one value")
    _validate_time_mlp(timesteps, fc1_weight, fc1_bias, fc2_weight, fc2_bias)
    _require_cuda_bf16(timesteps)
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
    _require_cuda_bf16(packed_latent)

    proj = _LinearWithBias.apply(packed_latent, vae2llm_weight, vae2llm_bias)
    t_emb = _time_mlp(timesteps, fc1_weight, fc1_bias, fc2_weight, fc2_bias)
    p_emb = pos_embed_table.detach().index_select(0, expected_ids)
    return ((proj.float() + t_emb.float()) + p_emb.float()).to(packed_latent.dtype)


def project_latent_out(hidden: Tensor, llm2vae_weight: Tensor, llm2vae_bias: Tensor) -> Tensor:
    _validate_rows(hidden, HIDDEN_SIZE, "hidden")
    _validate_linear(llm2vae_weight, llm2vae_bias, HIDDEN_SIZE, PATCH_DIM, hidden.device, "llm2vae")
    _require_cuda_bf16(hidden)
    return _LinearWithBias.apply(hidden, llm2vae_weight, llm2vae_bias)


class BagelLatentEmbedIOCudaOp:
    """Registry entry for the strict input embedding."""

    __call__ = staticmethod(bagel_latent_embed_in)


class BagelLatentEmbedIOSm90Op:
    """Hopper (SM90)-only validation entry point that rejects non-SM90/Triton execution."""

    def __call__(self, packed_latent: Tensor, *args, **kwargs) -> Tensor:
        if not packed_latent.is_cuda or torch.version.hip is not None:
            raise ValueError("cuda-sm90 candidate requires NVIDIA CUDA tensors")
        if torch.cuda.get_device_capability(packed_latent.device)[0] != 9:
            raise RuntimeError("cuda-sm90 candidate requires an NVIDIA Hopper (SM90) GPU")
        if bagel_latent_backend(packed_latent.device) == "triton":
            raise RuntimeError(
                "cuda-sm90 candidate refuses the Triton backend; "
                "use --candidate cuda or select an SM90 GEMM backend"
            )
        return bagel_latent_embed_in(packed_latent, *args, **kwargs)
