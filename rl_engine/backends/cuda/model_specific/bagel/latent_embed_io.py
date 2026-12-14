# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict BAGEL input embedding and output projection on CUDA (SM80+ / Hopper)."""

import os
from collections.abc import Sequence
from threading import Lock

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

from rl_engine.backends.cuda.gemm.det_gemm import (
    DetGemmOp,
    det_gemm_backend,
    det_gemm_backend_id,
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
    validate_linear_params,
    validate_matrix_rows,
    validate_position_ids,
    validate_timesteps,
)

_SPLIT_K_LOCK = Lock()
_BAGEL_BACKEND_ENV = "RL_KERNEL_BAGEL_GEMM_BACKEND"
_SHARED_BACKEND_ENV = "RL_KERNEL_DET_GEMM_BACKEND"
_TRITON_BACKEND = "triton"
_TRITON_BACKEND_ID = "rlkernel.det_gemm.triton_nosplitk_cuda.v1"
_TRITON_BLOCK_M = 64
_TRITON_BLOCK_N = 64
_TRITON_BLOCK_K = 32
_TRITON_REDUCE_BLOCK = 256
_TRITON_ACT_BLOCK = 1024

if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M", "N", "K"])
    def _det_gemm_bf16_triton_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Pinned fixed-tile no-split-K GEMM with FP32 accumulation (SM80+).
        # 1D tile grid with 64-bit decoding avoids CUDA's 65,535 grid.y ceiling.
        m_i64 = M.to(tl.int64)
        n_i64 = N.to(tl.int64)
        k_i64 = K.to(tl.int64)
        tiles_n = tl.cdiv(n_i64, BLOCK_N)
        pid = tl.program_id(0).to(tl.int64)
        pid_m = pid // tiles_n
        pid_n = pid - pid_m * tiles_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a_k_step = tl.full((), BLOCK_K, tl.int64) * stride_ak
        b_k_step = tl.full((), BLOCK_K, tl.int64) * stride_bk
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(k_i64, BLOCK_K)):
            k_rem = k_i64 - k.to(tl.int64) * BLOCK_K
            a = tl.load(
                a_ptrs, mask=(offs_m[:, None] < m_i64) & (offs_k[None, :] < k_rem), other=0.0
            )
            b = tl.load(
                b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < n_i64), other=0.0
            )
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
            a_ptrs += a_k_step
            b_ptrs += b_k_step
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        mask = (offs_m[:, None] < m_i64) & (offs_n[None, :] < n_i64)
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask)

    @triton.jit(do_not_specialize=["rows", "cols"])
    def _reduce_rows_fp32_left_fold_triton_kernel(
        x_ptr,
        out_ptr,
        rows,
        cols,
        stride_row,
        stride_col,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_c = pid * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = offs_c < cols
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for r in range(0, rows):
            row_offset = r.to(tl.int64) * stride_row
            val = tl.load(x_ptr + row_offset + offs_c * stride_col, mask=mask, other=0.0).to(
                tl.float32
            )
            acc = acc + val
        tl.store(out_ptr + offs_c, acc, mask=mask)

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


def _triton_bf16_mm(a: Tensor, b: Tensor) -> Tensor:
    m_size, k_size = a.shape
    n_size = b.shape[1]
    out = a.new_empty((m_size, n_size))
    if m_size == 0 or n_size == 0:
        return out
    if k_size == 0:
        out.zero_()
        return out
    grid = (triton.cdiv(m_size, _TRITON_BLOCK_M) * triton.cdiv(n_size, _TRITON_BLOCK_N),)
    _det_gemm_bf16_triton_kernel[grid](
        a,
        b,
        out,
        m_size,
        n_size,
        k_size,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=_TRITON_BLOCK_M,
        BLOCK_N=_TRITON_BLOCK_N,
        BLOCK_K=_TRITON_BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return out


def _triton_reduce_rows_fp32_left_fold(x: Tensor) -> Tensor:
    rows, cols = x.shape
    out = torch.empty((cols,), device=x.device, dtype=torch.float32)
    if cols == 0:
        return out
    if rows == 0:
        out.zero_()
        return out
    grid = (triton.cdiv(cols, _TRITON_REDUCE_BLOCK),)
    _reduce_rows_fp32_left_fold_triton_kernel[grid](
        x,
        out,
        rows,
        cols,
        x.stride(0),
        x.stride(1),
        BLOCK_C=_TRITON_REDUCE_BLOCK,
    )
    return out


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


def bagel_latent_backend(device: torch.device | None = None) -> str:
    """Resolve the active strict GEMM backend for CUDA SM80+ without silent fallback."""
    aliases = {"cuda": "sm90", "cublaslt": "cublaslt_nosplitk"}
    shared_raw = os.getenv(_SHARED_BACKEND_ENV, "auto").strip().lower()
    bagel_raw = os.getenv(_BAGEL_BACKEND_ENV, "").strip().lower() or "auto"
    shared = aliases.get(shared_raw, shared_raw)
    bagel = aliases.get(bagel_raw, bagel_raw)
    if shared not in {"auto", "sm90", "cublaslt_nosplitk"}:
        raise RuntimeError(
            f"{_SHARED_BACKEND_ENV} must be 'auto', 'sm90', or 'cublaslt_nosplitk', "
            f"got {shared!r}; unset it and set {_BAGEL_BACKEND_ENV}=triton for Triton"
        )
    if bagel not in {"auto", "sm90", "cublaslt_nosplitk", _TRITON_BACKEND}:
        raise RuntimeError(
            f"{_BAGEL_BACKEND_ENV} must be 'auto', 'sm90', "
            f"'cublaslt_nosplitk', or '{_TRITON_BACKEND}', got {bagel!r}"
        )
    if shared != "auto" and bagel not in {"auto", shared}:
        raise RuntimeError(
            f"{_BAGEL_BACKEND_ENV}={bagel!r} conflicts with {_SHARED_BACKEND_ENV}={shared!r}"
        )
    requested = shared if bagel == "auto" else bagel
    if requested == _TRITON_BACKEND:
        return _TRITON_BACKEND
    cc_major = torch.cuda.get_device_capability(device)[0]
    if cc_major != 9:
        if requested == "auto":
            return _TRITON_BACKEND
        raise RuntimeError(f"BAGEL latent embedding backend {requested!r} requires SM90")
    if shared != "auto":
        return shared
    # The shared auto resolver inspects the current device.
    with torch.cuda.device(device):
        shared_backend = det_gemm_backend()
    if requested != "auto" and shared_backend != requested:
        raise RuntimeError(
            f"{_BAGEL_BACKEND_ENV}={requested!r} conflicts with shared det_gemm backend "
            f"{shared_backend!r}; set {_SHARED_BACKEND_ENV}={requested!r} to pin a Hopper profile"
        )
    return shared_backend


def bagel_latent_backend_id(device: torch.device | None = None) -> str:
    """Return the versioned identifier of the active strict GEMM backend."""
    backend = bagel_latent_backend(device)
    if backend == _TRITON_BACKEND:
        return _TRITON_BACKEND_ID
    with torch.cuda.device(device):
        return det_gemm_backend_id()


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


def _configure_strict_gemm(backend: str, device: torch.device) -> None:
    if backend == _TRITON_BACKEND:
        if not _TRITON_AVAILABLE:
            raise RuntimeError("BAGEL latent embedding triton backend requires triton")
        return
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


def _linear(x: Tensor, weight: Tensor, backend: str) -> Tensor:
    if backend == _TRITON_BACKEND:
        return _triton_bf16_mm(x, weight.t())
    return det_gemm_linear(x, weight)


def _input_gradient(dy: Tensor, weight: Tensor, backend: str) -> Tensor:
    if backend == _TRITON_BACKEND:
        return _triton_bf16_mm(dy, weight)
    return det_gemm_linear_input_gradient(dy, weight)


def _weight_gradient(x: Tensor, dy: Tensor, backend: str) -> Tensor:
    if backend == _TRITON_BACKEND:
        return _triton_bf16_mm(dy.t(), x)
    return det_gemm_linear_weight_gradient(x, dy)


class _LinearWithBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        x, weight = x.contiguous(), weight.contiguous()
        ctx.save_for_backward(x, weight)
        with torch.cuda.device(x.device), torch.autocast(device_type="cuda", enabled=False):
            ctx.backend = bagel_latent_backend(x.device)
            _configure_strict_gemm(ctx.backend, x.device)
            mm = _linear(x, weight, ctx.backend)
            return (mm.float() + bias.float()).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        x, weight = ctx.saved_tensors
        dy = grad_output.contiguous()
        dx = dw = db = None
        with torch.cuda.device(x.device), torch.autocast(device_type="cuda", enabled=False):
            if bagel_latent_backend(x.device) != ctx.backend:
                raise RuntimeError("BAGEL latent embedding GEMM backend changed between passes")
            _configure_strict_gemm(ctx.backend, x.device)
            if ctx.needs_input_grad[0]:
                dx = _input_gradient(dy, weight, ctx.backend)
            if ctx.needs_input_grad[1]:
                dw = _weight_gradient(x, dy, ctx.backend)
            if ctx.needs_input_grad[2]:
                if ctx.backend == _TRITON_BACKEND:
                    db = _triton_reduce_rows_fp32_left_fold(dy).to(dy.dtype)
                else:
                    db = _C.reduce_rows_fp32_left_fold(dy.float()).to(dy.dtype)
        return dx, dw, db


class _TimestepSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        with torch.cuda.device(x.device):
            ctx.backend = bagel_latent_backend(x.device)
            if ctx.backend == _TRITON_BACKEND:
                return _triton_silu_fwd(x)
            return _C.silu_forward(x)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        with torch.cuda.device(x.device):
            if ctx.backend == _TRITON_BACKEND:
                return _triton_silu_bwd(grad_output, x)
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
        if bagel_latent_backend(packed_latent.device) == _TRITON_BACKEND:
            raise RuntimeError(
                "cuda-sm90 candidate refuses the Triton backend; "
                "use --candidate cuda or select an SM90 GEMM backend"
            )
        return bagel_latent_embed_in(packed_latent, *args, **kwargs)
