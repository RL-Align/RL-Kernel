# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Qwen4-35B-A3B QSA NVFP4 (E2M1 + per-16 E4M3FN scale) KV quantization.

Thin fail-closed wrapper around ``csrc/cuda/quant/nvfp4_kv_quant.cu``, which is
bit-for-bit identical to the PyTorch golden
``rl_engine.kernels.ops.pytorch.quant.nvfp4_kv_quant`` and vLLM PR #71659's
NVFP4 KV cache writer across SM80+ NVIDIA GPUs.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor
from torch.version import hip as torch_hip

from rl_engine.kernels.ops.pytorch.quant.nvfp4_kv_quant import (
    dtype_to_code,
    validate_kv_input,
    validate_packed_and_scales,
    validate_ste_mode,
)

_SYMBOLS = (
    "nvfp4_kv_quantize_forward",
    "nvfp4_kv_dequantize_forward",
    "nvfp4_kv_roundtrip_forward",
    "nvfp4_kv_ste_clamped_backward",
)


_CACHED_EXT = None


def _extension():
    global _CACHED_EXT
    if _CACHED_EXT is not None:
        return _CACHED_EXT
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("nvfp4_kv_quant CUDA backend requires NVIDIA CUDA.")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the CUDA extension first.") from exc
    missing = [name for name in _SYMBOLS if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(f"rl_engine._C lacks {missing}; rebuild the CUDA extension.")
    _CACHED_EXT = ext
    return ext


def _prepare_cuda_input(x: Tensor, name: str = "x", *, validate: bool = True) -> Tensor:
    if validate:
        validate_kv_input(x, name=name)
    if not x.is_cuda:
        raise RuntimeError(f"{name} must be a CUDA tensor.")
    x = x.contiguous()
    if x.numel() > 0 and x.data_ptr() % 16 != 0:
        x = x.clone()
    return x


def nvfp4_kv_quantize_cuda(x: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize CUDA ``x [..., D]`` to packed NVFP4 and per-16 E4M3FN scales."""
    x_c = _prepare_cuda_input(x)
    packed, scales = _extension().nvfp4_kv_quantize_forward(x_c)
    return packed, scales


def nvfp4_kv_dequantize_cuda(
    packed: Tensor,
    scales: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize CUDA packed NVFP4 ``[..., D // 2]`` + E4M3FN scales ``[..., D // 16]``."""
    scales_fp8 = validate_packed_and_scales(packed, scales)
    if not packed.is_cuda:
        raise RuntimeError("packed and scales must be CUDA tensors.")
    out_code = dtype_to_code(out_dtype)
    packed_c = packed.contiguous()
    if packed_c.numel() > 0 and packed_c.data_ptr() % 4 != 0:
        packed_c = packed_c.clone()
    scales_c = scales_fp8.contiguous()
    return _extension().nvfp4_kv_dequantize_forward(packed_c, scales_c, out_code)


class _Nvfp4KvRoundtripCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        out_dtype_code: int,
        ste_mode: str,
    ) -> Tensor:
        x_c = _prepare_cuda_input(x, validate=False)
        need_scales = ste_mode == "clamped" and bool(ctx.needs_input_grad[0])
        y, scales = _extension().nvfp4_kv_roundtrip_forward(x_c, out_dtype_code, need_scales)
        ctx.ste_mode = ste_mode
        ctx.x_dtype = x.dtype
        if need_scales:
            ctx.save_for_backward(x_c, scales)
        return y

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if ctx.ste_mode == "identity":
            grad_x = grad_out if grad_out.dtype == ctx.x_dtype else grad_out.to(ctx.x_dtype)
            return grad_x, None, None
        x_c, scales = ctx.saved_tensors
        grad_c = _prepare_cuda_input(grad_out, name="grad_out")
        grad_x = _extension().nvfp4_kv_ste_clamped_backward(grad_c, x_c, scales)
        return grad_x, None, None


def nvfp4_kv_roundtrip_cuda(
    x: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    ste_mode: str = "identity",
) -> Tensor:
    """Fused single-pass CUDA NVFP4 KV fake-quant round-trip with explicit STE backward."""
    validate_kv_input(x)
    if not x.is_cuda:
        raise RuntimeError("x must be a CUDA tensor.")
    validate_ste_mode(ste_mode)
    target_dtype = x.dtype if out_dtype is None else out_dtype
    out_code = dtype_to_code(target_dtype)
    ext = _extension()
    if not (torch.is_grad_enabled() and x.requires_grad):
        x_c = _prepare_cuda_input(x, validate=False)
        return ext.nvfp4_kv_roundtrip_forward(x_c, out_code, False)[0]
    return _Nvfp4KvRoundtripCudaFn.apply(x, out_code, ste_mode)


class Nvfp4KvQuantCudaOp:
    """Fail-closed CUDA backend for Qwen4 QSA NVFP4 KV quantization and round-trip."""

    def __init__(self) -> None:
        _extension()

    def __call__(
        self,
        x: Tensor,
        *,
        out_dtype: torch.dtype | None = None,
        ste_mode: str = "identity",
    ) -> Tensor:
        return self.roundtrip(x, out_dtype=out_dtype, ste_mode=ste_mode)

    def quantize(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return nvfp4_kv_quantize_cuda(x)

    def dequantize(
        self,
        packed: Tensor,
        scales: Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> Tensor:
        return nvfp4_kv_dequantize_cuda(packed, scales, out_dtype=out_dtype)

    def roundtrip(
        self,
        x: Tensor,
        *,
        out_dtype: torch.dtype | None = None,
        ste_mode: str = "identity",
    ) -> Tensor:
        return nvfp4_kv_roundtrip_cuda(x, out_dtype=out_dtype, ste_mode=ste_mode)


__all__ = [
    "Nvfp4KvQuantCudaOp",
    "nvfp4_kv_dequantize_cuda",
    "nvfp4_kv_quantize_cuda",
    "nvfp4_kv_roundtrip_cuda",
]
