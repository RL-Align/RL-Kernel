# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4-35B-A3B QSA NVFP4 (E2M1 + per-16 E4M3FN scale) KV cache quantization.

Golden reference aligned bit-for-bit with vLLM PR #71659 at commit
``90d317c06a31765c1ab8326ac1afe60533be01a4``
(``vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py::_store_qat_row``) and its
paged KV cache reader. For every group of 16 consecutive values along the last
dimension (e.g. Qwen4 post-QK-norm+RoPE K/V with ``head_dim=256``, 16 groups):

    abs_x       = |x_fp32|
    amax        = max(where(abs_x == abs_x, abs_x, +inf))   # NaN -> +inf
    scale_fp8   = clamp(amax * (1 / 6), 2^-9, 448).to(float8_e4m3fn)
    scale_byte  = where(amax < +inf, scale_fp8.view(uint8), 0x7F)
    s           = scale_fp8.float()
    code        = round_to_nearest_even_e2m1(abs_x, s)      # scaled midpoints
    nibble      = (signbit(x_fp32) << 3) | code             # preserves -0.0
    packed_byte = lo_nibble | (hi_nibble << 4)

Because quantization is local to each 16-element group, forward and backward are
strictly batch-invariant by construction.

``nvfp4_kv_roundtrip`` performs fake-quantization (quantize + dequantize) with
an explicit straight-through estimator (STE) backward contract:
- ``ste_mode="identity"`` (default): ``dX = dY`` (cast to ``x.dtype``), zero
  saved tensors.
- ``ste_mode="clamped"``: ``dX = where(|x_fp32| <= 6 * s, dY, 0)``, zeroing
  gradients outside the representable range (and on non-finite groups).
"""

from __future__ import annotations

import torch
from torch import Tensor

GROUP_SIZE = 16
QWEN4_HEAD_DIM = 256
SCALE_MIN = 2.0**-9
SCALE_MAX = 448.0
E4M3_NAN_BYTE = 0x7F
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
VLLM_NVFP4_PACKED_BYTES_PER_GROUP = GROUP_SIZE // 2
VLLM_NVFP4_SCALE_BYTES_PER_GROUP = 1
VLLM_NVFP4_ROW_BYTES_PER_GROUP = (
    VLLM_NVFP4_PACKED_BYTES_PER_GROUP + VLLM_NVFP4_SCALE_BYTES_PER_GROUP
)
VLLM_NVFP4_PR_COMMIT = "90d317c06a31765c1ab8326ac1afe60533be01a4"
# Unambiguous aliases exported by rl_engine.kernels.ops.pytorch.quant for
# downstream consumers (e.g., QW4-25 paged NVFP4 KV cache) alongside FP8 quant.
NVFP4_GROUP_SIZE = GROUP_SIZE
NVFP4_SCALE_MIN = SCALE_MIN
NVFP4_SCALE_MAX = SCALE_MAX
NVFP4_E4M3_NAN_BYTE = E4M3_NAN_BYTE
NVFP4_E2M1_GRID = E2M1_GRID
NVFP4_ROW_BYTES_PER_GROUP = VLLM_NVFP4_ROW_BYTES_PER_GROUP
INPUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
STE_MODES = ("identity", "clamped")

_DTYPE_TO_CODE = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}


def dtype_to_code(dtype: torch.dtype) -> int:
    if dtype not in _DTYPE_TO_CODE:
        raise TypeError(f"Unsupported dtype {dtype}; expected one of {INPUT_DTYPES}.")
    return _DTYPE_TO_CODE[dtype]


def validate_kv_input(x: Tensor, name: str = "x") -> None:
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if x.ndim < 1:
        raise ValueError(f"{name} must have at least 1 dimension, got shape {tuple(x.shape)}.")
    if x.shape[-1] == 0 or x.shape[-1] % GROUP_SIZE != 0:
        raise ValueError(
            f"{name} last dimension must be a positive multiple of {GROUP_SIZE}, "
            f"got {x.shape[-1]}."
        )
    if x.dtype not in INPUT_DTYPES:
        raise TypeError(f"{name} must be BF16, FP16, or FP32, got {x.dtype}.")
    if x.device.type not in {"cpu", "cuda"}:
        raise RuntimeError(f"{name} must be a CPU or CUDA tensor, got {x.device}.")


def validate_packed_and_scales(packed: Tensor, scales: Tensor) -> Tensor:
    if not isinstance(packed, Tensor) or not isinstance(scales, Tensor):
        raise TypeError("packed and scales must be torch.Tensor instances.")
    if packed.device != scales.device:
        raise RuntimeError(
            f"packed ({packed.device}) and scales ({scales.device}) must be on the same device."
        )
    if packed.device.type not in {"cpu", "cuda"}:
        raise RuntimeError(f"packed must be a CPU or CUDA tensor, got {packed.device}.")
    if packed.dtype is not torch.uint8:
        raise TypeError(f"packed must have dtype uint8, got {packed.dtype}.")
    if scales.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise TypeError(f"scales must have dtype float8_e4m3fn or uint8, got {scales.dtype}.")
    if packed.ndim < 1 or scales.ndim != packed.ndim:
        raise ValueError(
            f"packed (ndim={packed.ndim}) and scales (ndim={scales.ndim}) "
            "must have matching rank >= 1."
        )
    if packed.shape[-1] == 0 or packed.shape[-1] % (GROUP_SIZE // 2) != 0:
        raise ValueError(
            f"packed last dimension must be a positive multiple of {GROUP_SIZE // 2}, "
            f"got {packed.shape[-1]}."
        )
    if packed.shape[:-1] != scales.shape[:-1]:
        raise ValueError(
            f"packed leading dims {tuple(packed.shape[:-1])} must match "
            f"scales leading dims {tuple(scales.shape[:-1])}."
        )
    expected_groups = packed.shape[-1] // (GROUP_SIZE // 2)
    if scales.shape[-1] != expected_groups:
        raise ValueError(
            f"scales last dimension must equal packed.shape[-1] // {GROUP_SIZE // 2} "
            f"({expected_groups}), got {scales.shape[-1]}."
        )
    return scales.view(torch.float8_e4m3fn) if scales.dtype is torch.uint8 else scales


def validate_ste_mode(ste_mode: str) -> None:
    if ste_mode not in STE_MODES:
        raise ValueError(f"ste_mode must be one of {STE_MODES}, got {ste_mode!r}.")


@torch.no_grad()
def nvfp4_kv_quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize ``x [..., D]`` to packed NVFP4 and per-16 E4M3FN scales."""
    validate_kv_input(x)
    lead_shape = x.shape[:-1]
    dim = x.shape[-1]
    groups = dim // GROUP_SIZE

    x_f32 = x.float().reshape(*lead_shape, groups, GROUP_SIZE)
    abs_x = x_f32.abs()
    inf_val = torch.tensor(float("inf"), dtype=torch.float32, device=x.device)
    amax = torch.where(abs_x == abs_x, abs_x, inf_val).amax(dim=-1)

    inv_six = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=x.device)
    clamped_fp8 = (amax * inv_six).clamp(SCALE_MIN, SCALE_MAX).to(torch.float8_e4m3fn)
    nan_byte = torch.tensor(E4M3_NAN_BYTE, dtype=torch.uint8, device=x.device)
    scale_bytes = torch.where(amax < inf_val, clamped_fp8.view(torch.uint8), nan_byte)
    scales = scale_bytes.view(torch.float8_e4m3fn).contiguous()

    # Exact scaled-midpoint RNE matching vLLM _store_qat_row (zero division error).
    s = clamped_fp8.float().unsqueeze(-1)
    code = (
        (abs_x > 0.25 * s).to(torch.int32)
        + (abs_x >= 0.75 * s).to(torch.int32)
        + (abs_x > 1.25 * s).to(torch.int32)
        + (abs_x >= 1.75 * s).to(torch.int32)
        + (abs_x > 2.5 * s).to(torch.int32)
        + (abs_x >= 3.5 * s).to(torch.int32)
        + (abs_x > 5.0 * s).to(torch.int32)
    )
    sign = (x_f32.view(torch.int32) >> 31) & 1
    nibbles = (code | (sign << 3)).reshape(*lead_shape, dim // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scales


@torch.no_grad()
def nvfp4_kv_dequantize(
    packed: Tensor,
    scales: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize packed NVFP4 and per-16 E4M3FN scales back to ``[..., D]``."""
    scales_fp8 = validate_packed_and_scales(packed, scales)
    dtype_to_code(out_dtype)

    lo = (packed & 0x0F).to(torch.int64)
    hi = (packed >> 4).to(torch.int64)
    nibbles = torch.stack((lo, hi), dim=-1).flatten(-2)

    grid = torch.tensor(E2M1_GRID, dtype=torch.float32, device=packed.device)
    mag = grid[nibbles & 7]
    signed = torch.where((nibbles & 8) != 0, -mag, mag)
    s = scales_fp8.float().repeat_interleave(GROUP_SIZE, dim=-1)
    return (signed * s).to(out_dtype).contiguous()


def pack_vllm_nvfp4_row(packed: Tensor, scales: Tensor) -> Tensor:
    """Concatenate ``packed [..., D // 2]`` and ``scales [..., D // 16]`` into vLLM's row layout.

    For Qwen4 ``D = 256``, produces ``uint8 [..., 144]`` where ``[..., :128]`` holds
    packed E2M1 nibbles and ``[..., 128:144]`` holds E4M3FN scale bytes.
    """
    scales_fp8 = validate_packed_and_scales(packed, scales)
    return torch.cat((packed, scales_fp8.view(torch.uint8)), dim=-1).contiguous()


def unpack_vllm_nvfp4_row(row: Tensor) -> tuple[Tensor, Tensor]:
    """Split vLLM's ``uint8 [..., D // 2 + D // 16]`` row into ``(packed, scales)``."""
    if not isinstance(row, Tensor):
        raise TypeError("row must be a torch.Tensor.")
    if row.dtype is not torch.uint8:
        raise TypeError(f"row must have dtype uint8, got {row.dtype}.")
    if row.ndim < 1 or row.shape[-1] == 0 or row.shape[-1] % VLLM_NVFP4_ROW_BYTES_PER_GROUP != 0:
        raise ValueError(
            f"row last dimension must be a positive multiple of {VLLM_NVFP4_ROW_BYTES_PER_GROUP} "
            f"({VLLM_NVFP4_PACKED_BYTES_PER_GROUP} packed + "
            f"{VLLM_NVFP4_SCALE_BYTES_PER_GROUP} scale), got {tuple(row.shape)}."
        )
    groups = row.shape[-1] // VLLM_NVFP4_ROW_BYTES_PER_GROUP
    packed_bytes = groups * VLLM_NVFP4_PACKED_BYTES_PER_GROUP
    packed = row[..., :packed_bytes].contiguous()
    scales = row[..., packed_bytes:].contiguous().view(torch.float8_e4m3fn)
    return packed, scales


class _Nvfp4KvRoundtripGoldenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        out_dtype: torch.dtype,
        ste_mode: str,
    ) -> Tensor:
        packed, scales = nvfp4_kv_quantize(x)
        y = nvfp4_kv_dequantize(packed, scales, out_dtype=out_dtype)
        ctx.ste_mode = ste_mode
        ctx.x_dtype = x.dtype
        if ste_mode == "clamped":
            ctx.save_for_backward(x, scales)
        return y

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if ctx.ste_mode == "identity":
            grad_x = grad_out if grad_out.dtype == ctx.x_dtype else grad_out.to(ctx.x_dtype)
            return grad_x, None, None
        x, scales = ctx.saved_tensors
        bound = 6.0 * scales.float().repeat_interleave(GROUP_SIZE, dim=-1)
        mask = x.float().abs() <= bound
        grad_cast = grad_out if grad_out.dtype == ctx.x_dtype else grad_out.to(ctx.x_dtype)
        grad_x = torch.where(mask, grad_cast, torch.zeros_like(grad_cast))
        return grad_x, None, None


def nvfp4_kv_roundtrip(
    x: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    ste_mode: str = "identity",
) -> Tensor:
    """Fake-quantize ``x [..., D]`` through NVFP4 KV cache representation with STE backward."""
    validate_kv_input(x)
    validate_ste_mode(ste_mode)
    target_dtype = x.dtype if out_dtype is None else out_dtype
    dtype_to_code(target_dtype)
    return _Nvfp4KvRoundtripGoldenFn.apply(x, target_dtype, ste_mode)


class Nvfp4KvQuantOp:
    """Golden PyTorch operator for Qwen4 QSA NVFP4 KV quantization and round-trip."""

    def __call__(
        self,
        x: Tensor,
        *,
        out_dtype: torch.dtype | None = None,
        ste_mode: str = "identity",
    ) -> Tensor:
        return self.roundtrip(x, out_dtype=out_dtype, ste_mode=ste_mode)

    def quantize(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return nvfp4_kv_quantize(x)

    def dequantize(
        self,
        packed: Tensor,
        scales: Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> Tensor:
        return nvfp4_kv_dequantize(packed, scales, out_dtype=out_dtype)

    def roundtrip(
        self,
        x: Tensor,
        *,
        out_dtype: torch.dtype | None = None,
        ste_mode: str = "identity",
    ) -> Tensor:
        return nvfp4_kv_roundtrip(x, out_dtype=out_dtype, ste_mode=ste_mode)


__all__ = [
    "E2M1_GRID",
    "E4M3_NAN_BYTE",
    "GROUP_SIZE",
    "INPUT_DTYPES",
    "NVFP4_E2M1_GRID",
    "NVFP4_E4M3_NAN_BYTE",
    "NVFP4_GROUP_SIZE",
    "NVFP4_ROW_BYTES_PER_GROUP",
    "NVFP4_SCALE_MAX",
    "NVFP4_SCALE_MIN",
    "Nvfp4KvQuantOp",
    "QWEN4_HEAD_DIM",
    "SCALE_MAX",
    "SCALE_MIN",
    "STE_MODES",
    "VLLM_NVFP4_PACKED_BYTES_PER_GROUP",
    "VLLM_NVFP4_PR_COMMIT",
    "VLLM_NVFP4_ROW_BYTES_PER_GROUP",
    "VLLM_NVFP4_SCALE_BYTES_PER_GROUP",
    "dtype_to_code",
    "nvfp4_kv_dequantize",
    "nvfp4_kv_quantize",
    "nvfp4_kv_roundtrip",
    "pack_vllm_nvfp4_row",
    "unpack_vllm_nvfp4_row",
    "validate_kv_input",
    "validate_packed_and_scales",
    "validate_ste_mode",
]
