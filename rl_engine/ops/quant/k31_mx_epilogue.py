# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 deterministic fused FP32 epilogue for the MX path (RFC #924 item 49).

``k31_mx_epilogue`` takes the FP32 (or BF16) result of an MXFP4-weight x MXFP8-activation GEMM
and, in one pass, applies optional E8M0 per-row / per-column pre-scales, adds the FP32 LoRA delta,
applies the output scale and rounds ONCE to BF16; optionally it also emits the MXFP8 re-quant of
that BF16 output (block 32, E8M0 shared exponent) for the next layer. The math, in this exact
order (IEEE FP32, no FMA contraction)::

    y   = acc
    y  *= 2^(row_scale[m] - 127)        # optional
    y  *= 2^(col_scale[n] - 127)        # optional
    y   = y + lora_scale * delta        # optional
    y  *= out_scale
    out = bf16_rne(y)
    codes, scales = mx_quantize(out, "e4m3")   # optional, byte-identical to mxfp8_act_quant

``k31_mx_epilogue_reference`` is the PyTorch golden of exactly that recipe (the re-quant is the
repo's ``mx_quantize``). The CUDA kernel is byte-equal to it. There is no silent fallback: the
kernel path raises if the compiled extension lacks the symbol; pick the golden explicitly with
``impl="torch"``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.moe.mx_format import MX_BLOCK, MXTensor, e8m0_decode, mx_quantize

NON_FINITE_MESSAGE = (
    "non-finite values in the BF16 epilogue output; MXFP8 re-quantization is fail-closed"
)


@dataclass(frozen=True)
class MXEpilogueResult:
    out: Tensor  # bf16 [M, N]
    mx: MXTensor | None  # MXFP8 re-quant of ``out`` (None when requant=False)


def cuda_available() -> bool:
    return _EXT_AVAILABLE and _C is not None and hasattr(_C, "k31_mx_epilogue")


def _check_scalar(name: str, v: float) -> float:
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v}")
    return v


def _validate(
    acc: Tensor,
    delta: Tensor | None,
    row_scale: Tensor | None,
    col_scale: Tensor | None,
    check_codes: bool,
) -> None:
    if acc.ndim != 2:
        raise ValueError(f"acc must be 2-D [M, N], got shape {tuple(acc.shape)}")
    if acc.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"acc must be float32 or bfloat16, got {acc.dtype}")
    m, n = acc.shape
    if n % MX_BLOCK != 0:
        raise ValueError(f"N={n} is not divisible by the MX block size {MX_BLOCK}")
    if delta is not None:
        if delta.shape != acc.shape:
            raise ValueError(f"delta shape {tuple(delta.shape)} != acc shape {tuple(acc.shape)}")
        if delta.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"delta must be float32 or bfloat16, got {delta.dtype}")
        if delta.device != acc.device:
            raise ValueError("delta must be on the device of acc")
    for name, s, size in (("row_scale", row_scale, m), ("col_scale", col_scale, n)):
        if s is None:
            continue
        if s.dtype != torch.uint8 or s.ndim != 1 or s.shape[0] != size:
            raise ValueError(f"{name} must be uint8 E8M0 codes of shape [{size}]")
        if s.device != acc.device:
            raise ValueError(f"{name} must be on the device of acc")
        if check_codes and bool((s == 255).any()):
            raise ValueError(f"E8M0 NaN code 255 is not allowed in {name}")


def k31_mx_epilogue_reference(
    acc: Tensor,
    delta: Tensor | None = None,
    lora_scale: float = 1.0,
    row_scale: Tensor | None = None,
    col_scale: Tensor | None = None,
    out_scale: float = 1.0,
    requant: bool = True,
    check_finite: bool = True,
) -> MXEpilogueResult:
    """PyTorch golden of the epilogue (unfused: one torch op per step, then ``mx_quantize``)."""
    _validate(acc, delta, row_scale, col_scale, check_finite)
    lora_scale = _check_scalar("lora_scale", lora_scale)
    out_scale = _check_scalar("out_scale", out_scale)
    y = acc.to(torch.float32)
    if row_scale is not None:
        y = y * e8m0_decode(row_scale).unsqueeze(1)
    if col_scale is not None:
        y = y * e8m0_decode(col_scale).unsqueeze(0)
    if delta is not None:
        ls = torch.tensor(lora_scale, dtype=torch.float32, device=acc.device)
        y = y + ls * delta.to(torch.float32)
    y = y * torch.tensor(out_scale, dtype=torch.float32, device=acc.device)
    out = y.to(torch.bfloat16)
    mx = None
    if requant:
        if check_finite:
            mx = mx_quantize(out, "e4m3")  # raises ValueError on non-finite (fail-closed)
        else:
            raise ValueError("the torch golden has no unchecked non-finite re-quant")
    return MXEpilogueResult(out=out, mx=mx)


def k31_mx_epilogue(
    acc: Tensor,
    delta: Tensor | None = None,
    lora_scale: float = 1.0,
    row_scale: Tensor | None = None,
    col_scale: Tensor | None = None,
    out_scale: float = 1.0,
    requant: bool = True,
    check_finite: bool = True,
    impl: str = "cuda",
) -> MXEpilogueResult:
    """Fused deterministic FP32 epilogue (CUDA) with optional MXFP8 re-quant of the output.

    ``check_finite`` (re-quant only) reads the kernel's flag back, one device sync, and raises
    ``ValueError`` when a non-finite BF16 output reached the quantizer, like ``mx_quantize``.
    Non-contiguous inputs are made contiguous (an explicit copy, same result).
    """
    if impl == "torch":
        return k31_mx_epilogue_reference(
            acc, delta, lora_scale, row_scale, col_scale, out_scale, requant, check_finite
        )
    if impl != "cuda":
        raise ValueError(f"impl must be 'cuda' or 'torch', got {impl!r}")
    if not acc.is_cuda:
        raise ValueError("k31_mx_epilogue(impl='cuda') requires a CUDA tensor; use impl='torch'")
    if torch.version.hip is not None:
        raise RuntimeError("k31_mx_epilogue has no ROCm build (uses cuda_fp8.h); CUDA only")
    if not cuda_available():
        raise RuntimeError(
            "rl_engine._C has no k31_mx_epilogue symbol (extension not built with "
            "csrc/cuda/quant/k31_mx_epilogue.cu); refusing a silent fallback"
        )
    _validate(acc, delta, row_scale, col_scale, check_finite)
    lora_scale = _check_scalar("lora_scale", lora_scale)
    out_scale = _check_scalar("out_scale", out_scale)
    out, codes, scales, nonfinite = _C.k31_mx_epilogue(
        acc.contiguous(),
        None if delta is None else delta.contiguous(),
        lora_scale,
        None if row_scale is None else row_scale.contiguous(),
        None if col_scale is None else col_scale.contiguous(),
        out_scale,
        requant,
    )
    if not requant:
        return MXEpilogueResult(out=out, mx=None)
    if check_finite and bool(nonfinite.item()):
        raise ValueError(NON_FINITE_MESSAGE)
    mx = MXTensor(codes=codes, scales=scales, elem_format="e4m3", shape=tuple(out.shape))
    return MXEpilogueResult(out=out, mx=mx)
