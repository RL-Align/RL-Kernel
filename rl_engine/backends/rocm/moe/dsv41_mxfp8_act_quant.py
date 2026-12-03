# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MXFP8 activation quantization of the routed-expert input on Triton (ROCm).

The ROCm counterpart of the CUDA release's ``csrc/cuda/moe/mxfp8_act_quant.cu``: byte-equal
to ``rl_engine.moe.mx_format.mx_quantize(x, "e4m3")`` (profile ``oracle-fp32-serial-v1``).
Per 32 values of a row, ``code = clamp(floor(log2(amax)) - 8, -127, 127) + 127`` read off
the FP32 exponent bits (127 for an all-zero block), ``elem = e4m3(clamp(x / 2^(code-127),
-448, 448))`` with round to nearest even. Division by the power of two is a multiply by its
exact inverse, which rounds identically.

Non-finite input is fail-closed: the kernel ORs a device flag. ``mxfp8_act_quant_forward``
returns that flag (``check_finite="defer"`` in the MoE block keeps it on the device, so the
call has no host sync and captures in a graph); :func:`mxfp8_act_quant_fwd_triton` reads it
back and raises.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from rl_engine.kernels.ops.triton.moe.fused_mlp import _e8m0_code_and_inv
from rl_engine.moe.mx_format import MX_BLOCK, MXTensor

_NB = 16  # 32-value blocks per program


@triton.jit(do_not_specialize=["rows"])
def _quant_kernel(
    X, CODES, SCALES, FLAG, rows, K: tl.constexpr, NB: tl.constexpr, CHECK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1) * NB + tl.arange(0, NB)
    j = tl.arange(0, 32)
    cols = blk[:, None] * 32 + j[None, :]
    bmask = blk < K // 32
    x = tl.load(X + row * K + cols, mask=bmask[:, None], other=0.0).to(tl.float32)
    if CHECK:
        bad = ((x != x) | (tl.abs(x) == float("inf"))).to(tl.int32)
        tl.atomic_or(FLAG, tl.max(tl.max(bad, axis=1), axis=0))
    code, inv = _e8m0_code_and_inv(tl.max(tl.abs(x), axis=1))
    q = tl.minimum(tl.maximum(x * inv[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(CODES + row * K + cols, q.to(tl.uint8, bitcast=True), mask=bmask[:, None])
    tl.store(SCALES + row * (K // 32) + blk, code.to(tl.uint8), mask=bmask)


def mxfp8_act_quant_forward(x: Tensor, check_finite: bool = True) -> tuple[Tensor, Tensor, Tensor]:
    """``(codes uint8 [..., K], scales uint8 [..., K/32], nonfinite int32 [1])``.

    ``check_finite=False`` skips the flag (it stays 0); the caller then owns the check.
    """
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"MXFP8 quantization takes BF16/FP16/FP32, got {x.dtype}")
    if x.dim() < 1 or x.shape[-1] % MX_BLOCK:
        raise ValueError(f"last dim must be a multiple of {MX_BLOCK}, got {tuple(x.shape)}")
    if x.device.type != "cuda":
        raise ValueError("mxfp8_act_quant needs a GPU tensor")
    shape = tuple(x.shape)
    k = shape[-1]
    flat = x.contiguous().reshape(-1, k)
    rows = flat.shape[0]
    codes = torch.empty(rows, k, dtype=torch.uint8, device=x.device)
    scales = torch.empty(rows, k // MX_BLOCK, dtype=torch.uint8, device=x.device)
    flag = torch.zeros(1, dtype=torch.int32, device=x.device)
    if rows and k:
        with torch.cuda.device(x.device):
            _quant_kernel[(rows, triton.cdiv(k // MX_BLOCK, _NB))](
                flat,
                codes,
                scales,
                flag,
                rows,
                K=k,
                NB=_NB,
                CHECK=bool(check_finite),
                num_warps=4,
                enable_fp_fusion=False,
            )
    return (
        codes.reshape(shape),
        scales.reshape(*shape[:-1], k // MX_BLOCK),
        flag,
    )


def mxfp8_act_quant_fwd_triton(x: Tensor, check_finite: bool = True) -> MXTensor:
    """BF16/FP16/FP32 ``[..., K]`` -> MXFP8 (E4M3 codes + block-32 E8M0 scales).

    ``check_finite`` reads the fail-closed flag back (one device sync)."""
    codes, scales, flag = mxfp8_act_quant_forward(x, check_finite)
    if check_finite and int(flag.item()):
        raise ValueError("non-finite values in mxfp8_act_quant input; quantization is fail-closed")
    return MXTensor(codes=codes, scales=scales, elem_format="e4m3", shape=tuple(x.shape))
