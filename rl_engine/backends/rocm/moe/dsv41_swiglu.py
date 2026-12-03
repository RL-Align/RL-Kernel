# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Clamped SwiGLU of the DSv4.1 shared expert on Triton (ROCm).

The ROCm counterpart of the CUDA release's ``silu_and_mul_clamp`` (vLLM's
``silu_and_mul_with_clamp``, two BF16 roundings). Byte-equal to the golden
``rl_engine.reference.activation.silu_and_mul_clamp``:

    g   = fminf(gate, limit)                 NaN gate -> limit
    u   = fmaxf(fminf(up, limit), -limit)
    act = bf16(g / (expf(-g) + 1))           libdevice expf, correctly rounded divide
    out = bf16(act * (u + 0.0f))

Backward (``dz = [dgate | dup]`` BF16), as the golden, with no contracted multiply-add::

    sig   = 1 / (expf(-g) + 1),   dsilu = sig * ((g * (1 - sig)) + 1)
    dgate = (dh * u) * dsilu      where gate < limit, else 0
    dup   = dh * act              where -limit < up < limit, else 0
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice
from torch import Tensor

SWIGLU_LIMIT = 10.0
_BF = 1024


@triton.jit
def _clamped(gate, up, limit):
    g = tl.where(gate != gate, limit, tl.minimum(gate, limit))
    u = tl.where(up != up, limit, tl.minimum(up, limit))
    return g, tl.maximum(u, -limit)


@triton.jit(do_not_specialize=["rows"])
def _fwd_kernel(Z, H, rows, limit, F: tl.constexpr, BF: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    f = tl.program_id(1) * BF + tl.arange(0, BF)
    mask = f < F
    gate = tl.load(Z + t * (2 * F) + f, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(Z + t * (2 * F) + F + f, mask=mask, other=0.0).to(tl.float32)
    g, u = _clamped(gate, up, limit)
    act = tl.div_rn(g, libdevice.exp(-g) + 1.0).to(tl.bfloat16).to(tl.float32)
    tl.store(H + t * F + f, (act * (u + 0.0)).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _bwd_kernel(DH, Z, DZ, rows, limit, F: tl.constexpr, BF: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    f = tl.program_id(1) * BF + tl.arange(0, BF)
    mask = f < F
    gate = tl.load(Z + t * (2 * F) + f, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(Z + t * (2 * F) + F + f, mask=mask, other=0.0).to(tl.float32)
    dh = tl.load(DH + t * F + f, mask=mask, other=0.0).to(tl.float32)
    g, u = _clamped(gate, up, limit)
    den = libdevice.exp(-g) + 1.0
    sig = tl.div_rn(1.0, den)
    dsilu = sig * ((g * (1.0 - sig)) + 1.0)
    act = tl.div_rn(g, den).to(tl.bfloat16).to(tl.float32)
    dgate = tl.where(gate < limit, (dh * u) * dsilu, 0.0)
    dup = tl.where((up > -limit) & (up < limit), dh * act, 0.0)
    tl.store(DZ + t * (2 * F) + f, dgate.to(tl.bfloat16), mask=mask)
    tl.store(DZ + t * (2 * F) + F + f, dup.to(tl.bfloat16), mask=mask)


def _z(z: Tensor) -> Tensor:
    if z.ndim != 2 or z.dtype != torch.bfloat16 or z.device.type != "cuda":
        raise TypeError("z must be a 2-D BF16 GPU tensor [T, 2F]")
    if z.shape[1] % 2:
        raise ValueError("z's last dimension must be even ([gate | up])")
    return z.contiguous()


def silu_and_mul_clamp_triton(z: Tensor, limit: float = SWIGLU_LIMIT) -> Tensor:
    """``z [T, 2F]`` BF16 -> ``h [T, F]`` BF16."""
    z = _z(z)
    rows, f = z.shape[0], z.shape[1] // 2
    h = torch.empty(rows, f, dtype=torch.bfloat16, device=z.device)
    if rows and f:
        with torch.cuda.device(z.device):
            _fwd_kernel[(rows, triton.cdiv(f, _BF))](
                z, h, rows, float(limit), F=f, BF=_BF, num_warps=4, enable_fp_fusion=False
            )
    return h


def silu_and_mul_clamp_backward_triton(
    dh: Tensor, z: Tensor, limit: float = SWIGLU_LIMIT
) -> Tensor:
    """``dh [T, F]``, ``z [T, 2F]`` -> ``dz [T, 2F]`` BF16."""
    z = _z(z)
    rows, f = z.shape[0], z.shape[1] // 2
    if dh.shape != (rows, f):
        raise ValueError(f"dh shape {tuple(dh.shape)} != {(rows, f)}")
    dz = torch.empty_like(z)
    if rows and f:
        with torch.cuda.device(z.device):
            _bwd_kernel[(rows, triton.cdiv(f, _BF))](
                dh.to(torch.bfloat16).contiguous(),
                z,
                dz,
                rows,
                float(limit),
                F=f,
                BF=_BF,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return dz
