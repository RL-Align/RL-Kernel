# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 MXFP8 dense-linear goldens (design decision D12 of the CUDA release).

Ported from ``main`` (``rl_engine/kernels/ops/cuda/matmul/bf16_linear.py`` and
``rl_engine/models/deepseek_v41/loader.py``), torch only:

- :func:`mxfp8_fake_quant` rounds a BF16 activation to MXFP8 and back, DeepSeek's
  ``act_quant(x, 32, "ue8m0")``: per block of 32 values ``amax = max(|x|, 1e-4)``,
  ``s = 2^ceil(log2(amax * fp32(1/448)))`` from the bits, ``q = e4m3(clamp(x / s, -448,
  448))`` (round to nearest even), result ``BF16(q * s)``. Exact ops, row-local.
- :func:`mxfp8_dequant` expands an E4M3 ``[N, K]`` weight with ``[ceil(N/32), ceil(K/32)]``
  E8M0 block scales to BF16, exactly (an E4M3 value times a power of two is a BF16 value).

The ROCm Triton kernel ``rl_engine.backends.rocm.gemm.dsv41_bf16_linear.mxfp8_fake_quant``
is byte-equal to :func:`mxfp8_fake_quant`.
"""

from __future__ import annotations

import torch
from torch import Tensor

MX_BLOCK = 32
FP8_MAX = 448.0
E4M3 = torch.float8_e4m3fn
E8M0 = torch.float8_e8m0fnu


def mxfp8_fake_quant(x: Tensor, block: int = MX_BLOCK) -> Tensor:
    """BF16 ``x`` rounded to MXFP8 along its last dim and back (exact ops, row-local)."""
    if x.shape[-1] % block:
        raise ValueError(f"last dim {x.shape[-1]} is not a multiple of {block}")
    shape = x.shape
    xf = x.float().reshape(*shape[:-1], shape[-1] // block, block)
    amax = xf.abs().amax(-1).clamp(min=1e-4)
    s = amax * torch.tensor(1.0 / FP8_MAX, dtype=torch.float32, device=x.device)
    e = ((s.view(torch.int32) + 0x7FFFFF) >> 23) & 0xFF  # biased exponent of the scale
    scale = (e << 23).view(torch.float32)
    inv = ((254 - e) << 23).view(torch.float32)  # 1 / scale, exact
    q = (xf * inv[..., None]).clamp(-FP8_MAX, FP8_MAX).to(E4M3)
    return (q.float() * scale[..., None]).to(torch.bfloat16).reshape(shape)


def mxfp8_dequant(q: Tensor, scale: Tensor) -> Tensor:
    """BF16 ``W`` from E4M3 codes ``[N, K]`` and E8M0 block scales ``[ceil(N/32), ceil(K/32)]``.

    E8M0 code 255 (NaN) gives NaN; callers that load a checkpoint reject it first.
    """
    if q.dtype != E4M3 or scale.dtype != E8M0:
        raise TypeError(f"expected E4M3 codes and E8M0 scales, got {q.dtype} / {scale.dtype}")
    n, k = q.shape
    s = scale.float().repeat_interleave(MX_BLOCK, 0)[:n].repeat_interleave(MX_BLOCK, 1)[:, :k]
    return (q.float() * s).to(torch.bfloat16)


def mxfp8_quantize(w: Tensor) -> tuple[Tensor, Tensor]:
    """E4M3 codes and E8M0 scales of ``w`` ``[N, K]`` per 32 x 32 block (the checkpoint's
    layout): scale = the smallest power of two with ``amax / scale <= 448`` (amax floored at
    1e-4), codes saturated. Used for toy checkpoints and tests."""
    n, k = w.shape
    pn, pk = -(-n // MX_BLOCK) * MX_BLOCK, -(-k // MX_BLOCK) * MX_BLOCK
    wf = torch.nn.functional.pad(w.float(), (0, pk - k, 0, pn - n))
    blocks = wf.view(pn // MX_BLOCK, MX_BLOCK, pk // MX_BLOCK, MX_BLOCK)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-4)
    exp = torch.ceil(torch.log2(amax / FP8_MAX))
    scale = torch.exp2(exp)
    q = (blocks / scale[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(E4M3)
    return q.view(pn, pk)[:n, :k].contiguous(), scale.to(E8M0)
