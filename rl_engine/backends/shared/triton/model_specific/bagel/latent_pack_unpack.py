# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Bit-preserving BAGEL permutation between BCHW and B(h*w)(p*q*c)."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _permute_latents(
    source,
    target,
    elements,
    H: tl.constexpr,
    W: tl.constexpr,
    P: tl.constexpr,
    C: tl.constexpr,
    UNPACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    packed = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    token = packed // (P * P * C)
    batch = token // (H * W)
    patch_row = (token // W) % H * P + (packed // (P * C)) % P
    patch_col = token % W * P + (packed // C) % P
    channel = packed % C
    latent = ((batch * C + channel) * (H * P) + patch_row) * (W * P) + patch_col
    valid = packed < elements
    if UNPACK:
        value = tl.load(source + packed, valid)
        tl.store(target + latent, value, valid)
    else:
        value = tl.load(source + latent, valid)
        tl.store(target + packed, value, valid)


def permute_latents(
    source: Tensor, h: int, w: int, patch_size: int, channels: int, *, unpack: bool
) -> Tensor:
    batch = source.shape[0]
    shape = (
        (batch, channels, h * patch_size, w * patch_size)
        if unpack
        else (batch, h * w, patch_size**2 * channels)
    )
    target = source.new_empty(shape)
    if source.numel():
        block = 256
        with torch.cuda.device(source.device):
            _permute_latents[(triton.cdiv(source.numel(), block),)](
                source.contiguous(),
                target,
                source.numel(),
                h,
                w,
                patch_size,
                channels,
                unpack,
                block,
            )
    return target
