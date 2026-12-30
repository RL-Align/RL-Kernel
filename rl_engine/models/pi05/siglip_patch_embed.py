# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Frozen SigLIP image tokens for pi0.5 (RFC #1538 row 07)."""

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear


def _patch_sum(images: Tensor, weight: Tensor, bias: Tensor, positions: Tensor) -> Tensor:
    if images.ndim != 4 or images.shape[1:] != (3, 224, 224) or not images.shape[0]:
        raise ValueError("expected images of shape [N, 3, 224, 224] with N > 0")
    if weight.shape != (1152, 3, 14, 14) or bias is None or bias.shape != (1152,):
        raise ValueError("expected weight [1152, 3, 14, 14] and bias [1152]")
    if positions.shape != (256, 1152):
        raise ValueError("expected positions [256, 1152]")
    for tensor in (images, weight, bias, positions):
        if tensor.dtype != torch.float32:
            raise TypeError("SigLIP patch inputs must be FP32")
        if not tensor.is_cuda or tensor.device != images.device:
            raise ValueError("SigLIP patch inputs must be on one CUDA device")

    # Unfold follows Conv2d's channel, patch row, patch column order.
    patches = F.unfold(images, kernel_size=14, stride=14).transpose(1, 2)
    return fp32_linear(patches, weight.flatten(1), bias) + positions


def siglip_patch_embed(images: Tensor, weight: Tensor, bias: Tensor, positions: Tensor) -> Tensor:
    """Map FP32 NCHW camera images to [N, 256, 1152] BF16 tokens in raster order.

    Use the original Conv2d weight layout and the position embedding weight.
    The frozen vision tower needs forward only.
    """
    return _patch_sum(images, weight, bias, positions).bfloat16()
