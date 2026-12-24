# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""PyTorch reference for affine LayerNorm over the last dimension."""

import torch


def affine_layernorm_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Center before squaring, divide by H, and round only after the affine transform.

    Pass the same quantized values in FP32 for the pre-rounding comparison or
    in FP64 for a high-precision oracle. Autograd supplies all three gradients.
    """
    if x.ndim == 0 or weight.shape != x.shape[-1:] or bias.shape != weight.shape:
        raise ValueError("affine_layernorm requires x [..., H] and weight, bias [H]")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    values = x.to(dtype)
    centered = values - values.mean(dim=-1, keepdim=True)
    variance = centered.square().mean(dim=-1, keepdim=True)
    normalized = centered * torch.rsqrt(variance + eps)
    return (normalized * weight.to(dtype) + bias.to(dtype)).to(x.dtype)
