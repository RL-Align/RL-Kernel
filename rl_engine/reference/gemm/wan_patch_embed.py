# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference FP32 contracts and validation for Wan patch embedding (RFC #1352 row 09)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

WAN_PATCH_SIZE = (1, 2, 2)
VALID_OUTPUT_LAYOUTS = ("tokens", "ncdhw")


def validate_wan_patch_embed(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    patch_size: tuple[int, int, int] = WAN_PATCH_SIZE,
    output_layout: str = "tokens",
) -> tuple[int, int, int, int, int, int]:
    """Validate Wan 3D patch embedding inputs.

    Returns ``(B, C, O, F_out, H_out, W_out)``.
    """
    if output_layout not in VALID_OUTPUT_LAYOUTS:
        raise ValueError(
            f"output_layout must be one of {VALID_OUTPUT_LAYOUTS}, got {output_layout!r}"
        )
    if len(patch_size) != 3 or any(p < 1 for p in patch_size):
        raise ValueError(f"patch_size must be 3 positive ints, got {patch_size!r}")
    if x.ndim != 5:
        raise ValueError(f"x must be 5-D (B, C, F, H, W), got {tuple(x.shape)}")
    if weight.ndim != 5:
        raise ValueError(f"weight must be 5-D (O, C, pT, pH, pW), got {tuple(weight.shape)}")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError(
            f"Wan patch_embed requires bfloat16 x and weight, got {x.dtype} and {weight.dtype}"
        )
    if x.device != weight.device:
        raise ValueError("x and weight must share a device")

    b, c, f_in, h_in, w_in = x.shape
    out_c, w_c, pt, ph, pw = weight.shape
    if (pt, ph, pw) != tuple(patch_size):
        raise ValueError(
            f"weight kernel size {(pt, ph, pw)} does not match patch_size {tuple(patch_size)}"
        )
    if w_c != c:
        raise ValueError(f"weight input channels ({w_c}) do not match x channels ({c})")
    if f_in % pt != 0 or h_in % ph != 0 or w_in % pw != 0:
        raise ValueError(
            f"spatial/temporal dims {(f_in, h_in, w_in)} must be divisible by "
            f"patch_size {tuple(patch_size)}"
        )
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != out_c:
            raise ValueError(f"bias must have shape ({out_c},), got {tuple(bias.shape)}")
        if bias.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"bias must be bfloat16 or float32, got {bias.dtype}")
        if bias.device != x.device:
            raise ValueError("bias must share device with x")

    return b, c, out_c, f_in // pt, h_in // ph, w_in // pw


def unfold_wan_patches(
    x: torch.Tensor,
    patch_size: tuple[int, int, int] = WAN_PATCH_SIZE,
) -> torch.Tensor:
    """Unfold ``(B, C, F, H, W)`` into ``(B, F'*H'*W', C*pT*pH*pW)`` in weight order.

    Matches ``nn.Conv3d`` weight flattening order ``(C, pT, pH, pW)`` (NOT
    channel-last ``(pT, pH, pW, C)``).
    """
    pt, ph, pw = patch_size
    b, c, f_in, h_in, w_in = x.shape
    f_out, h_out, w_out = f_in // pt, h_in // ph, w_in // pw
    return (
        x.reshape(b, c, f_out, pt, h_out, ph, w_out, pw)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .contiguous()
        .reshape(b, f_out * h_out * w_out, c * pt * ph * pw)
    )


def wan_patch_embed_reference_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    patch_size: tuple[int, int, int] = WAN_PATCH_SIZE,
    output_layout: str = "tokens",
) -> torch.Tensor:
    """Pure FP32 ``conv3d`` reference with TF32 disabled on both matmul and cuDNN."""
    validate_wan_patch_embed(x, weight, bias, patch_size=patch_size, output_layout=output_layout)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        out = F.conv3d(
            x.float(),
            weight.float(),
            bias.float() if bias is not None else None,
            stride=patch_size,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    if output_layout == "tokens":
        return out.flatten(2).transpose(1, 2).contiguous()
    return out


__all__ = [
    "WAN_PATCH_SIZE",
    "VALID_OUTPUT_LAYOUTS",
    "unfold_wan_patches",
    "validate_wan_patch_embed",
    "wan_patch_embed_reference_fp32",
]
