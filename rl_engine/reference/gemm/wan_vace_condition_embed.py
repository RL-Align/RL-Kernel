# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Validation, padding and FP64 reference of the Wan VACE condition embedding (RFC #1353 row 04)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rl_engine.reference.gemm.wan_patch_embed import WAN_PATCH_SIZE, validate_wan_patch_embed

# 16 kept content latents, 16 changed content latents, 64 mask values.
VACE_CONDITION_CHANNELS = 96


def validate_wan_vace_condition(
    condition: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    seq_len: int,
) -> int:
    """Check shapes, dtypes and devices, and return the token count before padding.

    Accepted without an error, with the row of RFC #1353 or the caller that has to check it:
    - NaN or Inf: in the stored condition row 03, in weight and bias the caller. A check here
      would stall the GPU at every step.
    - Channels, frames or samples in the wrong order (rows 02 and 03).
    - Missing frames, which are padded (row 02).
    - A token grid or batch size that does not fit the main chain (row 05).
    """
    _, channels, _, frames, height, width = validate_wan_patch_embed(condition, weight, bias)
    if channels != VACE_CONDITION_CHANNELS:
        raise ValueError(f"condition must have {VACE_CONDITION_CHANNELS} channels, got {channels}")
    if bias is None or bias.dtype != torch.bfloat16:
        raise TypeError(f"a bfloat16 bias is required, got {None if bias is None else bias.dtype}")
    if type(seq_len) is not int:
        raise TypeError(f"seq_len must be an int, got {type(seq_len).__name__}")
    if condition.numel() == 0:
        raise ValueError(f"condition is empty, got shape {tuple(condition.shape)}")
    tokens = frames * height * width
    if seq_len < tokens:
        raise ValueError(f"seq_len ({seq_len}) is below the {tokens} tokens of the condition")
    return tokens


def pad_condition_tokens(tokens: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Append zero tokens to ``(B, L, N)`` up to ``seq_len``; the padding takes no gradient."""
    missing = seq_len - tokens.shape[1]
    if missing < 0:  # F.pad would truncate
        raise ValueError(f"seq_len ({seq_len}) is below the {tokens.shape[1]} tokens")
    return F.pad(tokens, (0, 0, 0, missing)) if missing else tokens


def wan_vace_condition_embed_reference(
    condition: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    seq_len: int,
) -> torch.Tensor:
    """FP64 ``conv3d``, then zero tokens as in Diffusers 423ab905 (``transformer_wan_vace.py``).

    Pass FP64 leaves to get FP64 gradients. FP64 has no TF32 path, so no flag is changed.
    """
    y = F.conv3d(condition.double(), weight.double(), bias.double(), stride=WAN_PATCH_SIZE)
    y = y.flatten(2).transpose(1, 2)
    return torch.cat([y, y.new_zeros(y.shape[0], seq_len - y.shape[1], y.shape[2])], dim=1)


__all__ = [
    "VACE_CONDITION_CHANNELS",
    "pad_condition_tokens",
    "validate_wan_vace_condition",
    "wan_vace_condition_embed_reference",
]
