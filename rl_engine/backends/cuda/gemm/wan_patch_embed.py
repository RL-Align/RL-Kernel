# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan 2.1/2.2 3D patch embedding via Row 07 token linear (RFC #1352 row 09).

Contract ``wan-patch-embed-v1``:
- Unfolds each ``(1, 2, 2)`` patch in ``nn.Conv3d``'s exact weight order
  ``(C, pT, pH, pW)`` (NOT channel-last ``(pT, pH, pW, C)``).
- Delegates the linear projection and backward pass to Row 07's
  :func:`rl_engine.backends.cuda.gemm.wan_token_linear.wan_token_linear` so
  both rollout (vLLM's linear-form ``Conv3dLayer``) and training (Diffusers
  ``nn.Conv3d``) share the exact same FP32-accumulated GEMM and deterministic
  bias reduction.
"""

from __future__ import annotations

import torch

from rl_engine.backends.cuda.gemm.wan_token_linear import wan_token_linear
from rl_engine.reference.gemm.wan_patch_embed import (
    WAN_PATCH_SIZE,
    unfold_wan_patches,
    validate_wan_patch_embed,
)

CONTRACT = "wan-patch-embed-v1"


def wan_patch_embed(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    patch_size: tuple[int, int, int] = WAN_PATCH_SIZE,
    out_dtype: torch.dtype | None = None,
    output_layout: str = "tokens",
) -> torch.Tensor:
    """Compute Wan 3D patch embedding as an unfolded Row 07 linear projection."""
    b, c, out_c, f_out, h_out, w_out = validate_wan_patch_embed(
        x, weight, bias, patch_size=patch_size, output_layout=output_layout
    )
    if not x.is_cuda:
        raise ValueError("wan_patch_embed requires CUDA tensors")

    pt, ph, pw = patch_size
    k = c * pt * ph * pw
    patches = unfold_wan_patches(x, patch_size=patch_size)
    weight_2d = weight.reshape(out_c, k)
    tokens = wan_token_linear(patches, weight_2d, bias, out_dtype=out_dtype)
    if output_layout == "ncdhw":
        return tokens.transpose(1, 2).reshape(b, out_c, f_out, h_out, w_out).contiguous()
    return tokens


class WanPatchEmbedOp:
    op_class = "reduction"
    contract = CONTRACT

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        patch_size: tuple[int, int, int] = WAN_PATCH_SIZE,
        out_dtype: torch.dtype | None = None,
        output_layout: str = "tokens",
    ) -> torch.Tensor:
        return wan_patch_embed(
            x,
            weight,
            bias,
            patch_size=patch_size,
            out_dtype=out_dtype,
            output_layout=output_layout,
        )


__all__ = ["CONTRACT", "WanPatchEmbedOp", "wan_patch_embed"]
