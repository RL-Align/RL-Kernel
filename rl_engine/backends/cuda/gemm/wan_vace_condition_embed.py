# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan VACE condition embedding (RFC #1353 row 04).

Contract ``wan-vace-condition-embed-v1``:
- The 96-channel condition runs through :func:`wan_patch_embed` (RFC #1352 row 09), so the
  launch and the backward are those of the Wan token linear (row 07).
- Zero tokens are appended after the projection, up to the token count of the main chain.
- Output and condition gradient of a sample do not depend on the rest of the batch. Weight
  and bias gradients sum over the batch, so they depend on how it is split.
"""

from __future__ import annotations

import torch

from rl_engine.backends.cuda.gemm.wan_patch_embed import wan_patch_embed
from rl_engine.reference.gemm.wan_vace_condition_embed import (
    pad_condition_tokens,
    validate_wan_vace_condition,
)

CONTRACT = "wan-vace-condition-embed-v1"


def wan_vace_condition_embed(
    condition: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    seq_len: int,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Embed a ``(B, 96, F, H, W)`` BF16 condition into ``(B, seq_len, N)`` control tokens.

    ``weight`` is ``(N, 96, 1, 2, 2)`` and ``bias`` is ``(N,)``, both BF16. ``seq_len`` is the
    token count of the main chain, with any sequence-parallel padding; a longer condition is
    refused. ``out_dtype`` is BF16 (default) or FP32, the value before the cast. An FP32 output
    takes another backward kernel, and its gradients can have other bits: runs that must agree
    use the same ``out_dtype``.

    The tier covers the weight gradient as returned, in BF16. Before that cast its error grows
    with the number of tokens in the batch and can exceed the FP32 tier. Training this weight,
    or summing its gradient in FP32 over ranks, needs the FP32 backward.

    Do not change the output in place. Without padding it is a view that autograd protects.
    """
    validate_wan_vace_condition(condition, weight, bias, seq_len=seq_len)
    tokens = wan_patch_embed(condition, weight, bias, out_dtype=out_dtype)
    return pad_condition_tokens(tokens, seq_len)


__all__ = ["CONTRACT", "wan_vace_condition_embed"]
