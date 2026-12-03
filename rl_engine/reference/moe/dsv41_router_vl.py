# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Official-style DSv4.1 vision router (golden): image-span tokens pick by ``bias_vl``.

Mirrors DeepSeek's official ``Gate.forward`` (HF revision ``08c8657f...``)::

    bias = torch.where(image_mask.unsqueeze(-1), bias_vl, bias)
    indices = (scores + bias).topk(k)[1]       # the bias picks experts only
    weights = scores.gather(1, indices)        # weights come from the unbiased scores

The selection, the weights and the normalization are the text golden's
(:func:`rl_engine.reference.moe.dsv41_router.route_topk`) run on the per-token bias, so the
Triton kernel's text-only contract (byte equality with that golden) carries over.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.reference.moe.dsv41_router import route_topk


def image_mask_from_ids(input_ids: Tensor, image_token_id: int) -> Tensor:
    """Every position of an image span carries ``image_token_id``."""
    return input_ids == image_token_id


def route_topk_vl(
    logits: Tensor,
    bias: Tensor,
    bias_vl: Tensor,
    image_mask: Tensor,
    routed_scaling_factor: float,
) -> tuple[Tensor, Tensor]:
    """``(weights FP32 [T, 6], ids int32 [T, 6])`` with the per-token correction bias."""
    if image_mask.shape != logits.shape[:1] or image_mask.dtype != torch.bool:
        raise ValueError("image_mask must be bool [T]")
    per_token = torch.where(image_mask[:, None], bias_vl.to(torch.float32), bias.to(torch.float32))
    return route_topk(logits, per_token, routed_scaling_factor)
