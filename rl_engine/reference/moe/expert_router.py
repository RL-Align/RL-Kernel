# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Router arithmetic in RLinf/lingbot-vla-v2 c1a56c5968d3, Qwen2TokenMoeBlock.forward."""

import torch
from torch import Tensor
from torch.nn import functional as F


def rlinf_router(hidden: Tensor, weight: Tensor, bias: Tensor):
    """Keep native topk and sum. Return weights before the final BF16 conversion."""
    with torch.autocast(hidden.device.type, enabled=False):
        logits = F.linear(hidden.float(), weight.float())
    scores = logits.sigmoid()
    indices = (scores + bias).topk(4, dim=-1).indices
    selected = scores.gather(1, indices)
    weights = selected / (selected.sum(-1, keepdim=True) + 1e-20) * 4.0
    return logits, indices, weights
