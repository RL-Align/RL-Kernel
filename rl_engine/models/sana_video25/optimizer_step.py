# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gradient clipping and AdamW for the adapter of SANA-Video 2.5 (RFC #1177 row 25).

Mirrors the update in ``train_video_scripts/train_sana_video25.py`` at
NVlabs/Sana@21146e6d9b154bb9e5821d8c8f4f22afec7746d6.
"""

from collections.abc import Iterable

import torch
from torch import nn

from rl_engine.ops.norm.reproducible import integer_square_bins, norm_from_bins


def make_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW over the trainable parameters.

    Upstream leaves the implementation open and gets ``foreach`` on CUDA. The plain loop and
    ``fused`` round differently.
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay, foreach=True)


@torch.no_grad()
def clip_gradients(parameters: Iterable[nn.Parameter], max_norm: float) -> float:
    """Scale the gradients like ``clip_grad_norm_`` and return their global norm before that.

    The norm comes from the exact sum of squares, so it does not depend on how the gradients are
    split into tensors.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = norm_from_bins(integer_square_bins(grads).tolist())
    factor = (max_norm / (torch.tensor(norm, dtype=torch.float32) + 1e-6)).clamp(max=1.0)
    for grad in grads:
        grad.mul_(factor)
    return norm
