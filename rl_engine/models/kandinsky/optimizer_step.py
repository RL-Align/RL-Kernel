# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""AdamW update of the Kandinsky 6.0 Lite adapter (RFC #1209 row 28).

``state_dict`` of the optimizer saves the settings, the weight of each sample and the moments.
"""

from collections.abc import Mapping, Sequence

import torch
from torch import nn


def make_adamw(
    model: nn.Module,
    sample_weights: Sequence[float],
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    max_norm: float = 1.0,
) -> torch.optim.AdamW:
    """AdamW over the trainable parameters, with the weights of the samples in an effective batch.

    PyTorch has other implementations than ``foreach``, which round differently on a GPU.
    """
    factors = {name: p for name, p in model.named_parameters() if p.requires_grad}
    group = {
        "params": factors.values(),
        "param_names": list(factors),
        "sample_weights": list(map(float, sample_weights)),
        "max_norm": max_norm,
    }
    return torch.optim.AdamW([group], lr=lr, weight_decay=weight_decay, foreach=True)


def update_adapter(
    optimizer: torch.optim.AdamW, gradients: Sequence[Mapping[str, torch.Tensor]]
) -> torch.Tensor:
    """Take the FP32 gradients of each sample by factor name, clip their weighted sum and step.

    Returns the global norm before the clipping. The clipped sum stays in ``grad``.
    """
    (group,) = optimizer.param_groups
    for name, factor in zip(group["param_names"], group["params"]):
        samples = zip(group["sample_weights"], gradients, strict=True)
        factor.grad = sum(weight * sample[name] for weight, sample in samples)
    norm = nn.utils.clip_grad_norm_(group["params"], group["max_norm"], error_if_nonfinite=True)
    optimizer.step()
    return norm
