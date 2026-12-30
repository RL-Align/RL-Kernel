# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
# Adapted from Kandinsky row 28 by abinzzz (2edbdbf4).
"""AdamW for the FP32 training factors of LongCat-Video-Avatar."""

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from .lora_target_map import TrainingLoRA


def make_adamw(
    adapters: Mapping[str, TrainingLoRA], batch_size: int, *, lr: float = 1e-4
) -> torch.optim.AdamW:
    """Keep the logical sample weights and stable factor order in the optimizer state."""
    factors = {
        f"{name}.{key}": p
        for name, layer in sorted(adapters.items())
        for key, p in layer.named_parameters()
    }
    if type(batch_size) is not int or batch_size < 1 or not factors:
        raise ValueError("expected training factors and a nonempty batch")
    if any(p.dtype != torch.float32 or not p.requires_grad for p in factors.values()):
        raise ValueError("expected trainable FP32 factors")
    group = {
        "params": list(factors.values()),
        "param_names": list(factors),
        "sample_weights": [1.0 / batch_size] * batch_size,
        "max_norm": 1.0,
    }
    return torch.optim.AdamW([group], lr=lr, weight_decay=1e-2, foreach=True)


@torch.no_grad()
def update_adapter(
    optimizer: torch.optim.AdamW, gradients: Sequence[Mapping[str, torch.Tensor]]
) -> torch.Tensor:
    """Average logical gradients, clip globally and step. Leave clipped gradients on the factors."""
    (group,) = optimizer.param_groups
    # Detached views share the weights but have independent grad slots until clipping succeeds.
    pending = [p.detach() for p in group["params"]]
    factors = dict(zip(group["param_names"], pending, strict=True))
    weights = group["sample_weights"]
    if len(gradients) != len(weights) or any(g.keys() != factors.keys() for g in gradients):
        raise ValueError("expected one complete gradient map per sample")
    for name, factor in factors.items():
        values = [sample[name] for sample in gradients]
        if any(
            g.dtype != torch.float32 or g.shape != factor.shape or g.device != factor.device
            for g in values
        ):
            raise ValueError(f"expected FP32 gradients matching {name}")
        factor.grad = sum(w * g for w, g in zip(weights, values, strict=True))
    norm = nn.utils.clip_grad_norm_(pending, group["max_norm"], error_if_nonfinite=True)
    for p, view in zip(group["params"], pending, strict=True):
        p.grad = view.grad
    optimizer.step()
    return norm
