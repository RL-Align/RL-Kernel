# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Trainable LongCat LoRA deltas, separate from the frozen distillation adapters."""

from collections.abc import Iterable, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .base_weight_loader import KEY_MAP

# Training includes audio attention and excludes the distillation-only FFN targets.
_PROJECTIONS = (
    "attn.qkv",
    "attn.proj",
    "cross_attn.q_linear",
    "cross_attn.kv_linear",
    "cross_attn.proj",
    "audio_cross_attn.q_linear",
    "audio_cross_attn.kv_linear",
    "audio_cross_attn.proj",
)
TRAINING_TARGETS = tuple(
    f"{prefix}.{projection}"
    for prefix in KEY_MAP["dit"].values()
    if prefix.startswith("dit.blocks.")
    for projection in _PROJECTIONS
)


class TrainingLoRA(nn.Module):
    """FP32 master factors for one packed or standalone projection."""

    rank = 32
    alpha = 32

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        out_features, in_features = weight.shape
        self.a = nn.Parameter(
            torch.empty(self.rank, in_features, device=weight.device, dtype=torch.float32)
        )
        self.b = nn.Parameter(
            torch.zeros(out_features, self.rank, device=weight.device, dtype=torch.float32)
        )
        nn.init.normal_(self.a, std=in_features**-0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.linear(x, self.a.to(x.dtype))
        return F.linear(hidden, self.b.to(x.dtype)) * (self.alpha / self.rank)


def build_training_lora(
    base: Mapping[str, torch.Tensor], targets: Iterable[str] = TRAINING_TARGETS
) -> dict[str, TrainingLoRA]:
    """Validate a proposed map against the row 09 inventory before freezing the base."""
    names = tuple(targets)
    if len(names) != len(TRAINING_TARGETS) or set(names) != set(TRAINING_TARGETS):
        raise ValueError("expected exactly the Avatar training LoRA targets")
    adapters = {name: TrainingLoRA(base[f"{name}.weight"]) for name in TRAINING_TARGETS}
    for tensor in base.values():
        tensor.requires_grad_(False)
    return adapters
