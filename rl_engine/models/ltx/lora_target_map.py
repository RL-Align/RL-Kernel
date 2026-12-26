# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LoRA targets of the LTX-2.5 transformer and their binding by name (RFC #1208 row 24).

Reference: ``t2v_lora.yaml`` and ``FlexibleStrategy._setup_lora`` of ltx-trainer in
Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642. The text connectors in the
transformer file have projections of the same names, which stay frozen.
"""

import re

import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.models.ltx.weight_loader import INVENTORY, component_tensors

LORA_TARGETS = re.compile(r"transformer_blocks.*to_(?:[qkv]|out\.0)\.weight")


def target_names() -> list[str]:
    """The 1,152 projections of the release that get an adapter."""
    return [
        name.removesuffix(".weight")
        for component in INVENTORY
        for name in component_tensors(component)
        if LORA_TARGETS.fullmatch(name)
    ]


class LoRALinear(nn.Module):
    """A projection plus the delta of FP32 factors, rounded once to the compute dtype."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        out, width = base.weight.shape
        device = base.weight.device
        self.base = base
        self.lora_a = nn.Linear(width, rank, bias=False, device=device, dtype=torch.float32)
        self.lora_b = nn.Linear(rank, out, bias=False, device=device, dtype=torch.float32)
        nn.init.zeros_(self.lora_b.weight)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.lora_a.weight.to(x.dtype), self.lora_b.weight.to(x.dtype)
        # The base runs first, as in PEFT. The order decides how the gradients of ``x`` are summed.
        return self.base(x) + F.linear(F.linear(x, a), b) * self.scale


def add_lora(model: nn.Module, targets: list[str], rank: int = 32, alpha: float = 32) -> None:
    """Freeze ``model`` and wrap the projections named in ``targets``. All of them must exist."""
    model.requires_grad_(False)
    for name in targets:
        path, _, child = name.rpartition(".")
        parent = model.get_submodule(path)
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha))
