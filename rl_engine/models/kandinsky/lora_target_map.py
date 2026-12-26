# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LoRA targets of the Kandinsky 6.0 Lite transformer and their binding (RFC #1209 row 25).

The attention of the text blocks, ``attn``, stays frozen. Modulation and output heads have an
``out_layer`` too, so the pattern names the attention modules.
"""

import re

import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.models.kandinsky.checkpoint import load_lite_manifest

LORA_TARGETS = re.compile(r".*_attention\.(?:to_query|to_key|to_value|out_layer)")


def target_names() -> list[str]:
    """The 768 projections of the pinned transformer that get an adapter."""
    files = load_lite_manifest().component("transformer").files.values()
    names = (name.removesuffix(".weight") for pinned in files for name in pinned.tensors)
    return [name for name in names if LORA_TARGETS.fullmatch(name)]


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
        return self.base(x) + F.linear(F.linear(x, a), b) * self.scale


def add_lora(model: nn.Module, targets: list[str], rank: int = 32, alpha: float = 32) -> None:
    """Freeze ``model`` and wrap the projections named in ``targets``. All of them must exist."""
    model.requires_grad_(False)
    for name in targets:
        path, _, child = name.rpartition(".")
        parent = model.get_submodule(path)
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha))
