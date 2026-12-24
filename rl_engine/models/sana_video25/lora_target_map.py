# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LoRA targets of the SANA-Video 2.5 base and their binding by name (RFC #1177 row 22).

Mirrors ``add_lora`` in ``diffusion/model/nets/sana_video25.py`` at
NVlabs/Sana@21146e6d9b154bb9e5821d8c8f4f22afec7746d6.
"""

import re
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.models.sana_video25.base_weight_loader import base_shapes

LORA_TARGETS = re.compile(
    r"^(video\.blocks\.\d+\.(attn|cross_attn|mlp)\.\w+"
    r"|audio\.blocks\.\d+"
    r"\.(attn|cross_attn|av_cross_attn\.to_audio|av_cross_attn\.to_video|mlp)\.\w+)$"
)


def target_names() -> list[str]:
    """The 1,270 projections that upstream adapts."""
    # The pattern also matches the norms, whose weights have one dimension.
    shapes = base_shapes()
    matrices = [name.removesuffix(".weight") for name in shapes if len(shapes[name]) == 2]
    return [name for name in matrices if LORA_TARGETS.match(name)]


class LoRALinear(nn.Module):
    """Upstream's wrapper, but it rounds its FP32 factors itself and needs no FSDP or autocast."""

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
        # The base runs first, as upstream. The order decides how the gradients of ``x`` are summed.
        return self.base(x) + F.linear(F.linear(x, a), b) * self.scale


def add_lora(model: nn.Module, targets: Iterable[str], rank: int, alpha: float) -> None:
    """Freeze ``model`` and wrap the projections named in ``targets``. All of them must exist."""
    model.requires_grad_(False)
    for name in targets:
        path, _, child = name.rpartition(".")
        parent = model.get_submodule(path)
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha))
