# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""BF16 SwiGLU with a separate rounding after SiLU."""

import torch
import torch.nn.functional as F
from torch import Tensor


def validate_swiglu_two_roundings(gate: Tensor, up: Tensor, width: int | None = None) -> None:
    if gate.ndim == 0 or not gate.numel() or gate.shape != up.shape:
        raise ValueError(
            "swiglu_two_roundings requires matching nonempty tensors of shape [..., I]"
        )
    if width is not None and gate.shape[-1] != width:
        raise ValueError(f"swiglu_two_roundings expected width {width}, got {gate.shape[-1]}")
    if gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16:
        raise TypeError("swiglu_two_roundings requires bfloat16 gate and up")
    if gate.device != up.device:
        raise ValueError("swiglu_two_roundings requires gate and up on the same device")


class SwiGLUTwoRoundingsReference:
    @staticmethod
    def forward_fp32(gate: Tensor, up: Tensor) -> Tensor:
        """Keep the internal BF16 boundary and expose the product before the final cast."""
        validate_swiglu_two_roundings(gate, up)
        with torch.autocast(gate.device.type, enabled=False):
            return F.silu(gate.float()).bfloat16().float() * up.float()

    def __call__(self, gate: Tensor, up: Tensor) -> Tensor:
        return self.forward_fp32(gate, up).bfloat16()
