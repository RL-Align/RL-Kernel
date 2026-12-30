# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1539 A09, applied to the input of a single router call."""

import torch


def flip_router_input_bit(hidden: torch.Tensor, token: int, channel: int) -> torch.Tensor:
    """Toggle the least significant BF16 bit without modifying the baseline."""
    if hidden.dtype != torch.bfloat16 or hidden.ndim != 2:
        raise ValueError("A09 expects BF16 router input [tokens, width]")
    changed = hidden.clone()
    changed.view(torch.int16)[token, channel] ^= 1
    return changed
