# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SwiGLU MLP of one LongCat-Video-Avatar 1.6 block.

Ported from ``FeedForwardSwiGLU`` in ``modules/blocks.py`` of LongCat-Video at 58eb336edc5c.
"""

import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    """``w2(silu(w1(x)) * w3(x))`` with the PyTorch kernels and casts of the pinned code.

    In BF16 the three linears, SiLU and the product each round their result. With two random samples
    of 24 tokens at width 128 and an RMS near 1, each linear is tested at the *reduction* WS1 tier
    and ``silu(a) * b`` at the *elementwise* one. The gradients of the whole MLP can miss the BF16
    tier where they cancel over the tokens.

    An outer autocast changes the dtype of the linears, as in the pinned code.

    Outputs have equal bits only between calls with the same batch size, frames and tokens per
    frame, as in the pinned code.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        hidden = -(-(8 * width // 3) // 256) * 256  # 2/3 of 4 * width, rounded up: 11,008 for 4,096
        self.w1 = nn.Linear(width, hidden, bias=False)
        self.w2 = nn.Linear(hidden, width, bias=False)
        self.w3 = nn.Linear(width, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
