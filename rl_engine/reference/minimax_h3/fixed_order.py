# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shape-independent FP32 reductions shared by the H3 goldens and backwards.

``torch.sum`` picks its reduction tree from the tensor shape, so a row's
result can change with the number of rows next to it. These helpers spell
the order out with elementwise ops only, which keeps every row's bytes a
function of that row alone.
"""

from __future__ import annotations

import torch


def tree_sum_lastdim_fp32(x: torch.Tensor) -> torch.Tensor:
    """Pairwise tree over the last dim: pad to a power of two, halve until 1.

    Level ``l`` adds element ``i`` and ``i + width/2`` for every ``i``. The
    tree depends only on the last-dim size.
    """

    x = x.float()
    width = x.shape[-1]
    if width == 0:
        return x.new_zeros(x.shape[:-1])
    padded = 1 << (width - 1).bit_length()
    if padded != width:
        x = torch.nn.functional.pad(x, (0, padded - width))
    while x.shape[-1] > 1:
        half = x.shape[-1] // 2
        x = x[..., :half] + x[..., half:]
    return x[..., 0]
