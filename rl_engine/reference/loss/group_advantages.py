# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Group-relative advantages in one fixed floating-point order.

``NativeGRPOLossOp`` and ``DistributedGRPOLossOp`` both call
:func:`group_advantages_fixed_order`, and the Triton ``_group_norm_kernel`` spells out the same
sequence of IEEE operations, so the three agree to the bit.

For one group of ``n`` rewards ``x``:

1. ``y = x - x[0]``: shift by the group's first reward. A constant group becomes exact zeros, and
   an offset shared by the rewards drops out before any sum is rounded.
2. ``mean = tree_sum(y) / n``.
3. ``c = y - mean``: centre before squaring (``VarianceFormula.TWO_PASS``).
4. ``var = tree_sum(c * c) / n``; ``std = sqrt(max(var, floor))``; ``advantage = c / std``, where
   ``floor`` is ``eps**2``, but at least float32's smallest normal (:func:`variance_floor`).

Division and square root are the correctly rounded IEEE operations and nothing is contracted into a
fused multiply-add, which is what the Triton kernel gets from ``div_rn``, ``sqrt_rn`` and
``enable_fp_fusion=False``.

``tree_sum`` adds lanes ``(0 + 1), (2 + 3), ...``, then the pairs of those, and so on up to the
root, over a block zero-padded to a power of two. Every level is one elementwise addition, so the
result does not depend on how a library splits a reduction across threads or on how many groups
share the call. Padding with ``+0.0`` leaves the sum of the real lanes unchanged, whatever the
block width. Every step is an IEEE operation in a fixed order, so other devices should give the
same bits; that has only been checked on arm64 and x86 CPUs and on one GPU (RTX 6000D, SM120).
"""

from __future__ import annotations

from typing import Sequence

import torch


def _next_pow2(value: int) -> int:
    return 1 << max(value - 1, 0).bit_length()


def adjacent_pair_sum(values: torch.Tensor) -> torch.Tensor:
    """Row sums of a ``(rows, width)`` tensor, ``width`` a power of two, in adjacent-pair order."""
    while values.shape[1] > 1:
        values = values[:, 0::2] + values[:, 1::2]
    return values[:, 0]


def sqrt_rn(values: torch.Tensor) -> torch.Tensor:
    """Correctly rounded float32 square root (what ``sqrt.rn.f32`` computes), on any device.

    The root is taken in float64 and rounded once to float32, which for a square root is the
    correctly rounded float32 result. Plain float32 ``torch.sqrt`` is not: on x86 CPUs with MKL it
    is 1 ulp off for about 0.7% of inputs.
    """
    return values.double().sqrt().float()


def variance_floor(std_eps: float) -> float:
    """``std_eps**2``, but never below float32's smallest normal.

    The square underflows float32 for ``std_eps`` below about 1e-19, which would leave a
    zero-variance group dividing zero by zero.
    """

    return max(std_eps**2, torch.finfo(torch.float32).tiny)


def group_advantages_fixed_order(
    rewards: torch.Tensor,
    group_boundaries: Sequence[int] | torch.Tensor,
    *,
    std_eps: float,
    mean_only: bool = False,
) -> torch.Tensor:
    """Normalize ``rewards`` within each group; see the module docstring for the exact order.

    ``group_boundaries`` is CSR-style (``num_groups + 1`` offsets into the flattened rewards).
    ``mean_only`` returns the centred rewards (the Dr.GRPO form) without the std divisor.
    """

    flat = rewards.reshape(-1).float()
    bounds = torch.as_tensor(group_boundaries, device=flat.device, dtype=torch.long)
    starts, sizes = bounds[:-1], bounds[1:] - bounds[:-1]
    if flat.numel() == 0:
        return flat.clone()
    if bool((sizes < 1).any().item()):
        raise ValueError("each group must contain at least one reward.")

    group_id = torch.repeat_interleave(torch.arange(sizes.numel(), device=flat.device), sizes)
    slot = torch.arange(flat.numel(), device=flat.device) - starts[group_id]
    # The padded block below holds ``num_groups * width`` floats, ``width`` being the next power
    # of two of the widest group, so in a ragged batch memory grows with that product rather than
    # with the number of rewards. This function also syncs the host twice on CUDA tensors (the two
    # ``.item()`` calls). That is acceptable for a reference implementation.
    width = _next_pow2(int(sizes.max().item()))
    counts = sizes.to(flat.dtype)

    def tree_sum(per_sequence: torch.Tensor) -> torch.Tensor:
        block = flat.new_zeros(sizes.numel(), width)
        block[group_id, slot] = per_sequence
        return adjacent_pair_sum(block)

    shifted = flat - flat[starts][group_id]
    centered = shifted - (tree_sum(shifted) / counts)[group_id]
    if mean_only:
        return centered
    variance = tree_sum(centered * centered) / counts
    std = sqrt_rn(variance.clamp_min(variance_floor(std_eps)))
    return centered / std[group_id]


__all__ = ["adjacent_pair_sum", "group_advantages_fixed_order", "sqrt_rn", "variance_floor"]
