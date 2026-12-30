# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed adjacent-pair summation trees for Triton kernels.

``tl.sum`` over a block leaves the order of the floating-point additions to Triton's lowering.
That order follows the register layout (warps, elements per thread), which a Triton release may
change, so one kernel source can give different FP32 bytes under two Triton versions.

The helpers here spell the order out: lanes ``(0 + 1), (2 + 3), ...``, then the pairs of those,
and so on up to the root. Each level is a ``tl.sum`` over an axis of length two, a single addition
per output lane, whose result does not depend on how it is lowered. Logical lane indices decide
the pairs, not the register layout.

A block padded with ``+0.0`` gives the sum of its real lanes whatever the block size: the padded
subtrees add ``+0.0`` (``x + 0.0 == x``; only a ``-0.0`` total becomes ``+0.0``).
"""

from __future__ import annotations

import triton
import triton.language as tl

# Both helpers unroll at most 20 levels: blocks of up to 2**20 lanes. The bound is a literal in each
# loop, not a module-level ``tl.constexpr``: Triton re-checks every global a kernel reads on each
# launch, and comparing two ``constexpr`` objects there costs about 1 us of host time per launch.


@triton.jit
def pair_tree_sum(x):
    """Sum of a 1-D power-of-two block in the adjacent-pair order (a scalar)."""
    for _ in tl.static_range(20):
        if x.shape[0] > 1:  # the block size is a compile-time constant: resolved statically
            x = tl.sum(tl.reshape(x, (x.shape[0] // 2, 2)), axis=1)
    tl.static_assert(x.shape[0] == 1, "pair_tree_sum: more than 2**20 lanes")
    return tl.sum(x, axis=0)  # one lane left


@triton.jit
def pair_tree_sum_rows(x):
    """Row sums of an ``(M, N)`` block (``N`` a power of two), each row in the adjacent-pair
    order: ``(M,)``."""
    for _ in tl.static_range(20):
        if x.shape[1] > 1:
            x = tl.sum(tl.reshape(x, (x.shape[0], x.shape[1] // 2, 2)), axis=2)
    tl.static_assert(x.shape[1] == 1, "pair_tree_sum_rows: more than 2**20 lanes")
    return tl.sum(x, axis=1)  # one lane left per row
