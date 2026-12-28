# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Simulated reference of GEMM contract ``seg8_fp32_sm90.v1``.

The in-instruction summation order of ``wgmma.m64n128k16`` is not documented, so the segment
partials come from a probe kernel (``_C.seg8_gemm_probe_sm90``) that issues the same instruction
sequence per segment as the production kernel (scale-d = 0 on the first k-step, then ascending
k-steps of 16) but without TMA, swizzle or pipelining: one warpgroup per 64 x 128 tile, operands
copied into an unswizzled shared-memory layout with ordinary stores, one k-step at a time. The
segment partials are then folded here, in PyTorch FP32, with the canonical tree and rounded to
BF16 once. The production kernel must match this bit for bit.

In a ``KERNEL_ALIGN_SM100=1`` build the probe is ``_C.seg8_gemm_probe_sm100`` (contract
``seg8_fp32_sm100.v1``): plain ``mma.sync.m16n8k16``, one k-step of 16 at a time, in ascending k from
zero, with no ``tcgen05``, TMA or tensor memory. The tree is the same.
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators import seg8_gemm as contract


def canonical_tree_fp32(parts: torch.Tensor) -> torch.Tensor:
    """Fold FP32 partials ``parts[S, ...]`` (S in 1, 2, 4, 8) with the canonical balanced tree.

    ``S = 8`` evaluates ``((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))``; smaller S evaluate the
    matching aligned subtree. Each node is one FP32 RNE add.
    """

    if parts.dtype != torch.float32:
        raise TypeError(f"canonical tree partials must be float32, got {parts.dtype}")
    s = parts.size(0)
    if s not in contract.SUBTREE_SIZES:
        raise ValueError(f"canonical tree needs 1, 2, 4 or 8 partials, got {s}")
    level = list(parts.unbind(0))
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return level[0]


def seg8_probe_partials(a: torch.Tensor, w: torch.Tensor, segments: int) -> torch.Tensor:
    """FP32 segment partials ``[segments, M, N]`` of ``a @ w.T`` from the probe kernel of the build."""

    from rl_engine.backends.extension import _C, sm100_build

    contract.check_reduced_dim(a.size(-1), segments)
    probe = _C.seg8_gemm_probe_sm100 if sm100_build() else _C.seg8_gemm_probe_sm90
    return probe(a.contiguous(), w.contiguous(), segments)


def seg8_reference_linear(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    segments: int = contract.SEGMENTS,
    out_fp32: bool = False,
) -> torch.Tensor:
    """Simulated-reference ``a @ w.T``: probe partials -> canonical FP32 tree -> BF16 once."""

    root = canonical_tree_fp32(seg8_probe_partials(a, w, segments))
    return root if out_fp32 else root.to(torch.bfloat16)


def fp64_linear(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact-input FP64 ``a @ w.T`` (accuracy reference)."""

    return a.double() @ w.double().t()


__all__ = [
    "canonical_tree_fp32",
    "fp64_linear",
    "seg8_probe_partials",
    "seg8_reference_linear",
]
