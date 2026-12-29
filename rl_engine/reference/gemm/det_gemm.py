# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Native PyTorch GEMM -- NON-deterministic reference baseline (WS1).

WARNING: torch.matmul (cuBLAS) does NOT guarantee batch-invariance -- cuBLAS
selects kernels by shape and may use split-K. This op exists only as a
correctness reference and benchmark target, NOT as a fallback. It is
intentionally excluded from the det_gemm registry dispatch.
"""

import torch

from rl_engine.utils.logger import logger


class NativeGemmOp:
    """Plain torch.matmul. Non-deterministic; reference / benchmark use only."""

    def __init__(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        logger.info("NativeGemmOp ready (non-deterministic torch.matmul reference).")

    def __call__(self, a, b):
        return torch.matmul(a, b)


_K_TREE_LEAF = 32


class DetGemmTreeReferenceOp:
    """Deterministic leaf-space mid-split tree, the canonical gold.

    The WS1 deterministic GEMM rounds every 32-element leaf and every tree
    merge node to BF16, so comparing a candidate against the single-rounding
    torch.matmul reference fails structurally at near-cancellation outputs.
    This op evaluates the exact contract tree (32-element leaves summed in
    FP32, BF16 RNE at every leaf and every mid-split merge, splitting in
    LEAF space) and is the accuracy gold for the deterministic GEMM across
    all backend profiles. Differentiable, so the gradient-accuracy judgment
    also compares against the tree's own VJP.
    """

    def __init__(self):
        logger.info("DetGemmTreeReferenceOp ready (leaf-space mid-split tree gold).")

    def __call__(self, a, b):
        a = a.contiguous()
        b = b.contiguous()
        k = a.size(1)
        num_leaves = (k + _K_TREE_LEAF - 1) // _K_TREE_LEAF

        def reduce_range(lo: int, hi: int) -> torch.Tensor:
            # [lo, hi) is a range of LEAF indices.
            if hi - lo == 1:
                start = lo * _K_TREE_LEAF
                end = min(start + _K_TREE_LEAF, k)
                return (a[:, start:end].float() @ b[start:end, :].float()).to(torch.bfloat16)
            midpoint = lo + (hi - lo) // 2
            return reduce_range(lo, midpoint) + reduce_range(midpoint, hi)

        return reduce_range(0, num_leaves)


class ElementSplitTreeReferenceOp:
    """Element-midpoint K-tree reference for Triton and CUDA naive fallback paths.

    Splits the reduction range in ELEMENT space until a leaf is at most
    ``_K_TREE_LEAF`` wide, sums each leaf in FP32 and rounds it to BF16, then
    merges sibling subtrees as BF16 tensor additions with BF16 RNE at every
    mid-split merge (a single binary add, equivalent to adding in FP32 and
    rounding once to BF16), matching the merge arithmetic of
    :class:`DetGemmTreeReferenceOp`.  This is
    the topology of the Triton ``_build_tree_plan`` and the CUDA scalar naive
    fallback, which differ from the leaf-space tree of
    :class:`DetGemmTreeReferenceOp` whenever K is not a multiple of the
    leaf-aligned power-of-two structure (for example GLM K=6144 gives 256
    24-wide leaves instead of 192 32-wide leaves).

    Leaf accumulation is vectorised with a FP32 matmul, so the order inside one
    leaf is not claimed to be bitwise identical to the kernels' ascending scalar
    FP32 order.  Use this op only as the same-topology accuracy gold for the
    Triton / CUDA naive paths; it does not replace the leaf-space
    :class:`DetGemmTreeReferenceOp`.
    """

    def __init__(self):
        logger.info("ElementSplitTreeReferenceOp ready (element-midpoint K-tree gold).")

    def __call__(self, a, b):
        a = a.contiguous()
        b = b.contiguous()
        if a.dim() != 2 or b.dim() != 2:
            raise ValueError("ElementSplitTreeReferenceOp expects two 2-D tensors")
        if a.size(1) != b.size(0):
            raise ValueError(f"ElementSplitTreeReferenceOp K mismatch: {a.size(1)} and {b.size(0)}")
        k = a.size(1)
        if k <= 0:
            raise ValueError(f"ElementSplitTreeReferenceOp K must be positive, got {k}")

        def reduce_range(lo: int, hi: int) -> torch.Tensor:
            if hi - lo <= _K_TREE_LEAF:
                return (a[:, lo:hi].float() @ b[lo:hi, :].float()).to(torch.bfloat16)
            midpoint = lo + (hi - lo) // 2
            return reduce_range(lo, midpoint) + reduce_range(midpoint, hi)

        return reduce_range(0, k)


def element_split_leaf_ranges(k_size: int) -> tuple[tuple[int, int], ...]:
    """Return the ``(start, end)`` element ranges of the element-midpoint leaves.

    The recursion matches :class:`ElementSplitTreeReferenceOp` and Triton's
    ``_build_tree_plan``, in leaf visit order.  Exposed as metadata so tests can
    compare leaf boundaries against the leaf-space tree without relying on a
    particular random sample.
    """

    if k_size <= 0:
        raise ValueError(f"element-split K must be positive, got {k_size}")
    ranges: list[tuple[int, int]] = []

    def visit(begin: int, end: int) -> None:
        if end - begin <= _K_TREE_LEAF:
            ranges.append((begin, end))
            return
        midpoint = begin + (end - begin) // 2
        visit(begin, midpoint)
        visit(midpoint, end)

    visit(0, k_size)
    return tuple(ranges)


def native_gemm(a, b):
    return torch.matmul(a, b)
