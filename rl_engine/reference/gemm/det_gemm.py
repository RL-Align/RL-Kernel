# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Native PyTorch GEMM -- NON-deterministic reference baseline (WS1).

WARNING: torch.matmul (cuBLAS) does NOT guarantee batch-invariance -- cuBLAS
selects kernels by shape and may use split-K. This op exists only as a
correctness reference and benchmark target, NOT as a fallback. It is
intentionally excluded from the det_gemm registry dispatch.
"""
import math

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
_ROWWISE_TILE = 4096


def _validate_ref_operands(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    rhs_transposed: bool,
) -> tuple[tuple[int, ...], int, int, int]:
    if a.ndim < 2 or b.ndim != 2:
        raise ValueError("expected a with shape [..., K] and 2D b/weight")
    lead_shape = tuple(a.shape[:-1])
    m = math.prod(lead_shape)
    k = int(a.shape[-1])
    n = int(b.shape[0] if rhs_transposed else b.shape[1])
    rhs_k = int(b.shape[1] if rhs_transposed else b.shape[0])
    if rhs_k != k:
        raise ValueError(f"reduction dimension mismatch: a has K={k}, rhs has K={rhs_k}")
    if bias is not None:
        if bias.ndim != 1 or int(bias.numel()) != n:
            raise ValueError(f"expected 1D bias with length {n}, got shape {tuple(bias.shape)}")
    return lead_shape, m, k, n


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

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        output_fp32: bool = False,
    ) -> torch.Tensor:
        lead_shape, m, k, n = _validate_ref_operands(a, b, bias=bias, rhs_transposed=False)
        out_dtype = torch.float32 if output_fp32 else torch.bfloat16
        if m == 0 or n == 0:
            return torch.empty((*lead_shape, n), device=a.device, dtype=out_dtype)

        a2 = a.reshape(m, k).contiguous()
        b2 = b.contiguous()
        if k == 0:
            if bias is not None:
                out = bias.float().unsqueeze(0).expand(m, n).to(out_dtype).contiguous()
            else:
                out = torch.zeros((m, n), device=a.device, dtype=out_dtype)
            return out.reshape(*lead_shape, n)

        num_leaves = (k + _K_TREE_LEAF - 1) // _K_TREE_LEAF

        def reduce_range(lo: int, hi: int) -> torch.Tensor:
            # [lo, hi) is a range of LEAF indices.
            if hi - lo == 1:
                start = lo * _K_TREE_LEAF
                end = min(start + _K_TREE_LEAF, k)
                return (a2[:, start:end].float() @ b2[start:end, :].float()).to(torch.bfloat16)
            midpoint = lo + (hi - lo) // 2
            return reduce_range(lo, midpoint) + reduce_range(midpoint, hi)

        root = reduce_range(0, num_leaves)
        if bias is not None:
            root_f32 = root.float() + bias.float().unsqueeze(0)
            out = root_f32 if output_fp32 else root_f32.to(torch.bfloat16)
        else:
            out = root.float() if output_fp32 else root
        return out.reshape(*lead_shape, n)

    def linear(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        output_fp32: bool = False,
    ) -> torch.Tensor:
        _validate_ref_operands(a, weight, bias=bias, rhs_transposed=True)
        return self(a, weight.t().contiguous(), bias=bias, output_fp32=output_fp32)


class DetGemmRowwiseFP32ReferenceOp:
    """Fixed-tile FP32-accumulation rowwise deterministic GEMM reference.

    Matches the Ascend `lm_head_ascend_forward` / `det_gemm_rowwise_ascend_fwd_fp32`
    contract: K is partitioned into ascending tiles of `tile_size` (4096), each
    tile is reduced in FP32, tiles are accumulated sequentially in FP32, optional
    bias is added in FP32, and a single final cast converts to `output_dtype`.
    """

    def __init__(self, tile_size: int = _ROWWISE_TILE):
        if tile_size <= 0:
            raise ValueError(f"tile_size must be positive, got {tile_size}")
        self.tile_size = int(tile_size)
        logger.info(
            "DetGemmRowwiseFP32ReferenceOp ready (tile_size=%d, FP32 accumulation).",
            self.tile_size,
        )

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        lead_shape, m, k, n = _validate_ref_operands(a, b, bias=bias, rhs_transposed=False)
        if m == 0 or n == 0:
            return torch.empty((*lead_shape, n), device=a.device, dtype=output_dtype)

        a2 = a.reshape(m, k).contiguous().float()
        b2 = b.contiguous().float()
        acc = torch.zeros((m, n), device=a.device, dtype=torch.float32)
        for row in range(m):
            row_acc = torch.zeros((n,), device=a.device, dtype=torch.float32)
            for start in range(0, k, self.tile_size):
                end = min(start + self.tile_size, k)
                row_acc = row_acc + (a2[row : row + 1, start:end] @ b2[start:end, :]).squeeze(0)
            acc[row] = row_acc
        if bias is not None:
            acc = acc + bias.float().unsqueeze(0)
        return acc.to(output_dtype).reshape(*lead_shape, n)

    def linear(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        _validate_ref_operands(a, weight, bias=bias, rhs_transposed=True)
        return self(a, weight.t().contiguous(), bias=bias, output_dtype=output_dtype)


def native_gemm(a, b):
    return torch.matmul(a, b)
