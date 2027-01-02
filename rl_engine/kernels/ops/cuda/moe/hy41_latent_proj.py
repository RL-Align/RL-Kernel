# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Hy4.1-flash latent MoE projections with the shared-expert merge.

Same contract as the golden ``rl_engine.kernels.ops.pytorch.moe.hy41_latent_proj``, on cuBLAS:
``torch.mm`` with FP32 output, then one pass that adds the accumulate input in FP32 and stores
the result with one rounding. ``torch.addmm`` is not used: on B200 its error is that of two
roundings.

A row's bytes must not depend on the batch. cuBLAS does not promise this. It is measured for these
shapes, and ``tests/ops/moe/test_hy41_latent_proj.py`` checks every batch size from 1 to 1100, so
run that test on each GPU architecture and torch version in use. The bytes belong to one
architecture and one cuBLAS version, so the rollout and the trainer must share both.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.moe.hy41_latent_proj import (
    HIDDEN,
    LATENT,
    check_gemm,
    check_weight,
    require_merge,
)


def _require_backend(a: Tensor) -> None:
    if a.device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError(f"the Hy4.1 latent projections need an NVIDIA GPU, got {a.device}")
    major = torch.cuda.get_device_capability(a.device)[0]
    if major not in (9, 10):
        raise RuntimeError(f"the Hy4.1 latent projections support SM90 and SM100, got SM{major}x")


@contextmanager
def _fp32_reduction():
    """By default PyTorch lets cuBLAS add partial sums of a BF16 product in BF16."""
    matmul = torch.backends.cuda.matmul
    before = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = before


@torch.no_grad()
def gemm_cuda(a: Tensor, b: Tensor, residual: Tensor | None, out_dtype: torch.dtype) -> Tensor:
    """``out_dtype(FP32(a @ b) + residual)``. The gradients are the explicit functions below."""
    check_gemm(a, b, residual, out_dtype)
    _require_backend(a)
    with _fp32_reduction():
        if residual is None:
            return torch.mm(a, b, out_dtype=out_dtype)
        acc = torch.mm(a, b, out_dtype=torch.float32)
    # The add runs in FP32 and rounds only when it stores.
    out = acc if out_dtype == torch.float32 else torch.empty_like(acc, dtype=out_dtype)
    return torch.add(acc, residual, out=out)


# cuBLAS sees one memory layout per operand, whatever view the caller passes.


def down_proj_cuda(x: Tensor, weight: Tensor) -> Tensor:
    check_weight(weight, LATENT, HIDDEN)
    return gemm_cuda(x.contiguous(), weight.contiguous().t(), None, torch.bfloat16)


def up_proj_cuda(
    routed: Tensor, weight: Tensor, shared: Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    check_weight(weight, HIDDEN, LATENT)
    shared = require_merge(shared, "shared")
    return gemm_cuda(routed.contiguous(), weight.contiguous().t(), shared, out_dtype)


def up_backward_cuda(dy: Tensor, weight: Tensor) -> Tensor:
    check_weight(weight, HIDDEN, LATENT)
    return gemm_cuda(dy.contiguous(), weight.contiguous(), None, torch.bfloat16)


def down_backward_cuda(
    dx_lat: Tensor, weight: Tensor, dx_shared: Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    check_weight(weight, LATENT, HIDDEN)
    dx_shared = require_merge(dx_shared, "dx_shared")
    dx_lat = dx_lat.to(torch.bfloat16).contiguous()
    return gemm_cuda(dx_lat, weight.contiguous(), dx_shared, out_dtype)


def weight_grad_cuda(x: Tensor, dy: Tensor, out_dtype: torch.dtype = torch.float32) -> Tensor:
    return gemm_cuda(dy.to(torch.bfloat16).contiguous().t(), x.contiguous(), None, out_dtype)
