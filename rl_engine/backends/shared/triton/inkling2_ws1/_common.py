# SPDX-License-Identifier: Apache-2.0
"""Launch rules shared by the Inkling 2 WS1 Triton kernels.

* Fixed launch configuration: block sizes, warps and stages are constants.
  Nothing depends on the number of rows, there is no autotune and no split-K
  inside a per-row reduction, so a row's result depends only on its inputs.
* Row counts are runtime arguments marked ``do_not_specialize`` so a batch of
  one row runs the same compiled kernel as a batch of many.
* Elementwise kernels launch with ``enable_fp_fusion=False``: a multiply and a
  following add stay two roundings, exactly like eager PyTorch.
* Reductions over tokens (parameter gradients) write fixed-size token-chunk
  partials that are then left-folded in chunk order: deterministic run to run,
  no atomics.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

ELEMENTWISE_OPTS = {"enable_fp_fusion": False}


def require_cuda(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        if not tensor.is_cuda:
            raise RuntimeError("Inkling 2 WS1 Triton kernels require CUDA tensors")


@triton.jit(do_not_specialize=["S", "NUMEL"])
def _left_fold_kernel(WS, OUT, S, NUMEL, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NUMEL
    acc = tl.load(WS + offs, mask=mask, other=0.0)
    for s in range(1, S):
        acc = acc + tl.load(WS + tl.cast(s, tl.int64) * NUMEL + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, acc.to(OUT.dtype.element_ty), mask=mask)


def left_fold(partials: torch.Tensor, *, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``((p[0] + p[1]) + p[2]) + ...`` over dim 0 of FP32 partials."""
    if partials.dtype != torch.float32:
        raise TypeError("partials must be FP32")
    partials = partials.contiguous()
    out = torch.empty(partials.shape[1:], device=partials.device, dtype=out_dtype)
    numel = out.numel()
    if numel:
        block = 1024
        _left_fold_kernel[(triton.cdiv(numel, block),)](
            partials,
            out,
            partials.shape[0],
            numel,
            BLOCK=block,
            num_warps=4,
            **ELEMENTWISE_OPTS,
        )
    return out
