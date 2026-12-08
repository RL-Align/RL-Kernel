# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RMSNorm under an explicit ``RMSNormContract`` (RFC #924 item 08).

Implementations (``impl=``):

* ``"k31"`` (default): the ``k31-rmsnorm-v1`` CUDA kernel (csrc/cuda/norm/k31_rmsnorm.cu).
  Vectorised, one read of x per forward, both cast orders fused, row-local ``dx`` kernel.
* ``"k31_golden"``: its bit-exact PyTorch replay (``rl_engine.reference.norm.k31_rmsnorm``),
  forward and backward; runs on CPU or GPU and is byte-equal to ``"k31"``.
* ``"cuda"``: the pre-existing row-per-block ``_C.rmsnorm_forward`` / ``_C.rmsnorm_backward_dx``
  kernels (profile ``rmsnorm-row-tree-v1``), the stand-in used by the item 27/28 chains.
  ``round_then_weight`` runs it with an FP32 all-ones weight, which yields ``bf16(x * rstd)``
  exactly, then one BF16 multiply.
* ``"golden"``: PyTorch reference with the shape-invariant FP32 statistic (within 1 ulp of
  ``"cuda"``).

Cast orders: ``fp32_epilogue`` ``y = bf16(x * rstd * w)``; ``round_then_weight``
``y = bf16(bf16(x * rstd) * w)`` (NeMo / HF ``KimiRMSNorm``). ``dx`` is row-local. The weight
gradient is an FP32 left fold over rows in flattened token order, cast once. Nothing depends on
the batch composition. See docs/contracts/embedding_norm.md.
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor

from rl_engine.contracts.operators.embedding_norm import RMSNormContract
from rl_engine.reference.norm import k31_rmsnorm as k31_ref
from rl_engine.reference.norm.rms_norm import shape_invariant_rstd

K31_KERNEL_ID = "csrc/cuda/norm/k31_rmsnorm.cu:fwd_kernel+bwd_dx_kernel"
CUDA_KERNEL_ID = "csrc/cuda/norm/rmsnorm.cu:rmsnorm_fwd_kernel+rmsnorm_bwd_dx_kernel"
IMPLS = ("k31", "k31_golden", "cuda", "golden")
PROFILES = {
    "k31": k31_ref.K31_RMSNORM_PROFILE,
    "k31_golden": k31_ref.K31_RMSNORM_PROFILE,
    "cuda": "rmsnorm-row-tree-v1",
    "golden": "rmsnorm-shape-invariant-reference",
}


@functools.lru_cache(maxsize=None)
def _ones_fp32(hidden: int, device: torch.device) -> Tensor:
    return torch.ones(hidden, dtype=torch.float32, device=device)


def _reduce_rows(rows: Tensor) -> Tensor:
    from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

    return reduce_rows_fp32(rows)


@functools.lru_cache(maxsize=None)
def _cuda_ext(name: str):
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    if not (_EXT_AVAILABLE and hasattr(_C, name)):
        raise RuntimeError(f"the compiled extension has no {name}; rebuild rl_engine._C")
    if torch.version.hip is not None:
        raise RuntimeError("item 08 qualifies the CUDA kernels only; ROCm is a separate gate")
    return _C


# --------------------------------------------------------------------------- k31-rmsnorm-v1


class _K31RMSNorm(torch.autograd.Function):
    """Shared autograd for the CUDA kernel and its golden; ``backend`` picks the arithmetic."""

    @staticmethod
    def forward(ctx, x2d: Tensor, weight: Tensor, eps: float, rtw: bool, backend: str):
        if backend == "cuda":
            y, rstd = _cuda_ext("k31_rmsnorm_forward").k31_rmsnorm_forward(
                x2d, weight.contiguous(), float(eps), bool(rtw)
            )
        else:
            y, rstd = k31_ref.forward(x2d, weight, float(eps), bool(rtw))
        ctx.rtw, ctx.backend = bool(rtw), backend
        ctx.save_for_backward(x2d, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        dy = grad_out.contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            if ctx.backend == "cuda":
                dx = _cuda_ext("k31_rmsnorm_backward_dx").k31_rmsnorm_backward_dx(
                    dy, x2d, weight.contiguous(), rstd, ctx.rtw
                )
            else:
                dx = k31_ref.backward_dx(dy, x2d, weight, rstd, ctx.rtw)
        if ctx.needs_input_grad[1]:
            rows = k31_ref.weight_grad_rows(dy, x2d, rstd, ctx.rtw)
            dw = _reduce_rows(rows).to(weight.dtype)
        return dx, dw, None, None, None


# --------------------------------------------------------------------------- rmsnorm-row-tree-v1


class _ContractRMSNormCuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d: Tensor, weight: Tensor, eps: float, cast_order: str):
        _C = _cuda_ext("rmsnorm_forward")
        hidden = x2d.shape[1]
        if cast_order == "fp32_epilogue":
            y, rstd = _C.rmsnorm_forward(x2d, weight.contiguous(), float(eps))
            normed = None
        else:
            # x * rstd * 1.0f is exactly x * rstd, so the kernel output is bf16(x * rstd).
            normed, rstd = _C.rmsnorm_forward(x2d, _ones_fp32(hidden, x2d.device), float(eps))
            y = normed * weight  # one correctly rounded BF16 product per element
        ctx.cast_order = cast_order
        ctx.save_for_backward(x2d, weight, rstd, normed)
        return y

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        _C = _cuda_ext("rmsnorm_backward_dx")
        x2d, weight, rstd, normed = ctx.saved_tensors
        dy = grad_out.contiguous()
        dx = dw = None
        if ctx.cast_order == "fp32_epilogue":
            if ctx.needs_input_grad[0]:
                dx = _C.rmsnorm_backward_dx(dy, x2d, weight.contiguous(), rstd)
            if ctx.needs_input_grad[1]:
                rows = dy.float() * x2d.float() * rstd.float().unsqueeze(-1)
                dw = _reduce_rows(rows).to(weight.dtype)
        else:
            if ctx.needs_input_grad[0]:
                dnormed = (dy * weight).contiguous()  # same BF16 rounding as autograd of w * n
                dx = _C.rmsnorm_backward_dx(
                    dnormed, x2d, _ones_fp32(x2d.shape[1], x2d.device), rstd
                )
            if ctx.needs_input_grad[1]:
                dw = _reduce_rows(dy.float() * normed.float()).to(weight.dtype)
        return dx, dw, None, None


def _golden(x: Tensor, weight: Tensor, eps: float, cast_order: str) -> Tensor:
    if x.numel() == 0:
        return (x.float() * weight.float()).to(x.dtype)  # empty, keeps the autograd graph
    x32 = x.float()
    rstd = shape_invariant_rstd(x32, eps).unsqueeze(-1)
    if cast_order == "fp32_epilogue":
        return (x32 * rstd * weight.float()).to(x.dtype)
    normed = (x32 * rstd).to(x.dtype)
    # A BF16 x BF16 product is exact in FP32, so this is byte-equal to ``weight * normed`` in
    # BF16, while autograd keeps the weight gradient in FP32 (the contract's dW definition).
    return (weight.float() * normed.float()).to(x.dtype)


# --------------------------------------------------------------------------- entry point


def contract_rms_norm(
    x: Tensor,
    weight: Tensor,
    *,
    contract: RMSNormContract,
    impl: str = "k31",
    validate: bool = True,
) -> Tensor:
    """``x [..., H]`` -> ``[..., H]`` in ``contract.act_dtype``; differentiable in x and weight.

    CUDA implementations require the compiled extension and a CUDA tensor and never fall back
    silently; the golden implementations run anywhere.
    """
    if impl not in IMPLS:
        raise ValueError(f"impl must be one of {IMPLS}, got {impl!r}")
    if validate:
        contract.validate(x, weight)
    eps, order = float(contract.eps), contract.cast_order
    if impl == "golden":
        return _golden(x, weight, eps, order)
    if impl in ("k31", "cuda") and not x.is_cuda:
        # Before the empty fast path: an empty CPU tensor must not slip past the guard.
        raise RuntimeError(f"impl={impl!r} needs a CUDA tensor")
    shape = x.shape
    x2d = x.reshape(-1, contract.hidden)
    if x2d.shape[0] == 0:
        return _golden(x, weight, eps, order)  # empty: no kernel launch
    if impl in ("k31", "k31_golden"):
        if contract.act_dtype != torch.bfloat16 or contract.weight_dtype != torch.bfloat16:
            raise ValueError("k31-rmsnorm-v1 is qualified for BF16 activations and weights only")
        k31_ref.check_hidden(contract.hidden)
        backend = "cuda" if impl == "k31" else "golden"
        rtw = order == "round_then_weight"
        needs_grad = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
        if backend == "cuda" and not needs_grad:
            # Inference / rollout fast path: one kernel launch, no autograd node.
            y = _cuda_ext("k31_rmsnorm_forward").k31_rmsnorm_forward(
                x2d.contiguous(), weight.contiguous(), eps, rtw
            )[0]
        else:
            y = _K31RMSNorm.apply(x2d.contiguous(), weight, eps, rtw, backend)
    else:
        y = _ContractRMSNormCuda.apply(x2d.contiguous(), weight, eps, order)
    return y.reshape(shape)


__all__ = ["CUDA_KERNEL_ID", "IMPLS", "K31_KERNEL_ID", "PROFILES", "contract_rms_norm"]
