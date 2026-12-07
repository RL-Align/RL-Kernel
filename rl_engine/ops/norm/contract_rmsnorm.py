# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RMSNorm under an explicit ``RMSNormContract`` (RFC #924 item 08).

No new kernel. ``impl="cuda"`` runs the existing row-per-block ``_C.rmsnorm_forward`` /
``_C.rmsnorm_backward_dx`` kernels (csrc/cuda/norm/rmsnorm.cu) and the FP32 left-fold row reducer;
``impl="golden"`` is the PyTorch reference with the shape-invariant FP32 statistic. Both honour the
contract's ``cast_order``:

* ``fp32_epilogue``: ``y = bf16(x * rstd * w)``. The CUDA kernel's native order.
* ``round_then_weight``: ``y = w * bf16(x * rstd)`` (NeMo / HF ``KimiRMSNorm``). On CUDA this runs
  the same kernel with an FP32 all-ones weight, which yields ``bf16(x * rstd)`` exactly, then one
  elementwise BF16 multiply, so the statistic and the reduction are shared by both orders.

The weight gradient is an FP32 left fold over rows in flattened token order, cast once; ``dx`` is
row-local. Neither depends on the batch composition. See docs/contracts/embedding_norm.md.
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor

from rl_engine.contracts.operators.embedding_norm import RMSNormContract
from rl_engine.reference.norm.rms_norm import shape_invariant_rstd

CUDA_KERNEL_ID = "csrc/cuda/norm/rmsnorm.cu:rmsnorm_fwd_kernel+rmsnorm_bwd_dx_kernel"


@functools.lru_cache(maxsize=None)
def _ones_fp32(hidden: int, device: torch.device) -> Tensor:
    return torch.ones(hidden, dtype=torch.float32, device=device)


def _reduce_rows(rows: Tensor) -> Tensor:
    from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

    return reduce_rows_fp32(rows)


class _ContractRMSNormCuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d: Tensor, weight: Tensor, eps: float, cast_order: str):
        from rl_engine.backends.extension import _C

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
        from rl_engine.backends.extension import _C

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


def contract_rms_norm(
    x: Tensor,
    weight: Tensor,
    *,
    contract: RMSNormContract,
    impl: str = "cuda",
    validate: bool = True,
) -> Tensor:
    """``x [..., H]`` -> ``[..., H]`` in ``contract.act_dtype``; differentiable in x and weight.

    ``impl="cuda"`` requires the compiled extension and a CUDA tensor (no silent fallback);
    ``impl="golden"`` runs anywhere.
    """
    if validate:
        contract.validate(x, weight)
    eps, order = float(contract.eps), contract.cast_order
    if impl == "golden":
        return _golden(x, weight, eps, order)
    if impl != "cuda":
        raise ValueError("impl must be 'cuda' or 'golden'")
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    if not (x.is_cuda and _EXT_AVAILABLE and hasattr(_C, "rmsnorm_forward")):
        raise RuntimeError("impl='cuda' needs a CUDA tensor and the compiled rmsnorm kernels")
    if torch.version.hip is not None:
        raise RuntimeError("item 08 qualifies the CUDA kernels only; ROCm is a separate gate")
    shape = x.shape
    x2d = x.reshape(-1, contract.hidden).contiguous()
    if x2d.shape[0] == 0:
        return _golden(x, weight, eps, order)  # empty: no kernel launch
    y = _ContractRMSNormCuda.apply(x2d, weight, eps, order)
    return y.reshape(shape)


__all__ = ["CUDA_KERNEL_ID", "contract_rms_norm"]
