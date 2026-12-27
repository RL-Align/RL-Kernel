# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Affine LayerNorm for Wan's CUDA cross-attention input."""

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.canonical_backward import active_session
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32


def _reduce(rows, reduction):
    if reduction == "serial":
        return reduce_rows_fp32(rows)
    return _C.affine_layernorm_reduce(rows, reduction == "blocked")


class _AffineLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps, reduction, keys, parameter_id):
        y, stats = _C.affine_layernorm_forward(x, weight, bias, eps)
        ctx.save_for_backward(x, weight, stats)
        ctx.reduction = reduction
        ctx.session = None
        if keys is not None and any(ctx.needs_input_grad[1:3]):
            ctx.session = active_session()
            if ctx.session is None:
                raise RuntimeError("logical_keys require an active canonical backward session")
            ctx.parameter_id = parameter_id
            ctx.slot = ctx.session.register(parameter_id, keys, reduction_profile=reduction)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, stats = ctx.saved_tensors
        need_params = any(ctx.needs_input_grad[1:3])
        direct = ctx.reduction == "direct"
        dy = grad_output.contiguous()
        dx, rows = _C.affine_layernorm_backward(dy, x, weight, stats, need_params and not direct)
        kernels = "rl_engine._C.affine_layernorm_backward"
        dw = db = None
        if need_params:
            if direct:
                if ctx.session is None:
                    reduced = _C.affine_layernorm_direct([x], [dy], [stats], None)
                else:
                    pending = ctx.session.submit_sources(ctx.parameter_id, ctx.slot, (x, dy, stats))
                    reduced = None
                    if pending is not None:
                        batches, order = pending
                        xs, dys, saved = zip(*batches, strict=True)
                        reduced = _C.affine_layernorm_direct(
                            list(xs), list(dys), list(saved), order
                        )
            elif ctx.session is None:
                reduced = _reduce(rows, ctx.reduction)
            else:
                # One shared permutation, one global reduction, no per-microbatch cast.
                reduced = ctx.session.submit_rows(
                    ctx.parameter_id, ctx.slot, rows, lambda r: _reduce(r, ctx.reduction)
                )
            if reduced is not None:
                dw, db = reduced.to(weight.dtype).chunk(2)
                reducer = {
                    "serial": "reduce_rows_fp32_left_fold",
                    "direct": "affine_layernorm_direct",
                }.get(ctx.reduction, "affine_layernorm_reduce")
                kernels += "+rl_engine._C." + reducer
        record_backward(
            "affine_layernorm",
            kernel_id=kernels,
            impl=f"cuda_affine_layernorm_{ctx.reduction}",
            family="cuda",
        )
        return dx, dw, db, None, None, None, None


def affine_layernorm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
    *,
    reduction: str = "direct",
    logical_keys: torch.Tensor | None = None,
    parameter_id: str | None = None,
) -> torch.Tensor:
    """Normalize [..., H] with same-dtype BF16 or FP32 parameters [H].

    serial, ordered and direct preserve the ascending FP32 left fold.
    The default direct path recomputes each term from saved statistics
    without a per-row parameter-gradient buffer. The blocked path folds
    consecutive tiles of 256 logical rows, then their FP32 partials. The two
    trees are distinct numerical profiles. Use the same profile in every
    microbatch. For a shared parameter pair, pass a unique parameter_id and
    distinct logical keys in a canonical session, with all forwards first.
    Without keys the input is already in logical order.
    """
    if (
        not _EXT_AVAILABLE
        or not hasattr(_C, "affine_layernorm_forward")
        or (reduction == "direct" and not hasattr(_C, "affine_layernorm_direct"))
    ):
        raise RuntimeError("rebuild rl_engine._C with affine_layernorm.cu")
    if x.ndim == 0 or not x.shape[-1]:
        raise ValueError("expected a nonempty hidden dimension")
    if reduction not in ("serial", "ordered", "direct", "blocked"):
        raise ValueError("reduction must be serial, ordered, direct or blocked")
    if (logical_keys is None) != (parameter_id is None):
        raise ValueError("provide logical_keys and parameter_id together")
    rows = x.contiguous().view(-1, x.shape[-1])
    if logical_keys is not None and (
        logical_keys.device != x.device
        or logical_keys.dtype not in (torch.int32, torch.int64)
        or logical_keys.ndim != 2
        or logical_keys.shape[0] != rows.shape[0]
        or logical_keys.shape[1] not in (2, 3)
    ):
        raise ValueError("expected integer logical_keys [rows, 2 or 3] on the input device")
    return _AffineLayerNorm.apply(
        rows,
        weight.contiguous(),
        bias.contiguous(),
        float(eps),
        reduction,
        logical_keys,
        parameter_id,
    ).view_as(x)
