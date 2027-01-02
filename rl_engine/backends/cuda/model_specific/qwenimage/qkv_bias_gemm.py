# SPDX-License-Identifier: Apache-2.0
"""Unsharded Qwen-Image QKV with the shared strict CUDA linear kernels."""

import torch
from torch.autograd.function import once_differentiable

from rl_engine.backends.cuda.model_specific.qwenimage.adaln_mod_projection import (
    aligned,
    require_device,
    require_extension,
)
from rl_engine.backends.extension import _C
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.canonical_backward import active_session
from rl_engine.reference.model_specific.qwenimage.qkv_bias_gemm import validate_qkv

_NAME = "qwenimage_qkv_bias_gemm"
_CONTRACT = "qwenimage-ws1-qkv-det-linear-v1"


class _QKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, keys, parameter_id):
        ctx.save_for_backward(x, weight)
        ctx.session = active_session()
        if any(ctx.needs_input_grad[1:3]):
            if ctx.session is None:
                raise RuntimeError("trainable QKV parameters require a canonical backward session")
            if keys is None or not isinstance(parameter_id, str) or not parameter_id.strip():
                raise ValueError("trainable QKV parameters require logical_keys and parameter_id")
            # A caller may reuse the metadata buffer for the next microbatch.
            keys = keys.clone()
        # Failed launches must not leave orphaned rows in the session.
        output = _C.qwenimage_det_linear_forward(x, weight, bias, 0, False)[0]
        if any(ctx.needs_input_grad[1:3]):
            if ctx.needs_input_grad[1]:
                ctx.wid = parameter_id + ".weight"
                ctx.ws = ctx.session.register(ctx.wid, keys)
            if ctx.needs_input_grad[2]:
                ctx.bid = parameter_id + ".bias"
                ctx.bs = ctx.session.register(ctx.bid, keys)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = dw = db = None
        executed = []
        if ctx.needs_input_grad[0]:
            # Bound the [144,rows,3072] FP32 partials to 216 MiB per call.
            dx = torch.empty_like(x)
            for dst, g in zip(dx.split(128), grad.split(128), strict=True):
                dst.copy_(
                    _C.qwenimage_det_linear_backward_input(aligned(g.float()), weight, x.dtype)
                )
            executed.append("backward_input")
        if ctx.needs_input_grad[1]:

            def reduce_weight(rows, grads):
                executed.append("backward_weight")
                return _C.qwenimage_det_linear_backward_weight(
                    aligned(grads.float()), aligned(rows), weight.dtype, False
                )[0]

            dw = ctx.session.submit_linear(ctx.wid, ctx.ws, x, grad, reduce_weight)
        if ctx.needs_input_grad[2]:

            def reduce_bias(grads):
                if not len(grads):
                    raise RuntimeError(f"no active logical rows for {ctx.bid}")
                executed.append("backward_bias")
                return _C.qwenimage_det_linear_backward_bias(aligned(grads.float()), x.dtype)

            db = ctx.session.submit_rows(ctx.bid, ctx.bs, grad, reduce_bias)
        if executed:
            record_backward(
                _NAME,
                kernel_id="+".join("rl_engine._C.qwenimage_det_linear_" + s for s in executed),
                impl=_CONTRACT,
                family="cuda",
            )
        return dx, dw, db, None, None


class QwenImageQKVBiasGemmCudaOp:
    """Call separately for image and text with distinct parameter IDs."""

    op_class = "reduction"
    kernel_id = "rl_engine._C.qwenimage_det_linear_forward"

    def __init__(self):
        require_extension()

    def forward(self, x, weight, bias, *, logical_keys=None, parameter_id=None):
        validate_qkv(x, weight, bias)
        require_device(x)
        if logical_keys is not None and (
            logical_keys.device != x.device
            or logical_keys.dtype != torch.int64
            or logical_keys.shape not in ((len(x), 2), (len(x), 3))
        ):
            raise ValueError("logical_keys must be int64 [M,2] or [M,3] on the input device")
        x, weight, bias = aligned(x), aligned(weight), aligned(bias)
        if not torch.is_grad_enabled():
            return _C.qwenimage_det_linear_forward(x, weight, bias, 0, False)[0]
        return _QKV.apply(x, weight, bias, logical_keys, parameter_id)

    __call__ = forward

    def implementation_info(self, x, weight, bias, **kwargs):
        validate_qkv(x, weight, bias)
        require_device(x)
        return dict(
            operator=_NAME,
            requested_backend="cuda",
            actual_backend="cuda",
            fallback=False,
            kernel_id=self.kernel_id,
            contract=_CONTRACT,
            execution_dtype=str(x.dtype),
            accumulation_dtype="float32",
            packing="Q;K;V",
            parameter_gradient="canonical logical rows",
        )
