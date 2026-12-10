# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA H3 gated residual (RFC #420 ``adaln_gate_residual``)."""

from __future__ import annotations

import torch

from rl_engine.backends.cuda.model_specific.minimax_h3.adaln_row_gather import (
    _check_repeats,
    _repeat_positions,
    _segment_tiles,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.minimax_h3.gate_residual import validate_h3_gate_residual

KERNEL_ID = "rl_engine._C.h3_gate_residual_forward"
BACKWARD_IMPL = "exact_dy_sorted_segment_dgate"
BACKWARD_KERNEL_ID = "torch.argsort[stable]+rl_engine._C.h3_gate_residual_backward"


def h3_gate_residual_available() -> bool:
    return bool(
        _EXT_AVAILABLE
        and hasattr(_C, "h3_gate_residual_forward")
        and hasattr(_C, "h3_gate_residual_backward")
    )


class _H3GateResidualCuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, y, gate, index):
        hidden = residual.shape[-1]
        res2 = residual.contiguous().view(-1, hidden)
        y2 = y.contiguous().view(-1, hidden)
        out = _C.h3_gate_residual_forward(res2, y2, gate, index)
        ctx.save_for_backward(y2, gate, index)
        # validate_h3_gate_residual makes y and residual one shape; each gradient is still viewed
        # as the shape of its own input.
        ctx.residual_shape, ctx.y_shape = residual.shape, y.shape
        return out.view(residual.shape)

    @staticmethod
    def backward(ctx, grad):
        y2, gate, index = ctx.saved_tensors
        g2 = grad.contiguous().view_as(y2)
        # The cotangent has the output's shape, which is the residual's; the residual's VJP is that
        # cotangent itself. reshape (not view) so a non-contiguous gradient is accepted. A residual
        # that needs no gradient (a frozen skip path) gets none.
        d_residual = grad.reshape(ctx.residual_shape) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[2]:
            # the gate table needs no gradient (a frozen AdaLN projection): skip the sorted
            # segment sum; dy is the same launch of the same kernel as below, so the same bytes
            _check_repeats(index, y2.shape[0])  # the full backward's refusal
            dy = _C.h3_gate_residual_backward_dy(g2, gate, index)
            record_backward(
                "adaln_gate_residual",
                kernel_id="rl_engine._C.h3_gate_residual_backward_dy",
                impl="row_local_dy",
                family="cuda",
            )
            return d_residual, dy.view(ctx.y_shape), None, None
        positions = _repeat_positions(index, y2.shape[0])
        tiles = _segment_tiles(positions, gate.shape[0])
        dy, dgate = _C.h3_gate_residual_backward(g2, y2, gate, index, *tiles)
        record_backward(
            "adaln_gate_residual", kernel_id=BACKWARD_KERNEL_ID, impl=BACKWARD_IMPL, family="cuda"
        )
        return d_residual, dy.view(ctx.y_shape), dgate, None


class H3GateResidualCudaOp:
    """CUDA candidate: ``residual + gate[index] * y`` in one elementwise pass.

    The gate row is gathered in the kernel from the AdaLN table view, and the
    two roundings match the eager expression, so the output is bitwise equal
    to diffusers. ``dy`` is bitwise equal to the eager VJP; ``dgate`` is a
    deterministic FP32 segment sum instead of ``index_select``'s BF16 atomics.
    """

    op_class = "reduction"
    kernel_id = KERNEL_ID
    backward_impl = BACKWARD_IMPL

    def __init__(self) -> None:
        if not h3_gate_residual_available():
            raise RuntimeError(
                "rl_engine._C lacks h3_gate_residual_*; rebuild with csrc/cuda/h3/gate_residual.cu"
            )

    def __call__(self, residual, y, gate, index, *, check_range: bool = True):
        return self.forward(residual, y, gate, index, check_range=check_range)

    def forward(self, residual, y, gate, index, *, check_range: bool = True):
        validate_h3_gate_residual(residual, y, gate, index, check_range=check_range)
        if not residual.is_cuda:
            raise ValueError("H3GateResidualCudaOp needs CUDA tensors")
        # A view of a wider table (``table.view(R, 6, H)[:, 2]``: unit column stride, row stride 6H)
        # goes to the kernel as it is, which indexes rows by the stride. Anything that is not a
        # table of dense rows (non-unit columns, or rows that overlap because the stride is below
        # H, as for an expanded table) is copied first.
        if gate.stride(1) != 1 or (gate.shape[0] > 1 and gate.stride(0) < gate.shape[1]):
            gate = gate.contiguous()
        return _H3GateResidualCuda.apply(residual, y, gate, index.contiguous())

    def forward_fp32(self, residual, y, gate, index):
        return self.forward(residual, y, gate, index).float()
