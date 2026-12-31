# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA SwiGLU with BF16 rounding after both SiLU and multiplication."""

from functools import lru_cache

import torch
from torch import Tensor

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.activation.swiglu_two_roundings import validate_swiglu_two_roundings

_KERNELS = "rl_engine.backends.cuda.activation.swiglu_two_roundings_kernels"
SWIGLU_FORWARD = f"{_KERNELS}._forward"
SWIGLU_BACKWARD = f"{_KERNELS}._backward"
_FWD_BLOCK = 2048
_BWD_BLOCK = 512


@lru_cache(maxsize=128)
def _launcher(kernel, device, n, block, count):
    # Cache compiled code only. Each launch uses the current stream and fresh operands.
    grid = ((n + block - 1) // block, 1, 1)
    compiled = kernel.warmup(
        *([torch.bfloat16] * count), n, block, grid=grid, enable_fp_fusion=False
    )
    return compiled[grid]


def _launch(kernel, block, *tensors):
    n = tensors[0].numel()
    device = tensors[0].get_device()
    with torch.cuda.device(device):
        # Triton dtype-only warmup assumes 16-byte alignment, even for contiguous slices.
        if torch.compiler.is_compiling() or any(t.data_ptr() % 16 for t in tensors):
            grid = ((n + block - 1) // block,)
            kernel[grid](*tensors, n, BLOCK=block, enable_fp_fusion=False)
        else:
            _launcher(kernel, device, n, block, len(tensors))(*tensors, n, block)


def _apply_forward(gate, up):
    try:
        from rl_engine.backends.cuda.activation.swiglu_two_roundings_kernels import _forward
    except ImportError as exc:
        raise RuntimeError(f"swiglu_two_roundings cannot load {SWIGLU_FORWARD}") from exc

    y = torch.empty_like(gate)
    _launch(_forward, _FWD_BLOCK, gate, up, y)
    return y


class _SwiGLUTwoRoundings(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        return _apply_forward(gate, up)

    @staticmethod
    def backward(ctx, dy):
        from rl_engine.backends.cuda.activation.swiglu_two_roundings_kernels import _backward

        gate, up = ctx.saved_tensors
        dgate, dup = torch.empty_like(gate), torch.empty_like(up)
        _launch(_backward, _BWD_BLOCK, dy.contiguous(), gate, up, dgate, dup)
        record_backward(
            "swiglu", kernel_id=SWIGLU_BACKWARD, impl="swiglu_two_roundings_bwd", family="triton"
        )
        return dgate, dup


def swiglu_two_roundings(gate: Tensor, up: Tensor, *, width: int | None = None) -> Tensor:
    """Apply BF16 SiLU(gate) * up to equal-shaped [..., width] operands."""
    validate_swiglu_two_roundings(gate, up, width)
    if not gate.is_cuda or torch.version.hip is not None:
        raise ValueError("swiglu_two_roundings requires NVIDIA CUDA")
    gate, up = gate.contiguous(), up.contiguous()
    if torch.is_grad_enabled() and (gate.requires_grad or up.requires_grad):
        return _SwiGLUTwoRoundings.apply(gate, up)
    return _apply_forward(gate, up)


class SwiGLUTwoRoundingsOp:
    """Adapter for the WS1 operator harness."""

    __call__ = staticmethod(swiglu_two_roundings)
