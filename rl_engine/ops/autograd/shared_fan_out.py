# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One tensor for many consumers, with a gradient sum in a fixed order."""

from __future__ import annotations

import torch

from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class _FanOut(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, count):
        return tuple(value.view_as(value) for _ in range(count))

    @staticmethod
    def backward(ctx, *grads):
        if torch.is_grad_enabled():  # create_graph: the compiled reduction has no autograd
            total = sum(grad.float() for grad in grads)  # from 0: the same left fold
        else:
            total = reduce_rows_fp32(torch.stack(grads))
        return total.to(grads[0].dtype), None


def fan_out(value: torch.Tensor, count: int) -> tuple[torch.Tensor, ...]:
    """Return ``count`` views of ``value``, one for each consumer.

    The gradient of ``value`` is the FP32 left fold of the output gradients in
    index order, rounded once to the dtype of ``value``. The order in which the
    backward reaches the consumers does not change it, provided that each output
    has one consumer: autograd adds the gradients of one output by itself.

    The views share the memory of ``value``: do not write into them.

    All ``count`` gradients are held until the last one arrives. An output
    without a gradient counts as zeros and is not reported; the caller checks
    that every consumer gives one.
    """

    if value.dtype not in _DTYPES:
        raise TypeError(f"value must be bf16, fp16 or fp32, got {value.dtype}")
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, got {count!r}")
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    return _FanOut.apply(value, count)


__all__ = ["fan_out"]
