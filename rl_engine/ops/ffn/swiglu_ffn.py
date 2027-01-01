# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gated FFN whose SwiGLU rounds once (#1477, row 09)."""

from collections.abc import Callable

from torch import Tensor, bfloat16, is_grad_enabled

from rl_engine.contracts.operators.activation import SwiGLUPackedOrder


def _refuse_create_graph(_: Tensor) -> None:
    # The kernels would return a gradient without a graph and raise nothing.
    if is_grad_enabled():
        raise RuntimeError("swiglu_ffn: create_graph=True is not supported")


def swiglu_ffn(
    x: Tensor,
    project_in: Callable[[Tensor], Tensor],
    project_out: Callable[[Tensor], Tensor],
) -> Tensor:
    """Compute ``project_out(SiLU(gate) * value)`` from the two halves of ``project_in(x)``.

    ``project_in`` must return BF16 with the gate in the first half; the result of
    ``project_out`` is not checked. A backward with ``create_graph=True`` raises, except through
    a reentrant checkpoint, which hides the flag.
    """
    from rl_engine.backends.shared.triton.activation.swiglu import TritonSwiGLUOp

    packed = project_in(x)
    if packed.dtype != bfloat16:
        raise TypeError(f"swiglu_ffn: project_in must return bfloat16, got {packed.dtype}")
    try:
        hidden = TritonSwiGLUOp()(packed_input=packed, packed_order=SwiGLUPackedOrder.GATE_UP)
    except (RuntimeError, ValueError) as error:
        raise type(error)(f"swiglu_ffn: {error}") from error
    result = project_out(hidden)
    if result.requires_grad:
        result.register_hook(_refuse_create_graph)
    return result
