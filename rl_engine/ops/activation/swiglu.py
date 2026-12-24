# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Explicit [F5] SwiGLU dispatch: ``silu(gate) * up`` with FP32 math, output in input dtype.

The caller names ``"cuda"``, ``"triton"`` or ``"reference"`` (PyTorch, any device); there is
no automatic fallback. Separate operands only: the strict layout keeps gate/up unfused.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Literal

from torch import Tensor

Backend = Literal["cuda", "triton", "reference"]


@cache
def _op(backend: str) -> Callable[[Tensor, Tensor], Tensor]:
    if backend == "cuda":
        from rl_engine.backends.cuda.activation.swiglu import SwiGLUCudaOp

        cuda = SwiGLUCudaOp()
        return lambda gate, up: cuda(gate, up)
    if backend == "triton":
        from rl_engine.backends.shared.triton.activation.swiglu import TritonSwiGLUOp

        triton = TritonSwiGLUOp()
        return lambda gate, up: triton(gate=gate, up=up)
    if backend == "reference":
        from rl_engine.reference.activation.swiglu import NativeSwiGLUOp

        native = NativeSwiGLUOp()
        return lambda gate, up: native(gate=gate, up=up)
    raise ValueError(f"unknown swiglu backend {backend!r}")


def swiglu(gate: Tensor, up: Tensor, *, backend: Backend) -> Tensor:
    """Differentiable ``silu(gate) * up`` for equal-shape operands."""
    return _op(backend)(gate, up)


__all__ = ["Backend", "swiglu"]
