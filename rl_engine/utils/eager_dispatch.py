# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Skip ``torch.library`` dispatch when a custom op is called eagerly.

Strict rollout ops are registered as ``torch.library.custom_op`` so that
``torch.compile`` and CUDA-graph capture see one opaque node. Called eagerly
(vLLM runs every prefill-carrying step eagerly under ``FULL_DECODE_ONLY``),
the registration only adds dispatcher work: about 9 us of host time per call
on top of a body that launches the same kernels. :func:`direct_call_allowed`
tells a wrapper when calling the op's Python body directly is equivalent to
calling the op: nothing is being traced or compiled, no fake/proxy/functional
or user dispatch mode is active, and autograd is not involved. The body runs
the same code on the same tensors either way, so results are identical.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.utils._python_dispatch as _python_dispatch

# Private PyTorch hooks, resolved defensively: a build without one of them
# simply never takes the fast path.
_current_dispatch_mode: Callable[[], Any] | None = getattr(
    _python_dispatch, "_get_current_dispatch_mode", None
)
_get_dispatch_mode: Callable[[Any], Any] | None = getattr(torch._C, "_get_dispatch_mode", None)
_MODE_KEYS = getattr(torch._C, "_TorchDispatchModeKey", None)
_INFRA_MODE_KEYS = tuple(
    getattr(_MODE_KEYS, name)
    for name in ("FAKE", "PROXY", "FUNCTIONAL")
    if hasattr(_MODE_KEYS, name)
)
_compiler = getattr(torch, "compiler", None)
_is_compiling: Callable[[], bool] | None = getattr(_compiler, "is_compiling", None)
_FAST_PATH_AVAILABLE = (
    _current_dispatch_mode is not None
    and _get_dispatch_mode is not None
    and len(_INFRA_MODE_KEYS) == 3
    and _is_compiling is not None
)


def direct_call_allowed(*tensors: torch.Tensor | None) -> bool:
    """Return True when calling a custom op's body equals calling the op."""

    if not _FAST_PATH_AVAILABLE:
        return False
    assert _is_compiling is not None and _current_dispatch_mode is not None
    assert _get_dispatch_mode is not None
    if _is_compiling():
        return False
    if _current_dispatch_mode() is not None:
        return False
    for key in _INFRA_MODE_KEYS:
        if _get_dispatch_mode(key) is not None:
            return False
    if torch.is_grad_enabled():
        for tensor in tensors:
            if tensor is not None and tensor.requires_grad:
                return False
    return True


__all__ = ["direct_call_allowed"]
