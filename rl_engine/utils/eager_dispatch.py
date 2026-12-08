# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Skip ``torch.library`` dispatch when a custom op is called eagerly.

Strict rollout ops are registered as ``torch.library.custom_op`` so that
``torch.compile`` and CUDA-graph capture see one opaque node. Called eagerly
(vLLM runs every prefill-carrying step eagerly under ``FULL_DECODE_ONLY``,
inside ``torch.inference_mode()``), the registration only adds dispatcher
work: a few microseconds of host time per call on top of a body that launches
the same kernels.

:func:`direct_call_allowed` returns True only where calling the op's Python
body is equivalent to calling the op:

- inference mode is on, so no autograd graph is recorded either way;
- nothing is being compiled or traced, and no fake/proxy/functional or user
  ``TorchDispatchMode`` is active;
- no forward-mode AD level is active (no dual tensors can reach the body);
- every tensor is exactly ``torch.Tensor`` or ``torch.nn.Parameter``: a
  subclass may override ``__torch_function__`` or ``__torch_dispatch__``,
  which the op path would run and the body would skip;
- no tensor requires grad.

The dispatcher also bumps the version counter of every argument an op
declares as mutated (its ADInplaceOrView kernel), also under inference mode
for normal tensors. The body writes through the CUDA extension, which does
not. Callers of a mutating op therefore call :func:`record_inplace_mutation`
on the mutated tensors after the body, so a tensor saved for backward by
another op and then mutated still fails at backward exactly as through the
dispatcher. Everywhere else the wrappers call the registered op.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.autograd.forward_ad as _forward_ad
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
_increment_version: Callable[[torch.Tensor], None] | None = getattr(
    torch.autograd.graph, "increment_version", None
)
_HAS_FORWARD_AD_LEVEL = isinstance(getattr(_forward_ad, "_current_level", None), int)
_FAST_PATH_AVAILABLE = (
    _current_dispatch_mode is not None
    and _get_dispatch_mode is not None
    and len(_INFRA_MODE_KEYS) == 3
    and _is_compiling is not None
    and _increment_version is not None
    and _HAS_FORWARD_AD_LEVEL
)
# Exact types only: a subclass is never assumed to be dispatch-transparent.
_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)


def direct_call_allowed(*tensors: torch.Tensor | None) -> bool:
    """Return True when calling a custom op's body equals calling the op."""

    if not _FAST_PATH_AVAILABLE:
        return False
    assert _is_compiling is not None and _current_dispatch_mode is not None
    assert _get_dispatch_mode is not None
    # First: Dynamo folds is_compiling() to True and must not trace the rest.
    if _is_compiling():
        return False
    if not torch.is_inference_mode_enabled():
        return False
    if _current_dispatch_mode() is not None:
        return False
    for key in _INFRA_MODE_KEYS:
        if _get_dispatch_mode(key) is not None:
            return False
    if _forward_ad._current_level >= 0:
        return False
    for tensor in tensors:
        if tensor is None:
            continue
        if type(tensor) not in _PLAIN_TENSOR_TYPES or tensor.requires_grad:
            return False
    return True


def record_inplace_mutation(*tensors: torch.Tensor) -> None:
    """Bump version counters as the dispatcher does for a mutated argument.

    Call it after running a mutating op's body directly, with exactly the
    arguments the op lists in ``mutates_args``. Inference tensors have no
    version counter (the dispatcher skips them too).
    """

    assert _increment_version is not None
    for tensor in tensors:
        if not tensor.is_inference():
            _increment_version(tensor)


__all__ = ["direct_call_allowed", "record_inplace_mutation"]
