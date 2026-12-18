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
  ``TorchDispatchMode`` and no ``TorchFunctionMode`` is active;
- no forward-mode AD level is active (no dual tensors can reach the body);
- every tensor is exactly ``torch.Tensor`` or ``torch.nn.Parameter``, or a
  subclass registered with :func:`register_dispatch_transparent_type` whose
  overrides were checked to change nothing: a subclass may override
  ``__torch_function__`` or ``__torch_dispatch__``, which the op path would
  run and the body would skip;
- no tensor requires grad.

Callers run the body inside :func:`eager_body`, which disables subclass
``__torch_function__`` handling exactly as ``torch.nn.Parameter``'s disabled
implementation does around the op call; without it every torch op inside
the body would go through a registered subclass's override (same result,
several times the host cost).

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
_torch_function_mode_enabled: Callable[[], bool] | None = getattr(
    torch._C, "_is_torch_function_mode_enabled", None
)
_disable_torch_function_subclass: Callable[[], Any] | None = getattr(
    torch._C, "DisableTorchFunctionSubclass", None
)
_HAS_FORWARD_AD_LEVEL = isinstance(getattr(_forward_ad, "_current_level", None), int)
_FAST_PATH_AVAILABLE = (
    _current_dispatch_mode is not None
    and _get_dispatch_mode is not None
    and len(_INFRA_MODE_KEYS) == 3
    and _is_compiling is not None
    and _increment_version is not None
    and _HAS_FORWARD_AD_LEVEL
    and _torch_function_mode_enabled is not None
    and _disable_torch_function_subclass is not None
)
_DISABLED_TORCH_DISPATCH = torch.Tensor.__dict__["__torch_dispatch__"]

# Verdict per concrete type. A subclass is never assumed transparent: it must
# descend from a registered root, inherit the root's overrides unchanged and
# pass the forwarding check below.
_TYPE_ALLOWED: dict[type, bool] = {torch.Tensor: True, torch.nn.Parameter: True}
_TRANSPARENT_ROOTS: list[type] = []


def _resolved(cls: type, name: str) -> Any:
    for klass in cls.__mro__:
        if name in klass.__dict__:
            return klass.__dict__[name]
    return None


def _forwards_unchanged(cls: type) -> bool:
    """``cls.__torch_function__`` calls ``func`` once, with the same arguments,
    and returns its result as is (no re-wrapping into ``cls``).

    That is what ``torch.nn.Parameter``'s disabled implementation does, and
    then calling a custom op with a ``cls`` tensor runs the op exactly as
    with a plain tensor.
    """

    result = torch.empty(0)
    args = (object(), result)
    kwargs = {"key": object()}
    seen: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def probe(*call_args: Any, **call_kwargs: Any) -> torch.Tensor:
        seen.append((call_args, call_kwargs))
        return result

    try:
        torch_function = getattr(cls, "__torch_function__")
        out = torch_function(probe, (cls,), args, dict(kwargs))
    except Exception:
        return False
    if out is not result or type(out) is not torch.Tensor or len(seen) != 1:
        return False
    call_args, call_kwargs = seen[0]
    return (
        len(call_args) == len(args)
        and all(a is b for a, b in zip(call_args, args))
        and call_kwargs.keys() == kwargs.keys()
        and call_kwargs["key"] is kwargs["key"]
    )


def _type_allowed(cls: type) -> bool:
    allowed = _TYPE_ALLOWED.get(cls)
    if allowed is None:
        allowed = _resolved(cls, "__torch_dispatch__") is _DISABLED_TORCH_DISPATCH and any(
            issubclass(cls, root)
            and _resolved(cls, "__torch_function__") is _resolved(root, "__torch_function__")
            for root in _TRANSPARENT_ROOTS
        )
        allowed = allowed and _forwards_unchanged(cls)
        _TYPE_ALLOWED[cls] = allowed
    return allowed


def register_dispatch_transparent_type(cls: type) -> bool:
    """Let ``cls`` (and subclasses that do not override again) take the fast path.

    Only for a tensor subclass whose ``__torch_function__`` merely forwards
    (vLLM's parameter classes forward to ``torch.nn.Parameter``'s disabled
    implementation) and which does not override ``__torch_dispatch__``. Both
    are checked here and again for each concrete subclass; returns False and
    registers nothing if ``cls`` does not qualify.
    """

    if not (
        isinstance(cls, type)
        and issubclass(cls, torch.Tensor)
        and _resolved(cls, "__torch_dispatch__") is _DISABLED_TORCH_DISPATCH
        and _forwards_unchanged(cls)
    ):
        return False
    if cls not in _TRANSPARENT_ROOTS:
        _TRANSPARENT_ROOTS.append(cls)
        for known, allowed in list(_TYPE_ALLOWED.items()):
            if not allowed:
                del _TYPE_ALLOWED[known]
    _TYPE_ALLOWED[cls] = True  # checked just above
    return True


def direct_call_allowed(*tensors: torch.Tensor | None) -> bool:
    """Return True when calling a custom op's body equals calling the op."""

    if not _FAST_PATH_AVAILABLE:
        return False
    assert _is_compiling is not None and _current_dispatch_mode is not None
    assert _get_dispatch_mode is not None and _disable_torch_function_subclass is not None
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
    assert _torch_function_mode_enabled is not None
    if _torch_function_mode_enabled():
        return False
    for tensor in tensors:
        if tensor is None:
            continue
        cls = type(tensor)
        if cls is torch.Tensor or cls is torch.nn.Parameter:
            if tensor.requires_grad:
                return False
        elif not _type_allowed(cls):
            return False
        else:
            # Reading the flag would itself go through the subclass override.
            with _disable_torch_function_subclass():
                if tensor.requires_grad:
                    return False
    return True


def eager_body() -> Any:
    """Context for running an op body after :func:`direct_call_allowed`.

    The op path, given a registered subclass, ends in ``torch.nn.Parameter``'s
    disabled ``__torch_function__``, which runs the op under this same guard.
    With plain tensors the guard changes nothing.
    """

    assert _disable_torch_function_subclass is not None
    return _disable_torch_function_subclass()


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


__all__ = [
    "direct_call_allowed",
    "eager_body",
    "record_inplace_mutation",
    "register_dispatch_transparent_type",
]
