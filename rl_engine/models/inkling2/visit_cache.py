# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini per-visit KV and convolution cache (INK-22)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def clone_visit_state_cuda(source: torch.Tensor) -> torch.Tensor:
    """Clone a CUDA KV or convolution state through the native copy kernel."""
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    if not _EXT_AVAILABLE or not hasattr(_C, "inkling2_visit_state_clone"):
        raise RuntimeError("Inkling 2 visit-state CUDA extension is unavailable")
    if not source.is_cuda or source.ndim == 0:
        raise ValueError("visit state must be a non-scalar CUDA tensor")
    if source.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("native visit-state clone supports float16, bfloat16, and float32")
    return _C.inkling2_visit_state_clone(source.contiguous())


def clone_visit_state_rocm(source: torch.Tensor) -> torch.Tensor:
    """Clone a ROCm KV or convolution state through the native HIP byte-copy kernel."""
    if torch.version.hip is None:
        raise RuntimeError("clone_visit_state_rocm requires a ROCm build of PyTorch")
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    if not _EXT_AVAILABLE or not hasattr(_C, "inkling2_visit_state_clone"):
        raise RuntimeError("Inkling 2 visit-state ROCm extension is unavailable")
    if not source.is_cuda or source.ndim == 0:
        raise ValueError("visit state must be a non-scalar ROCm tensor")
    if source.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("native visit-state clone supports float16, bfloat16, and float32")
    return _C.inkling2_visit_state_clone(source.contiguous())


@dataclass(frozen=True, order=True)
class VisitKey:
    physical_layer_id: int
    pass_index: int
    logical_visit_id: int


@dataclass
class VisitState:
    kv: torch.Tensor | None
    conv: torch.Tensor | None


class VisitStateCache:
    """Store cloned KV/conv states under physical-layer and logical-visit IDs.

    CUDA states are cloned by the native ``inkling2_visit_state_clone`` copy.
    A CUDA state that cannot take that path (extension missing or unsupported
    dtype) is cloned with ``tensor.clone()`` and recorded in :attr:`fallbacks`;
    :meth:`fallback` returns the reason string for ``VisitEvidence.record``.
    With ``strict=True`` such a state raises instead. CPU states are the
    reference path and are not counted as fallbacks.
    """

    NATIVE_BACKEND = "_C.inkling2_visit_state_clone"

    def __init__(self, *, strict: bool = False) -> None:
        self._states: dict[VisitKey, VisitState] = {}
        self.strict = strict
        self.fallbacks: list[str] = []

    def _clone_state(self, tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is None:
            return None
        if not tensor.is_cuda:
            return tensor.clone()
        reason = None
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            reason = f"torch.clone: native visit-state clone does not take {tensor.dtype}"
        else:
            from rl_engine.backends.extension import _C, _EXT_AVAILABLE

            if not _EXT_AVAILABLE or not hasattr(_C, "inkling2_visit_state_clone"):
                reason = "torch.clone: Inkling 2 visit-state CUDA extension is unavailable"
        if reason is None:
            return clone_visit_state_cuda(tensor)
        if self.strict:
            raise RuntimeError(f"strict visit cache refuses a fallback clone ({reason})")
        if reason not in self.fallbacks:
            self.fallbacks.append(reason)
        return tensor.clone()

    def fallback(self) -> str | None:
        """``None`` when every CUDA clone used the native kernel, else the reasons."""
        return "; ".join(self.fallbacks) if self.fallbacks else None

    def put(
        self,
        key: VisitKey,
        *,
        kv: torch.Tensor | None = None,
        conv: torch.Tensor | None = None,
    ) -> None:
        self._states[key] = VisitState(
            self._clone_state(kv),
            self._clone_state(conv),
        )

    def get(self, key: VisitKey) -> VisitState | None:
        state = self._states.get(key)
        if state is None:
            return None
        return VisitState(
            self._clone_state(state.kv),
            self._clone_state(state.conv),
        )

    def require(self, key: VisitKey) -> VisitState:
        state = self.get(key)
        if state is None:
            raise KeyError(f"no cached state for {key}")
        return state

    def clear_visit(self, key: VisitKey) -> None:
        self._states.pop(key, None)

    def clear_pass(self, pass_index: int) -> None:
        for key in tuple(self._states):
            if key.pass_index == pass_index:
                del self._states[key]

    def clear(self) -> None:
        self._states.clear()

    def keys(self) -> tuple[VisitKey, ...]:
        return tuple(sorted(self._states))
