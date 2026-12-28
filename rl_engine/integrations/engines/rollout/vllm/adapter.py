# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM-side operator boundary owned by RL-Kernel."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.runtime.plan import IntegrationPlan


def run_best_effort_cleanup(
    callbacks: Iterable[Callable[[], None]],
    *,
    label: str = "cleanup",
) -> None:
    """Run callbacks in LIFO order, isolating every error including BaseException.

    Every lightweight in-memory rollback step still executes even if an earlier
    callback raises an Exception or BaseException (e.g. KeyboardInterrupt).
    Re-raises the first non-Exception BaseException immediately without
    downgrading it; otherwise re-raises a single Exception directly or wraps
    multiple Exceptions in RuntimeError chained from the first.
    """

    base_exc: BaseException | None = None
    errors: list[Exception] = []
    for callback in reversed(tuple(callbacks)):
        try:
            callback()
        except Exception as exc:
            errors.append(exc)
        except BaseException as exc:
            if base_exc is None:
                base_exc = exc
    if base_exc is not None:
        raise base_exc
    if len(errors) == 1:
        raise errors[0]
    if len(errors) > 1:
        details = "; ".join(f"{type(err).__name__}: {err}" for err in errors)
        raise RuntimeError(f"{label} encountered {len(errors)} errors: {details}") from errors[0]


class BestEffortUndoStack:
    """ExitStack-compatible LIFO undo stack using BaseException-safe cleanup."""

    def __init__(self, *, label: str = "rollback") -> None:
        self._label = label
        self._callbacks: list[Callable[[], None]] = []

    def callback(
        self, func: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Callable[..., Any]:
        self._callbacks.append(lambda: func(*args, **kwargs))
        return func

    def pop_all(self) -> BestEffortUndoStack:
        transferred = BestEffortUndoStack(label=self._label)
        transferred._callbacks = self._callbacks
        self._callbacks = []
        return transferred

    def close(self) -> None:
        callbacks = self._callbacks
        self._callbacks = []
        run_best_effort_cleanup(callbacks, label=self._label)

    def __enter__(self) -> BestEffortUndoStack:
        return self

    def __exit__(self, _exc_type: Any, exc: Any, _tb: Any) -> bool:
        if exc is not None and not isinstance(exc, Exception):
            try:
                self.close()
            except Exception:
                pass
            return False
        self.close()
        return False


class VllmIntegration(FrameworkOperatorIntegration):
    def __init__(
        self,
        plan: IntegrationPlan,
        *,
        rl_kernel_operators: Mapping[str, Callable[..., Any]],
    ) -> None:
        super().__init__(
            framework="vllm",
            target="rollout",
            plan=plan,
            rl_kernel_operators=rl_kernel_operators,
        )
        self._uninstall_callbacks: list[Callable[[], None]] = []

    def register_uninstall(self, callback: Callable[[], None]) -> None:
        if not callable(callback):
            raise TypeError("uninstall callback must be callable")
        self._uninstall_callbacks.append(callback)

    def uninstall(self) -> None:
        callbacks = self._uninstall_callbacks
        self._uninstall_callbacks = []
        run_best_effort_cleanup(callbacks, label="vLLM integration uninstall")

    def attention(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("attention", native, *args, **kwargs)

    def ffn(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("ffn", native, *args, **kwargs)

    def logp(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("logp", native, *args, **kwargs)


__all__ = ["BestEffortUndoStack", "VllmIntegration", "run_best_effort_cleanup"]
