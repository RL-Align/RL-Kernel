# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM-side operator boundary owned by RL-Kernel."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.runtime.plan import IntegrationPlan


def _collect_cleanup_errors(
    callbacks: Iterable[Callable[[], None]],
) -> tuple[BaseException | None, list[Exception]]:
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
    return base_exc, errors


def _format_cleanup_errors(errors: Iterable[BaseException]) -> str:
    return "; ".join(f"{type(err).__name__}: {err}" for err in errors)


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

    base_exc, errors = _collect_cleanup_errors(callbacks)
    if base_exc is not None:
        raise base_exc
    if len(errors) == 1:
        raise errors[0]
    if len(errors) > 1:
        details = _format_cleanup_errors(errors)
        raise RuntimeError(f"{label} encountered {len(errors)} errors: {details}") from errors[0]


def restore_patched_class_attr(
    cls: Any,
    name: str,
    installed_value: Any,
    previous: Any,
    owned: bool,
) -> None:
    """Restore or delete ``cls.<name>`` only if it still holds ``installed_value``."""

    if name not in vars(cls) or vars(cls).get(name) is not installed_value:
        return
    if owned:
        setattr(cls, name, previous)
    else:
        delattr(cls, name)


def patch_class_attr_transactional(
    undo: Any | None,
    cls: Any,
    attr: str,
    value: Any,
    *,
    marker: str | None = None,
    marker_value: Any = None,
) -> None:
    """Register guarded undo BEFORE writing ``attr`` first and ``marker`` last.

    If a BaseException (e.g. KeyboardInterrupt) interrupts before, during, or
    between the ``attr`` and ``marker`` writes, the already-registered undo
    callbacks cleanly roll back whichever writes completed (0, 1, or both)
    without ever leaving an orphan marker or clobbering external replacements.
    """

    had_attr = attr in vars(cls)
    prev_attr = vars(cls).get(attr)
    if marker is not None:
        had_marker = marker in vars(cls)
        prev_marker = vars(cls).get(marker)

    if undo is not None:
        undo.callback(restore_patched_class_attr, cls, attr, value, prev_attr, had_attr)
        if marker is not None:
            undo.callback(
                restore_patched_class_attr, cls, marker, marker_value, prev_marker, had_marker
            )

    setattr(cls, attr, value)
    if marker is not None:
        setattr(cls, marker, marker_value)


class BestEffortUndoStack:
    """ExitStack-compatible LIFO undo stack preserving original exceptions on rollback."""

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

    def __exit__(self, _exc_type: Any, exc_val: Any, _exc_tb: Any) -> bool:
        callbacks = self._callbacks
        self._callbacks = []
        if not callbacks:
            return False
        if exc_val is None:
            run_best_effort_cleanup(callbacks, label=self._label)
            return False
        # The body already failed with exc_val (Exception or BaseException):
        # run every rollback callback best-effort, never replace exc_val, and
        # attach any cleanup errors for inspection.
        base_exc, errors = _collect_cleanup_errors(callbacks)
        cleanup_errors: tuple[BaseException, ...] = (
            (base_exc, *errors) if base_exc is not None else tuple(errors)
        )
        if cleanup_errors:
            existing = getattr(exc_val, "_rlk_cleanup_errors", ())
            try:
                exc_val._rlk_cleanup_errors = (*existing, *cleanup_errors)
            except (AttributeError, TypeError):
                pass
            add_note = getattr(exc_val, "add_note", None)
            if callable(add_note):
                try:
                    add_note(
                        f"{self._label} also encountered {len(cleanup_errors)} error(s): "
                        f"{_format_cleanup_errors(cleanup_errors)}"
                    )
                except Exception:
                    pass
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


__all__ = [
    "BestEffortUndoStack",
    "VllmIntegration",
    "patch_class_attr_transactional",
    "restore_patched_class_attr",
    "run_best_effort_cleanup",
]
