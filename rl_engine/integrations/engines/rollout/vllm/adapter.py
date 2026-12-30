# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM-side operator boundary owned by RL-Kernel."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from threading import RLock
from typing import Any

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.runtime.plan import IntegrationPlan


def _safe_format_exc(exc: BaseException) -> str:
    type_name = type(exc).__name__
    try:
        detail = str(exc)
    except BaseException as fmt_exc:
        detail = f"<__str__ failed with {type(fmt_exc).__name__}>"
    return f"{type_name}: {detail}"


def _format_cleanup_errors(errors: Iterable[BaseException]) -> str:
    return "; ".join(_safe_format_exc(err) for err in errors)


def _record_cleanup_error(errors: list[BaseException], exc: BaseException) -> None:
    try:
        raw_nested = getattr(exc, "_rlk_cleanup_errors", ())
        nested = tuple(raw_nested) if raw_nested else ()
    except BaseException:
        nested = ()
    try:
        is_summary = bool(getattr(exc, "_rlk_cleanup_summary", False))
    except BaseException:
        is_summary = False
    if is_summary and nested:
        errors.extend(nested)
    else:
        errors.append(exc)
        if nested:
            errors.extend(nested)


def _collect_cleanup_errors(
    callbacks: Iterable[Callable[[], None]],
) -> list[BaseException]:
    errors: list[BaseException] = []
    for callback in reversed(tuple(callbacks)):
        try:
            callback()
        except BaseException as exc:
            _record_cleanup_error(errors, exc)
    return errors


def _attach_cleanup_errors(
    target_exc: BaseException,
    cleanup_errors: Iterable[BaseException],
    *,
    label: str,
) -> None:
    try:
        existing = tuple(getattr(target_exc, "_rlk_cleanup_errors", ()))
    except BaseException:
        existing = ()
    seen_ids = {id(target_exc), *(id(err) for err in existing)}
    errs: list[BaseException] = []
    for err in cleanup_errors:
        if id(err) not in seen_ids:
            seen_ids.add(id(err))
            errs.append(err)
    if not errs:
        return
    try:
        target_exc._rlk_cleanup_errors = (*existing, *errs)  # type: ignore[attr-defined]
    except BaseException:
        pass
    try:
        add_note = getattr(target_exc, "add_note", None)
        if callable(add_note):
            summary = _format_cleanup_errors(errs)
            add_note(f"{label} also encountered {len(errs)} error(s): {summary}")
    except BaseException:
        pass


def _raise_cleanup_errors(errors: list[BaseException], *, label: str) -> None:
    if not errors:
        return
    for idx, err in enumerate(errors):
        if not isinstance(err, Exception):
            remaining = (*errors[:idx], *errors[idx + 1 :])
            _attach_cleanup_errors(err, remaining, label=label)
            raise err
    if len(errors) == 1:
        raise errors[0]
    details = _format_cleanup_errors(errors)
    summary_exc = RuntimeError(f"{label} encountered {len(errors)} errors: {details}")
    summary_exc._rlk_cleanup_summary = True  # type: ignore[attr-defined]
    _attach_cleanup_errors(summary_exc, errors, label=label)
    raise summary_exc from errors[0]


def run_best_effort_cleanup(
    callbacks: Iterable[Callable[[], None]],
    *,
    label: str = "cleanup",
) -> None:
    """Run callbacks in LIFO order, isolating every error including BaseException.

    Every lightweight in-memory rollback step still executes even if an earlier
    callback raises an Exception or BaseException (e.g. KeyboardInterrupt).
    Re-raises the first non-Exception BaseException immediately without
    downgrading it (attaching all remaining cleanup errors safely); otherwise
    re-raises a single Exception directly or wraps multiple Exceptions in
    RuntimeError chained from the first.
    """

    errors = _collect_cleanup_errors(callbacks)
    _raise_cleanup_errors(errors, label=label)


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

    Always runs inside a local BestEffortUndoStack so even when ``undo is None``
    any BaseException interrupting before, during, or between the ``attr`` and
    ``marker`` writes cleanly rolls back whichever writes completed (0, 1, or
    both) without leaving an orphan marker or clobbering external replacements.
    """

    had_attr = attr in vars(cls)
    prev_attr = vars(cls).get(attr)
    if marker is not None:
        had_marker = marker in vars(cls)
        prev_marker = vars(cls).get(marker)

    with BestEffortUndoStack(label=f"patch {cls.__name__}.{attr} rollback") as tx:
        tx.callback(restore_patched_class_attr, cls, attr, value, prev_attr, had_attr)
        if marker is not None:
            tx.callback(
                restore_patched_class_attr, cls, marker, marker_value, prev_marker, had_marker
            )
        setattr(cls, attr, value)
        if marker is not None:
            setattr(cls, marker, marker_value)
        if undo is not None:
            tx.transfer_to(undo)
        else:
            tx.pop_all()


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

    def transfer_to_registrar(self, register: Callable[[Callable[[], None]], Any]) -> None:
        """Atomically hand off callbacks to ``register`` without clearing before success.

        Shares the underlying callback list until ``register(transferred.close)``
        returns. If ``register`` raises, ``self`` still owns the list and rolls
        everything back in ``__exit__`` (draining the shared list in-place so a
        hostile registrar that registered before raising becomes a no-op).
        """

        if not self._callbacks:
            return
        transferred = BestEffortUndoStack(label=self._label)
        transferred._callbacks = self._callbacks
        register(transferred.close)
        self._callbacks = []

    def transfer_to(self, target: Any) -> None:
        self.transfer_to_registrar(target.callback)

    def pop_all(self) -> BestEffortUndoStack:
        transferred = BestEffortUndoStack(label=self._label)
        transferred._callbacks = self._callbacks
        self._callbacks = []
        return transferred

    def pop_callbacks(self) -> list[Callable[[], None]]:
        callbacks = list(self._callbacks)
        self._callbacks.clear()
        return callbacks

    def close(self) -> None:
        callbacks = list(self._callbacks)
        self._callbacks.clear()
        run_best_effort_cleanup(callbacks, label=self._label)

    def __enter__(self) -> BestEffortUndoStack:
        return self

    def __exit__(self, _exc_type: Any, exc_val: Any, _exc_tb: Any) -> bool:
        callbacks = list(self._callbacks)
        self._callbacks.clear()
        if not callbacks:
            return False
        if exc_val is None:
            run_best_effort_cleanup(callbacks, label=self._label)
            return False
        # The body already failed with exc_val (Exception or BaseException):
        # run every rollback callback best-effort, never replace exc_val, and
        # attach all cleanup errors safely for inspection.
        cleanup_errors = _collect_cleanup_errors(callbacks)
        _attach_cleanup_errors(exc_val, cleanup_errors, label=self._label)
        return False


class VllmIntegration(FrameworkOperatorIntegration):
    def __init__(
        self,
        plan: IntegrationPlan,
        *,
        rl_kernel_operators: Mapping[str, Callable[..., Any]],
        uninstall_lock: Any | None = None,
    ) -> None:
        super().__init__(
            framework="vllm",
            target="rollout",
            plan=plan,
            rl_kernel_operators=rl_kernel_operators,
        )
        self._restore_callbacks: list[tuple[Callable[[], None], bool]] = []
        self._uninstall_lock = uninstall_lock if uninstall_lock is not None else RLock()
        self._uninstalling = False
        self._uninstalled = False

    def register_restore(self, callback: Callable[[], None]) -> None:
        if not callable(callback):
            raise TypeError("restore callback must be callable")
        with self._uninstall_lock, self._lock:
            if self._uninstalling or self._uninstalled:
                raise RuntimeError("cannot register restore callback during or after uninstall")
            self._restore_callbacks.append((callback, False))

    def register_uninstall(self, callback: Callable[[], None]) -> None:
        if not callable(callback):
            raise TypeError("uninstall callback must be callable")
        with self._uninstall_lock, self._lock:
            if self._uninstalling or self._uninstalled:
                raise RuntimeError("cannot register uninstall callback during or after uninstall")
            self._restore_callbacks.append((callback, True))

    def _matches_installed_operator(
        self,
        expected: Callable[..., Any] | None,
        selected: Callable[..., Any],
    ) -> bool:
        if expected is None:
            return False
        if selected is expected:
            return True
        matcher = getattr(expected, "matches_operator", None)
        return bool(callable(matcher) and matcher(selected))

    def uninstall(self) -> None:
        errors: list[BaseException] = []
        with self._uninstall_lock:
            with self._lock:
                if self._uninstalled:
                    return
                if self._uninstalling:
                    raise RuntimeError("vLLM integration uninstall is already in progress")
                self._uninstalling = True
            draining_best_effort = False
            try:
                while True:
                    with self._lock:
                        if not self._restore_callbacks:
                            self._uninstalled = True
                            break
                        callback, best_effort = self._restore_callbacks[-1]
                    try:
                        callback()
                    except BaseException as exc:
                        if not best_effort and not draining_best_effort:
                            raise
                        draining_best_effort = True
                        _record_cleanup_error(errors, exc)
                        with self._lock:
                            if self._restore_callbacks and self._restore_callbacks[-1] == (
                                callback,
                                best_effort,
                            ):
                                self._restore_callbacks.pop()
                    else:
                        with self._lock:
                            if self._restore_callbacks and self._restore_callbacks[-1] == (
                                callback,
                                best_effort,
                            ):
                                self._restore_callbacks.pop()
            finally:
                with self._lock:
                    self._uninstalling = False
        if errors:
            _raise_cleanup_errors(errors, label="vLLM integration uninstall")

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
