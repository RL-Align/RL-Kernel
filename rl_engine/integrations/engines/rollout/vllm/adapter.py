# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM-side operator boundary owned by RL-Kernel."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from threading import RLock
from typing import Any

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.runtime.plan import IntegrationPlan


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
        self._restore_callbacks: list[Callable[[], None]] = []
        self._uninstall_lock = uninstall_lock if uninstall_lock is not None else RLock()
        self._uninstalling = False
        self._uninstalled = False

    def register_restore(self, callback: Callable[[], None]) -> None:
        if not callable(callback):
            raise TypeError("restore callback must be callable")
        with self._uninstall_lock, self._lock:
            if self._uninstalling or self._uninstalled:
                raise RuntimeError("cannot register restore callback during or after uninstall")
            self._restore_callbacks.append(callback)

    def uninstall(self) -> None:
        with self._uninstall_lock:
            with self._lock:
                if self._uninstalled:
                    return
                if self._uninstalling:
                    raise RuntimeError("vLLM integration uninstall is already in progress")
                self._uninstalling = True
            try:
                while True:
                    with self._lock:
                        if not self._restore_callbacks:
                            self._uninstalled = True
                            return
                        callback = self._restore_callbacks[-1]
                    callback()
                    with self._lock:
                        if self._restore_callbacks and self._restore_callbacks[-1] is callback:
                            self._restore_callbacks.pop()
            finally:
                with self._lock:
                    self._uninstalling = False

    def attention(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("attention", native, *args, **kwargs)

    def ffn(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("ffn", native, *args, **kwargs)

    def logp(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("logp", native, *args, **kwargs)


__all__ = ["VllmIntegration"]
