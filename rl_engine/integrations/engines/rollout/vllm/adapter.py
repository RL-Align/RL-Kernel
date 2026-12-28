# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM-side operator boundary owned by RL-Kernel."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.runtime.plan import IntegrationPlan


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
        errors: list[Exception] = []
        for callback in reversed(callbacks):
            try:
                callback()
            except Exception as exc:
                errors.append(exc)
        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 1:
            details = "; ".join(f"{type(err).__name__}: {err}" for err in errors)
            raise RuntimeError(
                f"vLLM integration uninstall encountered {len(errors)} errors: {details}"
            ) from errors[0]

    def attention(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("attention", native, *args, **kwargs)

    def ffn(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("ffn", native, *args, **kwargs)

    def logp(self, native: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return self.execute("logp", native, *args, **kwargs)


__all__ = ["VllmIntegration"]
