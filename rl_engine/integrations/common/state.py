# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Process-local framework integration state.

Ray actors and vLLM workers are separate processes, so each process owns one
integration object and emits its own readback file.  Keeping the registry here
also lets the Vime logprob provider join the same Megatron call accounting as
the Attention and FFN hooks.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import RLock
from typing import Literal

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration

FrameworkName = Literal["megatron", "vllm"]

_ACTIVE: dict[FrameworkName, FrameworkOperatorIntegration] = {}
_LOCK = RLock()


@dataclass
class MegatronInstallTransaction:
    tx_pid: int
    integration: FrameworkOperatorIntegration | None = None
    write_initial_readback: bool = False
    undo_actions: list[Callable[[], None]] = field(default_factory=list)
    after_publish: Callable[[], None] | None = None
    committed: bool = False

    def check_owner(self) -> None:
        if pending_megatron_install.get() is not self:
            raise RuntimeError("Megatron install transaction is no longer active")

    def add_undo(self, undo: Callable[[], None]) -> None:
        self.check_owner()
        self.undo_actions.append(undo)

    def patch_attribute(self, owner: object, name: str, value: object) -> None:
        attributes = vars(owner)
        owned = name in attributes
        original = attributes.get(name)

        def undo() -> None:
            if name in attributes and attributes[name] is value:
                if owned:
                    setattr(owner, name, original)
                else:
                    delattr(owner, name)

        self.add_undo(undo)
        try:
            self.check_owner()
            setattr(owner, name, value)
            self.check_owner()
        except BaseException:
            undo()
            raise

    def commit(self) -> None:
        self.check_owner()
        if self.integration is not None:
            set_active_integration("megatron", self.integration)
        self.committed = True

    def rollback(self, failure: BaseException) -> None:
        if self.integration is not None and _ACTIVE.get("megatron") is self.integration:
            del _ACTIVE["megatron"]
        while self.undo_actions:
            undo = self.undo_actions.pop()
            try:
                undo()
            except BaseException as undo_error:
                add_note = getattr(failure, "add_note", None)
                if callable(add_note):
                    add_note(f"RL-Kernel Megatron rollback step failed: {undo_error!r}")


pending_megatron_install: ContextVar[MegatronInstallTransaction | None] = ContextVar(
    "pending_megatron_install", default=None
)


@contextmanager
def megatron_installation(
    transaction: MegatronInstallTransaction | None = None,
) -> Iterator[MegatronInstallTransaction]:
    if transaction is not None:
        transaction.check_owner()
        yield transaction
        return
    with integration_installation():
        pending = pending_megatron_install.get()
        if pending is not None and pending.tx_pid == os.getpid():
            raise RuntimeError("Megatron installation is already in progress")
        tx = MegatronInstallTransaction(os.getpid())
        token = pending_megatron_install.set(tx)
        try:
            yield tx
            integration = tx.integration
            directory = integration.prepare_readback_installation() if integration else None
            tx.commit()
            if integration is not None:
                integration.finish_readback_installation(
                    directory, write_initial=tx.write_initial_readback, add_undo=tx.add_undo
                )
        except BaseException as error:
            tx.rollback(error)
            raise
        finally:
            pending_megatron_install.reset(token)
    try:
        if tx.after_publish is not None:
            tx.after_publish()
    except BaseException as error:
        with integration_installation():
            tx.rollback(error)
        raise


@contextmanager
def integration_installation() -> Iterator[None]:
    with _LOCK:
        yield


def set_active_integration(
    framework: FrameworkName,
    integration: FrameworkOperatorIntegration,
) -> None:
    if integration.framework != framework:
        raise ValueError(
            f"integration framework {integration.framework!r} does not match {framework!r}"
        )
    with _LOCK:
        existing = _ACTIVE.get(framework)
        if existing is not None and existing is not integration:
            raise RuntimeError(f"{framework} integration is already installed in this process")
        _ACTIVE[framework] = integration


def get_active_integration(
    framework: FrameworkName,
) -> FrameworkOperatorIntegration | None:
    with _LOCK:
        return _ACTIVE.get(framework)


def clear_active_integration(framework: FrameworkName) -> None:
    with _LOCK:
        _ACTIVE.pop(framework, None)


__all__ = [
    "FrameworkName",
    "clear_active_integration",
    "get_active_integration",
    "set_active_integration",
]
