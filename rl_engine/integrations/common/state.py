# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Process-local framework integration state."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import Event, RLock, get_ident
from types import MappingProxyType
from typing import Literal

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration

FrameworkName = Literal["megatron", "vllm"]


@dataclass
class _Publication:
    committed: bool = False


@dataclass(frozen=True)
class _Registration:
    pid: int
    integration: FrameworkOperatorIntegration
    publication: _Publication | None = None


_PUBLISHED_SNAPSHOT: Mapping[FrameworkName, _Registration] = MappingProxyType({})
_STATE_LOCK = RLock()


@dataclass
class MegatronInstallTransaction:
    pid: int
    owner: int
    done: Event
    integration: FrameworkOperatorIntegration | None = None
    write_initial_readback: bool = False
    readback_backfill: tuple[FrameworkOperatorIntegration, str] | None = None
    pending_env: dict[str, str | None] = field(default_factory=dict)
    previous_snapshot: Mapping[FrameworkName, _Registration] | None = None
    publication: _Publication = field(default_factory=_Publication)
    undo_actions: list[Callable[[], None]] = field(default_factory=list)
    before_publish: Callable[[], None] | None = None
    fork_error: RuntimeError = field(
        default_factory=lambda: RuntimeError("Installation interrupted by fork in child process")
    )

    def check_owner(self) -> None:
        if os.getpid() != self.pid:
            raise self.fork_error
        if get_pending_megatron_install() is not self:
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

    def publish_environment(self) -> None:
        for name, value in self.pending_env.items():
            previous = os.environ.get(name)
            if previous == value:
                continue

            def restore(key: str = name, original: str | None = previous) -> None:
                if original is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = original

            self.add_undo(restore)
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def rollback(self, failure: BaseException) -> None:
        while self.undo_actions:
            undo = self.undo_actions[-1]
            for attempt in range(2):
                try:
                    undo()
                except BaseException as undo_error:
                    if attempt == 0 and isinstance(undo_error, (OSError, KeyboardInterrupt)):
                        continue
                    add_note = getattr(failure, "add_note", None)
                    if callable(add_note):
                        add_note(f"RL-Kernel Megatron rollback step failed: {undo_error!r}")
                    break
                else:
                    break
            self.undo_actions.pop()

    def readback_target(self) -> tuple[FrameworkOperatorIntegration | None, str | None]:
        if self.readback_backfill is not None:
            return self.readback_backfill
        return self.integration, None


_STAGED: MegatronInstallTransaction | None = None


def get_pending_megatron_install() -> MegatronInstallTransaction | None:
    staged = _STAGED
    if staged is not None and staged.owner == get_ident() and staged.pid == os.getpid():
        return staged
    return None


def _reserve_megatron_install() -> MegatronInstallTransaction:
    global _STAGED
    tx = MegatronInstallTransaction(os.getpid(), get_ident(), Event())
    while True:
        with _STATE_LOCK:
            staged = _STAGED
            if staged is None:
                _STAGED = tx
                return tx
            if staged.owner == tx.owner:
                raise RuntimeError("Megatron installation is already in progress")
        staged.done.wait()


def _publish_megatron_install(tx: MegatronInstallTransaction) -> None:
    global _PUBLISHED_SNAPSHOT
    tx.check_owner()
    readback, directory = tx.readback_target()
    if readback is not None:
        readback.publish_readback_installation()
        if directory is not None:
            tx.patch_attribute(readback, "_readback_dir", directory)
    tx.check_owner()
    tx.publish_environment()
    tx.check_owner()
    if tx.integration is not None:
        _PUBLISHED_SNAPSHOT = MappingProxyType(
            {
                **_PUBLISHED_SNAPSHOT,
                "megatron": _Registration(tx.pid, tx.integration, tx.publication),
            }
        )
    tx.check_owner()


@contextmanager
def megatron_installation(
    transaction: MegatronInstallTransaction | None = None,
) -> Iterator[MegatronInstallTransaction]:
    global _PUBLISHED_SNAPSHOT, _STAGED
    if transaction is not None:
        transaction.check_owner()
        yield transaction
        return
    tx = _reserve_megatron_install()
    try:
        yield tx
        tx.check_owner()
        if tx.before_publish is not None:
            tx.before_publish()
        tx.check_owner()
        readback, directory = tx.readback_target()
        if readback is not None:
            readback.stage_readback_installation(
                write_initial=tx.write_initial_readback or directory is not None,
                add_undo=tx.add_undo,
                directory=directory,
            )
        readback_lock = readback._lock if readback is not None else nullcontext()
        with _STATE_LOCK, readback_lock:
            tx.previous_snapshot = _PUBLISHED_SNAPSHOT
            try:
                _publish_megatron_install(tx)
                tx.publication.committed = True
            except BaseException as error:
                if not tx.publication.committed:
                    if os.getpid() == tx.pid:
                        _PUBLISHED_SNAPSHOT = tx.previous_snapshot
                    tx.rollback(error)
                raise
    except BaseException as error:
        if not tx.publication.committed:
            tx.rollback(error)
        if os.getpid() != tx.pid and error is not tx.fork_error:
            raise tx.fork_error from error
        raise
    finally:
        if os.getpid() == tx.pid:
            with _STATE_LOCK:
                if _STAGED is tx:
                    _STAGED = None
            tx.done.set()


def _reset_registry_after_fork() -> None:
    global _STATE_LOCK, _PUBLISHED_SNAPSHOT, _STAGED
    _STATE_LOCK = RLock()
    pid = os.getpid()
    pending, _STAGED = _STAGED, None
    if pending is not None and pending.publication.committed:
        pending = None
    if pending is not None and pending.previous_snapshot is not None:
        _PUBLISHED_SNAPSHOT = pending.previous_snapshot
    _PUBLISHED_SNAPSHOT = MappingProxyType(
        {
            framework: _Registration(pid, registration.integration)
            for framework, registration in _PUBLISHED_SNAPSHOT.items()
        }
    )
    if pending is not None:
        pending.rollback(pending.fork_error)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=lambda: _STATE_LOCK.acquire(),
        after_in_parent=lambda: _STATE_LOCK.release(),
        after_in_child=_reset_registry_after_fork,
    )


def set_active_integration(
    framework: FrameworkName, integration: FrameworkOperatorIntegration
) -> None:
    global _PUBLISHED_SNAPSHOT
    integration_framework = integration.framework
    if integration_framework != framework:
        raise ValueError(
            f"integration framework {integration_framework!r} does not match {framework!r}"
        )
    with _STATE_LOCK:
        if framework == "megatron" and _STAGED is not None:
            raise RuntimeError("Megatron installation is already in progress")
        existing = get_active_integration(framework)
        if existing is not None and existing is not integration:
            raise RuntimeError(f"{framework} integration is already installed in this process")
        _PUBLISHED_SNAPSHOT = MappingProxyType(
            {**_PUBLISHED_SNAPSHOT, framework: _Registration(os.getpid(), integration)}
        )


def get_active_integration(framework: FrameworkName) -> FrameworkOperatorIntegration | None:
    registration = _PUBLISHED_SNAPSHOT.get(framework)
    if registration is None or registration.pid != os.getpid():
        return None
    if registration.publication is None or registration.publication.committed:
        return registration.integration
    return None


def clear_active_integration(framework: FrameworkName) -> None:
    global _PUBLISHED_SNAPSHOT
    with _STATE_LOCK:
        if framework == "megatron" and _STAGED is not None:
            raise RuntimeError("Megatron installation is already in progress")
        _PUBLISHED_SNAPSHOT = MappingProxyType(
            {
                name: registration
                for name, registration in _PUBLISHED_SNAPSHOT.items()
                if name != framework
            }
        )


__all__ = [
    "FrameworkName",
    "clear_active_integration",
    "get_active_integration",
    "set_active_integration",
]
