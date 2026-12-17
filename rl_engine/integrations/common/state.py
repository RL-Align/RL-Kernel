# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Process-local framework integration state."""

from __future__ import annotations

import os
import signal
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import Event, RLock, current_thread, get_ident, main_thread
from time import sleep
from types import FrameType, MappingProxyType
from typing import Literal, TypeVar

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration

FrameworkName = Literal["megatron", "vllm"]


@dataclass(frozen=True)
class _Registration:
    pid: int
    integration: FrameworkOperatorIntegration


_PUBLISHED_SNAPSHOT: Mapping[FrameworkName, _Registration] = MappingProxyType({})
_STATE_LOCK = RLock()
_GENERATION = 0
_COMMITTING_THREAD_ID: int | None = None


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
    previous_env: dict[str, str | None] = field(default_factory=dict)
    previous_readback_dir: str | None = None
    committed: bool = False
    aborted: bool = False
    undo_actions: list[Callable[[], None]] = field(default_factory=list)
    before_publish: Callable[[], None] | None = None
    fork_error: RuntimeError = field(
        default_factory=lambda: RuntimeError("Installation interrupted by fork in child process")
    )

    def check_owner(self) -> None:
        if self.aborted or os.getpid() != self.pid:
            raise self.fork_error
        if get_pending_megatron_install() is not self:
            raise RuntimeError("Megatron install transaction is no longer active")

    def is_published(self) -> bool:
        return self.committed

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


def _reserve_megatron_install(tx: MegatronInstallTransaction) -> None:
    global _STAGED
    while True:
        with _STATE_LOCK:
            staged = _STAGED
            if staged is None:
                _STAGED = tx
                return
            if staged.owner == tx.owner:
                raise RuntimeError("Megatron installation is already in progress")
        staged.done.wait()


def _release_megatron_install(tx: MegatronInstallTransaction) -> None:
    global _STAGED
    if os.getpid() != tx.pid:
        return
    try:
        with _STATE_LOCK:
            if _STAGED is tx:
                _STAGED = None
    finally:
        tx.done.set()


@contextmanager
def _defer_sigint() -> Iterator[Callable[[], AbstractContextManager[None]]]:
    if current_thread() is not main_thread():
        yield nullcontext
        return
    previous = signal.getsignal(signal.SIGINT)
    if not callable(previous):
        yield nullcontext
        return
    pending: tuple[int, FrameType | None] | None = None

    def defer(signum: int, frame: FrameType | None) -> None:
        nonlocal pending
        pending = (signum, frame)

    @contextmanager
    def allow_sigint() -> Iterator[None]:
        nonlocal pending
        try:
            signal.signal(signal.SIGINT, previous)
            if pending is not None:
                pending = None
                raise KeyboardInterrupt
            yield
        finally:
            signal.signal(signal.SIGINT, defer)

    try:
        signal.signal(signal.SIGINT, defer)
        yield allow_sigint
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending is not None:
            previous(*pending)


def _finalize_megatron_install(
    tx: MegatronInstallTransaction, allow_sigint: Callable[[], AbstractContextManager[None]]
) -> None:
    tx.publish_environment()
    if tx.readback_backfill is not None:
        existing, directory = tx.readback_backfill
        existing._readback_dir = directory
    readback, _ = tx.readback_target()
    if readback is not None:
        readback.publish_readback_installation(allow_sigint)
    else:
        with allow_sigint():
            pass


def _publish_megatron_install(
    tx: MegatronInstallTransaction, allow_sigint: Callable[[], AbstractContextManager[None]]
) -> None:
    global _COMMITTING_THREAD_ID, _GENERATION, _PUBLISHED_SNAPSHOT
    previous = _PUBLISHED_SNAPSHOT
    snapshot = dict(previous)
    integration = tx.integration
    if integration is not None:
        snapshot["megatron"] = _Registration(tx.pid, integration)
    snapshot_to_publish = MappingProxyType(snapshot)
    tx.previous_snapshot = previous

    tx.previous_env = {name: os.environ.get(name) for name in tx.pending_env}

    def restore_environment() -> None:
        for name, value in tx.previous_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    tx.undo_actions.append(restore_environment)
    if tx.readback_backfill is not None:
        existing, _ = tx.readback_backfill
        tx.previous_readback_dir = existing._readback_dir
        tx.undo_actions.append(lambda: setattr(existing, "_readback_dir", tx.previous_readback_dir))

    readback, _ = tx.readback_target()
    staged = readback._staged_readback if readback is not None else None
    tx.check_owner()
    if tx.aborted or os.getpid() != tx.pid:
        raise tx.fork_error
    try:
        _COMMITTING_THREAD_ID = get_ident()
        _GENERATION += 1
        _PUBLISHED_SNAPSHOT = snapshot_to_publish
        if tx.aborted or os.getpid() != tx.pid:
            _PUBLISHED_SNAPSHOT = _registrations_for_pid(previous, os.getpid())
            raise tx.fork_error
        _finalize_megatron_install(tx, allow_sigint)
        if tx.aborted or os.getpid() != tx.pid:
            raise tx.fork_error
        tx.committed = True
    except BaseException as error:
        if not tx.aborted:
            # Once the rename succeeds, another process can consume the readback.
            if staged is not None and not staged[0].exists() and staged[1].is_file():
                tx.committed = True
            if not tx.committed:
                _PUBLISHED_SNAPSHOT = previous
                tx.rollback(error)
        raise
    finally:
        if _GENERATION % 2:
            _GENERATION += 1
        _COMMITTING_THREAD_ID = None
        if tx.committed:
            tx.undo_actions.clear()
        tx.previous_snapshot = None


def _stage_and_publish(tx: MegatronInstallTransaction) -> None:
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
    with _STATE_LOCK, readback_lock, _defer_sigint() as allow_sigint:
        _publish_megatron_install(tx, allow_sigint)


@contextmanager
def megatron_installation(
    transaction: MegatronInstallTransaction | None = None,
) -> Iterator[MegatronInstallTransaction]:
    if transaction is not None:
        transaction.check_owner()
        yield transaction
        return
    tx = MegatronInstallTransaction(os.getpid(), get_ident(), Event())
    try:
        try:
            _reserve_megatron_install(tx)
            yield tx
            _stage_and_publish(tx)
        except BaseException as error:
            if not tx.committed:
                tx.rollback(error)
            if (tx.aborted or os.getpid() != tx.pid) and error is not tx.fork_error:
                raise tx.fork_error from error
            raise
        finally:
            _release_megatron_install(tx)
    except KeyboardInterrupt:
        _release_megatron_install(tx)
        raise


def _registrations_for_pid(
    snapshot: Mapping[FrameworkName, _Registration], pid: int
) -> Mapping[FrameworkName, _Registration]:
    return MappingProxyType(
        {
            framework: _Registration(pid, registration.integration)
            for framework, registration in snapshot.items()
        }
    )


def _reset_registry_after_fork() -> None:
    global _COMMITTING_THREAD_ID, _GENERATION, _STATE_LOCK, _PUBLISHED_SNAPSHOT, _STAGED
    _STATE_LOCK = RLock()
    pending = _STAGED
    if pending is not None and not pending.committed:
        pending.aborted = True
        if pending.previous_snapshot is not None and _GENERATION % 2:
            _PUBLISHED_SNAPSHOT = pending.previous_snapshot
        pending.rollback(pending.fork_error)
    _PUBLISHED_SNAPSHOT = _registrations_for_pid(_PUBLISHED_SNAPSHOT, os.getpid())
    if _GENERATION % 2:
        _GENERATION += 1
    _COMMITTING_THREAD_ID = None
    _STAGED = None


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


_T = TypeVar("_T")


def read_committed(
    read: Callable[[], _T], read_before_commit: Callable[[MegatronInstallTransaction], _T]
) -> _T:
    """Read registry state and installation environment from the same generation."""
    while True:
        generation = _GENERATION
        if generation % 2:
            if _COMMITTING_THREAD_ID == get_ident():
                assert _STAGED is not None
                return read_before_commit(_STAGED)
            sleep(0)
            continue
        value = read()
        if generation == _GENERATION:
            return value


def get_committed_env(name: str, default: str) -> str:
    def read() -> str:
        return os.getenv(name, default)

    def read_before_commit(tx: MegatronInstallTransaction) -> str:
        if name not in tx.previous_env:
            return read()
        value = tx.previous_env[name]
        return default if value is None else value

    return read_committed(read, read_before_commit)


def get_active_integration(framework: FrameworkName) -> FrameworkOperatorIntegration | None:
    def read_before_commit(tx: MegatronInstallTransaction) -> _Registration | None:
        assert tx.previous_snapshot is not None
        return tx.previous_snapshot.get(framework)

    registration = read_committed(lambda: _PUBLISHED_SNAPSHOT.get(framework), read_before_commit)
    if registration is None or registration.pid != os.getpid():
        return None
    return registration.integration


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
