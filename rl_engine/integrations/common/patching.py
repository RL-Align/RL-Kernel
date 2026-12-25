# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Restore framework attributes and registrations when installation fails."""

from collections.abc import Iterator, MutableMapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import Any

_ROLLBACK: ContextVar[ExitStack | None] = ContextVar("integration_patch_rollback", default=None)


@contextmanager
def patch_transaction() -> Iterator[ExitStack]:
    with ExitStack() as rollback:
        token = _ROLLBACK.set(rollback)
        try:
            yield rollback
            rollback.pop_all()
        finally:
            _ROLLBACK.reset(token)


def current_patch_transaction() -> ExitStack | None:
    """Return the active rollback stack for registrations outside Python attributes."""
    return _ROLLBACK.get()


def set_patch_attribute(owner: Any, name: str, value: Any) -> None:
    rollback = _ROLLBACK.get()
    if rollback is None:
        setattr(owner, name, value)
        return
    attributes = vars(owner)
    if name in attributes:
        original = attributes[name]
        setattr(owner, name, value)
        rollback.callback(setattr, owner, name, original)
    else:
        setattr(owner, name, value)
        rollback.callback(delattr, owner, name)


def set_patch_item(mapping: MutableMapping[str, Any], key: str, value: Any) -> None:
    rollback = _ROLLBACK.get()
    if rollback is not None:
        if key in mapping:
            rollback.callback(mapping.__setitem__, key, mapping[key])
        else:
            rollback.callback(mapping.pop, key, None)
    mapping[key] = value
