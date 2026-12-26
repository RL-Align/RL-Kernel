# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Autograd-lifetime canonical parameter-gradient reductions."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Iterator

import torch

WeightReducer = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class CanonicalRowOrder:
    """Lexicographic order with optional trailing, zero-contribution padding."""

    indices: torch.Tensor
    padding: torch.Tensor | None = None

    @classmethod
    def from_keys(cls, keys: torch.Tensor, *, fixed_size: bool) -> CanonicalRowOrder:
        if fixed_size:
            result, duplicate = cls.fixed_order(keys)
            torch._assert_async(~duplicate, "duplicate active logical keys")
            return result
        active = torch.nonzero(keys[:, 0] >= 0, as_tuple=False).reshape(-1)
        return cls(cls._sort(keys, active, padding_last=False))

    @staticmethod
    def _sort(keys: torch.Tensor, order: torch.Tensor, *, padding_last: bool) -> torch.Tensor:
        for column in range(keys.shape[1] - 1, -1, -1):
            values = keys[:, column].index_select(0, order)
            if padding_last and column == 0:
                # Sort the first column as unsigned so every negative (padding)
                # key follows even INT64_MAX, without reserving a sentinel.
                values = values ^ torch.iinfo(values.dtype).min
            order = order.index_select(0, torch.argsort(values, stable=True))
        return order

    @classmethod
    def fixed_order(cls, keys: torch.Tensor) -> tuple[CanonicalRowOrder, torch.Tensor]:
        """Sort on device and expose the duplicate flag for synchronous or graph validation."""
        indices = torch.arange(keys.shape[0], device=keys.device)
        order = cls._sort(keys, indices, padding_last=True)
        ordered = keys.index_select(0, order)
        padding = ordered[:, 0] < 0
        duplicate = (ordered[1:] == ordered[:-1]).all(dim=1) & ~padding[1:]
        return cls(order, padding), duplicate.any()

    def select(self, rows: torch.Tensor) -> torch.Tensor:
        ordered = rows.index_select(0, self.indices)
        if self.padding is not None:
            # Zero both operands before GEMM, including non-finite padding.
            ordered.masked_fill_(self.padding[:, None], 0)
        return ordered


@dataclass
class _Use:
    keys: torch.Tensor
    rows: torch.Tensor | None = None
    grads: torch.Tensor | None = None


@dataclass
class CanonicalBackwardSession:
    """Collect a graph's row-local parameter VJPs in logical-key order."""

    uses: dict[str, list[_Use]] = field(default_factory=dict)
    received: dict[str, int] = field(default_factory=dict)
    backward_started: bool = False
    _unique_keys: dict[str, set[tuple[int, ...]]] = field(default_factory=dict, init=False)

    def register(self, parameter_id: str, keys: torch.Tensor) -> int:
        if parameter_id in self._unique_keys:
            return self.register_unique((parameter_id,), keys)[parameter_id]
        self._check_registration(keys)
        return self._append(parameter_id, keys.detach())

    def _check_registration(self, keys: torch.Tensor) -> None:
        if self.backward_started:
            raise RuntimeError("cannot register canonical rows after backward started")
        if keys.dim() != 2 or keys.shape[1] not in (2, 3):
            raise ValueError("logical keys must have shape [rows, 2] or [rows, 3]")

    def _append(self, parameter_id: str, keys: torch.Tensor) -> int:
        slot = len(self.uses.setdefault(parameter_id, []))
        self.uses[parameter_id].append(_Use(keys=keys))
        return slot

    def register_unique(self, parameter_ids: tuple[str, ...], keys: torch.Tensor) -> dict[str, int]:
        """Register one chunk for several reductions after validating all their keys."""
        self._check_registration(keys)
        if not parameter_ids:
            return {}
        if keys.dtype not in (torch.int32, torch.int64):
            raise ValueError("logical keys must be int32 or int64")
        keys = keys.detach().clone()
        active_rows = [tuple(row) for row in keys.tolist() if row[0] >= 0]
        active_keys = set(active_rows)
        if len(active_keys) != len(active_rows):
            raise ValueError("duplicate active logical keys within chunk")
        for parameter_id in parameter_ids:
            entries = self.uses.get(parameter_id)
            if entries and (
                entries[0].keys.shape[1] != keys.shape[1] or entries[0].keys.device != keys.device
            ):
                raise ValueError("logical key width and device must match across chunks")
            if entries and parameter_id not in self._unique_keys:
                raise ValueError("unique logical keys must be enabled at the first registration")
            if not active_keys.isdisjoint(self._unique_keys.get(parameter_id, ())):
                raise ValueError(f"duplicate active logical keys across chunks for {parameter_id}")
        slots = {}
        for parameter_id in parameter_ids:
            self._unique_keys.setdefault(parameter_id, set()).update(active_keys)
            slots[parameter_id] = self._append(parameter_id, keys)
        return slots

    def submit_linear(
        self,
        parameter_id: str,
        slot: int,
        rows: torch.Tensor,
        grads: torch.Tensor,
        reducer: WeightReducer,
        *,
        allow_empty: bool = False,
        fixed_size: bool = False,
    ) -> torch.Tensor | None:
        self.backward_started = True
        entries = self.uses.get(parameter_id)
        if entries is None or slot >= len(entries):
            raise RuntimeError(f"unregistered canonical use: {parameter_id}:{slot}")
        entry = entries[slot]
        entry.rows = rows.reshape(-1, rows.shape[-1]).detach()
        entry.grads = grads.reshape(-1, grads.shape[-1]).detach()
        if entry.rows.shape[0] != entry.keys.shape[0]:
            raise ValueError("logical key count does not match linear rows")
        count = self.received.get(parameter_id, 0) + 1
        self.received[parameter_id] = count
        if count != len(entries):
            return None
        all_keys = torch.cat([item.keys for item in entries], dim=0)
        all_rows = torch.cat([item.rows for item in entries if item.rows is not None], dim=0)
        all_grads = torch.cat([item.grads for item in entries if item.grads is not None], dim=0)
        order = CanonicalRowOrder.from_keys(all_keys, fixed_size=fixed_size)
        if not fixed_size and not allow_empty and order.indices.numel() == 0:
            raise RuntimeError(f"no active logical rows for {parameter_id}")
        return reducer(order.select(all_rows), order.select(all_grads))

    def submit_rows(
        self,
        parameter_id: str,
        slot: int,
        rows: torch.Tensor,
        reducer: Callable[[torch.Tensor], torch.Tensor],
        *,
        fixed_size: bool = False,
    ) -> torch.Tensor | None:
        self.backward_started = True
        entries = self.uses.get(parameter_id)
        if entries is None or slot >= len(entries):
            raise RuntimeError(f"unregistered canonical use: {parameter_id}:{slot}")
        entry = entries[slot]
        entry.rows = rows.flatten(1).detach() if rows.ndim > 1 else rows[:, None].detach()
        if entry.rows.shape[0] != entry.keys.shape[0]:
            raise ValueError("logical key count does not match contribution rows")
        count = self.received.get(parameter_id, 0) + 1
        self.received[parameter_id] = count
        if count != len(entries):
            return None
        all_keys = torch.cat([item.keys for item in entries], dim=0)
        all_rows = torch.cat([item.rows for item in entries if item.rows is not None], dim=0)
        order = CanonicalRowOrder.from_keys(all_keys, fixed_size=fixed_size)
        return reducer(order.select(all_rows))

    def validate_complete(self) -> None:
        missing = {
            name: len(entries) - self.received.get(name, 0)
            for name, entries in self.uses.items()
            if self.received.get(name, 0) != len(entries)
        }
        if missing:
            raise RuntimeError(f"incomplete canonical submissions: {missing}")


_ACTIVE: ContextVar[CanonicalBackwardSession | None] = ContextVar(
    "rl_kernel_canonical_backward", default=None
)


def active_session() -> CanonicalBackwardSession | None:
    return _ACTIVE.get()


@contextmanager
def canonical_backward_session() -> Iterator[CanonicalBackwardSession]:
    if _ACTIVE.get() is not None:
        raise RuntimeError("canonical backward sessions cannot be nested")
    session = CanonicalBackwardSession()
    token = _ACTIVE.set(session)
    try:
        yield session
    finally:
        _ACTIVE.reset(token)


__all__ = [
    "CanonicalBackwardSession",
    "CanonicalRowOrder",
    "active_session",
    "canonical_backward_session",
]
