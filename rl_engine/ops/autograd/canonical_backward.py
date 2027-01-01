# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Autograd-lifetime canonical parameter-gradient reductions."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Iterator

import torch

WeightReducer = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

# H20/H3 row-count heuristic for attempting the CUDA order check.
# Small inputs retain stable sorting to avoid the extra check and synchronization.
# Larger, already ordered inputs can skip sorting and gradient gathering.
_CANONICAL_ORDER_REUSE_MIN_ROWS = 4096
# H20 measurements keep small copies on the original path, including when
# CUDA deterministic algorithms add sorting overhead to index_copy_.
_DIRECT_ROW_COPY_MIN_BYTES = 256 * 1024 * 1024


def _keys_are_canonical(keys: torch.Tensor) -> bool:
    """Prove that physical rows already have the unpadded logical order."""
    if keys.device.type == "cuda" and torch.version.hip is None:
        from rl_engine.backends.shared.triton.gemm.det_gemm import (
            _TRITON_AVAILABLE,
            _triton_keys_are_canonical,
        )

        if _TRITON_AVAILABLE:
            return _triton_keys_are_canonical(keys)
    before, after = keys[:-1], keys[1:]
    greater = after[:, 0] > before[:, 0]
    equal = after[:, 0] == before[:, 0]
    for column in range(1, keys.shape[1]):
        greater = greater | (equal & (after[:, column] > before[:, column]))
        equal = equal & (after[:, column] == before[:, column])
    return bool(torch.all(keys[:, 0] >= 0) & torch.all(greater))


@dataclass(frozen=True)
class CanonicalRowOrder:
    """Lexicographic logical-key order of a batch of rows.

    ``padding`` is set for a fixed-size order only: it keeps every physical row, puts the
    padding rows (negative first key) last, and :meth:`select` zeroes them. No shape then
    depends on the number of active rows, so the sort needs no host synchronization.
    """

    indices: torch.Tensor
    padding: torch.Tensor | None = None

    @classmethod
    def from_keys(cls, keys: torch.Tensor, *, fixed_size: bool) -> CanonicalRowOrder:
        """Sort ``keys``; a fixed-size order also rejects duplicate active keys."""
        if fixed_size:
            order, duplicate = cls.fixed_order(keys)
            torch._assert_async(~duplicate, "duplicate active logical keys")
            return order
        active = torch.nonzero(keys[:, 0] >= 0, as_tuple=True)[0]
        return cls(cls._sort(keys, active, padding_last=False))

    @classmethod
    def fixed_order(cls, keys: torch.Tensor) -> tuple[CanonicalRowOrder, torch.Tensor]:
        """Sort every row on the device; also return whether two active keys are equal."""
        indices = cls._sort(
            keys, torch.arange(keys.shape[0], device=keys.device), padding_last=True
        )
        ordered = keys.index_select(0, indices)
        padding = ordered[:, 0] < 0
        duplicate = (ordered[1:] == ordered[:-1]).all(dim=1) & ~padding[1:]
        return cls(indices, padding), duplicate.any()

    @staticmethod
    def _sort(keys: torch.Tensor, order: torch.Tensor, *, padding_last: bool) -> torch.Tensor:
        for column in range(keys.shape[1] - 1, -1, -1):
            values = keys[:, column].index_select(0, order)
            if padding_last and column == 0:
                # Flipping the sign bit sorts the negative padding keys after every
                # active key, including the largest integer, without a sentinel.
                values = values ^ torch.iinfo(values.dtype).min
            order = order.index_select(0, torch.argsort(values, stable=True))
        return order

    def select(self, rows: torch.Tensor) -> torch.Tensor:
        """Gather ``rows`` in this order, with zeros in the padding rows."""
        ordered = rows.index_select(0, self.indices)
        if self.padding is not None:
            # Padding may hold NaN or Inf, which a zero in the other operand would not hide.
            ordered.masked_fill_(self.padding[:, None], 0)
        return ordered


@dataclass
class _Use:
    keys: torch.Tensor
    contribution: object | None = None
    rows: torch.Tensor | None = None
    grads: torch.Tensor | None = None
    submitted: bool = False


def _release(entries: list[_Use]) -> None:
    """Drop saved rows once a parameter's reduction has been emitted."""
    for item in entries:
        item.rows = item.grads = None


@dataclass
class CanonicalBackwardSession:
    """Collect a graph's row-local parameter VJPs in logical-key order."""

    uses: dict[str, list[_Use]] = field(default_factory=dict)
    received: dict[str, int] = field(default_factory=dict)
    backward_started: bool = False
    expected_uses_per_parameter: int | None = None
    _normalized: dict[tuple[object, ...], tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, repr=False
    )
    _shareable: set[tuple[object, ...]] | None = field(default=None, repr=False)

    def expect_uses(self, count: int) -> None:
        """Declare the real schedule size before any forward registration.

        PP 1F1B may discover later forward uses after an early backward. The
        declaration prevents emitting a partial parameter gradient in between.
        """
        if type(count) is not int or count <= 0:
            raise ValueError("expected uses must be a positive integer")
        if self.expected_uses_per_parameter is not None:
            if count != self.expected_uses_per_parameter:
                raise RuntimeError("canonical schedule size changed within a step")
            return
        if self.uses or self.backward_started:
            raise RuntimeError("declare canonical schedule before forward registration")
        self.expected_uses_per_parameter = count

    def register(
        self,
        parameter_id: str,
        keys: torch.Tensor,
        *,
        contribution: object | None = None,
    ) -> int:
        if self.backward_started and self.expected_uses_per_parameter is None:
            raise RuntimeError("cannot register canonical rows after backward started")
        if keys.dim() != 2 or keys.shape[1] not in (2, 3):
            raise ValueError("logical keys must have shape [rows, 2] or [rows, 3]")
        slot = len(self.uses.setdefault(parameter_id, []))
        if (
            self.expected_uses_per_parameter is not None
            and slot >= self.expected_uses_per_parameter
        ):
            raise RuntimeError("canonical forward uses exceed the declared schedule")
        self.uses[parameter_id].append(_Use(keys=keys.detach(), contribution=contribution))
        return slot

    @staticmethod
    def _concatenate(values: list[torch.Tensor]) -> torch.Tensor:
        return values[0] if len(values) == 1 else torch.cat(values, dim=0)

    @staticmethod
    def _ordered_rows(values: list[torch.Tensor], order: torch.Tensor) -> torch.Tensor:
        """Copy multiple inputs directly into the existing canonical row order."""
        first = values[0]
        if (
            len(values) == 1
            or any(value.dtype != first.dtype or value.device != first.device for value in values)
            or first.device.type not in {"cpu", "cuda"}
            or (first.device.type == "cuda" and torch.version.hip is not None)
        ):
            return CanonicalBackwardSession._concatenate(values).index_select(0, order)

        total = sum(value.shape[0] for value in values)
        active = order.numel()
        if active < total:
            # Put padding after the active prefix. Every physical row gets a
            # unique destination, so each source can be copied without a gather.
            padding = torch.ones(total, dtype=torch.bool, device=order.device)
            padding.index_fill_(0, order, False)
            destination = padding.cumsum(0, dtype=torch.int64).add_(active - 1)
        else:
            destination = torch.empty(total, dtype=torch.int64, device=order.device)
        destination.index_copy_(
            0, order, torch.arange(active, dtype=torch.int64, device=order.device)
        )
        ordered = first.new_empty((total, first.shape[1]))
        offset = 0
        for value in values:
            count = value.shape[0]
            ordered.index_copy_(0, destination[offset : offset + count], value)
            offset += count
        return ordered[:active]

    def _normalize(
        self, parameter_id: str, values: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        entries = self.uses[parameter_id]
        # A token names one forward's shared weight/bias contribution. Matching
        # complete token sequences prove that both parameters receive the same
        # keys and upstream gradients, without a device equality check.
        signature = tuple(item.contribution for item in entries)
        if self._shareable is None and self.expected_uses_per_parameter is not None:
            # A declared schedule may register more uses after the first backward, so the
            # signatures seen now may still grow: sort every parameter on its own.
            self._shareable = set()
        elif self._shareable is None:
            # Forward registration is complete before backward. Build this once
            # so a model's parameters do not each scan the complete session.
            signatures = Counter(
                tuple(item.contribution for item in other)
                for other in self.uses.values()
                if all(item.contribution is not None for item in other)
            )
            self._shareable = {key for key, count in signatures.items() if count == 2}
        shared = signature in self._shareable
        if shared and signature in self._normalized:
            return self._normalized.pop(signature)
        keys = self._concatenate([item.keys for item in entries])
        reuse_order = (
            keys.shape[0] >= _CANONICAL_ORDER_REUSE_MIN_ROWS
            and keys.device.type == "cuda"
            and torch.version.hip is None
            and _keys_are_canonical(keys)
        )
        if reuse_order:
            order = torch.arange(keys.shape[0], device=keys.device)
            normalized = order, self._concatenate(values).contiguous()
        else:
            order = CanonicalRowOrder.from_keys(keys, fixed_size=False).indices
            normalized = order, self._concatenate(values).index_select(0, order)
        if shared:
            self._normalized[signature] = normalized
        return normalized

    def _fixed_order(self, entries: list[_Use]) -> CanonicalRowOrder:
        keys = self._concatenate([item.keys for item in entries])
        return CanonicalRowOrder.from_keys(keys, fixed_size=True)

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
        """Hand in one use; the last use sorts the rows of all uses and reduces them.

        With ``allow_empty`` the reducer also runs when every row is padding. With
        ``fixed_size`` it receives every row, the padding rows last and zeroed, so no
        shape depends on the keys; two equal active keys are an error.
        """

        self.backward_started = True
        entries = self.uses.get(parameter_id)
        if entries is None or slot >= len(entries):
            raise RuntimeError(f"unregistered canonical use: {parameter_id}:{slot}")
        entry = entries[slot]
        if entry.submitted:
            raise RuntimeError(f"duplicate canonical submission: {parameter_id}:{slot}")
        entry.submitted = True
        entry.rows = rows.reshape(-1, rows.shape[-1]).detach()
        entry.grads = grads.reshape(-1, grads.shape[-1]).detach()
        if entry.rows.shape[0] != entry.keys.shape[0]:
            raise ValueError("logical key count does not match linear rows")
        count = self.received.get(parameter_id, 0) + 1
        self.received[parameter_id] = count
        if count != (self.expected_uses_per_parameter or len(entries)):
            return None
        grads_by_use = [item.grads for item in entries if item.grads is not None]
        values = [item.rows for item in entries if item.rows is not None]
        _release(entries)
        if fixed_size:
            fixed = self._fixed_order(entries)
            return reducer(
                fixed.select(self._concatenate(values)),
                fixed.select(self._concatenate(grads_by_use)),
            )
        order, ordered_grads = self._normalize(parameter_id, grads_by_use)
        del grads_by_use
        if order.numel() == 0 and not allow_empty:
            raise RuntimeError(f"no active logical rows for {parameter_id}")
        if (
            len(values) > 1
            and values[0].device.type == "cuda"
            and torch.version.hip is None
            and sum(value.numel() * value.element_size() for value in values)
            >= _DIRECT_ROW_COPY_MIN_BYTES
        ):
            ordered_rows = self._ordered_rows(values, order)
        else:
            ordered_rows = self._concatenate(values).index_select(0, order)
        del values
        return reducer(ordered_rows, ordered_grads)

    def submit_rows(
        self,
        parameter_id: str,
        slot: int,
        rows: torch.Tensor,
        reducer: Callable[[torch.Tensor], torch.Tensor],
        *,
        fixed_size: bool = False,
    ) -> torch.Tensor | None:
        """Like :meth:`submit_linear` for one operand per row, such as a bias."""

        self.backward_started = True
        entries = self.uses.get(parameter_id)
        if entries is None or slot >= len(entries):
            raise RuntimeError(f"unregistered canonical use: {parameter_id}:{slot}")
        entry = entries[slot]
        if entry.submitted:
            raise RuntimeError(f"duplicate canonical submission: {parameter_id}:{slot}")
        entry.submitted = True
        # ``reshape(0, -1)`` is ambiguous, and a use may have no rows.
        entry.rows = (rows.flatten(1) if rows.dim() > 1 else rows[:, None]).detach()
        if entry.rows.shape[0] != entry.keys.shape[0]:
            raise ValueError("logical key count does not match contribution rows")
        count = self.received.get(parameter_id, 0) + 1
        self.received[parameter_id] = count
        if count != (self.expected_uses_per_parameter or len(entries)):
            return None
        values = [item.rows for item in entries if item.rows is not None]
        _release(entries)
        if fixed_size:
            return reducer(self._fixed_order(entries).select(self._concatenate(values)))
        _, ordered_rows = self._normalize(parameter_id, values)
        del values
        return reducer(ordered_rows)

    def validate_complete(self) -> None:
        missing = {
            name: dict(
                registered=len(entries),
                received=self.received.get(name, 0),
                expected=self.expected_uses_per_parameter or len(entries),
            )
            for name, entries in self.uses.items()
            if self.received.get(name, 0) != (self.expected_uses_per_parameter or len(entries))
            or (
                self.expected_uses_per_parameter is not None
                and len(entries) != self.expected_uses_per_parameter
            )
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
