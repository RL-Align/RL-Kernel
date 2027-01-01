# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Autograd-lifetime canonical parameter-gradient reductions."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Iterator

import torch

if TYPE_CHECKING:
    from rl_engine.distributed.algorithms.sequence_parallel import SequenceShard

WeightReducer = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class _Use:
    keys: torch.Tensor
    rows: torch.Tensor | None = None
    grads: torch.Tensor | None = None
    shard: SequenceShard | None = None

    def gather_shard(self) -> None:
        """Replace this rank's contribution by the rows of every sequence-parallel rank."""
        if self.shard is None:
            return
        tensors = [t for t in (self.keys, self.rows, self.grads) if t is not None]
        # Each token may own several rows (samples, heads); the keys travel with them, so the
        # sort by logical key restores the single-GPU order.
        tokens = self.shard.layout.local_length
        gathered = iter(
            value.flatten(0, 1)
            for value in self.shard.gather(*(t.reshape(tokens, -1, t.shape[-1]) for t in tensors))
        )
        self.keys = next(gathered)
        self.rows = None if self.rows is None else next(gathered)
        self.grads = None if self.grads is None else next(gathered)

    def release(self) -> None:
        # The session outlives the whole backward; rows that are already folded must not.
        self.rows = self.grads = None


@dataclass
class CanonicalBackwardSession:
    """Collect a graph's row-local parameter VJPs in logical-key order."""

    uses: dict[str, list[_Use]] = field(default_factory=dict)
    received: dict[str, int] = field(default_factory=dict)
    backward_started: bool = False
    # Last forward whose backward communicates on each collective in this graph.
    collective_tails: dict[object, torch.Tensor] = field(
        default_factory=dict, repr=False, compare=False
    )
    _shard: SequenceShard | None = field(default=None, repr=False, compare=False)

    @contextmanager
    def sequence_shard(self, shard: SequenceShard) -> Iterator[None]:
        """Mark the rows registered in this block as one rank's part of a split sequence.

        Their parameter gradients are folded over the rows of all ranks, so every rank gets
        the complete gradient. Keep operators on replicated rows (text, request conditions)
        outside: each rank already has all of those rows and must count them once. Logical
        keys must hold global token positions.
        """
        if self._shard is not None:
            raise RuntimeError("sequence shards cannot be nested")
        self._shard = shard
        try:
            yield
        finally:
            self._shard = None

    def register(self, parameter_id: str, keys: torch.Tensor) -> int:
        if self.backward_started:
            raise RuntimeError("cannot register canonical rows after backward started")
        if keys.dim() != 2 or keys.shape[1] not in (2, 3):
            raise ValueError("logical keys must have shape [rows, 2] or [rows, 3]")
        if self._shard is not None and keys.shape[0] % self._shard.layout.local_length:
            raise ValueError("sequence-sharded rows must be a multiple of the local token count")
        slot = len(self.uses.setdefault(parameter_id, []))
        self.uses[parameter_id].append(_Use(keys=keys.detach(), shard=self._shard))
        return slot

    def submit_linear(
        self,
        parameter_id: str,
        slot: int,
        rows: torch.Tensor,
        grads: torch.Tensor,
        reducer: WeightReducer,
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
        entry.gather_shard()
        count = self.received.get(parameter_id, 0) + 1
        self.received[parameter_id] = count
        if count != len(entries):
            return None
        all_keys = torch.cat([item.keys for item in entries], dim=0)
        all_rows = torch.cat([item.rows for item in entries if item.rows is not None], dim=0)
        all_grads = torch.cat([item.grads for item in entries if item.grads is not None], dim=0)
        for item in entries:
            item.release()
        valid = all_keys[:, 0] >= 0
        all_keys = all_keys[valid]
        all_rows = all_rows[valid]
        all_grads = all_grads[valid]
        if all_keys.shape[0] == 0:
            raise RuntimeError(f"no active logical rows for {parameter_id}")
        order = torch.arange(all_keys.shape[0], device=all_keys.device)
        for column in range(all_keys.shape[1] - 1, -1, -1):
            values = all_keys.index_select(0, order)[:, column]
            order = order.index_select(0, torch.argsort(values, stable=True))
        return reducer(all_rows.index_select(0, order), all_grads.index_select(0, order))

    def submit_rows(
        self,
        parameter_id: str,
        slot: int,
        rows: torch.Tensor,
        reducer: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor | None:
        self.backward_started = True
        entries = self.uses.get(parameter_id)
        if entries is None or slot >= len(entries):
            raise RuntimeError(f"unregistered canonical use: {parameter_id}:{slot}")
        entry = entries[slot]
        entry.rows = rows.reshape(rows.shape[0], -1).detach()
        if entry.rows.shape[0] != entry.keys.shape[0]:
            raise ValueError("logical key count does not match contribution rows")
        entry.gather_shard()
        count = self.received.get(parameter_id, 0) + 1
        self.received[parameter_id] = count
        if count != len(entries):
            return None
        all_keys = torch.cat([item.keys for item in entries], dim=0)
        all_rows = torch.cat([item.rows for item in entries if item.rows is not None], dim=0)
        for item in entries:
            item.release()
        valid = all_keys[:, 0] >= 0
        all_keys, all_rows = all_keys[valid], all_rows[valid]
        order = torch.arange(all_keys.shape[0], device=all_keys.device)
        for column in range(all_keys.shape[1] - 1, -1, -1):
            values = all_keys.index_select(0, order)[:, column]
            order = order.index_select(0, torch.argsort(values, stable=True))
        return reducer(all_rows.index_select(0, order))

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
        session.collective_tails.clear()
        _ACTIVE.reset(token)


__all__ = ["CanonicalBackwardSession", "active_session", "canonical_backward_session"]
