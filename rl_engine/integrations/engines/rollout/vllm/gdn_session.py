# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Experimental host-side ownership checks around caller-selected GDN slots.

This is not a scheduler. Callers must route all mutations through this session,
serialize calls, and order GPU streams before consuming or reusing storage.
"""

import torch

from rl_engine.contracts.operators.gdn_state import CacheIdentity, RequestSlot, StateSnapshot
from rl_engine.integrations.engines.rollout.vllm.gdn_cache import EagerGDNCacheAdapter


class GDNCacheSession:
    """Enforce leases and prefix identity for an opt-in eager cache adapter.

    State tensors remain on the bank device. Metadata checks are host-side;
    successful return means copies are enqueued, not CUDA work completed.
    External engine mutations bypass these checks and are unsupported.
    """

    def __init__(self, adapter: EagerGDNCacheAdapter, identity: CacheIdentity):
        self.adapter = adapter
        self.contract = adapter.contract
        self.identity = identity
        self._owners: dict[int, RequestSlot] = {}
        self._tokens: dict[int, tuple[int, ...]] = {}
        self._generation = 0

    def _indices(self, lease: RequestSlot):
        if self._owners.get(lease.slot) is not lease:
            raise ValueError("stale or foreign lease")
        return torch.tensor([lease.slot], dtype=torch.int64)

    @staticmethod
    def _validate_tokens(tokens):
        if not isinstance(tokens, tuple) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("tokens must be nonnegative integer tuple")

    def acquire(self, request_id: str, slot: int) -> RequestSlot:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be nonempty")
        if type(slot) is not int or not 0 < slot < self.adapter.recurrent.shape[0]:
            raise ValueError("slot must be a valid non-null block")
        if slot in self._owners or any(x.request_id == request_id for x in self._owners.values()):
            raise ValueError("request or slot already active")
        self.adapter.reset(torch.tensor([slot]))
        self._generation += 1
        lease = RequestSlot(request_id, slot, self._generation)
        self._owners[slot] = lease
        self._tokens[slot] = ()
        return lease

    def read(self, lease: RequestSlot) -> StateSnapshot:
        _, recurrent, conv = self.adapter.read(self._indices(lease))
        return StateSnapshot(
            self.identity,
            self.adapter.contract,
            self._tokens[lease.slot],
            recurrent[0],
            conv[0],
        )

    def advance(self, lease, *, start, tokens, recurrent, convolution) -> None:
        indices = self._indices(lease)
        self._validate_tokens(tokens)
        if type(start) is not int or start != len(self._tokens[lease.slot]) or not tokens:
            raise ValueError("advance requires nonempty tokens at current prefix length")
        self.adapter.write(indices, recurrent.unsqueeze(0), convolution.unsqueeze(0))
        self._tokens[lease.slot] += tokens

    def restore(self, lease, snapshot: StateSnapshot, *, prefix) -> None:
        indices = self._indices(lease)
        self._validate_tokens(prefix)
        if self._tokens[lease.slot]:
            raise ValueError("restore requires a fresh request")
        if snapshot.identity != self.identity or snapshot.contract != self.adapter.contract:
            raise ValueError("snapshot identity or numerical contract mismatch")
        if snapshot.tokens != prefix:
            raise ValueError("snapshot prefix mismatch")
        self.adapter.write(
            indices, snapshot.recurrent.unsqueeze(0), snapshot.convolution.unsqueeze(0)
        )
        self._tokens[lease.slot] = prefix

    def release(self, lease: RequestSlot) -> None:
        self.adapter.reset(self._indices(lease))
        del self._owners[lease.slot]
        del self._tokens[lease.slot]

    def change_identity(self, identity: CacheIdentity) -> None:
        """Invalidate cached state at a quiescent weight/context transition.

        Caller must drain GPU work, release all requests, use a fresh weight
        version for new weights, and coordinate the other model cache owners.
        Old snapshots remain allocated by their holders but fail restore checks.
        """
        if self._owners:
            raise ValueError("release all active requests before changing identity")
        if identity == self.identity:
            raise ValueError("new identity must differ")
        self.adapter.reset(torch.arange(1, self.adapter.recurrent.shape[0]))
        self.identity = identity
