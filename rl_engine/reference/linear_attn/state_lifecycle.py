# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU lifecycle oracle for QW4-19, not a serving allocator or vLLM adapter.

The caller selects slots. Both recurrent and convolution history belong to the
same request and prefix. Every read/snapshot copies storage; restore never casts.
"""

import torch
from torch import Tensor

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.contracts.operators.gdn_state import CacheIdentity, RequestSlot, StateSnapshot


class GDNStateLifecycle:
    """Single-layer, CPU-only oracle for ownership and prefix-copy semantics.

    vLLM must retain scheduling/allocation ownership in the eventual adapter.
    Host checks, copies, and token tuples here are for tests, not GPU hot paths.
    """

    def __init__(
        self,
        contract: GDNContract,
        identity: CacheIdentity,
        *,
        slots: int,
        conv_width: int = 4,
        state_dtype: torch.dtype = torch.float32,
        conv_dtype: torch.dtype = torch.bfloat16,
    ):
        if type(slots) is not int or slots < 1 or type(conv_width) is not int or conv_width < 1:
            raise ValueError("slots and conv_width must be positive integers")
        if state_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("recurrent state must be FP32 or BF16")
        contract.check_state_dtype(state_dtype)
        if conv_dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("unsupported convolution state dtype")
        self.contract, self.identity = contract, identity
        channels = 2 * contract.num_k_heads * contract.key_dim
        channels += contract.num_v_heads * contract.value_dim
        self._recurrent = torch.zeros(
            slots,
            contract.num_v_heads,
            contract.value_dim,
            contract.key_dim,
            device="cpu",
            dtype=state_dtype,
        )
        self._conv = torch.zeros(slots, channels, conv_width - 1, device="cpu", dtype=conv_dtype)
        self._owners: dict[int, RequestSlot] = {}
        self._generations = [0] * slots
        self._tokens: dict[int, tuple[int, ...]] = {}

    def _check(self, lease: RequestSlot) -> int:
        if self._owners.get(lease.slot) is not lease:
            raise ValueError("stale or unowned request slot")
        return lease.slot

    @staticmethod
    def _check_tokens(tokens: tuple[int, ...]) -> None:
        if not isinstance(tokens, tuple) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("tokens must be a tuple of nonnegative integer token IDs")

    def _check_states(self, recurrent: Tensor, convolution: Tensor) -> None:
        for name, value, bank in (
            ("recurrent", recurrent, self._recurrent),
            ("convolution", convolution, self._conv),
        ):
            if value.layout != torch.strided:
                raise ValueError(f"{name} state must use strided storage")
            if (
                value.shape != bank.shape[1:]
                or value.dtype != bank.dtype
                or value.device != bank.device
            ):
                raise ValueError(f"{name} state must match logical shape, dtype and CPU device")

    def _check_writable(self) -> None:
        if self._recurrent.is_inference() and not torch.is_inference_mode_enabled():
            raise RuntimeError("mutating inference banks requires torch.inference_mode()")

    def acquire(self, request_id: str, slot: int) -> RequestSlot:
        """Start a fresh request at a caller-selected free slot, including slot zero."""
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be nonempty")
        if type(slot) is not int or not 0 <= slot < len(self._generations):
            raise ValueError("slot is out of range")
        if slot in self._owners or any(x.request_id == request_id for x in self._owners.values()):
            raise ValueError("slot or request already active")
        self._check_writable()
        self._generations[slot] += 1
        lease = RequestSlot(request_id, slot, self._generations[slot])
        self._recurrent[slot].zero_()
        self._conv[slot].zero_()
        self._owners[slot] = lease
        self._tokens[slot] = ()
        return lease

    def read(self, lease: RequestSlot) -> StateSnapshot:
        slot = self._check(lease)
        return StateSnapshot(
            self.identity,
            self.contract,
            self._tokens[slot],
            self._recurrent[slot].clone(),
            self._conv[slot].clone(),
        )

    def advance(
        self,
        lease: RequestSlot,
        *,
        start: int,
        tokens: tuple[int, ...],
        recurrent: Tensor,
        convolution: Tensor,
    ) -> None:
        """Accept both states after processing exactly the supplied new tokens.

        Arithmetic remains owned by the caller. Offset checks detect stale/double
        commits; empty advances are rejected because empty calls must not mutate.
        """
        slot = self._check(lease)
        self._check_tokens(tokens)
        if type(start) is not int or start != len(self._tokens[slot]) or not tokens:
            raise ValueError("advance requires nonempty tokens at the current prefix length")
        self._check_states(recurrent, convolution)
        self._check_writable()
        with torch.no_grad():
            self._recurrent[slot].copy_(recurrent)
            self._conv[slot].copy_(convolution)
        self._tokens[slot] += tokens

    def restore(
        self, lease: RequestSlot, snapshot: StateSnapshot, *, prefix: tuple[int, ...]
    ) -> None:
        """Fork a compatible cached prefix into a fresh request without aliasing."""
        slot = self._check(lease)
        self._check_tokens(prefix)
        if self._tokens[slot]:
            raise ValueError("restore requires a fresh request")
        if snapshot.identity != self.identity or snapshot.contract != self.contract:
            raise ValueError("prefix identity or numerical contract mismatch")
        if snapshot.tokens != prefix:
            raise ValueError("cached prefix tokens do not match")
        self._check_states(snapshot.recurrent, snapshot.convolution)
        self._check_writable()
        with torch.no_grad():
            self._recurrent[slot].copy_(snapshot.recurrent)
            self._conv[slot].copy_(snapshot.convolution)
        self._tokens[slot] = prefix

    def release(self, lease: RequestSlot) -> None:
        slot = self._check(lease)
        self._check_writable()
        self._recurrent[slot].zero_()
        self._conv[slot].zero_()
        del self._owners[slot]
        del self._tokens[slot]
