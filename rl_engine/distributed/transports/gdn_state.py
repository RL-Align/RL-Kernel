# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered point-to-point transport for GDN state and its first-order gradients."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable


@dataclass(frozen=True)
class GDNState:
    """Convolution history and recurrent memory in logical sequence order."""

    conv: torch.Tensor
    """Pre-convolution history [sequences, channels, width - 1], oldest first."""

    recurrent: torch.Tensor
    """V-major GDN state [sequences, value_heads, value_dim, key_dim]."""

    def select(self, sequence: int) -> GDNState:
        """Keep the sequence axis so one chunk can use a one-slot state bank."""
        return GDNState(self.conv.narrow(0, sequence, 1), self.recurrent.narrow(0, sequence, 1))


@dataclass(frozen=True)
class _StateSpec:
    """Wire format of one sequence. Retains no activation storage for backward."""

    conv_shape: torch.Size
    """Shape of one convolution slot, including the leading singleton axis."""

    conv_dtype: torch.dtype
    """History precision chosen by the local convolution."""

    recurrent_shape: torch.Size
    """Shape of a single V-major recurrent slot."""

    recurrent_dtype: torch.dtype
    """Recurrent memory precision, independent of history precision."""

    device: torch.device
    """Receiver's local device, which can have a different ordinal on each rank."""

    @classmethod
    def from_banks(cls, state: GDNState) -> _StateSpec:
        """Each message contains one active slot, regardless of the packed batch size."""
        return cls(
            conv_shape=torch.Size((1, *state.conv.shape[1:])),
            conv_dtype=state.conv.dtype,
            recurrent_shape=torch.Size((1, *state.recurrent.shape[1:])),
            recurrent_dtype=state.recurrent.dtype,
            device=state.conv.device,
        )


@dataclass(frozen=True)
class _Peer:
    """Torch send/recv expect a global peer rank even with a CP subgroup."""

    group: dist.ProcessGroup
    global_rank: int
    spec: _StateSpec

    def send(self, conv: torch.Tensor, recurrent: torch.Tensor) -> None:
        """Keep wire order and storage dtypes identical in both directions."""
        dist.send(conv.contiguous(), dst=self.global_rank, group=self.group)
        dist.send(recurrent.contiguous(), dst=self.global_rank, group=self.group)

    def receive(self) -> GDNState:
        """Receive into fresh contiguous buffers in the original storage precision."""
        spec = self.spec
        conv = torch.empty(spec.conv_shape, dtype=spec.conv_dtype, device=spec.device)
        recurrent = torch.empty(
            spec.recurrent_shape, dtype=spec.recurrent_dtype, device=spec.device
        )
        dist.recv(conv, src=self.global_rank, group=self.group)
        dist.recv(recurrent, src=self.global_rank, group=self.group)
        return GDNState(conv, recurrent)


class _SendState(torch.autograd.Function):
    """A forward send becomes a receive of both state gradients in backward."""

    @staticmethod
    def forward(
        ctx, order: torch.Tensor, conv: torch.Tensor, recurrent: torch.Tensor, peer: _Peer
    ) -> torch.Tensor:
        ctx.peer = peer
        peer.send(conv, recurrent)
        return order

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_order: torch.Tensor):
        gradients = ctx.peer.receive()
        return grad_order, gradients.conv, gradients.recurrent, None


class _ReceiveState(torch.autograd.Function):
    """Return the incoming state as differentiable inputs to the local chunk."""

    @staticmethod
    def forward(ctx, order: torch.Tensor, peer: _Peer):
        ctx.peer = peer
        received = peer.receive()
        return order, received.conv, received.recurrent

    @staticmethod
    @once_differentiable
    def backward(
        ctx, grad_order: torch.Tensor, grad_conv: torch.Tensor, grad_recurrent: torch.Tensor
    ):
        # Autograd materializes zeros for an unused state. The peer still expects
        # both messages, even when this rank's local loss is identically zero.
        ctx.peer.send(grad_conv, grad_recurrent)
        return grad_order, None


class _OrderedOutput(torch.autograd.Function):
    """Connect a public result to the last transfer without any arithmetic."""

    @staticmethod
    def forward(ctx, order: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx, grad_value: torch.Tensor):
        return grad_value.new_empty(0), grad_value


class GDNStateChannel:
    """One forward call's local ordering of sends and receives on a CP group.

    A rank may send a prefix, then receive a suffix from the same peer. Backward
    must send the suffix gradient before waiting for the prefix gradient. Thread
    an empty tensor through the local operations to enforce this order even for
    disjoint chunks. It is never sent and never added to a floating-point value.
    """

    def __init__(self, group: dist.ProcessGroup, initial_state: GDNState) -> None:
        self._group = group
        self._spec = _StateSpec.from_banks(initial_state)
        self._order = torch.empty(
            0, device=self._spec.device, requires_grad=torch.is_grad_enabled()
        )

    def _peer(self, rank: int) -> _Peer:
        """Resolve a group-relative owner only at the PyTorch transport boundary."""
        return _Peer(self._group, dist.get_global_rank(self._group, rank), self._spec)

    def send(self, state: GDNState, destination: int) -> None:
        """Send one sequence to the next owner, retaining only buffer metadata."""
        self._order = _SendState.apply(
            self._order, state.conv, state.recurrent, self._peer(destination)
        )

    def receive(self, source: int) -> GDNState:
        """Receive the two tensors for one sequence from its previous owner."""
        self._order, conv, recurrent = _ReceiveState.apply(self._order, self._peer(source))
        return GDNState(conv, recurrent)

    def ordered_output(self, value: torch.Tensor) -> torch.Tensor:
        """Make local backward visit every transfer, including the final send."""
        if not torch.is_grad_enabled():
            # A callback may return a view of a trainable input even inside no_grad.
            return value.detach()
        if self._order.grad_fn is None:
            return value
        return _OrderedOutput.apply(self._order, value)
