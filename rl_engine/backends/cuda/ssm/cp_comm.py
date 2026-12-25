# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Point-to-point state handoff and rank-ordered gathers for contiguous CP."""

from contextlib import contextmanager

import torch
import torch.distributed as dist


def validate_boundary(state, halo, *, batch, heads, reverse):
    """Validate both payloads before enqueueing either transfer."""
    if state.shape != (batch, heads, 64, 128) or state.dtype != torch.float32:
        raise ValueError("expected FP32 SSM boundary [B,H,64,128]")
    if (
        halo.shape != (batch, heads * 96, 3)
        or halo.device != state.device
        or halo.dtype != (torch.float32 if reverse else torch.bfloat16)
    ):
        raise ValueError("expected BF16 history in forward and FP32 halo gradients in reverse")


def ordered_gather(local, sizes, group, *, axis=0):
    """Gather ragged shards using equal transport buffers. Strip padding before use."""
    if len(sizes) == 1:
        if local.size(axis) != sizes[0]:
            raise ValueError("incorrect local length")
        return local
    rank = dist.get_rank(group)
    if dist.get_world_size(group) != len(sizes) or sizes[rank] != local.size(axis):
        raise ValueError("incorrect CP group or local length")
    x = local.movedim(axis, 0)
    width = max(sizes)
    if x.size(0) < width:
        send = x.new_zeros((width, *x.shape[1:]))
        send[: x.size(0)].copy_(x)
    else:
        send = x.contiguous()
    # Process-group workers can complete a write outside the caller's
    # inference_mode context. Use ordinary destination tensors on the wire.
    with torch.inference_mode(False):
        buf = x.new_empty((width * len(sizes), *x.shape[1:]))
    dist.all_gather_into_tensor(buf, send, group=group)
    if min(sizes) != width:
        buf = torch.cat([buf.narrow(0, i * width, n) for i, n in enumerate(sizes)])
    return buf.movedim(0, axis).contiguous()


class BoundaryTransport:
    """One NCCL group per TP slice. Group rank is the logical shard index."""

    def __init__(self, plan, group, device, *, measure=False):
        self.plan = plan
        self.group = group
        self.device = torch.device(device)
        self.world = plan.topology.cp_size
        self.heads = 64 // plan.topology.tp_size
        self.events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] | None = (
            [] if measure else None
        )
        if torch.version.hip is not None or self.device.type != "cuda":
            raise ValueError("Nemotron CP requires NVIDIA CUDA")
        self.rank = 0
        if self.world > 1:
            if not dist.is_initialized() or dist.get_backend(group) != "nccl":
                raise RuntimeError("multi-rank CP requires an initialized NCCL group")
            if dist.get_world_size(group) != self.world:
                raise ValueError("CP group size mismatch")
            self.rank = dist.get_rank(group)
            # This first collective also initializes the communicator before
            # any P2P operation with only a subset of its ranks.
            signature = torch.tensor(
                [*plan.offsets, plan.topology.tp_size, plan.topology.tp_rank],
                dtype=torch.int64,
                device=device,
            )
            self._agree(signature, "sequence cuts or TP ownership")

    def _agree(self, values, name):
        """Compare equal-sized metadata before exchanging larger payloads."""
        with torch.inference_mode(False):
            peers = torch.empty((self.world, *values.shape), device=self.device, dtype=values.dtype)
        dist.all_gather_into_tensor(peers.flatten(0, 1), values.contiguous(), group=self.group)
        if not torch.equal(peers, values.expand_as(peers)):
            raise ValueError(f"CP ranks disagree on {name}")

    @contextmanager
    def _record(self, name):
        if self.events is None:
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.events.append((name, start, end))

    def timings(self):
        """Read measured stream intervals after the caller synchronizes the step."""
        totals: dict[str, float] = {}
        for name, begin, end in self.events or ():
            totals[name] = totals.get(name, 0.0) + begin.elapsed_time(end)
        return totals

    def gather(self, x, *, axis=0, sizes=None, name="gather"):
        with self._record(name):
            return ordered_gather(
                x, self.plan.sizes if sizes is None else sizes, self.group, axis=axis
            )

    def check_requests(self, keys):
        """Validate explicit request metadata before entering the P2P chain."""
        if (
            keys.ndim != 2
            or keys.shape[1] != 2
            or keys.dtype != torch.int64
            or keys.device != self.device
        ):
            raise ValueError("expected int64 request keys on the local device")
        if self.world > 1:
            # A mismatched number of rows must fail before the variable-size
            # key exchange. NCCL requires equal counts at this collective.
            self._agree(keys.new_tensor([keys.size(0)]), "request count")
            self._agree(keys, "request order")
        if (keys < 0).any() or torch.unique(keys[:, 0]).numel() != keys.size(0):
            raise ValueError("request IDs must be unique and keys nonnegative")

    def _peer(self, rank):
        if not 0 <= rank < self.world:
            raise ValueError("CP peer out of range")
        return dist.get_global_rank(self.group, rank) if self.group is not None else rank

    def receive(self, batch, *, reverse):
        """The owning end of the chain supplies the zero boundary condition."""
        other = self.rank + (1 if reverse else -1)
        with torch.inference_mode(False):
            state = torch.empty(
                (batch, self.heads, 64, 128), device=self.device, dtype=torch.float32
            )
            halo = torch.empty(
                (batch, self.heads * 96, 3),
                device=self.device,
                dtype=torch.float32 if reverse else torch.bfloat16,
            )
        if not 0 <= other < self.world:
            return state.zero_(), halo.zero_()
        with self._record("reverse_receive" if reverse else "forward_receive"):
            peer = self._peer(other)
            dist.recv(state, src=peer, group=self.group)
            dist.recv(halo, src=peer, group=self.group)
        return state, halo

    def send(self, state, halo, *, reverse):
        validate_boundary(state, halo, batch=state.shape[0], heads=self.heads, reverse=reverse)
        if state.device != self.device:
            raise ValueError("CP payload device mismatch")
        other = self.rank + (-1 if reverse else 1)
        if 0 <= other < self.world:
            with self._record("reverse_send" if reverse else "forward_send"):
                peer = self._peer(other)
                dist.send(state.contiguous(), dst=peer, group=self.group)
                dist.send(halo.contiguous(), dst=peer, group=self.group)
