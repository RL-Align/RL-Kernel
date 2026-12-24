# SPDX-License-Identifier: Apache-2.0
"""Bounded scratch for the packed TP (maximum, sum-exp) exchange."""

import threading

import torch
import torch.distributed as dist


class VocabWorkspace:
    """One FP32 allocation per explicit group and rank. Never exports scratch views.

    All group members must enter validated LogP operations in the same order.
    The staging lane and gathered rank lanes are separated by multiples of 512 bytes.
    """

    def __init__(self, group, device, max_bytes):
        self.group = group if group is not None else dist.group.WORLD
        self.rank = dist.get_rank(self.group)
        self.world = dist.get_world_size(self.group)
        device = torch.device(device)
        if self.rank < 0 or device.type not in ("cpu", "npu"):
            raise ValueError("expected a group member on CPU or NPU")
        self._stride = max_bytes // ((self.world + 1) * 512) * 128
        if self._stride <= 0:
            raise ValueError("workspace must fit at least one aligned lane per rank and staging")
        self._buffer = torch.empty(
            (self.world + 1, self._stride), device=device, dtype=torch.float32
        )
        self.device = self._buffer.device
        self._lock = threading.Lock()
        self._event = None
        self._work = None
        self._failed = False
        self._closed = False
        self.transfers = 0
        self.waits = 0

    @property
    def workspace_size_bytes(self):
        return 0 if self._closed else self._buffer.numel() * 4

    def signature(self, group, device):
        group = group if group is not None else dist.group.WORLD
        ready = (
            group is self.group
            and device == self.device
            and not self._closed
            and not self._failed
            and dist.get_rank(group) == self.rank
            and (device.type == "cpu" or torch.npu.current_device() == device.index)
        )
        return self._stride if ready else -1

    @torch.no_grad()
    def gather_tiles(self, m, s, counts):
        """Copy rank-owned tiles into independent, globally ordered merge inputs."""
        with self._lock:
            if self.signature(self.group, m.device) < 0:
                raise RuntimeError("workspace is closed, failed or on the wrong device")
            width = max(counts)
            rows = self._stride // (2 * width)
            if not rows:
                raise ValueError("workspace cannot fit one row of TP statistics")
            maxima = m.new_empty((m.size(0), sum(counts)))
            sums = torch.empty_like(maxima)
            stream = None
            if self.device.type == "npu":
                stream = torch.npu.current_stream(self.device)
                if self._event is not None:
                    stream.wait_event(self._event)
                    self.waits += 1
                self._buffer.record_stream(stream)
            try:
                for start in range(0, m.size(0), rows):
                    end = min(start + rows, m.size(0))
                    size = (end - start) * width * 2
                    stage = self._buffer[0, :size].view(-1, width, 2)
                    stage.zero_()
                    stage[:, : m.size(1), 0].copy_(m[start:end])
                    stage[:, : s.size(1), 1].copy_(s[start:end])
                    inbox = self._buffer[1:, :size].view(self.world, end - start, width, 2)
                    self._work = dist.all_gather(
                        list(inbox.unbind()), stage, group=self.group, async_op=True
                    )
                    self._work.wait()
                    self._work = None
                    self.transfers += 1
                    offset = 0
                    for rank, count in enumerate(counts):
                        dst = (slice(start, end), slice(offset, offset + count))
                        maxima[dst].copy_(inbox[rank, :, :count, 0])
                        sums[dst].copy_(inbox[rank, :, :count, 1])
                        offset += count
                if stream is not None:
                    self._event = torch.npu.Event()
                    self._event.record(stream)
            except BaseException:
                self._failed = True
                raise
            return maxima, sums

    def close(self):
        with self._lock:
            if self._closed:
                return
            if self._work is not None:
                self._work.wait()
                self._work = None
            if self._failed and self.device.type == "npu":
                torch.npu.synchronize(self.device)
            elif self._event is not None:
                self._event.synchronize()
            self._closed = True
            del self._buffer
