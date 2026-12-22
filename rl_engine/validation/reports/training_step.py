# SPDX-License-Identifier: Apache-2.0
"""Opt-in per-rank measurements. Only one peak-counter owner per device."""

from contextlib import contextmanager
from time import perf_counter

import torch


class TrainingStep:
    """Time a single step on the caller's stream. Regions may overlap.

    Storage bytes are a point-in-time attribution, first category wins.
    Missing categories and host allocator counters are unknown, not zero.
    The caller joins auxiliary streams before ending the full step.
    """

    categories = (
        "parameters",
        "gradients",
        "optimizer",
        "activations",
        "logits",
        "communication_workspace",
        "temporary",
    )

    def __init__(self, device, rank=0):
        self.device = torch.device(device)
        self.rank = rank
        self.events: list = []
        self.api = None if self.device.type == "cpu" else getattr(torch, self.device.type)
        if self.api:
            if self.device.index is not None and self.device.index != self.api.current_device():
                raise ValueError("select the rank device before profiling")
            self.device = torch.device(self.device.type, self.api.current_device())
            self.api.synchronize()
            self.api.reset_peak_memory_stats()

    def _stamp(self):
        if self.api is None:
            return perf_counter()
        event = self.api.Event(enable_timing=True)
        event.record()
        return event

    @contextmanager
    def region(self, name):
        start = self._stamp()
        try:
            yield
        finally:
            self.events.append((name, start, self._stamp()))

    def report(self, **groups):
        if groups.keys() - set(self.categories):
            raise ValueError("unknown storage category")
        if self.api:
            self.api.synchronize()
        times: dict[str, float] = {}
        for name, start, end in self.events:
            elapsed = start.elapsed_time(end) if self.api else 1000 * (end - start)
            times[name] = times.get(name, 0.0) + elapsed
        seen = set()
        sizes: dict[str, int | None] = dict.fromkeys(self.categories)
        for name in self.categories:
            if name not in groups:
                continue
            size = 0
            for t in groups[name]:
                if not isinstance(t, torch.Tensor) or t.device.type != self.device.type:
                    continue
                if self.device.index is not None and t.device.index != self.device.index:
                    continue
                storage = t.untyped_storage()
                key = (t.device, storage.data_ptr())
                if key not in seen:
                    size += storage.nbytes()
                    seen.add(key)
            sizes[name] = size
        counters = {
            k: getattr(self.api, k)() if self.api else None
            for k in (
                "memory_allocated",
                "memory_reserved",
                "max_memory_allocated",
                "max_memory_reserved",
            )
        }
        unknown = (
            max(0, counters["memory_allocated"] - sum(x or 0 for x in sizes.values()))
            if self.api
            else None
        )
        return dict(
            rank=self.rank,
            device=str(self.device),
            elapsed_ms=times,
            live_storage_bytes=sizes,
            unattributed_allocated_bytes=unknown,
            allocator_bytes=counters,
        )
