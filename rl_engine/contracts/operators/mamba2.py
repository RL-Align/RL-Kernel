# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Geometry and cache ownership for the Nemotron-3-Nano Mamba-2 mixer."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Mamba2SSDContract:
    """One local slice of complete groups. Each group owns eight heads.

    conv_compute_dtype selects the four taps and SiLU before the BF16 store.
    Carry the same contract across training, prefill, and decode.
    """

    tp_size: int = 1
    head_dim: int = 64
    state_dim: int = 128
    chunk_size: int = 128
    conv_width: int = 4
    epsilon: float = 1e-5
    norm_before_gate: bool = False
    dt_limit: tuple[float, float] = (0.0, float("inf"))
    conv_compute_dtype: torch.dtype = torch.float32

    def __post_init__(self):
        if self.conv_compute_dtype not in (torch.float32, torch.float64):
            raise ValueError("convolution compute dtype must be float32 or float64")
        if type(self.tp_size) is not int or self.tp_size not in (1, 2, 4, 8):
            raise ValueError("expected TP1/2/4/8 with complete groups of eight heads")
        dims = self.head_dim, self.state_dim, self.chunk_size, self.conv_width
        if any(type(d) is not int for d in dims) or dims != (64, 128, 128, 4):
            raise ValueError("expected P=64, N=128, chunk_size=128 and four conv taps")
        if self.norm_before_gate is not False or self.epsilon != 1e-5:
            raise ValueError("expected gate before group RMSNorm with eps=1e-5")
        if self.dt_limit != (0.0, float("inf")):
            raise ValueError("expected the checkpoint's default dt_limit=(0,inf)")

    @property
    def heads(self):
        return 64 // self.tp_size

    @property
    def groups(self):
        return self.heads // 8

    @property
    def inner(self):
        return self.heads * self.head_dim

    @property
    def channels(self):
        return self.inner + 2 * self.groups * self.state_dim

    @property
    def split(self):
        return self.inner, self.channels, self.heads

    def validate_offset(self, offset):
        if type(offset) is not int or offset < 0 or offset % self.chunk_size:
            raise ValueError("a bare state can resume only at a 128-token boundary")

    def provenance(self):
        return dict(
            backend="nemotron3.triton.ssd128.v1",
            tp_size=self.tp_size,
            heads=self.heads,
            groups=self.groups,
            chunk_size=self.chunk_size,
            chunk_anchor="sequence_start",
            state_dtype="float32",
            conv_compute_dtype=str(self.conv_compute_dtype).removeprefix("torch."),
            halo_width=3,
            norm_before_gate=False,
            tf32=False,
            fallback=False,
        )


@dataclass(frozen=True)
class Mamba2StateCacheSpec:
    slots: int
    contract: Mamba2SSDContract = Mamba2SSDContract()
    state_dtype: torch.dtype = torch.float32
    conv_dtype: torch.dtype = torch.bfloat16

    def __post_init__(self):
        if type(self.slots) is not int or self.slots <= 0:
            raise ValueError("cache requires positive slot count")
        if not isinstance(self.contract, Mamba2SSDContract):
            raise TypeError("cache requires a Mamba2SSDContract")
        if self.state_dtype != torch.float32 or self.conv_dtype != torch.bfloat16:
            raise ValueError("the cache requires FP32 SSM and BF16 convolution states")

    def check_slots(self, indices):
        slots = tuple(indices)
        if not slots or any(type(i) is not int or not 0 <= i < self.slots for i in slots):
            raise ValueError("expected nonempty, in-range host slot IDs")
        if len(set(slots)) != len(slots):
            raise ValueError("duplicate cache slot")
        return slots


def packed_offsets(cu_seqlens, total):
    cuts = tuple(cu_seqlens)
    if (
        len(cuts) < 2
        or any(type(i) is not int for i in cuts)
        or cuts[0] != 0
        or cuts[-1] != total
        or any(a >= b for a, b in zip(cuts[:-1], cuts[1:], strict=True))
    ):
        raise ValueError("expected host offsets for nonempty complete requests")
    return cuts
