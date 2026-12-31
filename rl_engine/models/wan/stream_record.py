# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record of a Streaming Wan rollout, a sequence of ``StreamChunk`` (RFC #1354 row 02)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.models.wan.trajectory import (
    TrajectoryMismatch,
    WanTrajectory,
    _tensor_bytes,
    compare_trajectories,
)

NO_ADAPTER = "none"  # version of a forward without an adapter


class CacheEntry(NamedTuple):
    """K/V of one block, each [B, tokens, heads, head_dim] or its ``digest``."""

    frames: tuple[int, ...]  # kept latent frames of the clip, in the order of K/V
    positions: tuple[int, ...]  # temporal position at which each of them is rotated
    rotated: bool  # whether K is stored after the rotation
    adapter_version: str  # of the weights that computed K/V
    keys: Tensor
    values: Tensor


torch.serialization.add_safe_globals([CacheEntry])  # so that ``StreamChunk.load`` accepts it


def digest(tensor: Tensor) -> Tensor:
    """SHA-256 of dtype, shape and bytes of each sample, [B, 32]. A digest is returned as it is."""
    if tensor.dtype == torch.uint8:
        return tensor
    rows = []
    for x in tensor:
        row = hashlib.sha256(f"{x.dtype}{list(x.shape)}".encode())
        row.update(_tensor_bytes(x).contiguous().numpy().data)
        rows.append(row.digest())
    return torch.tensor(rows, dtype=torch.uint8)


def _metadata_digest(value: object) -> Tensor:
    return torch.tensor([hashlib.sha256(repr(value).encode()).digest()], dtype=torch.uint8)


def _entry_digests(name: str, entries: Sequence[CacheEntry]) -> Iterator[tuple[None, str, Tensor]]:
    for block, entry in enumerate(entries):
        yield None, f"{name}[{block}]", _metadata_digest(entry[:3])
        yield None, f"{name}[{block}].keys", digest(entry.keys)
        yield None, f"{name}[{block}].values", digest(entry.values)
    yield None, f"{name}[{len(entries)}]", torch.empty(0)  # never equal to a further entry


@dataclass(frozen=True, eq=False, kw_only=True)
class StreamChunk(WanTrajectory):
    """One chunk with initial noise in its first latent and the policy's ``adapter_version``."""

    index: int
    start_frame: int
    prompt_id: str
    step_versions: tuple[str, ...]  # adapter of each denoising step
    history: tuple[CacheEntry, ...]  # read by every step, one entry per block
    block_outputs: Tensor  # [B, T, blocks, tokens, dim], or the digests [B, T, blocks, 32]
    clean_estimates: Tensor  # [B, T, C, F, H, W]
    clean_pass: tuple[CacheEntry, ...]  # written by the timestep-0 pass on the last latent

    def __post_init__(self, take_ownership: bool) -> None:
        super().__post_init__(take_ownership)

        def snapshot(tensor: Tensor) -> Tensor:
            """As in the base class: finite, no graph, no copy of a buffer that is handed over."""
            tensor = tensor.detach()
            if not take_ownership or tensor.untyped_storage().nbytes() > tensor.nbytes:
                tensor = tensor.clone()
            if tensor.numel() and not all(map(math.isfinite, torch.aminmax(tensor))):
                raise ValueError("keys and values must contain only finite values")
            return tensor

        for name in ("history", "clean_pass"):
            entries = tuple(
                CacheEntry(
                    tuple(map(int, entry.frames)),
                    tuple(map(int, entry.positions)),
                    bool(entry.rotated),
                    str(entry.adapter_version),
                    snapshot(entry.keys),
                    snapshot(entry.values),
                )
                for entry in getattr(self, name)
            )
            object.__setattr__(self, name, entries)
        # ``load`` rejects NumPy scalars.
        object.__setattr__(self, "index", int(self.index))
        object.__setattr__(self, "start_frame", int(self.start_frame))
        object.__setattr__(self, "prompt_id", str(self.prompt_id))
        object.__setattr__(self, "step_versions", tuple(map(str, self.step_versions)))

        batch, steps = self.all_timesteps.shape
        if self.block_outputs.shape[:2] != (batch, steps):
            raise ValueError("block_outputs must have shape [B, T, ...]")
        if self.clean_estimates.shape != self.velocity.shape:
            raise ValueError("clean_estimates must have the shape of velocity")
        allowed = [(self.adapter_version,) * steps]
        if not self.clean_pass:
            # The KL forward of TempAct has no adapter, reads history built with one, writes no K/V.
            allowed.append((NO_ADAPTER,) * steps)
        versions = {entry.adapter_version for entry in self.history + self.clean_pass}
        if self.step_versions not in allowed or versions - {self.adapter_version}:
            raise ValueError(
                f"chunk {self.index} of {self.adapter_version} mixes adapters: "
                f"steps {self.step_versions}, cache {sorted(versions)}"
            )

    def _observations(self) -> Iterator[tuple[int | None, str, Tensor]]:
        for name in ("index", "start_frame", "prompt_id", "step_versions"):
            yield None, name, _metadata_digest(getattr(self, name))
        yield from _entry_digests("history", self.history)
        for step, name, tensor in super()._observations():
            if name == "velocity":
                for block, output in enumerate(self.block_outputs[:, step].unbind(1)):
                    yield step, f"block_outputs[{block}]", digest(output)
                yield step, f"block_outputs[{self.block_outputs.shape[2]}]", torch.empty(0)
            yield step, name, tensor
            if name == "velocity":
                yield step, "clean_estimates", self.clean_estimates[:, step]
        yield from _entry_digests("clean_pass", self.clean_pass)


def compare_streams(
    expected: Sequence[StreamChunk], actual: Sequence[StreamChunk]
) -> tuple[int, TrajectoryMismatch] | None:
    """The first chunk that differs and the first place in it. Its history precedes step zero."""
    for lhs, rhs in zip_longest(expected, actual):
        if lhs is None or rhs is None:
            return (lhs or rhs).index, TrajectoryMismatch("index")
        if mismatch := compare_trajectories(lhs, rhs):
            return lhs.index, mismatch
    return None
