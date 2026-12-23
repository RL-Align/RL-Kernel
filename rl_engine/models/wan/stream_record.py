# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Record of a Streaming Wan rollout, a sequence of ``Chunk`` (RFC #1354 row 02).

The caller decides which tensors to keep. In place of the others the record holds their digest. The
fields follow the order in which the model runs, so ``first_divergence`` names the first place where
two streams differ.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, is_dataclass
from itertools import zip_longest
from os import PathLike
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from rl_engine.moe.contract import tensor_sha256


@dataclass(frozen=True, eq=False)
class CacheEntry:
    """K/V in the cache of one block."""

    frames: tuple[int, ...]  # kept latent frames of the clip, in the order of K/V
    positions: tuple[int, ...]  # temporal position at which each of them is rotated
    rotated: bool  # whether K is stored after the rotation
    adapter_version: str | None  # of the weights that computed K/V
    keys: Tensor | str
    values: Tensor | str


@dataclass(frozen=True, eq=False, kw_only=True)
class Step:
    """One forward of a chunk. A rollout ends each chunk with the timestep-0 pass."""

    adapter_version: str | None  # None without an adapter
    timestep: Tensor | str  # as passed to the model
    sigmas: Tensor | str | None = None  # FP32, of this step and of the next one
    latents: Tensor | str
    # Output of each block, in the timestep-0 pass the K/V that the block writes.
    blocks: tuple[Tensor | str | CacheEntry, ...] = ()
    velocity: Tensor | str | None = None
    clean_estimate: Tensor | str | None = None
    noise: Tensor | str | None = None  # added after the step
    log_prob: Tensor | str | None = None  # only where noise is added


@dataclass(frozen=True, eq=False)
class Chunk:
    """One chunk of latent frames."""

    index: int
    start_frame: int
    prompt_id: str
    noise: Tensor | str
    history: tuple[CacheEntry, ...]  # what every forward of the chunk reads, one entry per block
    steps: tuple[Step, ...]


def digest(tensor: Tensor) -> str:
    """Dtype, shape and SHA-256 of the bytes."""
    # squeeze, because tensor_sha256 fails for one value out of a row, such as log_probs[:, 1].
    return f"{tensor.dtype}{list(tensor.shape)} {tensor_sha256(tensor.squeeze())}"


def save_chunk(chunk: Chunk, path: str | PathLike[str]) -> None:
    """Write a chunk and the tensors that it keeps as one safetensors file."""
    tensors = {}

    def encode(node: Any) -> Any:
        if not isinstance(node, Tensor):
            return vars(node)
        # A copy, because safetensors rejects overlapping views, such as the sigmas of two steps.
        tensor = node.to("cpu", copy=True, memory_format=torch.contiguous_format)
        name = digest(tensor)
        tensors[name] = tensor
        return {"tensor": name}

    record = json.dumps(chunk, default=encode)
    sha256 = hashlib.sha256(record.encode()).hexdigest()
    save_file(tensors, path, metadata={"chunk": record, "sha256": sha256})


def load_chunk(path: str | PathLike[str]) -> Chunk:
    """Read a chunk. Its record, its tensors and its adapter versions are checked."""
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata()
        if hashlib.sha256(metadata["chunk"].encode()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"the record in {path} has changed")

        def build_node(node: dict[str, Any]) -> Tensor | CacheEntry | Step | Chunk:
            if "tensor" in node:
                tensor = file.get_tensor(node["tensor"])
                if (found := digest(tensor)) != node["tensor"]:
                    raise ValueError(f"{path} holds {found} as {node['tensor']}")
                return tensor
            node = {name: tuple(v) if isinstance(v, list) else v for name, v in node.items()}
            kind = CacheEntry if "frames" in node else Step if "timestep" in node else Chunk
            return kind(**node)

        chunk = json.loads(metadata["chunk"], object_hook=build_node)
    versions = {entry.adapter_version for entry in chunk.history}
    for step in chunk.steps:
        written = {entry.adapter_version for entry in step.blocks if isinstance(entry, CacheEntry)}
        # The KL forward of TempAct has no adapter, reads history built with one and writes no K/V.
        if step.adapter_version is not None or written:
            versions |= {step.adapter_version, *written}
    if len(versions) > 1:
        raise ValueError(f"chunk {chunk.index} mixes the adapters {sorted(map(str, versions))}")
    return chunk


def _divergence(expected: Any, actual: Any, place: str) -> str | None:
    """First place at or below ``place`` where two nodes of a record differ."""
    if isinstance(expected, tuple) and isinstance(actual, tuple):
        pairs = enumerate(zip_longest(expected, actual))
        found = (_divergence(*pair, f"{place}[{idx}]") for idx, pair in pairs)
    elif is_dataclass(expected) and is_dataclass(actual):
        fields = vars(expected).items()
        found = (_divergence(v, getattr(actual, name), f"{place}.{name}") for name, v in fields)
    else:
        expected, actual = (digest(v) if isinstance(v, Tensor) else v for v in (expected, actual))
        return None if expected == actual else place
    return next(filter(None, found), None)


def first_divergence(expected: Sequence[Chunk], actual: Sequence[Chunk]) -> str | None:
    """Place of the first value that differs between two streams, or None if they are equal."""
    for pair in zip_longest(expected, actual):
        index = next(chunk.index for chunk in pair if chunk)
        if place := _divergence(*pair, f"chunk[{index}]"):
            return place
    return None
