# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned causal Wan checkpoint and stream fixtures (RFC #1354 row 01).

Other files of the release have the same size, entry, tensor names and shapes as the pinned one,
so only the SHA-256 tells them apart. The prompt of a fixture is row ``index`` of its file, counted
from 0 without a header.
"""

import hashlib
import json
from collections.abc import Mapping
from mmap import ACCESS_READ, mmap
from pathlib import Path

import torch

from rl_engine.moe.contract import tensor_sha256

PINS = json.loads(Path(__file__).with_name("causal_checkpoint.json").read_bytes())


def base_tensors(prefix: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Map every tensor name of a checkpoint to its name and shape in the Wan2.1 1.3B transformer.

    ``prefix`` is the only part of a name that the map removes.
    """
    base = PINS["base"]
    return {
        prefix + name.format(i): (base_name.format(i), tuple(shape))
        for name, (base_name, shape) in base["tensors"].items()
        for i in range(base["blocks"])
    }


def load_weights(path: Path, checkpoint: str, chunk_frames: int) -> dict[str, torch.Tensor]:
    """Check a file against its pin and return its weights in BF16 under the base names.

    ``chunk_frames`` is the setting of the run. The file does not show for which one it was trained.
    """
    pin = PINS["checkpoints"][checkpoint]
    if chunk_frames != pin["chunk_frames"]:
        raise ValueError(f"{checkpoint}: chunk_frames {chunk_frames}, pinned {pin['chunk_frames']}")
    if (size := path.stat().st_size) != pin["size"]:
        raise ValueError(f"{path}: {size} bytes, pinned {pin['size']}")
    with path.open("rb") as stream, mmap(stream.fileno(), 0, access=ACCESS_READ) as content:
        sha256 = hashlib.sha256(content).hexdigest()
    if sha256 != pin["sha256"]:
        raise ValueError(f"{path}: SHA-256 {sha256}, pinned {pin['sha256']}")

    entries = torch.load(path, weights_only=True, mmap=True)
    if pin["entry"] not in entries:
        raise ValueError(f"{path}: no entry {pin['entry']}, only {list(entries)}")
    tensors, names = entries[pin["entry"]], base_tensors(pin["prefix"])
    found = {(name, str(tensor.dtype), tuple(tensor.shape)) for name, tensor in tensors.items()}
    expected = {(name, pin["dtype"], shape) for name, (_, shape) in names.items()}
    if found != expected:
        missing, unexpected = sorted(expected - found), sorted(found - expected)
        raise ValueError(f"{path}: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return {names[name][0]: tensor.bfloat16() for name, tensor in tensors.items()}


def weights_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Return the SHA-256 over name, dtype, shape and SHA-256 of all tensors, sorted by name.

    For the pinned weights under their base names it is the ``bf16_sha256`` of the pin.
    """
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        shape = list(tensor.shape)
        digest.update(f"{name} {tensor.dtype}{shape} {tensor_sha256(tensor)}\n".encode())
    return digest.hexdigest()
