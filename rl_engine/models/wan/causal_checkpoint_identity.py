# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned causal Wan checkpoint and stream fixtures (RFC #1354 row 01).

Other files of the release have the same size, entry, tensor names and shapes as the pinned one, but
another SHA-256. The prompt of a fixture is row ``index`` of its file, counted from 0 without a
header.
"""

import json
from pathlib import Path

import torch

from rl_engine.models.wan.checkpoint_identity import (
    _sha256_file,
    expected_transformer_schema,
    load_checkpoint_profile,
)

PINS = json.loads(Path(__file__).with_name("causal_checkpoint.json").read_bytes())
CONFIG = load_checkpoint_profile(PINS["base"]["checkpoint"])["config"]


def base_tensors(prefix: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Map every tensor name of a checkpoint to its name and shape in the Wan2.1 1.3B transformer.

    ``prefix`` is the only part of a name that the map removes.
    """
    schema = expected_transformer_schema(CONFIG)
    return {
        prefix + name.format(i): (base_name.format(i), schema[base_name.format(i)].shape)
        for name, base_name in PINS["base"]["names"].items()
        for i in range(CONFIG["num_layers"])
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
    if (sha256 := _sha256_file(path)) != pin["sha256"]:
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
