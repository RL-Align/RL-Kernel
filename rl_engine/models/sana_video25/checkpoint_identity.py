# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned identity of the SANA-Video 2.5 base checkpoint (RFC #1177 row 01).

The few-step weights carry the same safetensors metadata as the base weights, so files are told
apart by path, size and SHA-256 only.
"""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

CHECKPOINT = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
FILES = CHECKPOINT["files"]
BASE_WEIGHTS = "checkpoints/SANA_Video_2.5.safetensors"


def verify_files(root: Path, names: Iterable[str]) -> None:
    """Check the named files of a local snapshot against their pins."""
    for name in names:
        if name not in FILES:
            raise ValueError(f"{name}: not pinned for the base checkpoint")
        pin, path, digest = FILES[name], root / name, hashlib.sha256()
        if (size := path.stat().st_size) != pin["size"]:
            raise ValueError(f"{name}: {size} bytes, pinned {pin['size']}")
        with path.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        if (sha256 := digest.hexdigest()) != pin["sha256"]:
            raise ValueError(f"{name}: SHA-256 {sha256}, pinned {pin['sha256']}")
