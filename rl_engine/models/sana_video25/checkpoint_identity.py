# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned identity of the SANA-Video 2.5 base checkpoint (RFC #1177 row 01).

``checkpoint.json`` pins the reference source commit and, at one Hugging Face revision, the size
and SHA-256 of the base weights, the text encoder and the license files. The few-step weights
carry the same safetensors metadata as the base weights, so files are told apart by path, size
and digest only.
"""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

CHECKPOINT = json.loads(Path(__file__).with_name("checkpoint.json").read_text(encoding="utf-8"))
FILES = CHECKPOINT["files"]
BASE_WEIGHTS = "checkpoints/SANA_Video_2.5.safetensors"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(root: Path, names: Iterable[str]) -> None:
    """Check the named files of a local snapshot against their pins. ``FILES`` names them all."""
    for name in names:
        if name not in FILES:
            raise ValueError(f"{name}: not pinned for the base checkpoint")
        pin, size = FILES[name], (root / name).stat().st_size
        if size != pin["size"]:
            raise ValueError(f"{name}: {size} bytes, pinned {pin['size']}")
        digest = _sha256_file(root / name)
        if digest != pin["sha256"]:
            raise ValueError(f"{name}: SHA-256 {digest}, pinned {pin['sha256']}")
