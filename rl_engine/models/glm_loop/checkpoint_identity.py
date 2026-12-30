# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned files of both GLM-5.4 releases and their quantized weights (RFC #1388 row 01)."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

RELEASES = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())


def verify_files(root: Path, release: str, names: Sequence[str] = ()) -> None:
    """Check files of a local snapshot against the pins of one release, all of them by default."""
    files = RELEASES[release]["files"]
    for name in names or files:
        if name not in files:
            raise ValueError(f"{name}: not pinned for {release}")
        pin, path, digest = files[name], root / name, hashlib.sha256()
        if (size := path.stat().st_size) != pin["size"]:
            raise ValueError(f"{name}: {size} bytes, pinned {pin['size']} for {release}")
        with path.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        if (sha256 := digest.hexdigest()) != pin["sha256"]:
            raise ValueError(f"{name}: SHA-256 {sha256}, pinned {pin['sha256']} for {release}")


def map_scales(root: Path) -> dict[str, str]:
    """Map quantized weights to their scales by name. The config has to list exactly the others."""
    config = json.loads((root / "config.json").read_bytes())["quantization_config"]
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    # The config lists the loop gates under other names than the shards.
    gates = "model.language_model.loop_damp_gates.", "loop_region_gate_1_"
    listed = {name.replace(*gates) for name in config["modules_to_not_convert"]}
    scales = {name: f"{name}_scale_inv" for name in index if f"{name}_scale_inv" in index}
    unscaled = set(index).difference(scales, scales.values())
    unquantized = {name for name in index if listed & {name, name.rpartition(".")[0]}}
    if unscaled != unquantized:
        raise ValueError(f"{min(unscaled ^ unquantized)}: config and shard index disagree")
    return scales
