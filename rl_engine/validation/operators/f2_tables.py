# SPDX-License-Identifier: Apache-2.0
"""Export F2 fixtures on NVIDIA and verify them against a trusted manifest on HIP."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

from rl_engine.ops.rope.rope_table import (
    RoPETableIdentity,
    build_shared_rope_table,
    load_shared_rope_table,
    table_identity,
)


def export_tables(directory, lengths):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for length in lengths:
        c, s = build_shared_rope_table(length, device="cuda")
        manifest[str(length)] = asdict(table_identity(c, s))
        torch.save((c.cpu(), s.cpu()), directory / f"{length}.pt")
    return manifest


def validation_table(length, device="cuda"):
    if torch.version.hip is None:
        return build_shared_rope_table(length, device=device)
    directory = os.getenv("RL_KERNEL_F2_TABLE_DIR")
    manifest = os.getenv("RL_KERNEL_F2_TRUSTED_MANIFEST")
    if not directory or not manifest:
        raise RuntimeError("HIP requires RL_KERNEL_F2_TABLE_DIR and RL_KERNEL_F2_TRUSTED_MANIFEST")
    identities = json.loads(Path(manifest).read_text(encoding="utf-8"))
    expected = RoPETableIdentity(**identities[str(length)])
    if expected.length != length:
        raise ValueError("F2 manifest length mismatch")
    c, s = torch.load(Path(directory) / f"{length}.pt", map_location="cpu", weights_only=True)
    return load_shared_rope_table(c, s, expected=expected, device=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[0, 4, 131072])
    args = parser.parse_args()
    identities = export_tables(args.directory, args.lengths)
    args.manifest.write_text(json.dumps(identities, indent=2) + "\n", encoding="utf-8")
