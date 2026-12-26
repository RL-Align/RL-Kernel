# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rl_engine.models.wan import verify_snapshot
from rl_engine.models.wan.bf16_digest import weights_digest_from_shards
from tools.weights import verify_wan_checkpoint as cli

PROFILES = ("wan2.1-t2v-1.3b", "wan2.2-ti2v-5b", "wan2.1-vace-1.3b")


def _real_snapshots() -> list[tuple[str, Path]]:
    snapshots: list[tuple[str, Path]] = []
    single = os.environ.get("WAN_REAL_SNAPSHOT")
    if single:
        profile = os.environ.get("WAN_REAL_PROFILE", "wan2.2-ti2v-5b")
        snapshots.append((profile, Path(single)))
    root = os.environ.get("WAN_WEIGHTS_ROOT")
    if root:
        root_path = Path(root)
        for profile in PROFILES:
            candidate = root_path / profile
            if candidate.is_dir():
                snapshots.append((profile, candidate))
    return snapshots


@pytest.mark.real_weights
@pytest.mark.skipif(
    not (os.environ.get("WAN_REAL_SNAPSHOT") or os.environ.get("WAN_WEIGHTS_ROOT")),
    reason="optional real-weight integration; set WAN_REAL_SNAPSHOT or WAN_WEIGHTS_ROOT",
)
def test_real_weights_optional_integration():
    snapshots = _real_snapshots()
    assert snapshots
    for profile_id, root in snapshots:
        profile = verify_snapshot(root, profile_id)
        shards = [
            root / path
            for path in sorted(profile["files"])
            if path.startswith("transformer/") and path.endswith(".safetensors")
        ]
        assert weights_digest_from_shards(shards) == profile["bf16_sha256"]


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("RLK_WAN_NETWORK_TEST") != "1",
    reason="optional official Hub network integration; set RLK_WAN_NETWORK_TEST=1",
)
def test_network_hub_optional_integration():
    assert cli.main(["--remote-metadata"]) == 0
