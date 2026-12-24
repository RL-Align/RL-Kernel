# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rl_engine.models.wan import verify_snapshot

PROFILES = ("wan2.1-t2v-1.3b", "wan2.2-ti2v-5b")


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
        if not snapshots and (root_path / "transformer").is_dir():
            snapshots.append(
                (os.environ.get("WAN_REAL_PROFILE", "wan2.2-ti2v-5b"), root_path)
            )
    return snapshots


@pytest.mark.skipif(
    not (os.environ.get("WAN_REAL_SNAPSHOT") or os.environ.get("WAN_WEIGHTS_ROOT")),
    reason=(
        "optional real-weight integration test; set WAN_REAL_SNAPSHOT (+WAN_REAL_PROFILE) "
        "or WAN_WEIGHTS_ROOT"
    ),
)
def test_real_pins_optional_integration():
    snapshots = _real_snapshots()
    assert snapshots, "real snapshot environment variables were set but no snapshot found"
    for profile_id, root in snapshots:
        verify_snapshot(
            root,
            checkpoint_id=profile_id,
            scope="transformer",
            verify_content=True,
            verify_digest=True,
            raise_on_failure=True,
        )
