# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan Phase A fixture identity and checkpoint binding (RFC #1352 row 01)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rl_engine.models.wan import checkpoint_identity as identity

FIXTURES_PATH = Path(__file__).with_name("phase_a_fixtures.json")
_SCHEMA_VERSION = "wan-phase-a-fixtures-v1"
_FIXTURES = {
    "wan13-short": "wan2.1-t2v-1.3b",
    "wan13-long": "wan2.1-t2v-1.3b",
    "wan5-recipe": "wan2.2-ti2v-5b",
}


def _load_fixtures() -> dict[str, Any]:
    try:
        document = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise identity.CheckpointIdentityError(f"cannot load {FIXTURES_PATH}: {exc}") from exc
    fixtures = document.get("fixtures") if isinstance(document, dict) else None
    valid = (
        document.get("schema_version") == _SCHEMA_VERSION
        and isinstance(fixtures, dict)
        and set(fixtures) == set(_FIXTURES)
        and all(
            isinstance(fixtures[fid], dict)
            and fixtures[fid].get("fixture_id") == fid
            and fixtures[fid].get("checkpoint_id") == cid
            for fid, cid in _FIXTURES.items()
        )
    )
    if not valid:
        raise identity.CheckpointIdentityError("phase_a_fixtures.json: invalid schema or binding")
    return fixtures


def require_fixture(fixture_id: str, checkpoint_id: str) -> dict[str, Any]:
    fixtures = _load_fixtures()
    if fixture_id not in fixtures:
        raise identity.CheckpointIdentityError(f"unknown Phase A fixture {fixture_id!r}")
    fixture = fixtures[fixture_id]
    if fixture["checkpoint_id"] != checkpoint_id:
        raise identity.CheckpointIdentityError(
            f"fixture {fixture_id!r} requires {fixture['checkpoint_id']!r}, got {checkpoint_id!r}"
        )
    identity.load_checkpoint_profile(checkpoint_id)
    return fixture


def fixture_fingerprint(fixture: dict[str, Any]) -> str:
    encoded = json.dumps(
        fixture, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
