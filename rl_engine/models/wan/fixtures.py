# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan Phase A fixture identity and checkpoint binding (RFC #1352 row 01)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from rl_engine.models.wan import checkpoint_identity as identity

FIXTURES_PATH = Path(__file__).with_name("phase_a_fixtures.json")
_SCHEMA_VERSION = "wan-phase-a-fixtures-v1"
_FIXTURES = {
    "wan13-short": "wan2.1-t2v-1.3b",
    "wan13-long": "wan2.1-t2v-1.3b",
    "wan5-recipe": "wan2.2-ti2v-5b",
    "vace-recipe": "wan2.1-vace-1.3b",
    "vace-noref": "wan2.1-vace-1.3b",
    "vace-long": "wan2.1-vace-1.3b",
}
# A selection of the recipe's settings; the values are those after ``dgx.py`` changed ``base.py``.
IDENTITY_GRPO = json.loads(Path(__file__).with_name("identity_grpo.json").read_bytes())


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


def reference_images(fixture: dict[str, Any]) -> list[np.ndarray]:
    """Return the reference images of a VACE fixture as ``uint8`` RGB, ``[height, width, 3]``.

    They have the size of the video, so the pipelines neither resize nor pad them. The pipelines
    put each image before the ones already there: the last image is latent frame 0.

    Convert each image with ``PIL.Image.fromarray``, and pass ``None`` instead of an empty list.
    Diffusers rejects arrays and empty lists; vLLM-Omni takes arrays, but does not scale
    them to [-1, 1].

    They serve numerical tests only: a row that measures a reward needs real images.
    """
    pixels = fixture["pixels"]
    height, width = pixels["height"], pixels["width"]
    y, x = np.ogrid[:height, :width]
    planes = (x * 255 // (width - 1), y * 255 // (height - 1), (x // 16 + y // 16) % 2 * 255)
    image = np.stack(np.broadcast_arrays(*planes), axis=-1).astype(np.uint8)
    count = fixture["latent"]["frames"] - (pixels["frames"] + 3) // 4
    if count > 3:  # the fourth roll of three channels repeats the first image
        raise identity.CheckpointIdentityError(
            f"{fixture['fixture_id']}: at most 3 distinct reference images, got {count}"
        )
    images = [np.roll(image, i, axis=-1) for i in range(count)]
    digests = [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
    if digests != fixture.get("reference_images"):
        raise identity.CheckpointIdentityError(f"{fixture['fixture_id']}: reference images differ")
    return images
