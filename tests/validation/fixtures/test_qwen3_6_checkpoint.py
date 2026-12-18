# SPDX-License-Identifier: Apache-2.0
"""Guard the relocated Qwen3.6 checkpoint acceptance boundary."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rl_engine.validation.fixtures import (
    DEFAULT_MANIFEST_PATH,
    FixtureError,
    reject_if_diagnostic_fixture,
)
from rl_engine.validation.fixtures.qwen3_6_checkpoint import read_json
from tests.models.qwen3_5_moe import fixture
from tests.models.qwen3_5_moe._synthetic import build_synthetic_test_checkpoint


def test_acceptance_gate_is_exported_from_the_relocated_module() -> None:
    assert reject_if_diagnostic_fixture.__module__ == (
        "rl_engine.validation.fixtures.qwen3_6_checkpoint"
    )
    assert not hasattr(fixture, "reject_if_diagnostic_fixture")


def test_manifest_resolves_relative_to_the_relocated_module() -> None:
    assert DEFAULT_MANIFEST_PATH.is_file()


def test_rejects_directories_marked_as_diagnostic_fixtures(tmp_path: Path) -> None:
    (tmp_path / fixture.RECORD).write_text("{}")
    with pytest.raises(FixtureError, match="acceptance"):
        reject_if_diagnostic_fixture(tmp_path)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda identity: identity.pop("weight_snapshot"), "weight_snapshot.shards"),
        (lambda identity: identity.__setitem__("weight_snapshot", {}), "weight_snapshot.shards"),
        (
            lambda identity: identity["weight_snapshot"].pop("shards"),
            "weight_snapshot.shards",
        ),
        (
            lambda identity: identity["weight_snapshot"].__setitem__("shards", []),
            "weight_snapshot.shards",
        ),
        (
            lambda identity: identity["weight_snapshot"].pop("index_sha256"),
            "index_sha256",
        ),
    ],
    ids=[
        "missing-snapshot",
        "empty-snapshot",
        "missing-shards",
        "empty-shards",
        "missing-index-sha256",
    ],
)
def test_verify_weights_true_fails_closed_on_incomplete_snapshot(
    tmp_path: Path,
    mutator: Callable[[dict[str, Any]], Any],
    match: str,
) -> None:
    root, manifest_path = build_synthetic_test_checkpoint(tmp_path / "source", layers=4)
    manifest = read_json(manifest_path)
    mutator(manifest["model_identity"])
    broken_manifest = tmp_path / "broken_manifest.json"
    fixture.write_json(broken_manifest, manifest)

    with pytest.raises(FixtureError, match=match):
        reject_if_diagnostic_fixture(
            root, manifest_path=broken_manifest, required_layers=4, verify_weights=True
        )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda identity: identity.pop("weight_snapshot"),
        lambda identity: identity.__setitem__("weight_snapshot", {}),
        lambda identity: identity.__setitem__("weight_snapshot", {"pin_method": "partial"}),
        lambda identity: identity["weight_snapshot"].pop("index_sha256"),
        lambda identity: (
            identity["weight_snapshot"].pop("index_sha256"),
            identity["weight_snapshot"]["shards"][0].__setitem__("sha256", "0" * 64),
        ),
    ],
    ids=[
        "missing-snapshot",
        "empty-snapshot",
        "nonempty-without-index-or-shards",
        "nonempty-missing-index-sha256",
        "missing-index-sha256-and-mismatched-shard-sha256",
    ],
)
def test_verify_weights_false_skips_index_and_shard_digests(
    tmp_path: Path,
    mutator: Callable[[dict[str, Any]], Any],
) -> None:
    root, manifest_path = build_synthetic_test_checkpoint(tmp_path / "source", layers=4)
    manifest = read_json(manifest_path)
    first_shard = root / manifest["model_identity"]["weight_snapshot"]["shards"][0]["filename"]
    mutator(manifest["model_identity"])
    partial_manifest = tmp_path / "partial_manifest.json"
    fixture.write_json(partial_manifest, manifest)

    index_path = root / "model.safetensors.index.json"
    index_path.write_bytes(index_path.read_bytes() + b" ")
    shard_bytes = first_shard.read_bytes()
    first_shard.write_bytes(shard_bytes[:-1] + bytes([shard_bytes[-1] ^ 1]))

    reject_if_diagnostic_fixture(
        root, manifest_path=partial_manifest, required_layers=4, verify_weights=False
    )
