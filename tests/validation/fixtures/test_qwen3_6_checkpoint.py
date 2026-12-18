# SPDX-License-Identifier: Apache-2.0
"""Guard the relocated Qwen3.6 checkpoint acceptance boundary."""

from pathlib import Path

import pytest

from rl_engine.validation.fixtures import (
    DEFAULT_MANIFEST_PATH,
    FixtureError,
    reject_if_diagnostic_fixture,
)
from tests.models.qwen3_5_moe import fixture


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
