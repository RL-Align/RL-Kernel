# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The interpreter-start hook: it installs once, and strict fails closed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal import bootstrap


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(bootstrap.CONFIG_ENV, raising=False)


def test_no_config_means_no_install() -> None:
    assert bootstrap.install_from_environment() is False


def test_a_missing_file_is_reported_and_the_variable_is_consumed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import os

    os.environ[bootstrap.CONFIG_ENV] = str(tmp_path / "absent.json")

    assert bootstrap.install_from_environment() is False
    assert "install at interpreter start failed" in capsys.readouterr().err
    assert bootstrap.CONFIG_ENV not in os.environ


def test_strict_fails_closed_when_the_install_breaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A strict run that cannot install must stop, not fall back to stock numerics."""
    import os

    config_file = tmp_path / "rlk.json"
    config_file.write_text(
        json.dumps({"rl_kernel_areal_mode": "strict", "rl_kernel_readback_dir": str(tmp_path)}),
        encoding="utf-8",
    )
    os.environ[bootstrap.CONFIG_ENV] = str(config_file)
    monkeypatch.setattr(
        "rl_engine.integrations.orchestrators.areal.install.install_from_config",
        lambda config: (_ for _ in ()).throw(RuntimeError("routes unavailable")),
    )

    with pytest.raises(SystemExit):
        bootstrap.install_from_environment()


def test_observe_degrades_instead_of_dying(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    config_file = tmp_path / "rlk.json"
    config_file.write_text(
        json.dumps({"rl_kernel_areal_mode": "observe", "rl_kernel_readback_dir": str(tmp_path)}),
        encoding="utf-8",
    )
    os.environ[bootstrap.CONFIG_ENV] = str(config_file)
    monkeypatch.setattr(
        "rl_engine.integrations.orchestrators.areal.install.install_from_config",
        lambda config: (_ for _ in ()).throw(RuntimeError("routes unavailable")),
    )

    assert bootstrap.install_from_environment() is False
