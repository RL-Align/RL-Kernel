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


def test_a_missing_file_is_reported_and_the_variable_is_preserved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import os

    os.environ[bootstrap.CONFIG_ENV] = str(tmp_path / "absent.json")

    assert bootstrap.install_from_environment() is False
    assert "install at interpreter start failed" in capsys.readouterr().err
    assert bootstrap.CONFIG_ENV in os.environ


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


@pytest.mark.parametrize("contents", ["null", "{}", '{"rl_kernel_areal_mode": "invalid"}'])
def test_strict_marker_rejects_an_invalid_schema_or_mode(tmp_path, monkeypatch, contents):
    path = tmp_path / "adapter.json"
    path.write_text(contents, encoding="utf-8")
    monkeypatch.setenv(bootstrap.CONFIG_ENV, str(path))
    monkeypatch.setenv(bootstrap.STRICT_AT_START_ENV, "1")

    with pytest.raises(SystemExit):
        bootstrap.install_from_environment()


def test_non_strict_startup_preserves_marker(tmp_path, monkeypatch):
    import os

    path = tmp_path / "adapter.json"
    path.write_text('{"rl_kernel_areal_mode": "off"}', encoding="utf-8")
    monkeypatch.setenv(bootstrap.CONFIG_ENV, str(path))
    monkeypatch.setenv(bootstrap.STRICT_AT_START_ENV, "0")
    monkeypatch.setattr(
        "rl_engine.integrations.orchestrators.areal.install.install_from_config",
        lambda config: None,
    )

    assert bootstrap.install_from_environment() is True
    assert os.environ[bootstrap.STRICT_AT_START_ENV] == "0"


def test_idempotence_is_per_process_and_path(tmp_path, monkeypatch):
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path in paths:
        path.write_text('{"rl_kernel_areal_mode": "off"}')
    calls = []
    monkeypatch.setattr(
        "rl_engine.integrations.orchestrators.areal.install.install_from_config",
        calls.append,
    )
    monkeypatch.setenv(bootstrap.CONFIG_ENV, str(paths[0]))
    assert bootstrap.install_from_environment()
    assert not bootstrap.install_from_environment()
    monkeypatch.setenv(bootstrap.CONFIG_ENV, str(paths[1]))
    assert bootstrap.install_from_environment()
    monkeypatch.setattr(bootstrap.os, "getpid", lambda: -1)
    assert bootstrap.install_from_environment()
    assert len(calls) == 3


def test_child_fails_closed_after_parent_bootstrap(tmp_path):
    import os
    import subprocess
    import sys

    from rl_engine.integrations.orchestrators.areal.launch import SITECUSTOMIZE_SOURCE

    (tmp_path / "sitecustomize.py").write_text(SITECUSTOMIZE_SOURCE)
    config = tmp_path / "adapter.json"
    config.write_text('{"rl_kernel_areal_mode": "off"}')
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(tmp_path), os.getcwd()]),
        RLK_AREAL_CONFIG=str(config),
        RL_KERNEL_AREAL_STRICT_AT_START="0",
    )
    script = (
        "import os, subprocess, sys; "
        "os.environ['RL_KERNEL_AREAL_STRICT_AT_START']='1'; "
        "raise SystemExit(subprocess.call([sys.executable, '-c', 'pass']))"
    )
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "strict startup requires" in result.stderr


@pytest.mark.parametrize("strict", [True, False])
def test_sitecustomize_path_resolution_failure_in_subprocess(tmp_path, strict):
    import os
    import subprocess
    import sys

    from rl_engine.integrations.orchestrators.areal.launch import SITECUSTOMIZE_SOURCE

    hook = (
        "from pathlib import Path\n"
        "def fail_resolve(*args, **kwargs):\n"
        "    raise RuntimeError('resolve failed')\n"
        "Path.resolve = fail_resolve\n" + SITECUSTOMIZE_SOURCE
    )
    (tmp_path / "sitecustomize.py").write_text(hook)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(tmp_path), os.getcwd()]),
        RLK_AREAL_CONFIG=str(tmp_path / "adapter.json"),
        RL_KERNEL_AREAL_STRICT_AT_START="1" if strict else "0",
    )
    result = subprocess.run(
        [sys.executable, "-c", "print('trainer ran')"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (1 if strict else 0)
    assert ("trainer ran" in result.stdout) is not strict
    assert "resolve failed" in result.stderr


def test_bootstrap_path_resolution_failure_exits_one_in_subprocess(tmp_path):
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        PYTHONPATH=os.getcwd(),
        RLK_AREAL_CONFIG=str(tmp_path / "adapter.json"),
        RL_KERNEL_AREAL_STRICT_AT_START="1",
    )
    script = """from pathlib import Path
from rl_engine.integrations.orchestrators.areal.bootstrap import install_from_environment
def fail_resolve(*args, **kwargs):
    raise RuntimeError('resolve failed')
Path.resolve = fail_resolve
install_from_environment()
print('trainer ran')
"""
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "install at interpreter start failed: resolve failed" in result.stderr
    assert "trainer ran" not in result.stdout


def test_strict_rejects_zero_exit_from_installer(tmp_path, monkeypatch):
    path = tmp_path / "adapter.json"
    path.write_text('{"rl_kernel_areal_mode": "strict"}')
    monkeypatch.setenv(bootstrap.CONFIG_ENV, str(path))
    monkeypatch.setenv(bootstrap.STRICT_AT_START_ENV, "1")
    monkeypatch.setattr(
        "rl_engine.integrations.orchestrators.areal.install.install_from_config",
        lambda config: (_ for _ in ()).throw(SystemExit(0)),
    )
    with pytest.raises(SystemExit) as error:
        bootstrap.install_from_environment()
    assert error.value.code == 1


def test_sitecustomize_preserves_initial_strict_marker(tmp_path):
    import os
    import subprocess
    import sys

    from rl_engine.integrations.orchestrators.areal.launch import SITECUSTOMIZE_SOURCE

    package = tmp_path / "rl_engine/integrations/orchestrators/areal"
    package.mkdir(parents=True)
    for directory in [package, *list(package.parents)[:3]]:
        (directory / "__init__.py").touch()
    (package / "bootstrap.py").write_text(
        "import os\n"
        "def install_from_environment():\n"
        "    os.environ['RL_KERNEL_AREAL_STRICT_AT_START'] = '0'\n"
        "    raise RuntimeError('installation failed')\n"
    )
    (tmp_path / "sitecustomize.py").write_text(SITECUSTOMIZE_SOURCE)
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RL_KERNEL_AREAL_STRICT_AT_START="1")
    result = subprocess.run(
        [sys.executable, "-c", "print('trainer ran')"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "installation failed" in result.stderr
    assert "trainer ran" not in result.stdout


def test_non_strict_preserves_installer_system_exit(tmp_path, monkeypatch):
    path = tmp_path / "adapter.json"
    path.write_text('{"rl_kernel_areal_mode": "off"}')
    monkeypatch.setenv(bootstrap.CONFIG_ENV, str(path))
    monkeypatch.setenv(bootstrap.STRICT_AT_START_ENV, "0")
    monkeypatch.setattr(
        "rl_engine.integrations.orchestrators.areal.install.install_from_config",
        lambda config: (_ for _ in ()).throw(SystemExit(7)),
    )
    with pytest.raises(SystemExit) as error:
        bootstrap.install_from_environment()
    assert error.value.code == 7
