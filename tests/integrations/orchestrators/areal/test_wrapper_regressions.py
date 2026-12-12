from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from rl_engine.integrations.orchestrators.areal import bootstrap, injection, launch
from rl_engine.integrations.orchestrators.areal.config import MODE_FIELD, ArealConfig


def cfg(mode="strict"):
    return ArealConfig.from_mapping({MODE_FIELD: mode})


@pytest.mark.parametrize(
    "contents",
    [
        None,
        "{broken",
        "[]",
        json.dumps({MODE_FIELD: "strict", "rl_kernel_readback_dir": "relative"}),
    ],
)
def test_strict_bootstrap_bad_config(tmp_path, monkeypatch, contents):
    path = tmp_path / "config.json"
    if contents is not None:
        path.write_text(contents)
    monkeypatch.setenv(bootstrap.CONFIG_ENV, str(path))
    monkeypatch.setenv("RL_KERNEL_AREAL_STRICT_AT_START", "1")
    with pytest.raises(SystemExit):
        bootstrap.install_from_environment()


def test_strict_json_detected_before_schema_validation(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({MODE_FIELD: "strict", "rl_kernel_readback_dir": "relative"}))
    monkeypatch.setenv(bootstrap.CONFIG_ENV, str(path))
    monkeypatch.delenv("RL_KERNEL_AREAL_STRICT_AT_START", raising=False)
    with pytest.raises(SystemExit):
        bootstrap.install_from_environment()


def test_unreadable_config_strict(monkeypatch):
    monkeypatch.setenv(bootstrap.CONFIG_ENV, "/not-a-file")
    monkeypatch.setenv("RL_KERNEL_AREAL_STRICT_AT_START", "1")
    monkeypatch.setattr(
        Path, "read_text", lambda *a, **kw: (_ for _ in ()).throw(PermissionError("unreadable"))
    )
    with pytest.raises(SystemExit):
        bootstrap.install_from_environment()


def test_sitecustomize_import_failure_fails_closed(tmp_path):
    source = launch.SITECUSTOMIZE_SOURCE.replace(
        "try:\n", "try:\n    raise ImportError('injected bootstrap import failure')\n", 1
    )
    (tmp_path / "sitecustomize.py").write_text(source)
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RL_KERNEL_AREAL_STRICT_AT_START="1")
    result = subprocess.run(
        [sys.executable, "-c", "print('SHOULD_NOT_RUN')"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "SHOULD_NOT_RUN" not in result.stdout
    assert "bootstrap failed" in result.stderr
    assert "injected bootstrap import failure" in result.stderr


def test_custom_launcher_and_choices(tmp_path):
    path = tmp_path / "input.yaml"
    path.write_text("actor:\n  scheduling_spec:\n    - env_vars: {}\n")
    plan = launch.prepare(
        areal_config=path,
        mode="off",
        work_dir=tmp_path / "work",
        injection="env",
        launcher="my.launcher",
        script="train.py",
        python="py",
    )
    assert plan.command == ["py", "-m", "my.launcher", "train.py", "--config", str(plan.yaml_path)]
    assert (
        launch._parse_args(
            ["--areal-config", str(path), "--mode", "off", "--injection", "env"]
        ).injection
        == "env"
    )


def test_env_only_first_actor_spec_preserving_interpolations_and_aliases(tmp_path):
    doc = yaml.safe_load(
        """actor:
  scheduling_spec: &shared
    - env_vars: {PYTHONPATH: '${paths.python}'}
    - task_type: engine
      env_vars: {OTHER: yes}
ref: {scheduling_spec: '${actor.scheduling_spec}'}
rollout: {scheduling_spec: *shared}
critic: {scheduling_spec: '${actor.scheduling_spec}'}
paths: {python: /existing}
"""
    )
    out, roles = injection.EnvHookInjection().rewrite(
        doc, config=cfg(), python="py", config_path=tmp_path / "c.json"
    )
    assert roles == ("actor",)
    assert out["actor"]["scheduling_spec"][0]["env_vars"]["PYTHONPATH"].endswith("/existing")
    assert out["actor"]["scheduling_spec"][1] == doc["actor"]["scheduling_spec"][1]
    from omegaconf import OmegaConf

    expected = OmegaConf.to_container(OmegaConf.create(doc), resolve=True)["actor"][
        "scheduling_spec"
    ]
    for role in ("ref", "rollout", "critic"):
        resolved = OmegaConf.to_container(OmegaConf.create(out), resolve=True)
        assert resolved[role]["scheduling_spec"] == expected
    assert "RLK_AREAL_CONFIG" not in doc["actor"]["scheduling_spec"][0]["env_vars"]


def test_cmd_filters_and_rejects_skipped_workers(tmp_path):
    doc = {
        "actor": {
            "backend": "megatron:d2",
            "scheduling_spec": [{"task_type": "worker"}, {"task_type": "engine", "cmd": "custom"}],
        },
        "rollout": {"scheduling_spec": "${actor.scheduling_spec}"},
    }
    out, _ = injection.CmdInjection().rewrite(
        doc, config=cfg("off"), python="py", config_path=tmp_path / "c.json"
    )
    with pytest.raises(ValueError, match=r"actor.scheduling_spec\[1\].*strict"):
        injection.CmdInjection().rewrite(
            doc, config=cfg(), python="py", config_path=tmp_path / "c.json"
        )
    assert "worker_entry" in out["actor"]["scheduling_spec"][0]["cmd"]
    assert out["actor"]["scheduling_spec"][1] == doc["actor"]["scheduling_spec"][1]
    assert out["rollout"]["scheduling_spec"] == doc["actor"]["scheduling_spec"]
    doc["actor"]["scheduling_spec"][0]["cmd"] = "custom"
    with pytest.raises(ValueError, match=r"actor.scheduling_spec\[0\]"):
        injection.CmdInjection().rewrite(
            doc, config=cfg(), python="py", config_path=tmp_path / "c.json"
        )


def test_cmd_rejects_colocated_ref_fork(tmp_path):
    doc = {
        "actor": {"backend": "megatron:d1", "kl_ctl": 0.1, "scheduling_spec": [{}]},
        "ref": {
            "backend": "${actor.backend}",
            "scheduling_spec": "${actor.scheduling_spec}",
            "scheduling_strategy": {"type": "colocation", "target": "actor"},
        },
    }
    with pytest.raises(ValueError, match=r"ref.scheduling_spec\[0\].*fork"):
        injection.CmdInjection().rewrite(
            doc, config=cfg(), python="py", config_path=tmp_path / "c.json"
        )


@pytest.mark.parametrize("strategy", [injection.CmdInjection(), injection.EnvHookInjection()])
def test_non_strict_clears_stale_marker(tmp_path, strategy):
    doc = {
        "actor": {
            "backend": "megatron:d1",
            "scheduling_spec": [{"env_vars": {"RL_KERNEL_AREAL_STRICT_AT_START": "1"}}],
        }
    }
    out, _ = strategy.rewrite(doc, config=cfg("off"), python="py", config_path=tmp_path / "c.json")
    assert out["actor"]["scheduling_spec"][0]["env_vars"]["RL_KERNEL_AREAL_STRICT_AT_START"] == "0"


@pytest.mark.parametrize(
    "contents",
    [None, "{invalid", json.dumps({MODE_FIELD: "strict", "rl_kernel_readback_dir": "relative"})],
)
def test_sitecustomize_strict_bad_config_exits_before_user_code(tmp_path, contents):
    (tmp_path / "sitecustomize.py").write_text(launch.SITECUSTOMIZE_SOURCE)
    path = tmp_path / "config.json"
    if contents is not None:
        path.write_text(contents)
    root = Path(__file__).resolve().parents[4]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(tmp_path), str(root)]),
        RL_KERNEL_AREAL_STRICT_AT_START="1",
        RLK_AREAL_CONFIG=str(path),
    )
    result = subprocess.run(
        [sys.executable, "-c", "print('SHOULD_NOT_RUN')"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "SHOULD_NOT_RUN" not in result.stdout


def test_missing_config_variable_strict(monkeypatch):
    monkeypatch.delenv(bootstrap.CONFIG_ENV, raising=False)
    monkeypatch.setenv("RL_KERNEL_AREAL_STRICT_AT_START", "1")
    with pytest.raises(SystemExit):
        bootstrap.install_from_environment()


@pytest.mark.parametrize("task_type", [None, "", "worker"])
def test_default_worker_types_rewritten(tmp_path, task_type):
    doc = {"actor": {"backend": "megatron:d1", "scheduling_spec": [{"task_type": task_type}]}}
    out, _ = injection.CmdInjection().rewrite(
        doc, config=cfg(), python="py", config_path=tmp_path / "c.json"
    )
    assert "worker_entry" in out["actor"]["scheduling_spec"][0]["cmd"]


def test_cmd_preserves_non_megatron_backend(tmp_path):
    doc = {"actor": {"backend": "fsdp:d1", "scheduling_spec": [{"cmd": "custom"}]}}
    out, roles = injection.CmdInjection().rewrite(
        doc, config=cfg(), python="py", config_path=tmp_path / "c.json"
    )
    assert out == doc
    assert not roles


@pytest.mark.parametrize("strategy", [injection.CmdInjection(), injection.EnvHookInjection()])
def test_indirect_ref_and_critic_preserve_original_specs(tmp_path, strategy):
    doc = {
        "actor": {
            "backend": "megatron:d1",
            "scheduling_spec": [{"cmd": "python -m areal.infra.rpc.rpc_server"}],
        },
        "ref": {"backend": "fsdp:d1", "scheduling_spec": "${actor.scheduling_spec}"},
        "critic": {"scheduling_spec": "${ref.scheduling_spec}"},
        "rollout": {"scheduling_spec": "${ref.scheduling_spec}"},
    }
    out, _ = strategy.rewrite(doc, config=cfg(), python="py", config_path=tmp_path / "c.json")
    for role in ("ref", "critic", "rollout"):
        assert out[role]["scheduling_spec"] == doc["actor"]["scheduling_spec"]


def test_refs_to_independent_rewritten_ref_are_preserved(tmp_path):
    doc = {
        "actor": {"backend": "fsdp:d1", "kl_ctl": 0.1, "scheduling_spec": [{"cmd": "untouched"}]},
        "ref": {
            "backend": "megatron:d1",
            "scheduling_spec": [{"cmd": "python -m areal.infra.rpc.rpc_server"}],
        },
        "critic": {"scheduling_spec": "${ref.scheduling_spec}"},
        "rollout": {"scheduling_spec": "${critic.scheduling_spec}"},
    }
    out, roles = injection.CmdInjection().rewrite(
        doc, config=cfg(), python="py", config_path=tmp_path / "c.json"
    )
    assert roles == ("ref",)
    assert out["critic"]["scheduling_spec"] == doc["ref"]["scheduling_spec"]
    assert out["rollout"]["scheduling_spec"] == doc["ref"]["scheduling_spec"]


@pytest.mark.parametrize("strategy", [injection.CmdInjection(), injection.EnvHookInjection()])
def test_nested_interpolation_and_empty_env_rejection(tmp_path, strategy):
    doc = yaml.safe_load(
        """
kind: engine
command: python -m areal.infra.rpc.rpc_server
envs: [{PYTHONPATH: /original}]
shared: &spec
  backend: megatron:d1
  kl_ctl: 0
  scheduling_spec:
    - task_type: ${kind}
      cmd: ${command}
      env_vars: ${envs[0]}
actor: ${shared}
ref:
  backend: ${actor.backend}
  scheduling_strategy: {type: colocation, target: actor}
  scheduling_spec: ${actor.scheduling_spec}
rollout: {scheduling_spec: '${actor.scheduling_spec}'}
critic: {scheduling_spec: '${actor.scheduling_spec}'}
"""
    )
    out, roles = strategy.rewrite(doc, config=cfg(), python="python", config_path=tmp_path / "c")
    assert roles == ("actor",)
    assert out["actor"]["scheduling_spec"][0]["task_type"] == "engine"
    assert out["rollout"]["scheduling_spec"][0]["env_vars"] == {"PYTHONPATH": "/original"}
    assert out["critic"]["scheduling_spec"][0]["cmd"] == "python -m areal.infra.rpc.rpc_server"
    doc["envs"] = [[]]
    with pytest.raises(ValueError, match="env_vars must be a mapping"):
        strategy.rewrite(doc, config=cfg(), python="python", config_path=tmp_path / "c")
