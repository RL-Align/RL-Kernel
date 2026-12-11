# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Coverage for the injection strategies.

Two strategies are named and one is implemented. The point of these tests is that a
replacement stays a class: the launcher asks a strategy to rewrite a document and to
say whether a worker entry is needed, and nothing else in the adapter knows which
strategy ran.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal import injection
from rl_engine.integrations.orchestrators.areal.config import ArealConfig, MODE_FIELD

AREAL_CONFIG = """
actor:
  scheduling_spec:
    - task_type: worker
      gpu: 1
      cmd: python3 -m areal.infra.rpc.rpc_server
      env_vars: {}
ref:
  scheduling_spec: ${actor.scheduling_spec}
rollout:
  scheduling_spec: ${actor.scheduling_spec}
"""


@pytest.fixture()
def document() -> dict:
    import yaml

    return yaml.safe_load(AREAL_CONFIG)


@pytest.fixture()
def config() -> ArealConfig:
    return ArealConfig.from_mapping({MODE_FIELD: "strict"})


def test_auto_resolves_to_the_wrapper_on_the_pinned_areal() -> None:
    strategy = injection.select_injection("auto")

    assert isinstance(strategy, injection.CmdInjection)
    assert strategy.name == "cmd"


def test_cmd_is_selected_explicitly() -> None:
    assert isinstance(injection.select_injection("cmd"), injection.CmdInjection)


def test_native_is_selectable_but_not_implemented() -> None:
    strategy = injection.select_injection("native")

    assert isinstance(strategy, injection.NativeHookInjection)
    assert strategy.worker_entry_module() is None


def test_native_refuses_with_a_pointer_to_the_upstream_task(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    strategy = injection.select_injection("native")

    with pytest.raises(NotImplementedError, match="#872 task 5"):
        strategy.rewrite(
            document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
        )


@pytest.mark.parametrize("name", ["", "wrapper", "hook", "cmd2"])
def test_unknown_strategies_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="injection must be one of"):
        injection.select_injection(name)


def test_strategy_names_are_case_and_space_insensitive() -> None:
    assert injection.select_injection("  CMD ").name == "cmd"


def test_cmd_rewrites_only_training_roles(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    strategy = injection.select_injection("cmd")

    rewritten, roles = strategy.rewrite(
        document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ("actor",)
    assert rewritten["actor"]["scheduling_spec"][0]["cmd"].startswith("/opt/python -m ")
    assert rewritten["ref"]["scheduling_spec"] == "${actor.scheduling_spec}"
    assert rewritten["rollout"]["scheduling_spec"] == "${actor.scheduling_spec}"


def test_cmd_command_names_the_worker_entry(config: ArealConfig, tmp_path: Path) -> None:
    strategy = injection.select_injection("cmd")

    assert strategy.worker_entry_module() == injection.WORKER_ENTRY_MODULE
    assert injection.CmdInjection().name == "cmd"


def test_the_protocol_is_structural() -> None:
    """A replacement only has to provide the two members, not inherit anything."""

    class Replacement:
        name = "replacement"

        def rewrite(self, document, *, config, python, config_path):  # noqa: ANN001, ANN003, ANN201
            return dict(document), ()

        def worker_entry_module(self):  # noqa: ANN201
            return None

        def launch_command(self, *, python, script, yaml_path):  # noqa: ANN001, ANN201
            return [python, str(yaml_path)]

    assert isinstance(Replacement(), injection.Injection)


def test_env_is_selectable_by_name() -> None:
    assert isinstance(injection.select_injection("env"), injection.EnvHookInjection)


def test_env_sets_the_environment_instead_of_the_command(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    strategy = injection.select_injection("env")

    rewritten, roles = strategy.rewrite(
        document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    spec = rewritten["actor"]["scheduling_spec"][0]
    assert roles == ("actor",)
    assert spec["cmd"] == "python3 -m areal.infra.rpc.rpc_server"  # untouched
    assert spec["env_vars"]["RLK_AREAL_CONFIG"].endswith("c.json")
    assert spec["env_vars"]["PYTHONPATH"].startswith(str(tmp_path))


def test_env_keeps_an_existing_pythonpath(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["actor"]["scheduling_spec"][0]["env_vars"] = {"PYTHONPATH": "/already/there"}
    strategy = injection.select_injection("env")

    rewritten, _ = strategy.rewrite(
        document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    parts = rewritten["actor"]["scheduling_spec"][0]["env_vars"]["PYTHONPATH"].split(":")
    assert parts[0] == str(tmp_path)
    assert "/already/there" in parts
