# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Coverage for the injection strategies.

All three mechanisms (``cmd``, ``env``, and ``native``) sit behind the same
:class:`~rl_engine.integrations.orchestrators.areal.injection.Injection`
interface so the launcher delegates rewriting and command construction to the
selected strategy without encoding framework-specific edits itself.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from rl_engine.integrations.orchestrators.areal import injection
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_TP_FIELD,
    MODE_FIELD,
    READBACK_FIELD,
    ArealConfig,
)

AREAL_CONFIG = """
actor:
  backend: megatron:d4p1t1
  kl_ctl: 0.1
  scheduling_spec:
    - task_type: worker
      gpu: 1
      cmd: python3 -m areal.infra.rpc.rpc_server
      env_vars: {}
ref:
  backend: ${actor.backend}
  scheduling_spec: ${actor.scheduling_spec}
rollout:
  backend: vllm:d4p1t1
  scheduling_spec: ${actor.scheduling_spec}
"""


@pytest.fixture()
def document() -> dict:
    return yaml.safe_load(AREAL_CONFIG)


@pytest.fixture()
def config() -> ArealConfig:
    return ArealConfig.from_mapping({MODE_FIELD: "strict", CANONICAL_TP_FIELD: 1})


def test_auto_resolves_to_the_wrapper_on_the_pinned_areal() -> None:
    strategy = injection.select_injection("auto")

    assert isinstance(strategy, injection.CmdInjection)
    assert strategy.name == "cmd"


def test_cmd_is_selected_explicitly() -> None:
    assert isinstance(injection.select_injection("cmd"), injection.CmdInjection)


def test_native_is_selectable() -> None:
    strategy = injection.select_injection("native")

    assert isinstance(strategy, injection.NativeHookInjection)
    assert strategy.name == "native"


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

    assert roles == ("actor", "ref")
    assert rewritten["actor"]["scheduling_spec"][0]["cmd"].startswith("/opt/python -m ")
    assert (
        rewritten["ref"]["scheduling_spec"][0]["cmd"]
        == rewritten["actor"]["scheduling_spec"][0]["cmd"]
    )
    assert rewritten["rollout"]["scheduling_spec"] == document["actor"]["scheduling_spec"]


def test_the_protocol_is_structural() -> None:
    """A replacement only has to provide the protocol members, not inherit anything."""

    class Replacement:
        name = "replacement"

        def rewrite(self, document, *, config, python, config_path):  # noqa: ANN001, ANN003, ANN201
            return dict(document), ()

        def launch_command(
            self,
            *,
            python,  # noqa: ANN001
            script,  # noqa: ANN001
            yaml_path,  # noqa: ANN001
            scheduler_type=None,  # noqa: ANN001
            launcher=injection.DEFAULT_LAUNCHER_MODULE,  # noqa: ANN001
        ):  # noqa: ANN201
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
    assert spec["cmd"] == "python3 -m areal.infra.rpc.rpc_server"
    assert spec["env_vars"]["RLK_AREAL_CONFIG"].endswith("c.json")
    assert spec["env_vars"]["RL_KERNEL_AREAL_STRICT_AT_START"] == "1"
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


def test_env_breaks_rollout_actor_scheduling_spec_alias(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    """Training sitecustomize shims must not leak into rollout via ${actor.scheduling_spec}."""
    document["actor"]["scheduling_spec"][0]["env_vars"] = {"USER_FLAG": "keep"}
    strategy = injection.select_injection("env")

    rewritten, roles = strategy.rewrite(
        document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ("actor",)
    assert rewritten["ref"]["scheduling_spec"] == document["actor"]["scheduling_spec"]
    rollout_spec = rewritten["rollout"]["scheduling_spec"]
    assert isinstance(rollout_spec, list)
    assert rollout_spec[0]["env_vars"] == {"USER_FLAG": "keep"}
    assert "RLK_AREAL_CONFIG" not in rollout_spec[0]["env_vars"]
    assert "PYTHONPATH" not in rollout_spec[0]["env_vars"]


def test_env_breaks_yaml_anchor_between_actor_and_rollout_specs(
    config: ArealConfig, tmp_path: Path
) -> None:
    anchored = yaml.safe_load(
        """
actor:
  scheduling_spec: &shared_spec
    - task_type: worker
      cmd: python3 -m areal.infra.rpc.rpc_server
      env_vars:
        FOO: bar
rollout:
  scheduling_spec: *shared_spec
"""
    )
    strategy = injection.select_injection("env")

    rewritten, _ = strategy.rewrite(
        anchored, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    actor_spec = rewritten["actor"]["scheduling_spec"]
    rollout_spec = rewritten["rollout"]["scheduling_spec"]
    assert actor_spec is not rollout_spec
    assert actor_spec[0] is not rollout_spec[0]
    assert "RLK_AREAL_CONFIG" in actor_spec[0]["env_vars"]
    assert rollout_spec[0]["env_vars"] == {"FOO": "bar"}


def test_env_launch_command_uses_spmd_launcher_and_respects_custom_launcher(
    tmp_path: Path,
) -> None:
    strategy = injection.select_injection("env")
    yaml_path = tmp_path / "areal-rlk.yaml"

    assert strategy.launch_command(
        python="/opt/python", script="train.py", yaml_path=yaml_path
    ) == [
        "/opt/python",
        "-m",
        injection.DEFAULT_LAUNCHER_MODULE,
        "train.py",
        "--config",
        str(yaml_path),
    ]
    assert strategy.launch_command(
        python="/opt/python",
        script="train.py",
        yaml_path=yaml_path,
        scheduler_type="local",
        launcher="areal.infra.launcher.slurm",
    ) == ["/opt/python", "-m", "areal.infra.launcher.slurm", "train.py", "--config", str(yaml_path)]


def test_native_off_returns_unmodified_copy(document: dict, tmp_path: Path) -> None:
    original = copy.deepcopy(document)
    off = ArealConfig.from_mapping({MODE_FIELD: "off"})
    strategy = injection.select_injection("native")

    rewritten, roles = strategy.rewrite(
        document, config=off, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ()
    assert document == original
    assert rewritten["ref"]["backend"] == original["actor"]["backend"]
    assert rewritten is not document
    assert "megatron" not in rewritten["actor"]


@pytest.mark.parametrize("role", ["actor", "ref"])
def test_native_off_removes_a_preconfigured_rl_kernel_backend(
    document: dict, tmp_path: Path, role: str
) -> None:
    document[role]["megatron"] = {"numerics_backend": "rl_kernel"}
    off = ArealConfig.from_mapping({MODE_FIELD: "off"})
    strategy = injection.select_injection("native")

    rewritten, roles = strategy.rewrite(
        document, config=off, python="/opt/python", config_path=tmp_path / "c.json"
    )
    assert roles == ()
    assert "numerics_backend" not in rewritten[role]["megatron"]


def test_native_observe_sets_numerics_and_rollout_without_chunked_flags(
    document: dict, tmp_path: Path
) -> None:
    readback = str(tmp_path / "readbacks")
    observe = ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: readback})
    strategy = injection.select_injection("native")

    rewritten, roles = strategy.rewrite(
        document, config=observe, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ("actor", "ref", "rollout")
    actor_megatron = rewritten["actor"]["megatron"]
    assert actor_megatron["numerics_backend"] == "rl_kernel"
    assert actor_megatron["numerics_options"] == observe.to_numerics_options()
    assert "enable_chunked_logits" not in actor_megatron
    assert "lm_head_loss_chunk_size" not in actor_megatron
    assert rewritten["ref"]["megatron"] == actor_megatron
    assert rewritten["actor"]["scheduling_spec"] == document["actor"]["scheduling_spec"]
    assert rewritten["ref"]["scheduling_spec"] == document["actor"]["scheduling_spec"]
    rollout_env = rewritten["rollout"]["scheduling_spec"][0]["env_vars"]
    assert rollout_env["RL_KERNEL_VLLM_INTEGRATION"] == "1"
    assert rollout_env["RL_KERNEL_MODE"] == "observe"
    assert "VIME_RL_KERNEL_STRICT" not in rollout_env
    assert rollout_env["RL_KERNEL_READBACK_DIR"] == readback


def test_native_strict_sets_chunked_logits_default_and_preserves_positive_size(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["actor"]["megatron"] = {"lm_head_loss_chunk_size": 0}
    document["ref"]["megatron"] = {"lm_head_loss_chunk_size": 512}
    strategy = injection.select_injection("native")

    rewritten, roles = strategy.rewrite(
        document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ("actor", "ref", "rollout")
    assert rewritten["actor"]["megatron"]["enable_chunked_logits"] is True
    assert rewritten["actor"]["megatron"]["lm_head_loss_chunk_size"] == 1024
    assert rewritten["ref"]["megatron"]["enable_chunked_logits"] is True
    assert rewritten["ref"]["megatron"]["lm_head_loss_chunk_size"] == 512


def test_native_strict_refuses_explicit_chunked_logits_false(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["actor"]["megatron"] = {"enable_chunked_logits": False}
    strategy = injection.select_injection("native")

    with pytest.raises(ValueError, match="enable_chunked_logits=False"):
        strategy.rewrite(
            document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
        )


@pytest.mark.parametrize("bad_size", [-1, -128, True, "1024"])
def test_native_strict_refuses_negative_or_invalid_chunk_size(
    bad_size, document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["actor"]["megatron"] = {"lm_head_loss_chunk_size": bad_size}
    strategy = injection.select_injection("native")

    with pytest.raises(ValueError, match="lm_head_loss_chunk_size"):
        strategy.rewrite(
            document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
        )


def test_native_strict_refuses_entropy_requires_grad(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["actor"]["megatron"] = {"entropy_requires_grad": True}
    strategy = injection.select_injection("native")

    with pytest.raises(ValueError, match="entropy_requires_grad=True"):
        strategy.rewrite(
            document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
        )


def test_native_refuses_conflicting_numerics_backend(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["actor"]["megatron"] = {"numerics_backend": "other_backend"}
    strategy = injection.select_injection("native")

    with pytest.raises(ValueError, match="numerics_backend is already set"):
        strategy.rewrite(
            document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
        )


def test_native_accepts_existing_rl_kernel_numerics_backend(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["actor"]["megatron"] = {"numerics_backend": "rl_kernel"}
    strategy = injection.select_injection("native")

    rewritten, _ = strategy.rewrite(
        document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert rewritten["actor"]["megatron"]["numerics_backend"] == "rl_kernel"


def test_native_follows_megatron_reference_copy_on_write(
    config: ArealConfig, tmp_path: Path
) -> None:
    shared_megatron = {"tensor_model_parallel_size": 4}
    doc = {
        "shared": {"megatron": shared_megatron},
        "actor": {"backend": "megatron:d1p1t4", "megatron": "${shared.megatron}"},
        "rollout": {"backend": "vllm:d1p1t4"},
    }
    strategy = injection.select_injection("native")

    rewritten, roles = strategy.rewrite(
        doc, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ("actor", "rollout")
    assert rewritten["actor"]["megatron"]["tensor_model_parallel_size"] == 4
    assert rewritten["actor"]["megatron"]["numerics_backend"] == "rl_kernel"
    assert shared_megatron == {"tensor_model_parallel_size": 4}
    assert rewritten["shared"]["megatron"] == {"tensor_model_parallel_size": 4}


def test_native_materializes_ref_megatron_actor_alias(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["ref"]["megatron"] = "${actor.megatron}"
    strategy = injection.select_injection("native")

    rewritten, roles = strategy.rewrite(
        document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ("actor", "ref", "rollout")
    assert rewritten["ref"]["megatron"] == rewritten["actor"]["megatron"]
    assert rewritten["ref"]["megatron"] is not rewritten["actor"]["megatron"]
    assert rewritten["actor"]["megatron"]["numerics_backend"] == "rl_kernel"


def test_native_skips_non_megatron_hf_roles(config: ArealConfig, tmp_path: Path) -> None:
    doc = {
        "actor": {"backend": "megatron:d1p1t1"},
        "ref": {"backend": "fsdp:d1p1t1", "megatron": {"unused": True}},
        "rollout": {"backend": "vllm:d1p1t1"},
    }
    strategy = injection.select_injection("native")

    rewritten, roles = strategy.rewrite(
        doc, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ("actor", "rollout")
    assert "numerics_backend" not in rewritten["ref"]["megatron"]

    hf_only = {
        "actor": {"path": "Qwen/Qwen2.5-0.5B-Instruct"},
        "ref": {"backend": "fsdp:d1p1t1"},
    }
    rewritten_hf, hf_roles = strategy.rewrite(
        hf_only, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )
    assert hf_roles == ()
    assert "megatron" not in rewritten_hf["actor"]


def test_native_rollout_breaks_actor_alias_and_preserves_user_fields(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    document["actor"]["scheduling_spec"][0]["env_vars"] = {"USER_VAR": "1"}
    strategy = injection.select_injection("native")

    rewritten, _ = strategy.rewrite(
        document, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert rewritten["actor"]["scheduling_spec"][0]["env_vars"] == {"USER_VAR": "1"}
    assert rewritten["ref"]["scheduling_spec"] == document["actor"]["scheduling_spec"]
    rollout_spec = rewritten["rollout"]["scheduling_spec"][0]
    assert rollout_spec["cmd"] == "python3 -m areal.infra.rpc.rpc_server"
    assert rollout_spec["gpu"] == 1
    assert rollout_spec["env_vars"]["USER_VAR"] == "1"
    assert rollout_spec["env_vars"]["RL_KERNEL_VLLM_INTEGRATION"] == "1"


def test_native_rollout_breaks_yaml_anchor_identity(config: ArealConfig, tmp_path: Path) -> None:
    anchored = yaml.safe_load(
        """
actor:
  backend: megatron:d1p1t1
  scheduling_spec: &shared_spec
    - task_type: worker
      cmd: python3 -m areal.infra.rpc.rpc_server
      env_vars:
        FOO: bar
rollout:
  backend: vllm:d1p1t1
  scheduling_spec: *shared_spec
"""
    )
    strategy = injection.select_injection("native")

    rewritten, _ = strategy.rewrite(
        anchored, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert rewritten["actor"]["scheduling_spec"][0]["env_vars"] == {"FOO": "bar"}
    assert rewritten["rollout"]["scheduling_spec"][0]["env_vars"]["FOO"] == "bar"
    rollout_spec = rewritten["rollout"]["scheduling_spec"]
    actor_spec = rewritten["actor"]["scheduling_spec"]
    assert rollout_spec[0]["env_vars"]["RL_KERNEL_VLLM_INTEGRATION"] == "1"
    assert actor_spec is not rollout_spec
    assert actor_spec[0] is not rollout_spec[0]


def test_native_rollout_materializes_default_spec_if_omitted(
    config: ArealConfig, tmp_path: Path
) -> None:
    doc = {"actor": {"backend": "megatron:d1p1t1"}, "rollout": {"backend": "vllm:d1p1t1"}}
    strategy = injection.select_injection("native")

    rewritten, roles = strategy.rewrite(
        doc, config=config, python="/opt/python", config_path=tmp_path / "c.json"
    )

    assert roles == ("actor", "rollout")
    assert rewritten["rollout"]["scheduling_spec"] == [
        {
            "cmd": "python -m areal.infra.rpc.rpc_server",
            "env_vars": {
                "RL_KERNEL_VLLM_INTEGRATION": "1",
                "RL_KERNEL_MODE": "strict",
                "RL_KERNEL_CONSISTENCY": config.consistency_environment,
                "VIME_RL_KERNEL_STRICT": "1",
                "RL_KERNEL_ATTENTION_CASE": "R/R",
                "RL_KERNEL_FFN_CASE": "R/R",
                "RL_KERNEL_LOGP_CASE": "R/R",
                "RL_KERNEL_STRICT_CANONICAL_TP": "1",
            },
        }
    ]


def test_native_rollout_rejects_unresolvable_reference(config: ArealConfig, tmp_path: Path) -> None:
    doc = {
        "actor": {"backend": "megatron:d1p1t1"},
        "rollout": {"backend": "vllm:d1p1t1", "scheduling_spec": "${missing.spec}"},
    }
    strategy = injection.select_injection("native")

    with pytest.raises(ValueError):
        strategy.rewrite(doc, config=config, python="/opt/python", config_path=tmp_path / "c.json")


def test_native_rollout_accepts_explicit_rollout_environment(
    document: dict, config: ArealConfig, tmp_path: Path
) -> None:
    strategy = injection.NativeHookInjection()

    rewritten, _ = strategy.rewrite(
        document,
        config=config,
        python="/opt/python",
        config_path=tmp_path / "c.json",
        rollout_environment={"CUSTOM_KEY": "custom-value"},
    )

    assert rewritten["rollout"]["scheduling_spec"][0]["env_vars"] == {"CUSTOM_KEY": "custom-value"}


def test_native_launch_command_dispatches_by_scheduler_type(tmp_path: Path) -> None:
    strategy = injection.select_injection("native")
    yaml_path = tmp_path / "areal-rlk.yaml"

    assert strategy.launch_command(
        python="/opt/python",
        script="train.py",
        yaml_path=yaml_path,
        scheduler_type="local",
    ) == ["/opt/python", "train.py", "--config", str(yaml_path)]

    assert strategy.launch_command(
        python="/opt/python",
        script="train.py",
        yaml_path=yaml_path,
    ) == [
        "/opt/python",
        "-m",
        injection.DEFAULT_LAUNCHER_MODULE,
        "train.py",
        "--config",
        str(yaml_path),
    ]

    assert strategy.launch_command(
        python="/opt/python",
        script="train.py",
        yaml_path=yaml_path,
        scheduler_type="ray",
        launcher="areal.infra.launcher.ray",
    ) == ["/opt/python", "-m", "areal.infra.launcher.ray", "train.py", "--config", str(yaml_path)]

    with pytest.raises(ValueError, match="needs --script"):
        strategy.launch_command(
            python="/opt/python", script=None, yaml_path=yaml_path, scheduler_type="local"
        )


def test_native_does_not_inject_a_disabled_reference_alias(document, config, tmp_path):
    document["actor"]["kl_ctl"] = 0.0
    document["ref"]["megatron"] = "${actor.megatron}"
    rewritten, roles = injection.NativeHookInjection().rewrite(
        document, config=config, python="python", config_path=tmp_path / "worker.json"
    )
    assert roles == ("actor", "rollout")
    assert rewritten["ref"]["megatron"] == document["actor"].get("megatron", {})
