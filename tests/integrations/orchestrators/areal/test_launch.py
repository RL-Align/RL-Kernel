# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Coverage for the AReaL launch wrapper.

The wrapper's contract is narrow and therefore testable without AReaL: the
original configuration is never modified, only training roles are repointed,
every other key survives the round trip, and the config file the workers read
is the one the command line names.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from rl_engine.integrations.orchestrators.areal import injection, launch
from rl_engine.integrations.orchestrators.areal.config import MODE_FIELD, READBACK_FIELD

AREAL_CONFIG = """
experiment_name: demo
seed: 1
scheduler:
  type: local
cluster:
  n_nodes: 1
  n_gpus_per_node: 8
  fileroot: /tmp/areal/experiments
gconfig:
  n_samples: 4
actor:
  backend: megatron:d4p1t1
  path: Qwen/Qwen3-8B
  scheduling_spec:
    - task_type: worker
      port_count: 2
      gpu: 1
      mem: 32
      cmd: python3 -m areal.infra.rpc.rpc_server
      env_vars: {}
ref:
  backend: ${actor.backend}
  scheduling_spec: ${actor.scheduling_spec}
rollout:
  backend: vllm:d4p1t1
  scheduling_spec: ${actor.scheduling_spec}
"""


@pytest.fixture(autouse=True)
def isolate_environment() -> None:
    """The wrapper reads the environment as a fallback, so the suite must not leak into it."""
    watched = (
        "RL_KERNEL_AREAL_MODE",
        "RL_KERNEL_READBACK_DIR",
        "RL_KERNEL_STRICT_CANONICAL_TP",
        "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE",
    )
    saved = {name: os.environ.pop(name, None) for name in watched}
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture()
def areal_config(tmp_path: Path) -> Path:
    path = tmp_path / "input.yaml"
    path.write_text(AREAL_CONFIG, encoding="utf-8")
    return path


def _prepare(areal_config: Path, tmp_path: Path, **kwargs) -> launch.LaunchPlan:
    return launch.prepare(
        areal_config=areal_config,
        mode=kwargs.pop("mode", "strict"),
        work_dir=kwargs.pop("work_dir", tmp_path / "work"),
        python=kwargs.pop("python", "/opt/python"),
        script=kwargs.pop("script", "examples/math/gsm8k_rl.py"),
        **kwargs,
    )


def test_only_the_actor_command_is_rewritten(areal_config: Path, tmp_path: Path) -> None:
    plan = _prepare(areal_config, tmp_path)

    written = yaml.safe_load(plan.yaml_path.read_text(encoding="utf-8"))

    assert written["actor"]["scheduling_spec"][0]["cmd"] == (
        f"/opt/python -m {injection.WORKER_ENTRY_MODULE} --rlk-config {plan.config_path}"
    )
    assert plan.rewritten_roles == ("actor",)
    # Indirections are preserved; they resolve to the rewritten actor spec.
    assert written["ref"]["scheduling_spec"] == "${actor.scheduling_spec}"
    assert written["rollout"]["scheduling_spec"] == "${actor.scheduling_spec}"


def test_unrelated_keys_survive_the_round_trip(areal_config: Path, tmp_path: Path) -> None:
    plan = _prepare(areal_config, tmp_path)

    original = yaml.safe_load(areal_config.read_text(encoding="utf-8"))
    written = yaml.safe_load(plan.yaml_path.read_text(encoding="utf-8"))
    original["actor"]["scheduling_spec"][0]["cmd"] = written["actor"]["scheduling_spec"][0]["cmd"]

    assert written == original


def test_the_input_file_is_never_modified(areal_config: Path, tmp_path: Path) -> None:
    before = areal_config.read_text(encoding="utf-8")

    _prepare(areal_config, tmp_path)

    assert areal_config.read_text(encoding="utf-8") == before


def test_worker_config_file_records_mode_and_readback(areal_config: Path, tmp_path: Path) -> None:
    readback = tmp_path / "readbacks"
    plan = _prepare(areal_config, tmp_path, mode="observe", readback_dir=str(readback))

    payload = json.loads(plan.config_path.read_text(encoding="utf-8"))

    assert payload == {
        MODE_FIELD: "observe",
        READBACK_FIELD: str(readback),
        launch.INJECTION_FIELD: "cmd",
    }
    # The mode is carried on the plan and in the worker's JSON, never as an
    # environment variable: nothing reads RL_KERNEL_AREAL_MODE.
    assert plan.mode == "observe"
    assert "RL_KERNEL_AREAL_MODE" not in plan.environment
    assert plan.environment["RL_KERNEL_READBACK_DIR"] == str(readback)


def test_off_mode_exports_nothing(areal_config: Path, tmp_path: Path) -> None:
    plan = _prepare(areal_config, tmp_path, mode="off")

    assert plan.environment == {}
    assert plan.mode == "off"


def test_rollout_environment_enables_the_vllm_plugin(areal_config: Path, tmp_path: Path) -> None:
    plan = _prepare(areal_config, tmp_path, mode="strict")

    environment = plan.environment
    assert environment["RL_KERNEL_VLLM_INTEGRATION"] == "1"
    assert environment["RL_KERNEL_MODE"] == "strict"
    assert environment["VIME_RL_KERNEL_STRICT"] == "1"
    assert environment["RL_KERNEL_ATTENTION_CASE"] == "R/R"
    assert environment["RL_KERNEL_FFN_CASE"] == "R/R"
    assert environment["RL_KERNEL_LOGP_CASE"] == "R/R"


def test_observe_without_a_readback_directory_is_refused(
    areal_config: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="only product is the execution evidence"):
        _prepare(areal_config, tmp_path, mode="observe")


def test_command_targets_the_areal_launcher(areal_config: Path, tmp_path: Path) -> None:
    plan = _prepare(areal_config, tmp_path, script="examples/math/gsm8k_rl.py")

    assert plan.command == [
        "/opt/python",
        "examples/math/gsm8k_rl.py",
        "--config",
        str(plan.yaml_path),
    ]


def test_the_spmd_configuration_gets_the_env_hook(tmp_path: Path) -> None:
    """AReaL's SPMD launcher ignores SchedulingSpec.cmd, so the default is the env hook."""
    path = tmp_path / "spmd.yaml"
    path.write_text(
        "experiment_name: demo\n"
        "actor:\n"
        "  scheduling_spec:\n"
        "    - cmd: python3 -m areal.infra.rpc.rpc_server\n"
        "      env_vars: {}\n",
        encoding="utf-8",
    )

    plan = launch.prepare(
        areal_config=path,
        mode="off",
        work_dir=tmp_path / "work",
        script="examples/math/gsm8k_rl.py",
    )

    written = yaml.safe_load(plan.yaml_path.read_text(encoding="utf-8"))
    spec = written["actor"]["scheduling_spec"][0]
    assert plan.injection == "env"
    assert spec["cmd"] == "python3 -m areal.infra.rpc.rpc_server"
    assert spec["env_vars"]["RLK_AREAL_CONFIG"].endswith(launch.CONFIG_FILE_NAME)
    assert (plan.yaml_path.parent / launch.SITECUSTOMIZE_NAME).is_file()
    # default python is this interpreter, not the test's "/opt/python" (none passed)
    assert plan.command[1:3] == ["-m", launch.DEFAULT_LAUNCHER_MODULE]


def test_the_spmd_entry_is_refused(tmp_path: Path) -> None:
    """AReaL's SPMD launcher ignores SchedulingSpec.cmd, so a rewrite there is a no-op.

    The wrapper must refuse instead of starting a run that looks integrated and is
    not: the SPMD launcher builds ``torchrun <script> --config`` itself.
    """
    path = tmp_path / "spmd.yaml"
    path.write_text(
        "experiment_name: demo\n"
        "actor:\n"
        "  scheduling_spec:\n"
        "    - cmd: python3 -m areal.infra.rpc.rpc_server\n"
        "      env_vars: {}\n",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="never reads SchedulingSpec.cmd"):
        launch.prepare(
            areal_config=path,
            mode="off",
            work_dir=tmp_path / "work",
            script="examples/math/gsm8k_rl.py",
            injection="cmd",
        )


def test_the_single_controller_entry_requires_a_script(tmp_path: Path) -> None:
    path = tmp_path / "local.yaml"
    path.write_text(
        "experiment_name: demo\nscheduler:\n  type: local\nactor:\n"
        "  scheduling_spec:\n"
        "    - cmd: python3 -m areal.infra.rpc.rpc_server\n"
        "      env_vars: {}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="needs --script"):
        launch.prepare(areal_config=path, mode="off", work_dir=tmp_path / "work")


def test_a_configuration_without_a_rewritable_role_is_refused(tmp_path: Path) -> None:
    """Every role delegating its spec elsewhere means nothing would be rewritten.

    Launching in that state produces a run that looks integrated and is not, so the
    wrapper refuses instead of starting a native run.
    """
    path = tmp_path / "input.yaml"
    path.write_text(
        "actor:\n"
        "  backend: megatron:d1p1t1\n"
        "  scheduling_spec: ${ref.scheduling_spec}\n"
        "ref: {}\n"
        "rollout:\n"
        "  backend: vllm:d1p1t1\n",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="no training role with its own scheduling_spec"):
        launch.prepare(
            areal_config=path,
            mode="strict",
            work_dir=tmp_path / "work",
            python="/opt/python",
            script="examples/math/gsm8k_rl.py",
        )


def test_a_non_mapping_document_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "input.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="must contain a YAML mapping"):
        launch.prepare(
            areal_config=path,
            mode="strict",
            work_dir=tmp_path / "work",
            script="examples/math/gsm8k_rl.py",
        )


def test_dry_run_does_not_start_the_launcher(areal_config: Path, tmp_path: Path, capsys) -> None:
    started: list[object] = []

    exit_code = launch.main(
        [
            "--areal-config",
            str(areal_config),
            "--mode",
            "strict",
            "--work-dir",
            str(tmp_path / "work"),
            "--python",
            "/opt/python",
            "--script",
            "examples/math/gsm8k_rl.py",
            "--dry-run",
        ],
        run=lambda command, env: started.append((command, env)) or 0,
    )

    assert exit_code == 0
    assert started == []
    printed = capsys.readouterr().out
    assert "roles:   actor" in printed
    assert "command: /opt/python examples/math/gsm8k_rl.py --config" in printed


def test_the_module_is_runnable_as_a_command() -> None:
    """The documented entry point is ``python -m ...launch``, so the guard must exist.

    Without it the module imports and silently exits 0 without doing anything,
    which reads exactly like a successful no-op run.
    """
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-m", "rl_engine.integrations.orchestrators.areal.launch", "--help"],
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Launch an AReaL run with RL-Kernel routes" in completed.stdout


def test_run_receives_the_command_and_environment(areal_config: Path, tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def run(command, environment):
        seen["command"] = list(command)
        seen["environment"] = dict(environment)
        return 7

    exit_code = launch.main(
        [
            "--areal-config",
            str(areal_config),
            "--mode",
            "strict",
            "--readback-dir",
            str(tmp_path / "readbacks"),
            "--work-dir",
            str(tmp_path / "work"),
            "--python",
            "/opt/python",
            "--script",
            "examples/math/gsm8k_rl.py",
        ],
        run=run,
    )

    assert exit_code == 7
    assert seen["command"][:2] == ["/opt/python", "examples/math/gsm8k_rl.py"]
    assert "RL_KERNEL_AREAL_MODE" not in seen["environment"]
    assert seen["environment"]["RL_KERNEL_READBACK_DIR"] == str(tmp_path / "readbacks")


def test_generated_files_land_beside_the_readbacks(areal_config: Path, tmp_path: Path) -> None:
    """A finished run must still carry the configuration it was launched with."""
    readback = tmp_path / "run" / "readbacks"

    plan = launch.prepare(
        areal_config=areal_config,
        mode="observe",
        script="examples/math/gsm8k_rl.py",
        readback_dir=str(readback),
        python="/opt/python",
    )

    assert plan.yaml_path.parent == tmp_path / "run" / "readbacks-generated"
    assert plan.config_path.parent == plan.yaml_path.parent


def test_an_explicit_work_dir_still_wins(areal_config: Path, tmp_path: Path) -> None:
    explicit = tmp_path / "chosen"

    plan = launch.prepare(
        areal_config=areal_config,
        mode="observe",
        script="examples/math/gsm8k_rl.py",
        readback_dir=str(tmp_path / "readbacks"),
        work_dir=explicit,
        python="/opt/python",
    )

    assert plan.yaml_path.parent == explicit.resolve()


def _with_topologies(tmp_path: Path, *, training: str, rollout: str) -> Path:
    """The suite's configuration with the two declared topologies replaced."""
    text = AREAL_CONFIG.replace("megatron:d4p1t1", training).replace("vllm:d4p1t1", rollout)
    path = tmp_path / "input.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_one_canonical_tree_reaches_both_channels(tmp_path: Path) -> None:
    path = _with_topologies(tmp_path, training="megatron:d1p1t4", rollout="vllm:d1p1t4")

    plan = _prepare(path, tmp_path, mode="strict")

    payload = json.loads(plan.config_path.read_text(encoding="utf-8"))
    assert payload["rl_kernel_canonical_tp"] == 4
    assert plan.canonical_tp == 4
    assert plan.environment["RL_KERNEL_STRICT_CANONICAL_TP"] == "4"


def test_a_strict_run_with_two_tensor_parallelisms_is_refused(tmp_path: Path) -> None:
    path = _with_topologies(tmp_path, training="megatron:d1p1t4", rollout="vllm:d1p1t2")

    with pytest.raises(SystemExit, match="training TP=4, rollout TP=2"):
        _prepare(path, tmp_path, mode="strict")


def test_an_explicit_canonical_tp_accepts_the_layout(tmp_path: Path) -> None:
    path = _with_topologies(tmp_path, training="megatron:d1p1t4", rollout="vllm:d1p1t2")

    plan = _prepare(path, tmp_path, mode="strict", canonical_tp=4)

    payload = json.loads(plan.config_path.read_text(encoding="utf-8"))
    assert plan.canonical_tp == 4
    assert payload["rl_kernel_canonical_tp"] == 4
    assert plan.environment["RL_KERNEL_STRICT_CANONICAL_TP"] == "4"


def test_an_explicit_canonical_tp_must_form_a_tree(tmp_path: Path) -> None:
    path = _with_topologies(tmp_path, training="megatron:d1p1t4", rollout="vllm:d1p1t2")

    with pytest.raises(SystemExit, match="power of two"):
        _prepare(path, tmp_path, mode="strict", canonical_tp=12)


def test_a_canonical_tp_in_the_environment_is_the_same_decision(
    areal_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hand-started worker states it in the shell; the wrapper republishes it."""
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2")

    plan = _prepare(areal_config, tmp_path, mode="strict")

    assert plan.canonical_tp == 2
    assert plan.environment["RL_KERNEL_STRICT_CANONICAL_TP"] == "2"


def test_two_canonical_sources_must_agree(
    areal_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "8")

    with pytest.raises(SystemExit, match="disagree"):
        _prepare(areal_config, tmp_path, mode="strict", canonical_tp=4)


def test_a_canonical_tree_is_refused_outside_strict(areal_config: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="installs no strict kernel"):
        _prepare(
            areal_config,
            tmp_path,
            mode="observe",
            readback_dir=str(tmp_path / "readbacks"),
            canonical_tp=4,
        )


def test_the_plan_reports_the_tree(tmp_path: Path) -> None:
    path = _with_topologies(tmp_path, training="megatron:d1p1t4", rollout="vllm:d1p1t4")

    plan = _prepare(path, tmp_path, mode="strict")

    assert "canonical TP=4" in plan.describe()


def test_a_strict_run_without_a_rollout_backend_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "no-rollout.yaml"
    path.write_text(
        "scheduler:\n"
        "  type: local\n"
        "actor:\n"
        "  backend: megatron:d1p1t1\n"
        "  scheduling_spec:\n"
        "    - cmd: python3 -m areal.infra.rpc.rpc_server\n"
        "      env_vars: {}\n",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="rollout.backend is missing"):
        _prepare(path, tmp_path, mode="strict")


def test_a_strict_run_with_two_context_parallelisms_is_refused(tmp_path: Path) -> None:
    """AReaL's inference grammar has no c dimension, so training CP must be 1."""
    path = _with_topologies(tmp_path, training="megatron:d1p1t4c2", rollout="vllm:d1p1t4")

    with pytest.raises(SystemExit, match="training CP=2, rollout CP=1"):
        _prepare(path, tmp_path, mode="strict")


def _write_readbacks(directory: Path, *, calls: int = 1) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for target, framework in (("training", "megatron"), ("rollout", "vllm")):
        cases = {
            module: {
                "module": module,
                "case_id": "R/R",
                "training_implementation": "rl_kernel",
                "rollout_implementation": "rl_kernel",
                "purpose": "test",
                "diagnostic_axes": [],
            }
            for module in ("attention", "ffn", "logp")
        }
        payload = {
            "framework": framework,
            "canonical_layout": {"RL_KERNEL_STRICT_CANONICAL_TP": "4"},
            "target": target,
            "plan": {"schema_version": "rlkernel.debug_matrix.v1", "cases": cases},
            "installed_hooks": {module: "fake" for module in cases},
            "fallbacks": [],
            "profile_calls": {},
            "operators": {
                module: {
                    "framework": framework,
                    "target": target,
                    "module": module,
                    "case_id": "R/R",
                    "implementation": "rl_kernel",
                    "backend_id": f"rlkernel.{module}.core",
                    "call_count": calls,
                    "execution_mode": "eager",
                    "provenance": {"runtime_platform": "cuda"},
                }
                for module in cases
            },
        }
        (directory / f"{framework}-{target}-1.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )


def _run_launch(
    tmp_path: Path, areal_config: Path, *, mode: str, readback: Path | None, code: int = 0
):
    argv = [
        "--areal-config",
        str(areal_config),
        "--mode",
        mode,
        "--work-dir",
        str(tmp_path / "work"),
        "--python",
        "/opt/python",
        "--script",
        "examples/math/gsm8k_rl.py",
    ]
    if readback is not None:
        argv += ["--readback-dir", str(readback)]
    return launch.main(argv, run=lambda command, environment: code)


def test_a_ready_strict_run_keeps_the_launcher_exit_code(
    areal_config: Path, tmp_path: Path, capsys
) -> None:
    readback = tmp_path / "readbacks"
    _write_readbacks(readback)

    assert _run_launch(tmp_path, areal_config, mode="strict", readback=readback) == 0
    assert "strict-ready" in capsys.readouterr().out


def test_a_strict_run_whose_routes_never_ran_fails_the_wrapper(
    areal_config: Path, tmp_path: Path, capsys
) -> None:
    readback = tmp_path / "readbacks"
    _write_readbacks(readback, calls=0)

    assert _run_launch(tmp_path, areal_config, mode="strict", readback=readback) == 1
    assert "NOT strict-ready" in capsys.readouterr().err


def test_a_failing_launcher_is_not_relabelled(areal_config: Path, tmp_path: Path) -> None:
    readback = tmp_path / "readbacks"
    _write_readbacks(readback, calls=0)

    assert _run_launch(tmp_path, areal_config, mode="strict", readback=readback, code=7) == 7


def test_a_non_strict_run_is_not_judged(areal_config: Path, tmp_path: Path) -> None:
    readback = tmp_path / "readbacks"
    _write_readbacks(readback, calls=0)

    assert _run_launch(tmp_path, areal_config, mode="observe", readback=readback) == 0


def test_a_strict_run_without_readbacks_warns_instead_of_claiming_readiness(
    areal_config: Path, tmp_path: Path, capsys
) -> None:
    assert _run_launch(tmp_path, areal_config, mode="strict", readback=None) == 0
    assert "strict readiness is unverified" in capsys.readouterr().err
