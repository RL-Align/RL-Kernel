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
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import pytest
import yaml

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.integrations.orchestrators.areal import injection, launch
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_VOCAB_FIELD,
    MODE_FIELD,
    PADDED_VOCAB_ENV,
    READBACK_FIELD,
    REAL_VOCAB_ENV,
    REAL_VOCAB_FIELD,
    ArealConfig,
)
from rl_engine.integrations.orchestrators.areal.install import EXPORTED_ENVIRON

REAL_VOCAB = 151643
CANONICAL_VOCAB = 151936
STRICT_VOCAB_ARGS = (
    "--real-vocab-size",
    str(REAL_VOCAB),
    "--canonical-vocab-size",
    str(CANONICAL_VOCAB),
)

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
  kl_ctl: 0.1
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
  scheduling_strategy: {type: colocation, target: actor, fork: false}
  scheduling_spec: ${actor.scheduling_spec}
rollout:
  backend: vllm:d4p1t1
  scheduling_spec: ${actor.scheduling_spec}
"""


@pytest.fixture(autouse=True)
def isolate_environment() -> Iterator[None]:
    """The wrapper reads the environment as a fallback, so the suite must not leak into it."""
    watched = (
        "RL_KERNEL_AREAL_MODE",
        "RL_KERNEL_READBACK_DIR",
        "RL_KERNEL_STRICT_CANONICAL_TP",
        "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE",
        REAL_VOCAB_ENV,
        PADDED_VOCAB_ENV,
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
    mode = kwargs.pop("mode", "strict")
    if mode == "strict":
        kwargs.setdefault("real_vocab_size", REAL_VOCAB)
        kwargs.setdefault("canonical_vocab_size", CANONICAL_VOCAB)
    return launch.prepare(
        areal_config=areal_config,
        mode=mode,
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
    assert plan.rewritten_roles == ("actor", "ref")
    assert (
        written["ref"]["scheduling_spec"][0]["cmd"] == written["actor"]["scheduling_spec"][0]["cmd"]
    )
    assert (
        written["rollout"]["scheduling_spec"][0]["cmd"] == "python3 -m areal.infra.rpc.rpc_server"
    )


def test_unrelated_keys_survive_the_round_trip(areal_config: Path, tmp_path: Path) -> None:
    plan = _prepare(areal_config, tmp_path)

    original = yaml.safe_load(areal_config.read_text(encoding="utf-8"))
    written = yaml.safe_load(plan.yaml_path.read_text(encoding="utf-8"))
    assert written["gconfig"] == original["gconfig"]
    assert written["actor"]["path"] == original["actor"]["path"]
    assert written["rollout"]["scheduling_spec"] == original["actor"]["scheduling_spec"]


def test_the_input_file_is_never_modified(areal_config: Path, tmp_path: Path) -> None:
    before = areal_config.read_text(encoding="utf-8")

    _prepare(areal_config, tmp_path)

    assert areal_config.read_text(encoding="utf-8") == before


def test_worker_config_file_records_mode_and_readback(areal_config: Path, tmp_path: Path) -> None:
    readback = tmp_path / "readbacks"
    plan = _prepare(areal_config, tmp_path, mode="observe", readback_dir=str(readback))

    payload = json.loads(plan.config_path.read_text(encoding="utf-8"))

    provenance = payload.pop("rl_kernel_areal_provenance")
    assert provenance["yaml_path"] == str(plan.yaml_path)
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
    assert "RLK_AREAL_CONFIG" not in spec["env_vars"]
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

    with pytest.raises(ValueError, match="not found"):
        _prepare(path, tmp_path)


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

    exit_code = launch.main(
        [
            "--areal-config",
            str(areal_config),
            "--mode",
            "strict",
            *STRICT_VOCAB_ARGS,
            "--work-dir",
            str(tmp_path / "work"),
            "--python",
            "/opt/python",
            "--script",
            "examples/math/gsm8k_rl.py",
            "--dry-run",
        ],
        run=lambda command, env: pytest.fail("dry run must not start the launcher"),
    )

    assert exit_code == 0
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
    def run(command: Sequence[str], environment: Mapping[str, str]) -> int:
        assert command[:2] == ["/opt/python", "examples/math/gsm8k_rl.py"]
        assert "RL_KERNEL_AREAL_MODE" not in environment
        assert environment["RL_KERNEL_READBACK_DIR"] == str(tmp_path / "readbacks")
        return 7

    exit_code = launch.main(
        [
            "--areal-config",
            str(areal_config),
            "--mode",
            "strict",
            *STRICT_VOCAB_ARGS,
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


@pytest.mark.parametrize("strategy", ["env", "cmd", "native", "auto"])
def test_strict_requires_megatron_actor_before_writing(tmp_path, strategy):
    path = tmp_path / "input.yaml"
    path.write_text(
        AREAL_CONFIG.replace("backend: megatron:d4p1t1", "backend: fsdp:d4p1t1").replace(
            "backend: ${actor.backend}", "backend: megatron:d4p1t1"
        )
    )
    work = tmp_path / "work"
    with pytest.raises(SystemExit, match="requires a Megatron actor backend"):
        _prepare(path, tmp_path, work_dir=work, injection=strategy)
    assert not work.exists()


def test_strict_accepts_resolved_megatron_actor(areal_config, tmp_path):
    content = areal_config.read_text().replace(
        "actor:\n  backend: megatron:d4p1t1",
        "backend_choice: megatron:d4p1t1\nactor:\n  backend: ${backend_choice}",
    )
    areal_config.write_text(content)
    assert _prepare(areal_config, tmp_path).rewritten_roles == ("actor", "ref")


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


def _write_readbacks(
    directory: Path,
    *,
    calls: int = 1,
    modules: tuple[str, ...] = ("attention", "ffn", "logp"),
    workers: int = 4,
) -> None:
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
            for module in modules
        }
        payload = {
            "framework": framework,
            "canonical_layout": {
                CANONICAL_TP_ENV: "1",
                CANONICAL_VOCAB_ENV: str(CANONICAL_VOCAB),
            },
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
        for worker in range(workers):
            (directory / f"{framework}-{target}-{worker}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )


def _run_launch(
    tmp_path: Path,
    areal_config: Path,
    *,
    mode: str,
    readback: Path | None,
    run: Callable[[Sequence[str], Mapping[str, str]], int] | None = None,
    injection: str = "auto",
) -> int:
    argv = [
        "--areal-config",
        str(areal_config),
        "--mode",
        mode,
        "--injection",
        injection,
        "--work-dir",
        str(tmp_path / "work"),
        "--python",
        "/opt/python",
        "--script",
        "examples/math/gsm8k_rl.py",
    ]
    if mode == "strict":
        argv.extend(STRICT_VOCAB_ARGS)
    if readback is not None:
        argv += ["--readback-dir", str(readback)]
    return launch.main(argv, run=run or (lambda command, environment: 0))


@pytest.mark.parametrize("injection", ["cmd", "native"])
@pytest.mark.parametrize(("calls", "code"), [(1, 0), (0, 1)])
def test_strict_launch_verifies_readbacks_written_by_the_child(
    areal_config: Path, tmp_path: Path, capsys, injection: str, calls: int, code: int
) -> None:
    readback = tmp_path / "readbacks"

    def run(command, environment):
        _write_readbacks(Path(environment["RL_KERNEL_READBACK_DIR"]), calls=calls)
        return 0

    assert (
        _run_launch(
            tmp_path, areal_config, mode="strict", readback=readback, run=run, injection=injection
        )
        == code
    )
    output = capsys.readouterr()
    if code:
        assert "NOT strict-ready" in output.err
    else:
        assert "strict-ready" in output.out


@pytest.mark.parametrize("mode", ["observe", "strict"])
def test_preexisting_readbacks_are_refused_before_launch(
    areal_config: Path, tmp_path: Path, mode: str
) -> None:
    readback = tmp_path / "readbacks"
    _write_readbacks(readback)

    def run(command, environment):
        pytest.fail("the launcher must not start with stale readbacks")

    with pytest.raises(SystemExit, match="fresh or empty --readback-dir"):
        _run_launch(tmp_path, areal_config, mode=mode, readback=readback, run=run)
    assert not (tmp_path / "work").exists()


def test_strict_launch_without_new_readbacks_cannot_pass(
    areal_config: Path, tmp_path: Path, capsys
) -> None:
    readback = tmp_path / "readbacks"
    readback.mkdir()

    assert _run_launch(tmp_path, areal_config, mode="strict", readback=readback) == 1
    assert "no readback for target training" in capsys.readouterr().err


def test_strict_launch_refuses_partial_routes(areal_config: Path, tmp_path: Path, capsys) -> None:
    readback = tmp_path / "readbacks"

    def run(command, environment):
        _write_readbacks(readback, modules=("logp",))
        return 0

    assert _run_launch(tmp_path, areal_config, mode="strict", readback=readback, run=run) == 1
    output = capsys.readouterr()
    assert "NOT strict-ready" in output.err
    assert "plan is missing expected RL-Kernel routes: attention, ffn" in output.err


def test_a_failing_launcher_is_not_relabelled(areal_config: Path, tmp_path: Path) -> None:
    assert (
        _run_launch(
            tmp_path,
            areal_config,
            mode="strict",
            readback=tmp_path / "readbacks",
            run=lambda command, environment: 7,
        )
        == 7
    )


def test_observe_requires_native_operator_calls(areal_config: Path, tmp_path: Path) -> None:
    readback = tmp_path / "readbacks"

    def run(command, environment):
        _write_readbacks(readback, calls=0)
        return 0

    assert _run_launch(tmp_path, areal_config, mode="observe", readback=readback, run=run) == 1


def test_a_strict_run_without_readbacks_warns_instead_of_claiming_readiness(
    areal_config: Path, tmp_path: Path, capsys
) -> None:
    assert _run_launch(tmp_path, areal_config, mode="strict", readback=None) == 0
    assert "strict readiness is unverified" in capsys.readouterr().err


def test_cli_exposes_env_injection_strategy(areal_config: Path, tmp_path: Path) -> None:
    seen_command: list[str] = []

    def run(command: Sequence[str], environment: Mapping[str, str]) -> int:
        seen_command.extend(command)
        return 0

    work_dir = tmp_path / "work"
    exit_code = launch.main(
        [
            "--areal-config",
            str(areal_config),
            "--mode",
            "strict",
            *STRICT_VOCAB_ARGS,
            "--injection",
            "env",
            "--work-dir",
            str(work_dir),
            "--python",
            "/opt/python",
            "--script",
            "examples/math/gsm8k_rl.py",
        ],
        run=run,
    )

    assert exit_code == 0
    assert seen_command[1:3] == ["-m", launch.DEFAULT_LAUNCHER_MODULE]
    assert (work_dir / launch.SITECUSTOMIZE_NAME).is_file()
    payload = json.loads((work_dir / launch.CONFIG_FILE_NAME).read_text(encoding="utf-8"))
    assert payload[launch.INJECTION_FIELD] == "env"
    written = yaml.safe_load((work_dir / launch.CONFIG_YAML_NAME).read_text(encoding="utf-8"))
    rollout_env = written["rollout"]["scheduling_spec"][0]["env_vars"]
    assert "RLK_AREAL_CONFIG" not in rollout_env
    assert "PYTHONPATH" not in rollout_env


def test_native_injection_local_scheduler_prepare_and_dry_run(
    areal_config: Path, tmp_path: Path, capsys
) -> None:
    plan = _prepare(areal_config, tmp_path, injection="native", mode="strict")

    assert plan.injection == "native"
    assert plan.command == [
        "/opt/python",
        "examples/math/gsm8k_rl.py",
        "--config",
        str(plan.yaml_path),
    ]
    assert not (plan.yaml_path.parent / launch.SITECUSTOMIZE_NAME).exists()

    payload = json.loads(plan.config_path.read_text(encoding="utf-8"))
    expected_config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "strict",
            "rl_kernel_canonical_tp": 1,
            REAL_VOCAB_FIELD: REAL_VOCAB,
            CANONICAL_VOCAB_FIELD: CANONICAL_VOCAB,
        }
    )
    provenance = payload.pop("rl_kernel_areal_provenance")
    assert provenance["yaml_path"] == str(plan.yaml_path)
    assert payload == {**expected_config.to_numerics_options(), launch.INJECTION_FIELD: "native"}

    written = yaml.safe_load(plan.yaml_path.read_text(encoding="utf-8"))
    original = yaml.safe_load(areal_config.read_text(encoding="utf-8"))
    assert written["actor"]["scheduling_spec"] == original["actor"]["scheduling_spec"]
    assert written["ref"]["scheduling_spec"] == original["actor"]["scheduling_spec"]
    for role in ("actor", "ref"):
        megatron = written[role]["megatron"]
        assert megatron["numerics_backend"] == "rl_kernel"
        assert megatron["numerics_options"] == expected_config.to_numerics_options()
        assert megatron["enable_chunked_logits"] is True
        assert megatron["lm_head_loss_chunk_size"] == 1024
    assert written["rollout"]["scheduling_spec"][0]["env_vars"] == plan.environment

    exit_code = launch.main(
        [
            "--areal-config",
            str(areal_config),
            "--mode",
            "strict",
            *STRICT_VOCAB_ARGS,
            "--injection",
            "native",
            "--work-dir",
            str(tmp_path / "dry"),
            "--python",
            "/opt/python",
            "--script",
            "examples/math/gsm8k_rl.py",
            "--dry-run",
        ],
        run=lambda command, env: pytest.fail("dry run must not start the launcher"),
    )

    assert exit_code == 0
    assert "inject:  native" in capsys.readouterr().out


def test_native_injection_spmd_scheduler_and_custom_launcher(tmp_path: Path) -> None:
    path = tmp_path / "spmd.yaml"
    path.write_text(
        "experiment_name: demo\n"
        "scheduler:\n"
        "  type: null\n"
        "actor:\n"
        "  backend: megatron:d1p1t1\n"
        "rollout:\n"
        "  backend: vllm:d1p1t1\n",
        encoding="utf-8",
    )

    plan = launch.prepare(
        areal_config=path,
        mode="strict",
        work_dir=tmp_path / "work",
        python="/opt/python",
        script="examples/math/gsm8k_rl.py",
        launcher="areal.infra.launcher.slurm",
        injection="native",
        real_vocab_size=REAL_VOCAB,
        canonical_vocab_size=CANONICAL_VOCAB,
    )

    assert plan.command == [
        "/opt/python",
        "-m",
        "areal.infra.launcher.slurm",
        "examples/math/gsm8k_rl.py",
        "--config",
        str(plan.yaml_path),
    ]
    assert not (plan.yaml_path.parent / launch.SITECUSTOMIZE_NAME).exists()


def test_native_mode_off_passes_through_without_rewriting_roles(
    areal_config: Path, tmp_path: Path
) -> None:
    plan = _prepare(areal_config, tmp_path, mode="off", injection="native")

    assert plan.rewritten_roles == ()
    assert plan.environment == {}
    assert not (plan.yaml_path.parent / launch.SITECUSTOMIZE_NAME).exists()
    original = yaml.safe_load(areal_config.read_text(encoding="utf-8"))
    written = yaml.safe_load(plan.yaml_path.read_text(encoding="utf-8"))
    from omegaconf import OmegaConf

    assert OmegaConf.to_container(
        OmegaConf.create(written), resolve=True
    ) == OmegaConf.to_container(OmegaConf.create(original), resolve=True)

    exit_code = launch.main(
        [
            "--areal-config",
            str(areal_config),
            "--mode",
            "off",
            "--injection",
            "native",
            "--work-dir",
            str(tmp_path / "cli-off"),
            "--python",
            "/opt/python",
            "--script",
            "examples/math/gsm8k_rl.py",
        ],
        run=lambda command, env: 0,
    )
    assert exit_code == 0


def test_off_strips_inherited_integration_environment(
    areal_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    integration_vars = (
        *EXPORTED_ENVIRON,
        "RLK_AREAL_CONFIG",
        "RL_KERNEL_AREAL_MODE",
        "RL_KERNEL_AREAL_STRICT_AT_START",
    )
    for name in integration_vars:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("AREAL_USER_FLAG", "keep")

    def run(command, environment):
        assert not set(integration_vars).intersection(environment)
        assert environment["AREAL_USER_FLAG"] == "keep"
        return 0

    assert _run_launch(tmp_path, areal_config, mode="off", readback=None, run=run) == 0
    assert os.environ["RL_KERNEL_VLLM_INTEGRATION"] == "1"


def test_off_auto_removes_a_preconfigured_rl_kernel_backend(
    areal_config: Path, tmp_path: Path
) -> None:
    document = yaml.safe_load(areal_config.read_text(encoding="utf-8"))
    document["actor"]["megatron"] = {"numerics_backend": "rl_kernel"}
    areal_config.write_text(yaml.safe_dump(document), encoding="utf-8")

    plan = _prepare(areal_config, tmp_path, mode="off")
    result = yaml.safe_load(plan.yaml_path.read_text())
    assert "numerics_backend" not in result["actor"]["megatron"]


def test_strict_native_requires_a_megatron_actor(tmp_path: Path) -> None:
    config = _with_topologies(tmp_path, training="fsdp:d1p1t1", rollout="vllm:d1p1t1")

    with pytest.raises(SystemExit, match="requires a Megatron actor backend"):
        _prepare(config, tmp_path, injection="native")
    assert not (tmp_path / "work" / launch.CONFIG_YAML_NAME).exists()


def test_real_vocab_size_cli_and_canonical_vocab_flow_to_channels(
    areal_config: Path, tmp_path: Path
) -> None:
    work_dir = tmp_path / "work"
    seen_env: dict[str, str] = {}

    def run(command: Sequence[str], environment: Mapping[str, str]) -> int:
        seen_env.update(environment)
        return 0

    exit_code = launch.main(
        [
            "--areal-config",
            str(areal_config),
            "--mode",
            "strict",
            "--injection",
            "native",
            "--canonical-vocab-size",
            "151936",
            "--real-vocab-size",
            "151643",
            "--work-dir",
            str(work_dir),
            "--python",
            "/opt/python",
            "--script",
            "examples/math/gsm8k_rl.py",
        ],
        run=run,
    )

    assert exit_code == 0
    payload = json.loads((work_dir / launch.CONFIG_FILE_NAME).read_text(encoding="utf-8"))
    assert payload[REAL_VOCAB_FIELD] == 151643
    assert payload[CANONICAL_VOCAB_FIELD] == 151936
    assert seen_env[REAL_VOCAB_ENV] == "151643"
    assert seen_env[PADDED_VOCAB_ENV] == "151936"
    written = yaml.safe_load((work_dir / launch.CONFIG_YAML_NAME).read_text(encoding="utf-8"))
    assert written["actor"]["megatron"]["numerics_options"][REAL_VOCAB_FIELD] == 151643
    rollout_env = written["rollout"]["scheduling_spec"][0]["env_vars"]
    assert rollout_env[REAL_VOCAB_ENV] == "151643"
    assert rollout_env[PADDED_VOCAB_ENV] == "151936"


@pytest.mark.parametrize("real", [151643, 151936])
def test_local_config_json_resolves_real_vocab_size_in_strict_mode(
    tmp_path: Path, real: int
) -> None:
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"vocab_size": real}), encoding="utf-8")
    cfg = tmp_path / "local-model.yaml"
    cfg.write_text(
        f"model_dir: {model_dir}\n" + AREAL_CONFIG.replace("Qwen/Qwen3-8B", "${model_dir}"),
        encoding="utf-8",
    )

    plan = _prepare(cfg, tmp_path, mode="strict", real_vocab_size=None)

    assert plan.real_vocab_size == real
    payload = json.loads(plan.config_path.read_text(encoding="utf-8"))
    assert payload[REAL_VOCAB_FIELD] == real
    assert plan.environment[REAL_VOCAB_ENV] == str(real)
    assert plan.environment[PADDED_VOCAB_ENV] == "151936"
    assert f"real vocab={real}" in plan.describe()


def test_local_config_json_real_vocab_without_canonical_vocab_is_refused(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"vocab_size": 151643}), encoding="utf-8")
    cfg = tmp_path / "local-model.yaml"
    cfg.write_text(AREAL_CONFIG.replace("Qwen/Qwen3-8B", str(model_dir)), encoding="utf-8")

    with pytest.raises(SystemExit, match="--real-vocab-size and --canonical-vocab-size"):
        _prepare(cfg, tmp_path, mode="strict", real_vocab_size=None, canonical_vocab_size=None)


@pytest.mark.parametrize(
    "vocab_args",
    [(), ("--canonical-vocab-size", str(CANONICAL_VOCAB)), ("--real-vocab-size", str(REAL_VOCAB))],
)
def test_strict_dry_run_requires_the_vocab_pair(
    areal_config: Path, tmp_path: Path, vocab_args: tuple[str, ...]
) -> None:
    work_dir = tmp_path / "work"
    with pytest.raises(SystemExit, match="--real-vocab-size and --canonical-vocab-size"):
        launch.main(
            [
                "--areal-config",
                str(areal_config),
                "--mode",
                "strict",
                "--work-dir",
                str(work_dir),
                "--script",
                "train.py",
                "--dry-run",
                *vocab_args,
            ]
        )
    assert not work_dir.exists()


def test_inherited_padded_vocab_size_must_match_canonical(
    areal_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CANONICAL_VOCAB_ENV, str(CANONICAL_VOCAB))
    monkeypatch.setenv(REAL_VOCAB_ENV, str(REAL_VOCAB))
    monkeypatch.setenv(PADDED_VOCAB_ENV, str(CANONICAL_VOCAB + 2))
    with pytest.raises(SystemExit, match=f"{PADDED_VOCAB_ENV}=.*disagree"):
        _prepare(areal_config, tmp_path, canonical_vocab_size=None, real_vocab_size=None)
    assert not (tmp_path / "work").exists()

    monkeypatch.setenv(PADDED_VOCAB_ENV, str(CANONICAL_VOCAB))
    plan = _prepare(areal_config, tmp_path, canonical_vocab_size=None, real_vocab_size=None)
    assert plan.canonical_vocab_size == CANONICAL_VOCAB
    assert plan.real_vocab_size == REAL_VOCAB


def test_real_vocab_size_conflicts_are_refused(
    areal_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(REAL_VOCAB_ENV, "151643")
    with pytest.raises(SystemExit, match="disagree"):
        _prepare(
            areal_config,
            tmp_path,
            mode="strict",
            canonical_vocab_size=151936,
            real_vocab_size=32000,
        )

    monkeypatch.delenv(REAL_VOCAB_ENV, raising=False)
    for bad_real, bad_padded, match in (
        (0, 151936, "must be a positive integer"),
        (-1, 151936, "must be a positive integer"),
        (151938, 151936, "positive and at most the even"),
        (151643, 151937, "positive and at most the even"),
    ):
        with pytest.raises(SystemExit, match=match):
            _prepare(
                areal_config,
                tmp_path,
                mode="strict",
                canonical_vocab_size=bad_padded,
                real_vocab_size=bad_real,
            )

    with pytest.raises(SystemExit, match="installs no strict kernel"):
        _prepare(
            areal_config,
            tmp_path,
            mode="observe",
            readback_dir=str(tmp_path / "readbacks"),
            real_vocab_size=151643,
        )


@pytest.mark.parametrize("strategy", ["cmd", "auto", "native"])
def test_actual_two_step_config_strict_without_reference(tmp_path, strategy):
    fixture = Path(__file__).with_name("gsm8k-2step-native-smoke.yaml")
    plan = _prepare(fixture, tmp_path, injection=strategy, mode="strict")
    assert "actor" in plan.rewritten_roles
    assert "ref" not in plan.rewritten_roles
    assert plan.canonical_tp == 1


@pytest.mark.parametrize("strategy", ["cmd", "auto", "env", "native"])
def test_off_cleans_scheduling_environments(tmp_path, strategy):
    document = yaml.safe_load(AREAL_CONFIG)
    document["actor"]["scheduling_spec"][0]["env_vars"] = {
        "RL_KERNEL_TEST": "stale",
        "VIME_RL_KERNEL_TEST": "stale",
        "RLK_AREAL_CONFIG": "stale",
        "USER_VALUE": "keep",
    }
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document))
    plan = _prepare(path, tmp_path, mode="off", injection=strategy)
    rewritten = yaml.safe_load(plan.yaml_path.read_text())
    for role in ("actor", "ref", "rollout"):
        env = rewritten[role]["scheduling_spec"][0]["env_vars"]
        assert env == {"USER_VALUE": "keep"}


def test_observe_clears_stale_rollout_strict_values(tmp_path):
    document = yaml.safe_load(AREAL_CONFIG)
    document["actor"]["scheduling_spec"][0]["env_vars"] = {
        "RL_KERNEL_STRICT_CANONICAL_TP": "8",
        "VIME_RL_KERNEL_STALE": "1",
        "USER": "keep",
    }
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document))
    plan = _prepare(
        path, tmp_path, mode="observe", injection="native", readback_dir=str(tmp_path / "reads")
    )
    env = yaml.safe_load(plan.yaml_path.read_text())["rollout"]["scheduling_spec"][0]["env_vars"]
    assert "RL_KERNEL_STRICT_CANONICAL_TP" not in env
    assert "VIME_RL_KERNEL_STALE" not in env
    assert env["USER"] == "keep"


def test_native_strict_variant_and_cli_overrides(tmp_path, areal_config):
    model = tmp_path / "model with spaces"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"vocab_size": REAL_VOCAB}))
    original = areal_config.read_bytes()
    overrides = [f"actor.path={json.dumps(str(model))}", "+total_train_steps=2"]
    work = tmp_path / "generated"
    readbacks = tmp_path / "readbacks"
    verify_json = tmp_path / "verify.json"

    def run(command, environment):
        assert command == [
            "/opt/python",
            "train.py",
            "--config",
            str(work / launch.CONFIG_YAML_NAME),
            *overrides,
        ]
        assert environment["RL_KERNEL_ATTENTION_CASE"] == "P/P"
        assert environment["RL_KERNEL_FFN_CASE"] == environment["RL_KERNEL_LOGP_CASE"] == "R/R"
        assert environment[REAL_VOCAB_ENV] == str(REAL_VOCAB)
        _write_readbacks(readbacks, modules=("ffn", "logp"))
        return 0

    assert (
        launch.main(
            [
                "--areal-config",
                str(areal_config),
                "--mode",
                "strict",
                "--variant",
                "strict-no-attention",
                "--injection",
                "native",
                "--script",
                "train.py",
                "--python",
                "/opt/python",
                "--canonical-vocab-size",
                str(CANONICAL_VOCAB),
                "--readback-dir",
                str(readbacks),
                "--work-dir",
                str(work),
                "--verify-output",
                str(verify_json),
                "--areal-override",
                overrides[0],
                "--areal-override",
                overrides[1],
            ],
            run=run,
        )
        == 0
    )
    rewritten = yaml.safe_load((work / launch.CONFIG_YAML_NAME).read_text())
    worker_config = rewritten["actor"]["megatron"]["numerics_options"]
    assert ArealConfig.from_mapping(worker_config).plan.cases["attention"].case_id == "P/P"
    assert areal_config.read_bytes() == original
    assert json.loads(verify_json.read_text())["ok"] is True


def test_strict_launch_rejects_missing_sibling_workers(areal_config, tmp_path, capsys):
    def run(_command, environment):
        _write_readbacks(Path(environment["RL_KERNEL_READBACK_DIR"]), workers=3)
        return 0

    assert (
        _run_launch(tmp_path, areal_config, mode="strict", readback=tmp_path / "readbacks", run=run)
        == 1
    )
    assert "training: expected 4 worker readbacks, found 3" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("override", "training"),
    [
        ((), 4),
        (("ref.scheduling_strategy={type: colocation, target: actor}",), 8),
        (("ref.scheduling_strategy.fork=true",), 8),
        (("ref.scheduling_strategy.type=separation",), 8),
        (("ref.scheduling_strategy.type=separation", "actor.kl_ctl=0"), 4),
    ],
)
def test_observe_counts_resolved_local_processes(areal_config, tmp_path, override, training):
    plan = launch.prepare(
        areal_config=areal_config,
        mode="observe",
        readback_dir=str(tmp_path / "readbacks"),
        script="examples/math/gsm8k_rl.py",
        areal_overrides=(*override, "rollout.backend=vllm:d2p2t3"),
    )
    assert plan.expected_worker_counts == {"training": training, "rollout": 12}


@pytest.mark.parametrize(
    ("configured_real", "padded", "message"),
    [
        (130, 130, "multiple of 64"),
        (192, 192, "real vocabulary 192 does not match model vocab_size 130"),
    ],
)
def test_local_tied_qwen_vocab_is_checked_before_launch(tmp_path, configured_real, padded, message):
    model = tmp_path / "local-model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "vocab_size": 130, "tie_word_embeddings": True})
    )
    config = tmp_path / "local-model.yaml"
    config.write_text(AREAL_CONFIG.replace("Qwen/Qwen3-8B", str(model)))
    with pytest.raises(SystemExit, match=message):
        launch.prepare(
            areal_config=config,
            mode="strict",
            real_vocab_size=configured_real,
            canonical_vocab_size=padded,
            work_dir=tmp_path / "work",
        )
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("strategy", ["cmd", "env", "native"])
@pytest.mark.parametrize("role", ["actor", "ref", "rollout"])
def test_resolved_env_validation_for_all_roles(tmp_path, strategy, role):
    document = yaml.safe_load(AREAL_CONFIG)
    document["bad"] = []
    document[role]["scheduling_spec"] = [{"env_vars": "${bad}"}]
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match=rf"{role}.*env_vars"):
        launch.prepare(
            areal_config=path,
            mode="observe",
            readback_dir=str(tmp_path / "rb"),
            work_dir=tmp_path / "work",
            injection=strategy,
            script="train.py",
        )


@pytest.mark.parametrize("strategy", ["cmd", "env", "native"])
def test_off_resolves_and_scrubs_sections_and_child_environment(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("BACKEND_NAME", "rl_kernel")
    monkeypatch.setenv("RL_KERNEL_MEGATRON_STRICT_MOE", "1")
    monkeypatch.setenv("RL_KERNEL_VLLM_STRICT_MOE", "1")
    document = yaml.safe_load(AREAL_CONFIG)
    document["actor"]["megatron"] = {
        "numerics_backend": "${oc.env:BACKEND_NAME}",
        "numerics_options": {"rl_kernel_areal_mode": "strict", "other": 3},
    }
    document["actor"]["scheduling_spec"][0]["env_vars"] = {
        "RL_KERNEL_MEGATRON_STRICT_MOE": "1",
        "KEEP": "yes",
    }
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document))
    captured = {}

    def run(command, env):
        captured.update(env)
        return 0

    assert (
        launch.main(
            [
                "--areal-config",
                str(path),
                "--mode",
                "off",
                "--injection",
                strategy,
                "--script",
                "train.py",
                "--work-dir",
                str(tmp_path / "work"),
            ],
            run=run,
        )
        == 0
    )
    result = yaml.safe_load((tmp_path / "work" / launch.CONFIG_YAML_NAME).read_text())
    for role in ("actor", "ref", "rollout"):
        assert result[role]["scheduling_spec"][0]["env_vars"] == {"KEEP": "yes"}
    assert result["actor"]["megatron"] == {"numerics_options": {"other": 3}}
    assert "RL_KERNEL_MEGATRON_STRICT_MOE" not in captured
    assert "RL_KERNEL_VLLM_STRICT_MOE" not in captured


@pytest.mark.parametrize("strategy", ["cmd", "env", "native"])
@pytest.mark.parametrize("use_environment", [False, True])
def test_strict_topology_resolves_environment_and_whole_sections(
    tmp_path, monkeypatch, strategy, use_environment
):
    monkeypatch.setenv("ACTOR_BACKEND", "megatron:d4p1t2c1")
    monkeypatch.setenv("ROLLOUT_BACKEND", "vllm:d4p1t2")
    document = yaml.safe_load(AREAL_CONFIG)
    document["actor"]["backend"] = "${oc.env:ACTOR_BACKEND}"
    document["rollout"]["backend"] = "${oc.env:ROLLOUT_BACKEND}"
    if use_environment:
        monkeypatch.setenv("ACTOR_SECTION", json.dumps(document["actor"]))
        monkeypatch.setenv("REF_SECTION", json.dumps(document["ref"]))
        document["actor"] = "${oc.create:${oc.env:ACTOR_SECTION}}"
        document["ref"] = "${oc.create:${oc.env:REF_SECTION}}"
    else:
        document["roles"] = {"training": document["actor"], "reference": document["ref"]}
        document["actor"] = "${roles.training}"
        document["ref"] = "${roles.reference}"
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document))
    plan = launch.prepare(
        areal_config=path,
        mode="strict",
        work_dir=tmp_path / "work",
        injection=strategy,
        script="train.py",
        canonical_vocab_size=64,
        real_vocab_size=60,
    )
    result = yaml.safe_load(plan.yaml_path.read_text())
    assert plan.canonical_tp == 2
    assert result["actor"]["backend"] == "megatron:d4p1t2c1"


def test_launch_preserves_unrelated_environment_interpolations(tmp_path, monkeypatch):
    monkeypatch.setenv("UNRELATED_TEST_SECRET", "secret-value")
    document = yaml.safe_load(AREAL_CONFIG)
    document["unrelated"] = "${oc.env:UNRELATED_TEST_SECRET}"
    monkeypatch.delenv("UNRELATED_MISSING", raising=False)
    document["unrelated_missing"] = "${oc.env:UNRELATED_MISSING}"
    document["ref"]["megatron"] = "${actor.megatron}"
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document))
    plan = launch.prepare(
        areal_config=path,
        mode="strict",
        work_dir=tmp_path / "work",
        injection="native",
        script="train.py",
        canonical_vocab_size=64,
        real_vocab_size=60,
    )
    raw = plan.yaml_path.read_text()
    result = yaml.safe_load(raw)
    assert result["unrelated"] == "${oc.env:UNRELATED_TEST_SECRET}"
    assert result["unrelated_missing"] == "${oc.env:UNRELATED_MISSING}"
    assert "secret-value" not in raw
    assert result["actor"]["megatron"]["numerics_backend"] == "rl_kernel"


@pytest.mark.parametrize("strategy", ["cmd", "env", "native"])
@pytest.mark.parametrize("role", ["actor", "ref"])
@pytest.mark.parametrize("has_backend", [False, True])
def test_planning_override_restores_backend_on_aliased_role(
    areal_config, tmp_path, strategy, role, has_backend
):
    """A role alias is a YAML template, and its add/replace override targets the emitted role."""
    document = yaml.safe_load(AREAL_CONFIG)
    alias = f"backend_{role}"
    section = document[role]
    section["scheduling_spec"] = document["actor"]["scheduling_spec"]
    stock_backend = "megatron:d2p1t1"
    if has_backend:
        section["backend"] = stock_backend
    else:
        section.pop("backend", None)
    document[alias] = section
    document[role] = f"${{{alias}}}"
    areal_config.write_text(yaml.safe_dump(document))
    override = f"{'' if has_backend else '+'}{role}.backend=megatron:d4p1t1"

    plan = _prepare(areal_config, tmp_path, injection=strategy, areal_overrides=[override])

    assert plan.command[-1] == override
    result = yaml.safe_load(plan.yaml_path.read_text())
    assert alias not in result
    if has_backend:
        assert result[role]["backend"] == stock_backend
    else:
        assert "backend" not in result[role]
    if strategy == "native":
        assert result[role]["megatron"]["numerics_backend"] == "rl_kernel"
    elif strategy == "cmd":
        assert injection.WORKER_ENTRY_MODULE in result[role]["scheduling_spec"][0]["cmd"]
    else:
        env = result["actor"]["scheduling_spec"][0]["env_vars"]
        assert env["RLK_AREAL_CONFIG"] == str(plan.config_path)


@pytest.mark.parametrize("strategy", ["cmd", "env", "native"])
@pytest.mark.parametrize("mode", ["strict", "off"])
@pytest.mark.parametrize("kl_ctl", [None, 0])
def test_worker_only_paths_remain_lazy(areal_config, tmp_path, monkeypatch, strategy, mode, kl_ctl):
    monkeypatch.setenv("SCHEDULER", "local")
    monkeypatch.delenv("RLK_TEST_UNUSED", raising=False)
    document = yaml.safe_load(AREAL_CONFIG)
    worker_path = "${oc.env:RLK_TEST_UNUSED}"
    document["scheduler"]["type"] = "${oc.env:SCHEDULER}"
    document["actor"].update(path=worker_path, worker_only=worker_path)
    document["actor"]["kl_ctl"] = kl_ctl
    document["ref"].update(path=worker_path, backend=worker_path)
    document["unrelated"] = worker_path
    areal_config.write_text(yaml.safe_dump(document))
    vocab = {"real_vocab_size": 60, "canonical_vocab_size": 64} if mode == "strict" else {}

    plan = _prepare(areal_config, tmp_path, mode=mode, injection=strategy, **vocab)
    result = yaml.safe_load(plan.yaml_path.read_text())
    assert result["actor"]["path"] == result["actor"]["worker_only"] == worker_path
    assert result["ref"]["path"] == result["ref"]["backend"] == result["unrelated"] == worker_path
    assert "ref" not in plan.rewritten_roles


def test_local_vocab_inspection_reports_unavailable_worker_path(
    areal_config, tmp_path, monkeypatch
):
    monkeypatch.delenv("RLK_TEST_UNUSED", raising=False)
    document = yaml.safe_load(AREAL_CONFIG)
    document["actor"]["path"] = "${oc.env:RLK_TEST_UNUSED}"
    areal_config.write_text(yaml.safe_dump(document))

    with pytest.raises(SystemExit, match=r"actor\.path:.*RLK_TEST_UNUSED"):
        _prepare(areal_config, tmp_path, real_vocab_size=None)


@pytest.mark.parametrize("strategy", ["cmd", "env", "native"])
@pytest.mark.parametrize("disabled", [False, True])
def test_target_alias_overrides_feed_planning_and_runtime(
    areal_config, tmp_path, strategy, disabled
):
    document = yaml.safe_load(AREAL_CONFIG)
    actor = document.pop("actor")
    actor.pop("kl_ctl")
    ref = document.pop("ref")
    ref["backend"] = "megatron:d1p1t2"
    ref.pop("scheduling_strategy")
    document["backend_actor"] = actor
    document["tokenizer_path"] = "${backend_actor.path}"
    document["actor_alias"] = "${backend_actor}"
    document["actor"] = "${actor_alias}"
    document["backend_ref"] = ref
    document["ref"] = "${backend_ref}"
    areal_config.write_text(yaml.safe_dump(document))
    overrides = [
        "+backend_actor.kl_ctl=0",
        "backend_ref.backend=megatron:d2p1t1",
    ]
    if not disabled:
        overrides.append("++backend_actor.kl_ctl=0.1")

    plan = _prepare(
        areal_config,
        tmp_path,
        injection=strategy,
        areal_overrides=overrides,
        readback_dir=str(tmp_path / "readback"),
    )

    assert plan.expected_worker_counts["training"] == (4 if disabled else 6)
    expected_overrides = ["+actor.kl_ctl=0", "ref.backend=megatron:d2p1t1"]
    if not disabled:
        expected_overrides.append("actor.kl_ctl=0.1")
    assert plan.command[-len(expected_overrides) :] == expected_overrides
    emitted = yaml.safe_load(plan.yaml_path.read_text())
    assert not {"backend_actor", "backend_ref", "actor_alias"} & emitted.keys()
    assert emitted["tokenizer_path"] == actor["path"]
    assert "kl_ctl" not in emitted["actor"]
    if strategy == "native":
        assert emitted["actor"]["megatron"]["numerics_backend"] == "rl_kernel"
    elif strategy == "cmd":
        assert injection.WORKER_ENTRY_MODULE in emitted["actor"]["scheduling_spec"][0]["cmd"]
    else:
        assert emitted["actor"]["scheduling_spec"][0]["env_vars"]["RLK_AREAL_CONFIG"] == str(
            plan.config_path
        )

    assert emitted["ref"]["backend"] == "megatron:d1p1t2"
    if disabled:
        assert "ref" not in plan.rewritten_roles


def test_role_and_target_overrides_keep_cli_order(areal_config, tmp_path):
    document = yaml.safe_load(AREAL_CONFIG)
    document["ref"].pop("scheduling_strategy")
    document["backend_actor"] = document["actor"]
    document["actor"] = "${backend_actor}"
    areal_config.write_text(yaml.safe_dump(document))
    overrides = ["actor.backend=megatron:d2p1t1", "backend_actor.backend=megatron:d3p1t1"]

    plan = _prepare(
        areal_config,
        tmp_path,
        areal_overrides=overrides,
        readback_dir=str(tmp_path / "readback"),
    )

    assert plan.expected_worker_counts["training"] == 6
    assert plan.command[-2:] == [overrides[0], "actor.backend=megatron:d3p1t1"]
    emitted = yaml.safe_load(plan.yaml_path.read_text())
    assert emitted["actor"]["backend"] == document["backend_actor"]["backend"]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("+actor.kl_ctl=0.2", r"actor\.kl_ctl already exists"),
        ("total_train_steps=2", "total_train_steps is missing"),
    ],
)
def test_launch_rejects_invalid_override_operators(areal_config, tmp_path, override, message):
    with pytest.raises(ValueError, match=message):
        _prepare(areal_config, tmp_path, areal_overrides=[override])


def test_launch_forwards_upsert_for_present_and_missing_fields(areal_config, tmp_path):
    overrides = ["++actor.kl_ctl=0", "++total_train_steps=2"]
    plan = _prepare(areal_config, tmp_path, areal_overrides=overrides, injection="native")
    assert plan.command[-2:] == overrides
    generated = yaml.safe_load(plan.yaml_path.read_text())
    assert generated["actor"]["kl_ctl"] == 0.1
    assert "total_train_steps" not in generated
    assert "ref" not in plan.rewritten_roles


def test_launch_counts_and_injects_reference_with_default_kl_ctl(areal_config, tmp_path):
    document = yaml.safe_load(AREAL_CONFIG)
    document["actor"].pop("kl_ctl")
    document["actor"]["backend"] = "megatron:d1p1t1"
    document["ref"]["backend"] = "megatron:d2p1t1"
    document["ref"].pop("scheduling_strategy")
    areal_config.write_text(yaml.safe_dump(document))

    plan = _prepare(
        areal_config, tmp_path, injection="native", readback_dir=str(tmp_path / "readbacks")
    )

    assert plan.expected_worker_counts["training"] == 3
    assert "ref" in plan.rewritten_roles
    emitted = yaml.safe_load(plan.yaml_path.read_text())
    assert "kl_ctl" not in emitted["actor"]
    assert emitted["ref"]["megatron"]["numerics_backend"] == "rl_kernel"


@pytest.mark.parametrize(("raw", "training"), [("1e-2", 3), ("1E-2", 3), ("1e2", 3), ("0", 1)])
def test_kl_ctl_overrides_drive_reference_worker_planning(areal_config, tmp_path, raw, training):
    document = yaml.safe_load(AREAL_CONFIG)
    document["actor"]["backend"] = "megatron:d1p1t1"
    document["ref"]["backend"] = "megatron:d2p1t1"
    document["ref"].pop("scheduling_strategy")
    areal_config.write_text(yaml.safe_dump(document))
    override = f"++actor.kl_ctl={raw}"

    plan = _prepare(
        areal_config,
        tmp_path,
        injection="native",
        readback_dir=str(tmp_path / "readbacks"),
        areal_overrides=[override],
    )

    assert plan.expected_worker_counts["training"] == training
    assert ("ref" in plan.rewritten_roles) == (training > 1)
    assert plan.command[-1] == override


@pytest.fixture
def aliased_output(areal_config, tmp_path, monkeypatch, request):
    monkeypatch.chdir(areal_config.parent)
    alias = tmp_path / "alias.yaml"
    if request.param == "same":
        return areal_config
    if request.param == "relative":
        return Path(areal_config.name)
    if request.param == "symlink":
        alias.symlink_to(areal_config)
    else:
        alias.hardlink_to(areal_config)
    return alias


@pytest.mark.parametrize(
    "aliased_output", ["same", "relative", "symlink", "hardlink"], indirect=True
)
def test_prepare_rejects_output_alias_before_writing(areal_config, aliased_output):
    contents = areal_config.read_bytes()
    paths = set(areal_config.parent.iterdir())
    with pytest.raises(SystemExit, match=r"--output .* must differ from --areal-config"):
        launch.prepare(
            areal_config=areal_config,
            output=aliased_output,
            mode="off",
            injection="env",
            script="train.py",
        )
    assert areal_config.read_bytes() == contents
    assert set(areal_config.parent.iterdir()) == paths


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    "aliased_output", ["same", "relative", "symlink", "hardlink"], indirect=True
)
def test_cli_rejects_output_alias_before_writing(areal_config, aliased_output, dry_run):
    contents = areal_config.read_bytes()
    paths = set(areal_config.parent.iterdir())
    args = [
        "--areal-config",
        str(areal_config),
        "--output",
        str(aliased_output),
        "--mode",
        "off",
        "--injection",
        "env",
        "--script",
        "train.py",
    ]

    def run(*args):
        pytest.fail("an aliased output must never launch AReaL")

    with pytest.raises(SystemExit, match=r"--output .* must differ from --areal-config"):
        launch.main([*args, *(["--dry-run"] if dry_run else [])], run=run)
    assert areal_config.read_bytes() == contents
    assert set(areal_config.parent.iterdir()) == paths


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("alias", ["same", "relative", "symlink", "hardlink"])
@pytest.mark.parametrize(
    ("filename", "label"),
    [
        ("run.yaml.rlk-areal-config.json", "runtime JSON"),
        ("rlk-areal-config.json", "runtime JSON"),
        ("sitecustomize.py", "sitecustomize"),
        ("run.yaml.rlk-areal-config.lock", "runtime lock"),
    ],
)
def test_cli_rejects_derived_output_alias_before_writing(
    tmp_path, monkeypatch, filename, label, alias, dry_run
):
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / filename
    document = yaml.safe_load(AREAL_CONFIG)
    if filename == launch.CONFIG_FILE_NAME:
        document["rl_kernel_areal_provenance"] = {
            "provenance_by_output": {launch.CONFIG_YAML_NAME: {}}
        }
    contents = json.dumps(document).encode()
    destination.write_bytes(contents)
    source = destination
    if alias == "relative":
        source = Path(filename)
    elif alias == "symlink":
        source = tmp_path / "input.yaml"
        source.symlink_to(destination)
    elif alias == "hardlink":
        source = tmp_path / "input.yaml"
        source.hardlink_to(destination)

    args = [
        "--areal-config",
        str(source),
        "--mode",
        "off",
        "--injection",
        "env",
        "--script",
        "train.py",
    ]
    if filename == launch.CONFIG_FILE_NAME:
        args += ["--work-dir", str(tmp_path)]
    else:
        args += ["--output", "run.yaml"]
    if dry_run:
        args.append("--dry-run")

    def run(*args):
        pytest.fail("an aliased destination must never launch AReaL")

    paths = {path: path.lstat().st_ino for path in tmp_path.iterdir()}
    with pytest.raises(SystemExit, match=rf"{label} .* must differ from --areal-config"):
        launch.main(args, run=run)
    assert source.read_bytes() == destination.read_bytes() == contents
    assert {path: path.lstat().st_ino for path in tmp_path.iterdir()} == paths


@pytest.fixture
def symlinked_areal_config(areal_config, tmp_path):
    link = tmp_path / "links" / "input.yaml"
    link.parent.mkdir()
    link.symlink_to(areal_config)
    return link


@pytest.mark.parametrize("entrypoint", ["prepare", "launch", "dry-run"])
@pytest.mark.parametrize("sidecar_directory", ["link", "target"])
@pytest.mark.parametrize("option", ["--output", "--verify-output"])
def test_symlink_input_protects_shared_sidecars(
    tmp_path, symlinked_areal_config, entrypoint, sidecar_directory, option
):
    source = symlinked_areal_config
    directory = source.parent if sidecar_directory == "link" else source.resolve().parent
    sidecar = directory / launch.CONFIG_FILE_NAME
    sidecar.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "new" / "run.yaml"
    options = {"output": output}
    options[option[2:].replace("-", "_")] = sidecar

    with pytest.raises(SystemExit, match=rf"{option} .* must differ from --areal-config"):
        if entrypoint == "prepare":
            launch.prepare(areal_config=source, mode="off", script="train.py", **options)
        else:
            args = ["--areal-config", str(source), "--mode", "off", "--script", "train.py"]
            for label, path in options.items():
                args.extend([f"--{label.replace('_', '-')}", str(path)])
            if entrypoint == "dry-run":
                args.append("--dry-run")
            launch.main(args, run=lambda *_: pytest.fail("the trainer must not start"))

    assert sidecar.read_text(encoding="utf-8") == "{}\n"
    assert not output.parent.exists()


@pytest.mark.parametrize(
    ("filename", "label"),
    [
        ("run.yaml.rlk-areal-config.json", "runtime JSON"),
        ("run.yaml.rlk-areal-config.lock", "runtime lock"),
        ("sitecustomize.py", "sitecustomize"),
    ],
)
def test_symlink_input_protects_shared_sidecar_from_generated_artifacts(
    tmp_path, symlinked_areal_config, filename, label
):
    source = symlinked_areal_config
    sidecar = source.parent / launch.CONFIG_FILE_NAME
    sidecar.write_text("{}\n", encoding="utf-8")
    generated = tmp_path / "generated"
    generated.mkdir()
    (generated / filename).hardlink_to(sidecar)
    output = generated / "run.yaml"
    with pytest.raises(SystemExit, match=rf"{label} .* must differ from --areal-config"):
        launch.prepare(
            areal_config=source, mode="off", output=output, injection="env", script="train.py"
        )
    assert sidecar.read_text(encoding="utf-8") == "{}\n"
    assert set(generated.iterdir()) == {generated / filename}


@pytest.mark.parametrize("entry", ["prepare", "launch", "dry-run"])
def test_env_output_cannot_replace_the_bootstrap(tmp_path, areal_config, entry):
    output = tmp_path / "new" / "sitecustomize.py"
    with pytest.raises(SystemExit, match=r"sitecustomize .* must differ from --output"):
        if entry == "prepare":
            launch.prepare(areal_config=areal_config, output=output, mode="off", injection="env")
        else:
            args = [
                "--areal-config",
                str(areal_config),
                "--output",
                str(output),
                "--mode",
                "off",
                "--injection",
                "env",
                "--script",
                "train.py",
            ]
            if entry == "dry-run":
                args.append("--dry-run")
            launch.main(args, run=lambda *_: pytest.fail("the trainer must not start"))
    assert not output.parent.exists()


@pytest.mark.parametrize("input_file", [False, True], ids=["regular-file", "input-yaml"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_readback_file_is_refused_before_generated_directory(
    tmp_path, areal_config, input_file, dry_run
):
    readbacks = areal_config if input_file else tmp_path / "reads"
    if not input_file:
        readbacks.write_text("previous contents", encoding="utf-8")
    before = readbacks.read_bytes()
    args = [
        "--areal-config",
        str(areal_config),
        "--readback-dir",
        str(readbacks),
        "--mode",
        "observe",
        "--script",
        "train.py",
    ]
    if dry_run:
        args.append("--dry-run")
    message = "must differ from --areal-config" if input_file else "must be a directory"
    with pytest.raises(SystemExit, match=rf"--readback-dir .* {message}"):
        launch.main(args, run=lambda *_: pytest.fail("the trainer must not start"))
    assert readbacks.read_bytes() == before
    assert not (tmp_path / f"{readbacks.name}-generated").exists()


@pytest.mark.parametrize("option", ["work_dir", "output"])
def test_prepare_refuses_file_in_explicit_directory_path(tmp_path, areal_config, option):
    existing = tmp_path / "existing-file"
    existing.write_text("previous contents", encoding="utf-8")
    directories = set(tmp_path.rglob("*"))
    path = existing / "nested"
    if option == "output":
        path /= "out.yaml"
    with pytest.raises(
        SystemExit, match=r"--(?:work-dir|output parent) .* (?:directory|Directory)"
    ):
        launch.prepare(areal_config=areal_config, mode="off", script="train.py", **{option: path})
    assert set(tmp_path.rglob("*")) == directories


@pytest.mark.parametrize("entry", ["prepare", "launch", "dry-run"])
@pytest.mark.parametrize("alias", ["direct", "relative", "symlink", "hardlink"])
@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("input", "--areal-config"),
        ("run.yaml", "--output"),
        ("run.yaml.rlk-areal-config.json", "runtime JSON"),
        ("run.yaml.rlk-areal-config.lock", "runtime lock"),
        ("sitecustomize.py", "sitecustomize"),
    ],
)
def test_verify_output_cannot_alias_input_or_generated_artifacts(
    tmp_path, monkeypatch, areal_config, entry, alias, name, label
):
    monkeypatch.chdir(tmp_path)
    work = tmp_path / "generated"
    target = areal_config if name == "input" else work / name
    verdict = target
    if alias == "relative":
        verdict = target.relative_to(tmp_path)
    elif alias in ("symlink", "hardlink"):
        verdict = tmp_path / "verdict.json"
        if alias == "symlink":
            verdict.symlink_to(target)
        else:
            if target != areal_config:
                work.mkdir()
                target.write_text("existing artifact", encoding="utf-8")
            verdict.hardlink_to(target)
    before = {
        path: (path.lstat().st_ino, path.read_bytes() if path.is_file() else None)
        for path in tmp_path.rglob("*")
    }
    with pytest.raises(SystemExit, match=rf"--verify-output .* must differ from {label}"):
        if entry == "prepare":
            launch.prepare(
                areal_config=areal_config,
                output=work / "run.yaml",
                verify_output=verdict,
                readback_dir=str(tmp_path / "reads"),
                mode="observe",
                script="train.py",
                injection="env",
            )
        else:
            args = [
                "--areal-config",
                str(areal_config),
                "--mode",
                "observe",
                "--script",
                "train.py",
                "--injection",
                "env",
                "--output",
                str(work / "run.yaml"),
                "--verify-output",
                str(verdict),
                "--readback-dir",
                str(tmp_path / "reads"),
            ]
            if entry == "dry-run":
                args.append("--dry-run")
            launch.main(args, run=lambda *_: pytest.fail("the trainer must not start"))
    assert {
        path: (path.lstat().st_ino, path.read_bytes() if path.is_file() else None)
        for path in tmp_path.rglob("*")
    } == before


@pytest.mark.parametrize("dry_run", [False, True])
def test_readback_directory_cannot_alias_verify_output(tmp_path, areal_config, dry_run):
    readback = tmp_path / "reads"
    output = tmp_path / "verdict.json"
    output.symlink_to(readback)
    args = [
        "--areal-config",
        str(areal_config),
        "--mode",
        "observe",
        "--readback-dir",
        str(readback),
        "--verify-output",
        str(output),
        "--script",
        "train.py",
    ]
    if dry_run:
        args.append("--dry-run")
    with pytest.raises(SystemExit, match=r"--readback-dir .* must differ from --verify-output"):
        launch.main(args, run=lambda *_: pytest.fail("the trainer must not start"))
    assert not readback.exists()
    assert not (tmp_path / "reads-generated").exists()


def test_verify_output_cannot_replace_default_runtime_json(tmp_path, areal_config):
    work = tmp_path / "generated"
    with pytest.raises(SystemExit, match=r"--verify-output .* must differ from runtime JSON"):
        launch.prepare(
            areal_config=areal_config,
            work_dir=work,
            verify_output=work / launch.CONFIG_FILE_NAME,
            mode="off",
            script="train.py",
        )
    assert not work.exists()
