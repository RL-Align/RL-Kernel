# SPDX-License-Identifier: Apache-2.0
"""The adapter launcher: one config for every arm, and only the arm's groups on (CPU)."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from rl_engine.integrations.orchestrators.areal.config import ArealConfig
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    arms,
    launcher,
    matching,
    native_backend,
    run_arm,
    run_trainer,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import load_view
from rl_engine.integrations.orchestrators.areal.experiments.outcome.spec import RunSpec

pytestmark = pytest.mark.unit

VOCAB = 151936
# The parts of AReaL's Megatron GRPO example the launcher edits, interpolations included.
EXAMPLE = """
experiment_name: gsm8k-grpo
trial_name: trial0
tokenizer_path: ${actor.path}
cluster: {n_nodes: 1, n_gpus_per_node: 8, fileroot: /tmp/areal, name_resolve: {type: nfs}}
scheduler: {type: null}
gconfig: {n_samples: 4, max_new_tokens: 1024}
rollout:
  backend: "vllm:d4p1t1"
  scheduling_spec: ${actor.scheduling_spec}
actor:
  backend: "megatron:d4p1t1"
  path: Qwen/Qwen2.5-1.5B-Instruct
  mb_spec: {max_tokens_per_mb: 10240}
  megatron: {wrap_with_ddp: true}
  scheduling_spec:
    - {task_type: worker, port_count: 2, gpu: 1, cmd: python3 -m other, env_vars: {}}
ref: {backend: "${actor.backend}", path: "${actor.path}"}
vllm: {model: "${actor.path}", seed: 1, enforce_eager: true}
train_dataset: {path: openai/gsm8k, batch_size: 256}
valid_dataset: {path: openai/gsm8k, batch_size: 256}
saver: {freq_epochs: 1}
stats_logger: {fileroot: /tmp/areal, wandb: {mode: disabled}}
"""


@pytest.fixture(scope="module")
def view():
    return load_view()


@pytest.fixture
def plan(view, tmp_path):
    """``plan("B2", groups=("G1",))`` -> (LaunchPlan, RunArtefacts of its files)."""

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"vocab_size": VOCAB}))

    def make(name: str, spec_changes=None, **arm_changes):
        phase = {"B2": "pilot_b", "B0+": "full_async"}.get(name, "pilot_a")
        fields, flat = run_arm.protocol_run_values(view, name, phase, 1)
        fields.update(spec_changes or {})
        spec = RunSpec(
            run_id=name,
            arm=name,
            model=str(model),
            train_data="/d/dapo-math-17k",
            config_overrides=flat,
            **fields,
        )
        arm = replace(arms.get_arm(name), **arm_changes)
        made = launcher.get_launcher("adapter").plan(
            spec, arm, tmp_path / name, areal_root=Path("/areal"),
            base_config=yaml.safe_load(EXAMPLE),
        )  # fmt: skip
        launcher.write_plan(made)
        artefacts = matching.RunArtefacts(
            name, spec.to_dict(), made.config, {}, {**arm.to_dict(), "launcher": "adapter"}
        )
        return made, artefacts

    return make


def _differences(result) -> list[str]:
    return [d["key"] for control in result["controls"].values() for d in control["differences"]]


@pytest.mark.parametrize("groups", [("G1", "G3", "G4"), ("G3",), ("G2", "G5")])
def test_arms_differ_only_in_what_the_hook_loads(view, plan, groups):
    _, b0 = plan("B0")
    _, b1 = plan("B1")
    _, b2 = plan("B2", groups=groups)

    assert matching.compare(b0, b1, protocol=view.data)["matched"]
    assert _differences(matching.compare(b0, b2, protocol=view.data)) == ["spec.phase"]


def test_the_layout_is_the_specs_and_the_protocol_wins(view, plan):
    made, _ = plan("B0")
    config = made.config
    assert config["actor"]["backend"] == "megatron:d1p1t4"
    assert config["rollout"]["backend"] == "vllm:d1p1t4"
    assert config["cluster"]["n_nodes"] == 2 and config["scheduler"]["type"] == "ray"
    assert config["actor"]["use_decoupled_loss"] is False  # the protocol, over the default True
    assert config["saver"]["freq_steps"] == view.cadence
    assert "ref" not in config
    assert config["tokenizer_path"] == "${actor.path}"  # AReaL resolves its own references
    assert made.command[1:3] == ["-m", run_trainer.__name__]
    assert made.command[3].endswith("outcome/train_dapo.py")
    for role in ("actor", "rollout"):
        (spec,) = config[role]["scheduling_spec"]
        assert spec["cmd"].endswith("areal.infra.rpc.rpc_server")
        assert spec["env_vars"] == made.arm_env
    server = json.loads(made.arm_env[run_trainer.VLLM_SERVER_ARGS_ENV])
    compilation = json.loads(server["compilation_config"])
    assert server["optimization_level"] == 0
    assert compilation["cudagraph_capture_sizes"] == list(range(1, 129))


def test_native_arms_load_only_the_fused_rope_backend(plan):
    for name in ("B0", "B0+"):
        made, _ = plan(name)
        megatron = made.config["actor"]["megatron"]
        assert megatron["numerics_backend"] == native_backend.IMPORT_PATH
        assert "numerics_options" not in megatron
        assert made.arm_env["VLLM_PLUGINS"] == ""
        assert {k for k in made.arm_env if k.startswith("RL_KERNEL_")} == {
            run_trainer.STATS_ENV,
            run_trainer.VLLM_SERVER_ARGS_ENV,
        }
        assert made.selection is None
    made, _ = plan("B0", native_fused_kernels=False)
    assert "numerics_backend" not in made.config["actor"]["megatron"]


GEMM = {
    "RL_KERNEL_DET_GEMM_BACKEND",
    "RL_KERNEL_DET_GEMM_LT_CACHE",
    "CUBLAS_WORKSPACE_CONFIG",
    "CUBLASLT_WORKSPACE_SIZE",
}
ATTENTION = {"VLLM_ATTENTION_BACKEND", "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"}
COLLECTIVES = {"NCCL_NVLS_ENABLE"}


@pytest.mark.parametrize(
    ("groups", "engine", "vocab", "fused_native_rope"),
    [
        (("G1",), set(), False, False),
        (("G3",), ATTENTION, False, True),
        (("G1", "G3", "G4"), GEMM | ATTENTION, True, False),
        (("G2", "G5"), GEMM | COLLECTIVES, True, True),
    ],
)
def test_a_relaxed_arm_sets_only_what_its_groups_need(
    plan, monkeypatch, groups, engine, vocab, fused_native_rope
):
    monkeypatch.setenv("NCCL_NVLS_ENABLE", "1")  # the shell's own value reaches native groups
    made, _ = plan("B2", groups=groups)
    env = made.arm_env
    options = made.config["actor"]["megatron"]["numerics_options"]

    assert env["RL_KERNEL_GROUPS"] == ",".join(groups) and env["RL_KERNEL_MODE"] == "relaxed"
    assert env["VLLM_PLUGINS"] == "rl_kernel"
    assert (GEMM | ATTENTION | COLLECTIVES) & set(env) == engine
    assert ("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE" in env) is vocab
    assert made.env["NCCL_NVLS_ENABLE"] == ("0" if "G5" in groups else "1")
    config = ArealConfig.from_mapping(options)
    assert config.groups == groups and config.native_rope_fusion is fused_native_rope
    assert made.selection["preset"] is None and made.selection["validated"] is False
    assert made.selection["rl_kernel_groups"] == list(groups)


def test_strict_runs_through_the_group_plan(plan):
    made, _ = plan("B1")
    config = ArealConfig.from_mapping(made.config["actor"]["megatron"]["numerics_options"])
    assert config.variant == "strict-groups" and config.provider_strict
    assert made.arm_env["RL_KERNEL_GROUPS"] == "G1,G2,G3,G4,G5"
    assert GEMM | ATTENTION | COLLECTIVES <= set(made.arm_env)
    assert made.selection is None


def test_the_cached_gemm_is_on_and_a_run_can_turn_it_off(plan):
    name = "RL_KERNEL_DET_GEMM_LT_CACHE"
    assert plan("B1")[0].arm_env[name] == "1"
    made, _ = plan("B1", {"extra_env": {name: "0"}})
    assert made.arm_env[name] == made.env[name] == "0"
    for role in ("actor", "rollout"):
        assert made.config[role]["scheduling_spec"][0]["env_vars"][name] == "0"


def test_the_controller_does_not_leak_numerics_into_an_arm(plan, monkeypatch):
    for name in ("RL_KERNEL_GROUPS", "VIME_RL_KERNEL_STRICT", "VLLM_ATTENTION_BACKEND"):
        monkeypatch.setenv(name, "stale")
    made, _ = plan("B0")
    assert "stale" not in made.env.values()


def test_missing_preset_or_reused_readbacks_stop_the_launch(plan, tmp_path):
    with pytest.raises(arms.ArmUnavailable, match="unknown group preset"):
        plan("B2", preset="made-up")
    with pytest.raises(arms.ArmUnavailable, match="exactly one of"):
        plan("B2")
    readback = tmp_path / "B2" / "launch" / "readback"
    readback.mkdir(parents=True)
    (readback / "old.json").write_text("{}")
    with pytest.raises(arms.ArmUnavailable, match="arm B2"):
        plan("B2", groups=("G1",))


# ----------------------------------------------------------------- native backend


def _fake_rope_utils(monkeypatch, kernel):
    names = "megatron.core.models.common.embeddings".split(".")
    for depth in range(1, len(names) + 1):
        monkeypatch.setitem(
            sys.modules, ".".join(names[:depth]), types.ModuleType(".".join(names[:depth]))
        )
    rope_utils = types.ModuleType("rope_utils")
    rope_utils.fused_apply_rotary_pos_emb_thd = kernel  # type: ignore[attr-defined]
    embeddings = sys.modules["megatron.core.models.common.embeddings"]
    embeddings.rope_utils = rope_utils  # type: ignore[attr-defined]


def test_native_backend_turns_fused_rope_on_and_checks_the_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "areal.models.mcore.registry", None)
    backend = native_backend.FusedNativeBackend({})
    bridge = SimpleNamespace(config=SimpleNamespace(apply_rope_fusion=False))
    bridge.set_extra_args = lambda **extra: setattr(bridge, "config", SimpleNamespace(**extra))
    engine = SimpleNamespace(bridge=bridge, tf_config=bridge.config)

    built_from = backend.configure(engine, engine.tf_config)
    assert built_from is bridge.config is engine.tf_config
    assert built_from.apply_rope_fusion is True
    assert backend.lm_head_logprobs_fn(engine, print) is None

    def model(fused: bool):
        config = SimpleNamespace(apply_rope_fusion=fused)
        return SimpleNamespace(module=SimpleNamespace(output_layer=object(), config=config))

    _fake_rope_utils(monkeypatch, kernel=print)
    backend.on_model_built(engine, [model(True)])
    with pytest.raises(RuntimeError, match="apply_rope_fusion=False"):
        backend.on_model_built(engine, [model(True), model(False)])
    _fake_rope_utils(monkeypatch, kernel=None)
    with pytest.raises(RuntimeError, match="Transformer Engine"):
        backend.on_model_built(engine, [model(True)])
    with pytest.raises(ValueError, match="takes no options"):
        native_backend.FusedNativeBackend({"mode": "strict"})


# ---------------------------------------------------------------- trainer wrapper


@pytest.fixture
def fake_areal(monkeypatch):
    """The AReaL classes the trainer wrapper patches."""

    calls = SimpleNamespace(commits=[], bundles=[])

    class StatsLogger:
        def commit(self, epoch, step, global_step, data):
            calls.commits.append(global_step)
            return "committed"

    class VLLMConfig:
        @staticmethod
        def build_args(eager=False):
            return {"seed": 1, "enforce_eager": eager}

    class DataController:
        _WORKERS_READY_TIMEOUT = 30.0

    class RayScheduler:
        def _create_placement_group(self, role, bundles, timeout):
            calls.bundles.append((role, bundles))

    for name, attributes in {
        "areal.utils.stats_logger": {"StatsLogger": StatsLogger},
        "areal.api.cli_args": {"vLLMConfig": VLLMConfig},
        "areal.infra.data_service.controller.controller": {"DataController": DataController},
        "areal.infra.scheduler.ray": {"RayScheduler": RayScheduler},
    }.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        for depth in range(1, name.count(".") + 1):
            parent = ".".join(name.split(".")[:depth])
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
        monkeypatch.setitem(sys.modules, name, module)
    calls.vllm, calls.controller = VLLMConfig, DataController
    return calls


def test_trainer_wrapper_runs_the_script_with_its_patches(tmp_path, monkeypatch, fake_areal):
    script = tmp_path / "train.py"
    script.write_text(
        "import sys\n"
        "from areal.utils.stats_logger import StatsLogger\n"
        "from areal.infra.scheduler.ray import RayScheduler\n"
        "assert sys.argv[1:] == ['--config', 'c.yaml'] and __name__ == '__main__'\n"
        "rows = [{'loss': 0.5, 'bad': float('nan')}, {'n': 3}]\n"
        "assert StatsLogger().commit(0, 1, 7, rows) == 'committed'\n"
        "RayScheduler()._create_placement_group('actor', [{'GPU': 1}], 1.0)\n"
        "RayScheduler()._create_placement_group('rollout', [{'GPU': 1}], 1.0)\n"
    )
    stats = tmp_path / "out" / "stats.jsonl"
    monkeypatch.setattr(sys, "argv", ["run_trainer"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv(run_trainer.STATS_ENV, str(stats))
    monkeypatch.setenv(run_trainer.VLLM_SERVER_ARGS_ENV, '{"optimization_level": 0}')
    monkeypatch.setenv(run_trainer.WORKERS_READY_TIMEOUT_ENV, "600")
    monkeypatch.setenv(run_trainer.RAY_ROLE_RESOURCES_ENV, "actor=train_node")

    run_trainer.main([str(script), "--config", "c.yaml"])

    rows = [json.loads(line) for line in stats.read_text().splitlines()]
    assert [(r["global_step"], r["index"]) for r in rows] == [(7, 0), (7, 1)]
    assert rows[0]["stats"] == {"loss": 0.5, "bad": "nan"} and rows[1]["stats"] == {"n": 3}
    assert rows[0]["wall_time"] >= rows[0]["trainer_started"]
    assert fake_areal.commits == [7]
    assert fake_areal.vllm.build_args()["optimization_level"] == 0
    assert fake_areal.controller._WORKERS_READY_TIMEOUT == 600.0
    assert fake_areal.bundles == [
        ("actor", [{"GPU": 1, "train_node": 0.001}]),
        ("rollout", [{"GPU": 1}]),
    ]


def test_server_arguments_never_replace_areals_own():
    merge = run_trainer.merge_server_args
    assert merge({"seed": 1, "x": None}, {"x": 2, "seed": 1}) == {"seed": 1, "x": 2}
    with pytest.raises(RuntimeError, match="already set"):
        merge({"seed": 1}, {"seed": 2})
    with pytest.raises(RuntimeError, match="enforce_eager"):
        merge({"enforce_eager": True}, {"compilation_config": "{}"})


@pytest.mark.parametrize("raw", ["actor", "actor=", "=node"])
def test_malformed_role_resources_are_refused(raw):
    with pytest.raises(SystemExit, match="role=resource"):
        run_trainer.parse_role_resources(raw)
