# SPDX-License-Identifier: Apache-2.0
"""CPU import/registration contracts with explicit GPU dependency doubles."""

import ast
import importlib
import importlib.util
import json
import os
import sys
import types
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
import torch

from rl_engine.integrations.common.mhc_worker import P1Worker
from rl_engine.integrations.orchestrators.verl.plugin_launch import (
    PROFILES,
    launch_plan,
    load_profile,
    m2f1_arguments,
    validate_geometry,
    verify_rank_mapping,
)


@pytest.fixture
def plugin(monkeypatch):
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "amd")
    # When RLK_VERL_CHECKOUT is provided, execute the actual pinned registry
    # module without importing the GPU engine package's eager FSDP dependencies.
    root = os.environ.get("RLK_VERL_CHECKOUT")
    if root:
        spec = importlib.util.spec_from_file_location(
            "_rlk_upstream_registry", Path(root) / "verl/workers/engine/base.py"
        )
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        Registry, Base = base.EngineRegistry, base.BaseEngine
    else:

        class Base:
            pass

        class Registry:
            entries = {}

            @classmethod
            def register(cls, model_type, backend, **kwargs):
                def wrap(engine):
                    cls.entries[(model_type, backend)] = engine
                    return engine

                return wrap

            @classmethod
            def get_engine_cls(cls, model_type, backend):
                return cls.entries[(model_type, backend)]

    base = types.ModuleType("verl.workers.engine.base")
    base.EngineRegistry = Registry
    monkeypatch.setitem(sys.modules, base.__name__, base)
    native = types.ModuleType("rl_engine.integrations.orchestrators.verl.native_engine")

    @dataclass
    class Config:
        strategy: str = "rlk_megatron"
        use_remove_padding: bool = False
        use_fused_kernels: bool = False
        rlk_weight_version: int = 0

        def __post_init__(self):
            assert self.strategy == "rlk_megatron"

    native.RLKNativeMcoreEngineConfig = Config
    native.RLKNativeMegatronEngine = type("Native", (Base,), {})
    monkeypatch.setitem(sys.modules, native.__name__, native)
    name = "rl_engine.integrations.orchestrators.verl.plugin"
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    yield module, Registry
    sys.modules.pop(name, None)


def test_external_library_registration(plugin):
    module, registry = plugin
    assert registry.get_engine_cls("language_model", "rlk_dsv4_rocm") is module.DSV4ROCmEngine
    config = module.DSV4ROCmEngineConfig()
    assert config.strategy == "rlk_dsv4_rocm" and config.rlk_allow_right_padding
    with pytest.raises(ValueError):
        module.DSV4ROCmEngineConfig(rlk_weight_version=1)


def test_raw_policy_scores_preserve_native_autograd(plugin, monkeypatch):
    module, _ = plugin
    parent = module.DSV4ROCmEngine.__bases__[0]
    monkeypatch.setattr(
        parent,
        "_lm_head_logits_processor",
        lambda self, logits, *args, **kwargs: dict(raw_log_probs=logits, log_probs=logits + 10),
        raising=False,
    )
    engine = module.DSV4ROCmEngine()
    raw = torch.tensor([0.25], requires_grad=True)
    result = engine._lm_head_logits_processor(raw, None, torch.ones(1))
    assert result["log_probs"] is raw
    result["log_probs"].sum().backward()
    assert raw.grad.item() == 1
    with pytest.raises(ValueError, match="temperature"):
        engine._lm_head_logits_processor(raw, None, torch.tensor([0.5]))
    with pytest.raises(ValueError, match="transformed"):
        engine._lm_head_logits_processor(raw, None, torch.ones(1), score_centering=True)


def test_inherited_native_optimizer_version_commit_and_failure(monkeypatch):
    # Execute the shipped native method with CPU optimizer/device services.
    # The GPU-only MCore imports are intentionally not emulated here.
    path = Path(__file__).resolve().parents[3] / (
        "rl_engine/integrations/orchestrators/verl/native_engine.py"
    )
    tree = ast.parse(path.read_text())
    original = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RLKNativeMegatronEngine"
    )
    step = next(
        n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == "optimizer_step"
    )
    candidate = ast.ClassDef(
        name="Native",
        bases=[ast.Name(id="Parent", ctx=ast.Load())],
        keywords=[],
        body=[step],
        decorator_list=[],
    )

    class Parent:
        fail = False

        def optimizer_step(self):
            if self.fail:
                raise RuntimeError("failed native optimizer")
            return 0.5

    scope = dict(Parent=Parent, ExitStack=ExitStack, torch=torch)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[])),
            str(path),
            "exec",
        ),
        scope,
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    engine = scope["Native"]()
    p1 = P1Worker("verl", "training", backend="reference")
    engine._rlk_models = [types.SimpleNamespace(_rlk_p1=p1)]
    engine.rlk_weight_version = 0
    assert engine.optimizer_step() == 0.5
    assert engine.rlk_weight_version == p1.version == 1
    engine.fail = True
    with pytest.raises(RuntimeError, match="native optimizer"):
        engine.optimizer_step()
    assert engine.rlk_weight_version == p1.version == 1
    with pytest.raises(RuntimeError):
        with p1.request(1):
            pass


def test_logical_tokens_padding_and_trainable_coverage(plugin):
    from rl_engine.integrations.engines.train.megatron.logical_keys import right_padded_lengths

    module, _ = plugin
    cases = module.logical_cases(
        torch.nested.nested_tensor(
            [torch.tensor([0, 4, 5]), torch.tensor([0, 4, 5]), torch.tensor([0, 2])],
            layout=torch.jagged,
        )
    )
    assert len(cases) == 2
    assert right_padded_lengths(torch.tensor([[0, 4, 5, 0], [0, 2, 0, 0]]), cases) == [3, 2]
    model = torch.nn.Linear(2, 2, bias=False)
    model._rlk_checkpoint_export_parameters = {"head.weight": (model.weight,)}
    model._rlk_checkpoint_export = [("head.weight", model.weight)]
    module.validate_trainable_export(model)
    optimizer = types.SimpleNamespace(param_groups=[{"params": [model.weight]}])
    module.validate_optimizer_coverage([model], optimizer)
    optimizer.param_groups = []
    with pytest.raises(RuntimeError, match="optimizer"):
        module.validate_optimizer_coverage([model], optimizer)
    model._rlk_checkpoint_export = []
    with pytest.raises(RuntimeError, match="weight export"):
        module.validate_trainable_export(model)


class FakeEvent:
    def __init__(self, enable_timing=False):
        pass

    def record(self):
        pass

    def elapsed_time(self, other):
        return 2.0


def recording_engine(module, monkeypatch, tmp_path):
    """A DSV4ROCmEngine with the recording state that _build_megatron_module sets, on CPU."""
    monkeypatch.setenv("RLK_PLUGIN_OUTPUT", str(tmp_path))
    monkeypatch.setenv("RLK_PLUGIN_RECORD", "1")
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    engine = module.DSV4ROCmEngine()
    engine._rlk_timers, engine._rlk_loss_calls, engine._rlk_micro = [], [], 0
    engine._rlk_placement = dict(node_ip="node0", rank=0, physical_gpu=1)
    engine.rlk_weight_version = 0
    return engine


def test_m2f1_native_loss_hook_checks_rollout_before_backward(plugin, monkeypatch, tmp_path):
    module, _ = plugin
    monkeypatch.setenv("RLK_PLUGIN_M2F1", "1")
    import megatron.core.parallel_state as mpu

    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 3)
    calls = []
    losses = types.ModuleType("verl.workers.utils.losses")

    def native_loss(config, model_output, data, **kwargs):
        calls.append("native_loss")
        return model_output["log_probs"].sum(), {}

    losses.ppo_loss = native_loss
    padding = types.ModuleType("verl.workers.utils.padding")
    padding.no_padding_2_padding = lambda value, data: value
    monkeypatch.setitem(sys.modules, losses.__name__, losses)
    monkeypatch.setitem(sys.modules, padding.__name__, padding)
    parent = module.DSV4ROCmEngine.__bases__[0]

    def forward(self, data, loss_function, forward_only):
        return loss_function(model_output={"log_probs": raw}, data=data, dp_group=None)

    monkeypatch.setattr(parent, "forward_backward_batch", forward, raising=False)

    class Data(dict):
        def select(self, *names):
            return Data({name: self[name] for name in names})

        def to_padded_tensor(self):
            return self

    engine = recording_engine(module, monkeypatch, tmp_path)
    raw = torch.tensor([[-1.0, 0.0]], requires_grad=True)
    data = Data(
        input_ids=torch.tensor([[7, 8]]),
        old_log_probs=raw.detach().clone(),
        rollout_log_probs=raw.detach().clone(),
        response_mask=torch.ones_like(raw),
        advantages=torch.ones_like(raw),
    )
    result = engine.forward_backward_batch(data, partial(native_loss, object()))
    result[0].backward()
    assert torch.equal(raw.grad, torch.ones_like(raw)) and calls == ["native_loss"]
    saved = torch.load(tmp_path / "update-forward-rank0-v1-micro0.pt")
    assert saved["input_token_rows"] == [[7, 8]] and saved["dp_rank"] == 3
    assert torch.equal(saved["current"], raw.detach()) and torch.equal(saved["old"], raw.detach())
    assert saved["rollout_log_probs"].shape == raw.shape and saved["advantages"].shape == raw.shape
    losses_written = json.loads((tmp_path / "native-loss-rank0-v1.json").read_text())
    assert [c["value"] for c in losses_written] == [-1.0] and losses_written[0]["finite"]
    assert [t["name"] for t in engine._rlk_timers] == ["forward_backward"]
    data["rollout_log_probs"][0, 1] = -0.0
    with pytest.raises(RuntimeError, match="bit mismatches"):
        engine.forward_backward_batch(data, partial(native_loss, object()))
    assert calls == ["native_loss"]


@pytest.mark.parametrize("mode", ["updated", "unchanged", "zero_gradient"])
def test_m2f1_effective_optimizer_receipts_and_closed_admission(
    plugin, monkeypatch, tmp_path, mode
):
    import json

    module, _ = plugin
    monkeypatch.setenv("RLK_PLUGIN_M2F1", "1")
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.grad = (
        torch.zeros_like(model.weight) if mode == "zero_gradient" else torch.ones_like(model.weight)
    )
    model._rlk_p1 = P1Worker("verl", "training", backend="reference")
    engine = recording_engine(module, monkeypatch, tmp_path)
    engine._rlk_models = [model]
    engine._rlk_parity = []

    def step(self):
        if mode == "updated":
            with torch.no_grad():
                model.weight.add_(1.0)
        self.rlk_weight_version += 1
        return 1.0

    monkeypatch.setattr(module.DSV4ROCmEngine.__bases__[0], "optimizer_step", step, raising=False)
    original_tensor = torch.tensor

    def cpu_flag(*args, **kwargs):
        kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_flag)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 128)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 256)
    if mode == "updated":
        assert engine.optimizer_step() == 1.0
        record = json.loads((tmp_path / "actor-rank0-v1.json").read_text())
        assert record["changed_parameters"] == ["weight"] and record["gradients_nonzero"]
        assert record["grad_norm_before_clipping"] == 1.0
        gradients = json.loads((tmp_path / "actor-gradients-rank0-v1.json").read_text())
        assert gradients["weight"]["l2_norm"] == 2.0 and len(gradients["weight"]["sha256"]) == 64
        assert gradients["weight"]["shape"] == [2, 2]
        assert [(t["name"], t["device_seconds"]) for t in record["timers"]] == [
            ("optimizer_step", 0.002)
        ]
    else:
        with pytest.raises(RuntimeError):
            engine.optimizer_step()
        assert not list(tmp_path.glob("actor-rank*.json"))
        if mode == "unchanged":
            with pytest.raises(RuntimeError, match="unavailable"):
                with model._rlk_p1.request(0):
                    pass


@pytest.mark.parametrize("name", PROFILES)
def test_recipe_profiles_preserve_geometry_and_gate_execution(name):
    profile = validate_geometry(load_profile(name))
    plan = launch_plan(
        profile,
        checkpoint="/model path",
        train="/data/train.parquet",
        validation="/data/val.parquet",
    )
    if name in ("M1F-1", "M1F-2", "M2F-1", "M2F-2", "M2F-3"):
        assert plan["status"] == "REQUIRES_RUNTIME_PREFLIGHT" and not plan["blockers"]
    else:
        assert plan["status"] == "BLOCKED" and plan["blockers"]
    assert sum(profile["actor"]["layer_split"]) == 43
    verify_rank_mapping(profile["actor"]["stage_rank_map"], plan["actor"]["stage_rank_map"])
    with pytest.raises(ValueError):
        verify_rank_mapping(profile["actor"]["stage_rank_map"], [])
    profile["actor"]["expert_dp"] += 1
    with pytest.raises(ValueError):
        validate_geometry(profile)


def test_real_hydra_composition():
    pytest.importorskip("verl")
    from hydra import compose, initialize_config_module

    with initialize_config_module(
        config_module="rl_engine.integrations.orchestrators.verl.verl_config", version_base=None
    ):
        config = compose(config_name="dsv4_rocm_grpo")
    assert config.actor_rollout_ref.actor.megatron.strategy == "rlk_dsv4_rocm"
    assert config.actor_rollout_ref.hybrid_engine and config.trainer.v1.trainer_mode == "sync"
    assert config.actor_rollout_ref.rollout.mode == "async"  # async serving API, sync trainer
    assert config.actor_rollout_ref.ref.megatron.forward_only and not config.critic.enable
    with initialize_config_module(
        config_module="rl_engine.integrations.orchestrators.verl.verl_config", version_base=None
    ):
        for name in PROFILES:
            profile = load_profile(name)
            plan = launch_plan(
                profile,
                checkpoint="/models/original 43l",
                train="/data/train",
                validation="/data/val",
            )
            config = compose(config_name="dsv4_rocm_grpo", overrides=plan["argv"][7:])
            assert (
                config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
                == profile["actor"]["pp"]
            )
            assert (
                config.actor_rollout_ref.rollout.tensor_model_parallel_size
                == profile["rollout"]["tp"]
            )
            assert config.actor_rollout_ref.model.path == "/models/original 43l"


def test_real_m2f1_hydra_configuration_requires_runtime_values(tmp_path, monkeypatch):
    pytest.importorskip("verl")
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf

    monkeypatch.setenv("RL_KERNEL_COMMIT", "a" * 40)
    plan = launch_plan(
        load_profile("M2F-1"), checkpoint="/model", train="/train", validation="/val"
    )
    command = m2f1_arguments(
        plan,
        node_ips=["node0", "node1"],
        ray_address="auto",
        output=tmp_path,
        steps=3,
        learning_rate=1e-4,
        weight_decay=0.0,
    )
    with initialize_config_module(
        config_module="rl_engine.integrations.orchestrators.verl.verl_config", version_base=None
    ):
        config = compose(config_name="dsv4_rocm_m2f1", overrides=command[7:])
    assert config.actor_rollout_ref.actor.megatron.expert_model_parallel_size == 8
    assert config.actor_rollout_ref.rollout.enable_sleep_mode
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.enable_cumem_allocator
    assert config.actor_rollout_ref.actor.optim.lr == 1e-4
    assert config.actor_rollout_ref.actor.optim.total_training_steps == 3
    env = OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True)
    assert env["RLK_PLUGIN_M2F1"] == "1"
    assert env["VERL_FILE_LOGGER_PATH"] == str(tmp_path / "metrics.jsonl")
    assert env["RL_KERNEL_COMMIT"] == "a" * 40


def test_real_m2f1_hydra_configuration_takes_decay_style_and_data_order_from_the_run(tmp_path):
    pytest.importorskip("verl")
    from hydra import compose, initialize_config_module

    plan = launch_plan(
        load_profile("M2F-1"), checkpoint="/model", train="/train", validation="/val"
    )
    kwargs = dict(
        rl_kernel_commit="a" * 40,
        node_ips=["node0", "node1"],
        ray_address="auto",
        output=tmp_path,
        steps=3,
        learning_rate=1e-4,
        weight_decay=0.0,
    )
    with initialize_config_module(
        config_module="rl_engine.integrations.orchestrators.verl.verl_config", version_base=None
    ):
        default = compose(
            config_name="dsv4_rocm_m2f1", overrides=m2f1_arguments(plan, **kwargs)[7:]
        )
        chosen = compose(
            config_name="dsv4_rocm_m2f1",
            overrides=m2f1_arguments(
                plan, lr_decay_style="linear", fixed_data_order=True, **kwargs
            )[7:],
        )
    assert (
        default.actor_rollout_ref.actor.optim.lr_decay_style == "constant" and default.data.shuffle
    )
    assert (
        chosen.actor_rollout_ref.actor.optim.lr_decay_style == "linear"
        and chosen.data.shuffle is False
    )


def recipe_run_plugin_arguments(output):
    """The argument list of the Recipe's run_plugin.sh, which passes no lock files."""
    return [
        "plugin_launch",
        "--profile",
        "M2F-1",
        "--checkpoint",
        "/model",
        "--train",
        "/train",
        "--validation",
        "/val",
        "--node-ips",
        "10.0.0.1,10.0.0.2",
        "--ray-address",
        "10.0.0.1:6379",
        "--output",
        str(output),
        "--steps",
        "3",
        "--learning-rate",
        "1e-4",
        "--weight-decay",
        "0.0",
    ]


def test_recipe_run_plugin_arguments_launch_and_ray_gets_the_resolved_values(tmp_path, monkeypatch):
    from rl_engine.integrations.orchestrators.verl import plugin_launch

    output = tmp_path / "run"
    monkeypatch.setenv("RL_KERNEL_COMMIT", "b" * 40)
    monkeypatch.setattr(sys, "argv", recipe_run_plugin_arguments(output))
    monkeypatch.setattr(
        plugin_launch, "runtime_preflight", lambda *arguments: dict(runtime="double")
    )
    launched = {}
    monkeypatch.setattr(
        plugin_launch.subprocess,
        "run",
        lambda command, env: launched.update(command=command)
        or types.SimpleNamespace(returncode=1),
    )
    assert plugin_launch.main() == 1
    assert json.loads((output / "launch.json").read_text())["checkpoint_identity"] is None
    prefix = "ray_kwargs.ray_init.runtime_env.env_vars."
    assert prefix + 'RL_KERNEL_COMMIT="' + "b" * 40 + '"' in launched["command"]
    assert prefix + f'VERL_FILE_LOGGER_PATH="{output}/metrics.jsonl"' in launched["command"]


def test_lock_files_come_in_a_pair(tmp_path, monkeypatch):
    from rl_engine.integrations.orchestrators.verl import plugin_launch

    monkeypatch.setenv("RL_KERNEL_COMMIT", "b" * 40)
    monkeypatch.setattr(
        sys,
        "argv",
        recipe_run_plugin_arguments(tmp_path / "run") + ["--sources-lock", "/sources.lock.json"],
    )
    with pytest.raises(SystemExit):
        plugin_launch.main()
    assert not (tmp_path / "run").exists()


def test_the_commit_passed_to_ray_defaults_to_the_environment_and_must_be_a_full_commit(
    tmp_path, monkeypatch
):
    plan = launch_plan(
        load_profile("M2F-1"), checkpoint="/model", train="/train", validation="/val"
    )
    kwargs = dict(
        node_ips=["node0", "node1"],
        ray_address="auto",
        output=tmp_path,
        steps=3,
        learning_rate=1e-4,
        weight_decay=0.0,
    )
    key = "ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_COMMIT="
    monkeypatch.setenv("RL_KERNEL_COMMIT", "c" * 40)
    assert key + '"' + "c" * 40 + '"' in m2f1_arguments(plan, **kwargs)
    assert key + '"' + "d" * 40 + '"' in m2f1_arguments(plan, rl_kernel_commit="d" * 40, **kwargs)
    for bad in ("", "e" * 39, "F" * 40):
        with pytest.raises(ValueError, match="RL_KERNEL_COMMIT"):
            m2f1_arguments(plan, rl_kernel_commit=bad, **kwargs)
    monkeypatch.delenv("RL_KERNEL_COMMIT")
    with pytest.raises(ValueError, match="RL_KERNEL_COMMIT"):
        m2f1_arguments(plan, **kwargs)


def test_the_dsv4_actor_opens_the_one_microbatch_scope_only_for_its_own_passes(plugin, monkeypatch):
    module, _ = plugin
    from rl_engine.integrations.orchestrators.verl import schedule_hook

    seen = []
    monkeypatch.setattr(
        module.DSV4ROCmEngine,
        "_rlk_forward_backward_batch",
        lambda self, data, loss_function, forward_only: seen.append(schedule_hook._SELECTED.get()),
    )
    engine = object.__new__(module.DSV4ROCmEngine)
    engine._rlk_one_microbatch = True
    engine.forward_backward_batch(None)
    engine._rlk_one_microbatch = False
    engine.forward_backward_batch(None)
    assert seen == [True, False] and not schedule_hook._SELECTED.get()


def test_reviewed_packages_refuses_other_versions(monkeypatch):
    from rl_engine.integrations.orchestrators.verl import runtime_versions as versions

    pins = {"verl": versions.PINS["verl"]}
    monkeypatch.setattr(versions.metadata, "version", lambda name: "3.8.0")
    monkeypatch.setattr(versions, "source_revision", lambda name, module: pins[name][1])
    assert versions.reviewed_packages({"triton": "3.8.0"}, pins)["triton"] == "3.8.0"
    with pytest.raises(ValueError, match="triton 3.8.0 != pinned 3.8.1"):
        versions.reviewed_packages({"triton": "3.8.1"}, pins)
    with pytest.raises(ValueError, match="actual source"):
        versions.reviewed_packages({}, {"verl": ("verl", "0" * 40)})


def test_worker_extension_import_version_and_failed_update(monkeypatch):
    from tests.integrations.common.test_verl_plugin_weights import CHECKPOINT, Wrapper, stream

    prefix = "verl.workers.rollout.vllm_rollout"
    bucket = types.ModuleType(prefix + ".bucketed_weight_transfer")
    queued = []

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received(queued, True)

    bucket.BucketedWeightReceiver = Receiver
    utils = types.ModuleType(prefix + ".utils")
    utils.vLLMColocateWorkerExtension = type(
        "Extension", (), {"_get_zmq_handle": lambda s: "ipc://test"}
    )
    gpu = types.ModuleType("vllm.v1.worker.gpu_worker")
    gpu.Worker = type("Worker", (), {})
    for m in (bucket, utils, gpu):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    name = "rl_engine.integrations.engines.rollout.vllm.plugin_worker"
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    try:
        worker = module.DSV4ROCmWorkerExtension()
        wrapper = Wrapper()
        worker._rlk_worker = P1Worker("verl", "rollout", backend="reference")
        worker._rlk_verified = False
        worker._rlk_checkpoint_identity = CHECKPOINT
        worker.device = torch.device("cpu")
        worker.model_runner = types.SimpleNamespace(get_model=lambda: wrapper)
        queued[:] = stream({"norm.weight": wrapper.model.norm.weight.detach().clone()}, version=0)
        result = worker.update_weights_from_ipc()
        assert result["weight_version"] == 0 and not wrapper.loads
        queued[:] = stream({"norm.weight": torch.full((2,), 3.0)}, version=1)
        result = worker.update_weights_from_ipc()
        assert result["weight_version"] == 1
        assert result["weight_changed"]
        distributed = types.ModuleType("vllm.distributed")
        distributed.get_pp_group = lambda: types.SimpleNamespace(rank_in_group=0)
        distributed.get_tensor_model_parallel_rank = lambda: 0
        monkeypatch.setitem(sys.modules, distributed.__name__, distributed)
        assert worker.rlk_weight_readback()["weight_version"] == 1
        with torch.no_grad():
            wrapper.model.norm.weight.add_(1)
        with pytest.raises(RuntimeError, match="live rollout"):
            worker.rlk_weight_readback()
        queued[:] = stream({"norm.weight": torch.full((2,), 4.0)}, version=3)
        with pytest.raises(ValueError, match="version"):
            worker.update_weights_from_ipc()
        assert not worker._rlk_verified and worker._rlk_worker.version == 1
        with pytest.raises(RuntimeError):
            with worker._rlk_worker.request(1):
                pass
    finally:
        sys.modules.pop(name, None)


def test_rollout_worker_refuses_mxfp4_indexer_keys(monkeypatch):
    verl, vllm = "verl.workers.rollout.vllm_rollout.", "vllm.v1."
    doubles = {
        verl + "bucketed_weight_transfer": dict(BucketedWeightReceiver=object),
        verl + "utils": dict(vLLMColocateWorkerExtension=object),
        vllm + "worker.gpu_worker": dict(Worker=object),
        vllm + "attention.backends.mla.indexer": dict(dsa_indexer_uses_fp4=lambda config: True),
    }
    for name, members in doubles.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**members))
    name = "rl_engine.integrations.engines.rollout.vllm.plugin_worker"
    monkeypatch.delitem(sys.modules, name, raising=False)
    worker = importlib.import_module(name).DSV4ROCmWorker()
    del sys.modules[name]
    worker.vllm_config = None
    with pytest.raises(ValueError, match="indexer_kv_dtype=fp8"):
        worker.load_model()


def test_dsv41_worker_takes_only_the_actors_next_adapters(monkeypatch):
    from rl_engine.integrations.dsv41 import vllm_model
    from rl_engine.models.deepseek_v41.model import Dsv41Model
    from tests.integrations.common.test_verl_plugin_weights import CHECKPOINT, stream

    received = []

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            for pair in received:
                on_bucket_received([pair], pair is received[-1])
                pair[1].zero_()  # verl reuses its buffer
            received.clear()  # verl's sender gets its last acknowledgement here

    class Model:
        rlk_set_lora = vllm_model.RlkDeepseekV41ForCausalLM.rlk_set_lora
        forward = vllm_model.RlkDeepseekV41ForCausalLM.forward
        rlk_release, rlk_graphs, rlk_syncs, rlk_synced = CHECKPOINT, None, 0, True

    verl, vllm = "verl.workers.rollout.vllm_rollout.", "vllm."
    extension = type("Extension", (), {"_get_zmq_handle": lambda self: "ipc://test"})
    logger = types.SimpleNamespace(info=print)
    doubles = {
        verl + "bucketed_weight_transfer": dict(BucketedWeightReceiver=Receiver),
        verl + "utils": dict(vLLMColocateWorkerExtension=extension),
        vllm + "logger": dict(init_logger=lambda name: logger),
        vllm + "v1.worker.gpu_worker": dict(Worker=object),
        vllm + "forward_context": dict(get_forward_context=None),
    }
    for name, members in doubles.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**members))
    monkeypatch.setattr(vllm_model, "register", lambda: None)
    monkeypatch.setenv("RL_KERNEL_DSV41_ROLLOUT", "1")  # the import sets it
    name = "rl_engine.integrations.dsv41.vllm_worker"
    monkeypatch.delitem(sys.modules, name, raising=False)
    worker = importlib.import_module(name).RlkWorkerExtension()
    del sys.modules[name]
    attn = types.SimpleNamespace(w=types.SimpleNamespace(lora={}))
    moe = types.SimpleNamespace(lora=None, lora_params=lambda: [])
    layer = types.SimpleNamespace(index=0, attn=attn, moe=moe)
    model = Model()
    model.rlk_model = Dsv41Model(config=None, embed=None, layers=[layer], norm=None)
    worker.device = torch.device("cpu")
    worker.model_runner = types.SimpleNamespace(get_model=lambda: model)

    def adapters(value, **header):
        a, b = torch.full((2, 4, 4), value, dtype=torch.bfloat16)
        name = "layers.0.attn.wq_b.lora_"
        return stream({name + "A": a, name + "B": b}, **header)

    def sync(pairs):
        received[:] = pairs
        worker.update_weights_from_ipc(peft_config={"lora_alpha": 8}, base_sync_done=True)

    sync(adapters(1.0, version=0))
    assert model.rlk_synced and all((t == 1).all() for t in model.rlk_model.lora_parameters())
    changed = adapters(2.0)
    changed[1][1][0, 0] = 3
    for pairs, error in (
        (adapters(2.0, version=0), "stale weights"),
        (adapters(2.0, checkpoint="b" * 64), "another checkpoint"),
        (adapters(2.0)[:-1], "header or trailer"),
        (changed, "differ from the manifest"),
    ):
        with pytest.raises(ValueError, match=error):
            sync(pairs)
        assert not received  # refused after the transfer, or verl's sender would wait forever
        with pytest.raises(RuntimeError, match="adapter sync failed"):
            model.forward(None, None)
    sync(adapters(2.0))
    assert model.rlk_synced and all((t == 2).all() for t in model.rlk_model.lora_parameters())
    model.rlk_set_lora = lambda adapters: None
    with pytest.raises(RuntimeError, match="not the actor's"):
        sync(adapters(3.0, version=2))


def test_q_up_binding_replaces_vllms_triton_gemm(monkeypatch):
    from rl_engine.integrations.engines.rollout.vllm import q_up_projection

    class Kernel:
        use_triton, use_bpreshuffle = True, False
        config = types.SimpleNamespace(out_dtype=torch.bfloat16)

    aiter = types.SimpleNamespace(AiterFp8BlockScaledMMKernel=Kernel)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.kernels.linear.scaled_mm.aiter", aiter)
    monkeypatch.setattr(q_up_projection, "fixed_q_up_fp8", lambda *operands: operands)
    kernel = Kernel()
    wq_b = types.SimpleNamespace(quant_method=types.SimpleNamespace(fp8_linear=kernel))
    q_up_projection.bind_q_up_projection(types.SimpleNamespace(wq_b=wq_b, indexer=None))
    A, B, As, Bs = torch.arange(4)
    assert kernel.apply_block_scaled_mm(A=A, B=B, As=As, Bs=Bs) == (A, B, As, Bs)


def test_without_recording_the_actor_writes_only_the_original_receipt(
    plugin, monkeypatch, tmp_path
):
    """Recording off: no extra tensors, files, events or synchronisation."""
    module, _ = plugin
    monkeypatch.setenv("RLK_PLUGIN_M2F1", "1")
    monkeypatch.setenv("RLK_PLUGIN_OUTPUT", str(tmp_path))
    monkeypatch.delenv("RLK_PLUGIN_RECORD", raising=False)
    synchronised = []
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **kwargs: pytest.fail("GPU event while recording is off")
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: synchronised.append(1))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 128)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 256)
    original_tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda *a, **k: original_tensor(*a, **dict(k, device="cpu"))
    )
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.grad = torch.ones_like(model.weight)
    model._rlk_p1 = P1Worker("verl", "training", backend="reference")
    engine = module.DSV4ROCmEngine()
    engine._rlk_models, engine._rlk_parity, engine._rlk_placement = [model], [], {}
    engine.rlk_weight_version = 0

    def step(self):
        with torch.no_grad():
            model.weight.add_(1.0)
        self.rlk_weight_version += 1
        return 1.0

    monkeypatch.setattr(module.DSV4ROCmEngine.__bases__[0], "optimizer_step", step, raising=False)
    engine.optimizer_step()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["actor-rank0-v1.json"]
    keys = set(json.loads((tmp_path / "actor-rank0-v1.json").read_text()))
    assert keys == {
        "weight_version",
        "rank",
        "gradients_finite",
        "gradients_nonzero",
        "changed_parameters",
        "parity",
        "optimizer_seconds",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "placement",
    }
    assert not hasattr(engine, "_rlk_timers")
