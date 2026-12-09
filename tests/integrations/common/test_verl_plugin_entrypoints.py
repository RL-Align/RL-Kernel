# SPDX-License-Identifier: Apache-2.0
"""CPU import/registration contracts with explicit GPU dependency doubles."""

import ast
import importlib
import importlib.util
import os
import sys
import types
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from rl_engine.integrations.common.mhc_worker import P1Worker
from rl_engine.integrations.orchestrators.verl.plugin_launch import (
    PROFILES,
    launch_plan,
    load_profile,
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


@pytest.mark.parametrize("name", PROFILES)
def test_recipe_profiles_preserve_geometry_and_block_execution(name):
    profile = validate_geometry(load_profile(name))
    plan = launch_plan(
        profile,
        checkpoint="/model path",
        train="/data/train.parquet",
        validation="/data/val.parquet",
    )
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
