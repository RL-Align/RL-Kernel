# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Relaxed mode of the AReaL adapter: one group selection, switched on both sides.

The tests follow the selection from the launcher to both workers: which groups the
configuration names, what each side reads, what the engine must provide for them, which
evidence the worker leaves and how a run is judged from it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
import yaml

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.integrations.common.state import clear_active_integration
from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime
from rl_engine.integrations.engines.train.megatron.runtime import MegatronIntegration
from rl_engine.integrations.orchestrators.areal import backend as backend_module
from rl_engine.integrations.orchestrators.areal import install as install_module
from rl_engine.integrations.orchestrators.areal import launch
from rl_engine.integrations.orchestrators.areal.backend import (
    AReaLNumericsBackend,
    ChunkedLMHeadAdapter,
)
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_TP_FIELD,
    CANONICAL_VOCAB_FIELD,
    GROUPS_FIELD,
    MODE_ENV,
    MODE_FIELD,
    NATIVE_ROPE_FUSION_FIELD,
    PADDED_VOCAB_ENV,
    PRESET_FIELD,
    READBACK_FIELD,
    REAL_VOCAB_ENV,
    REAL_VOCAB_FIELD,
    VARIANT_FIELD,
    ArealConfig,
)
from rl_engine.integrations.orchestrators.areal.install import (
    EXPORTED_ENVIRON,
    PROVIDER_STRICT_ENV,
    VLLM_INTEGRATION_ENV,
    _runtime_environment_updates,
    assert_installation_ready,
    export_rollout_environment,
    export_runtime_environment,
)
from rl_engine.integrations.orchestrators.areal.verify import check_directory, group_evidence
from rl_engine.runtime.consistency import CONSISTENCY_ENV, resolve_consistency
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import integration_plan_from_environment

PRESET = "dense-no-g5"  # the preset this tree registers: G1-G4
READBACKS = "/tmp/readbacks"
VOCAB = {REAL_VOCAB_FIELD: 100, CANONICAL_VOCAB_FIELD: 128, CANONICAL_TP_FIELD: 4}
G1, G2, G3, G4, G5 = (OperatorGroup(f"G{n}") for n in range(1, 6))


@pytest.fixture(autouse=True)
def clean_state():
    watched = (MODE_ENV, *EXPORTED_ENVIRON)
    saved = {name: os.environ.pop(name, None) for name in watched}
    clear_active_integration("megatron")
    yield
    if megatron_runtime._PREPARED_INSTALL is not None:
        megatron_runtime._PREPARED_INSTALL.abort()
    clear_active_integration("megatron")
    for name, value in saved.items():
        os.environ.pop(name, None)
        if value is not None:
            os.environ[name] = value


def _relaxed(groups: str | None = None, **options) -> ArealConfig:
    selection = {PRESET_FIELD: PRESET} if groups is None else {GROUPS_FIELD: groups}
    return ArealConfig.from_mapping(
        {MODE_FIELD: "relaxed", READBACK_FIELD: READBACKS, **selection, **options}
    )


# ---------------------------------------------------------------- configuration


@pytest.mark.parametrize("groups", [None, "G1,G3,G4", "g4, g1"])
def test_selection_round_trips_through_the_worker_mapping(groups) -> None:
    config = _relaxed(groups, **VOCAB)
    options = json.loads(json.dumps(config.to_numerics_options()))

    assert ArealConfig.from_mapping(options) == config
    assert config.plan.group_plan is not None
    assert config.plan.group_plan.preset == (PRESET if groups is None else None)
    assert config.provider_strict is False


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({}, "exactly one of"),
        ({PRESET_FIELD: PRESET, GROUPS_FIELD: "G1"}, "exactly one of"),
        ({PRESET_FIELD: "made-up"}, "unknown group preset"),
        ({GROUPS_FIELD: "G9"}, "G9"),
        ({GROUPS_FIELD: "G1,G2,G3,G4,G5"}, "use strict for all groups"),
        ({GROUPS_FIELD: "G5"}, "G5 requires G2"),
        ({GROUPS_FIELD: ()}, "enabled groups"),
        ({GROUPS_FIELD: "G1", NATIVE_ROPE_FUSION_FIELD: True}, "needs G1 native"),
        ({GROUPS_FIELD: "G3", NATIVE_ROPE_FUSION_FIELD: "yes"}, "must be a boolean"),
    ],
)
def test_ambiguous_or_invalid_selections_are_refused(options, match) -> None:
    with pytest.raises(ValueError, match=match):
        ArealConfig.from_mapping({MODE_FIELD: "relaxed", READBACK_FIELD: READBACKS, **options})


def test_relaxed_needs_a_place_for_its_evidence() -> None:
    with pytest.raises(ValueError, match="which fell back"):
        ArealConfig.from_mapping({MODE_FIELD: "relaxed", GROUPS_FIELD: "G1"})


def test_a_module_selection_cannot_describe_relaxed() -> None:
    selection = resolve_consistency("relaxed", overrides={"attention": "rl_kernel"})
    with pytest.raises(ValueError, match="by group, not by module"):
        ArealConfig(mode="relaxed", groups=("G3",), selection=selection)


@pytest.mark.parametrize("mode", ["off", "observe", "strict"])
def test_group_fields_belong_to_relaxed(mode) -> None:
    with pytest.raises(ValueError, match="require mode=relaxed"):
        ArealConfig.from_mapping({MODE_FIELD: mode, READBACK_FIELD: READBACKS, GROUPS_FIELD: "G1"})


# ------------------------------------------------------------------- environment


@pytest.mark.parametrize("groups", [None, "G1,G3,G4", "G2,G5"])
def test_both_sides_rebuild_the_same_group_plan(groups, monkeypatch) -> None:
    config = _relaxed(groups, **VOCAB)

    export_runtime_environment(config)
    training = integration_plan_from_environment()
    rollout_env = export_rollout_environment(config)
    for name in EXPORTED_ENVIRON:
        monkeypatch.delenv(name, raising=False)
    for name, value in rollout_env.items():
        monkeypatch.setenv(name, value)

    assert training == integration_plan_from_environment() == config.plan
    assert rollout_env["RL_KERNEL_MODE"] == "relaxed"
    assert rollout_env[VLLM_INTEGRATION_ENV] == "1"
    # The module payload would contradict the groups, and nothing here fails closed.
    assert CONSISTENCY_ENV not in rollout_env and PROVIDER_STRICT_ENV not in rollout_env


@pytest.mark.parametrize(("groups", "needed"), [("G1,G3", False), ("G3,G4", True), ("G2,G5", True)])
def test_layout_travels_only_with_the_groups_that_use_it(groups, needed, monkeypatch) -> None:
    monkeypatch.setenv(CANONICAL_TP_ENV, "4")
    monkeypatch.setenv(CANONICAL_VOCAB_ENV, "128")
    monkeypatch.setenv(REAL_VOCAB_ENV, "100")

    exported = export_rollout_environment(_relaxed(groups))

    names = (CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV, REAL_VOCAB_ENV, PADDED_VOCAB_ENV)
    expected = ("4", "128", "100", "128") if needed else (None,) * 4
    assert tuple(exported.get(name) for name in names) == expected


def test_leaving_relaxed_clears_its_exports() -> None:
    export_runtime_environment(_relaxed("G1,G4", **VOCAB))
    assert os.environ["RL_KERNEL_GROUPS"] == "G1,G4"

    export_runtime_environment(ArealConfig(mode="off"))

    set_names = {name for name in EXPORTED_ENVIRON if name in os.environ}
    assert set_names == {
        "RL_KERNEL_MODE",
        CONSISTENCY_ENV,
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
    }
    assert os.environ["RL_KERNEL_MODE"] == "off"


def test_strict_keeps_its_module_plan_and_strict_groups_opts_into_the_group_plan() -> None:
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict"})
    grouped = ArealConfig.from_mapping({MODE_FIELD: "strict", VARIANT_FIELD: "strict-groups"})

    assert strict.plan.group_plan is None
    assert _runtime_environment_updates(strict)["RL_KERNEL_GROUPS"] is None
    assert grouped.plan.group_plan is not None and grouped.plan.group_plan.fail_on_fallback
    updates = _runtime_environment_updates(grouped)
    assert updates["RL_KERNEL_GROUPS"] == "G1,G2,G3,G4,G5"
    assert updates[PROVIDER_STRICT_ENV] == "1"
    assert all(grouped.group_enabled(group) for group in (G1, G2, G3, G4, G5))
    assert strict.replaces_lm_head and strict.deterministic_collectives


# ------------------------------------------------------------------ installation


def _integration(config: ArealConfig, hooks: dict[OperatorGroup, str], operators=None):
    integration = MegatronIntegration(config.plan, rl_kernel_operators=operators or {})
    modules = {G2: "ffn", G3: "attention", G4: "logp"}
    for group, subpath in hooks.items():
        if group in modules:
            integration.record_installed_hook(modules[group], f"fake.{subpath}")
        else:
            integration.record_group_hook(group, subpath, f"fake.{subpath}")
    return integration


def test_startup_requires_a_hook_for_every_enabled_group() -> None:
    config = _relaxed("G1,G3,G4", **VOCAB)

    with pytest.raises(RuntimeError, match="not installed: G1"):
        assert_installation_ready(
            config, _integration(config, {G3: "attention_core"}), expected_modules=("attention",)
        )
    ready = _integration(config, {G1: "rmsnorm", G3: "attention_core"})
    # The host binds the LM head after the model is built.
    assert_installation_ready(config, ready, expected_modules=("attention", "ffn"))
    with pytest.raises(RuntimeError, match="not installed: logp, G4"):
        assert_installation_ready(config, ready)


# ------------------------------------------------------------------------ engine


class _Bridge:
    """mbridge: extra arguments rebuild the config the model is built from."""

    def __init__(self, **config) -> None:
        self.extra_args: dict[str, object] = {}
        self._base = config
        self.config = SimpleNamespace(**config)

    def set_extra_args(self, **kwargs) -> None:
        self.extra_args.update(kwargs)
        self.config = SimpleNamespace(**{**self._base, **self.extra_args})


def _engine(*, chunked=True, pp=1, bridge_cls="mbridge", rope_fusion=False):
    bridge = _Bridge(sequence_parallel=True, apply_rope_fusion=rope_fusion, padded_vocab_size=128)
    engine = SimpleNamespace(
        config=SimpleNamespace(
            is_critic=False,
            megatron=SimpleNamespace(
                enable_chunked_logits=chunked, lm_head_loss_chunk_size=1024 if chunked else 0
            ),
        ),
        parallel_strategy=SimpleNamespace(pipeline_parallel_size=pp, tensor_parallel_size=4),
        bridge=bridge,
        bridge_cls=bridge_cls,
        hf_config=SimpleNamespace(vocab_size=100),
        tf_config=bridge.config,
    )
    return engine


def _backend(monkeypatch, groups: str, **options):
    config = _relaxed(groups, **options)
    backend = AReaLNumericsBackend(config.to_numerics_options())
    integration = _integration(
        config,
        {
            group: subpath
            for group, subpath in (
                (G1, "rmsnorm"), (G2, "ffn"), (G3, "attention_core"), (G5, "ffn_collective")
            )
            if config.group_enabled(group)
        },
    )  # fmt: skip
    monkeypatch.setattr(backend_module, "install_from_config", lambda *_a, **_kw: integration)
    return backend, integration


@pytest.mark.parametrize(
    ("groups", "expected"),
    [("G1", True), ("G2", False), ("G3", False), ("G4", False), ("G2,G5", False)],
)
def test_sequence_parallel_stays_unless_a_replaced_module_forbids_it(
    monkeypatch, groups, expected
) -> None:
    backend, _ = _backend(monkeypatch, groups)
    engine = _engine()

    built_from = backend.configure(engine, engine.tf_config)

    assert built_from.sequence_parallel is expected
    assert built_from is engine.bridge.config is engine.tf_config


@pytest.mark.parametrize(
    ("groups", "option", "before", "after"),
    [
        ("G1", False, True, False),  # the aligned RoPE replaces the unfused one
        ("G1", False, False, False),
        ("G3", False, False, False),  # native G1: AReaL's own setting stays
        ("G3", False, True, True),
        ("G3", True, False, True),  # the fused native kernel, on request
    ],
)
def test_rope_fusion_follows_g1(monkeypatch, groups, option, before, after) -> None:
    options = {NATIVE_ROPE_FUSION_FIELD: True} if option else {}
    backend, _ = _backend(monkeypatch, groups, **options)
    engine = _engine(rope_fusion=before)

    assert backend.configure(engine, engine.tf_config).apply_rope_fusion is after


def test_engine_requirements_follow_the_groups(monkeypatch) -> None:
    backend, _ = _backend(monkeypatch, "G1,G3")
    engine = _engine(chunked=False)
    backend.configure(engine, engine.tf_config)
    backend.on_model_built(engine, [])  # nothing to check: AReaL's LM head stays
    assert backend.lm_head_logprobs_fn(engine, F.linear) is None

    backend, _ = _backend(monkeypatch, "G4")
    engine = _engine(chunked=False)
    with pytest.raises(RuntimeError, match="relaxed .* requires enable_chunked_logits=True"):
        backend.configure(engine, engine.tf_config)

    backend, _ = _backend(monkeypatch, "G1")
    engine = _engine(pp=2)
    with pytest.raises(RuntimeError, match="PP > 1"):
        backend.configure(engine, engine.tf_config)

    backend, _ = _backend(monkeypatch, "G2")
    engine = _engine(bridge_cls="megatron-bridge")
    with pytest.raises(RuntimeError, match="megatron-bridge with TP > 1"):
        backend.configure(engine, engine.tf_config)


def test_failed_startup_restores_the_engine(monkeypatch) -> None:
    config = _relaxed("G1,G3")
    backend = AReaLNumericsBackend(config.to_numerics_options())

    def fail(*_args, **_kwargs):
        raise RuntimeError("install failed")

    monkeypatch.setattr(install_module, "initialize_from_environment", fail)
    engine = _engine(rope_fusion=True)
    original = engine.tf_config

    with pytest.raises(RuntimeError, match="install failed"):
        backend.configure(engine, original)

    assert engine.tf_config is original is engine.bridge.config
    assert engine.bridge.extra_args == {}
    assert "RL_KERNEL_GROUPS" not in os.environ


class _Output(NamedTuple):
    logprobs: torch.Tensor
    entropy: torch.Tensor
    vocab_min: torch.Tensor
    vocab_max: torch.Tensor
    vocab_mean: torch.Tensor
    vocab_norm: torch.Tensor


class _LogpOperator:
    backend_id = "rlkernel.linear_logp.bitwise.v1"
    provenance = {"actual_backend": backend_id}

    def __call__(self, request):
        logp = torch.log_softmax(request.logits.float(), dim=-1)
        picked = logp.gather(1, request.target_ids.reshape(-1, 1)).squeeze(1)
        return SimpleNamespace(logp=picked, entropy=-(logp.exp() * logp).sum(-1))


@pytest.mark.parametrize(("groups", "tree"), [("G1,G3,G4", False), ("G2,G4,G5", True)])
def test_lm_head_reduces_natively_without_g5_and_leaves_evidence(monkeypatch, groups, tree) -> None:
    backend, integration = _backend(monkeypatch, groups, **VOCAB)
    integration.install_operator("logp", _LogpOperator())
    reductions = []

    def project(hidden, weight, bias, _group, *, deterministic_collectives=True):
        reductions.append(deterministic_collectives)
        return F.linear(hidden, weight, bias)

    monkeypatch.setattr(backend_module, "strict_tp_lm_head_logits", project)
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _Output)
    weight = torch.randn(128, 8, dtype=torch.bfloat16, requires_grad=True)
    layer = SimpleNamespace(weight=weight, chunked_loss_supported=True)
    engine = _engine()
    backend.configure(engine, engine.tf_config)
    backend.on_model_built(engine, [SimpleNamespace(output_layer=layer)])
    adapter = backend.lm_head_logprobs_fn(engine, F.linear)
    assert isinstance(adapter, ChunkedLMHeadAdapter)

    hidden = torch.randn(5, 8, dtype=torch.bfloat16)
    out = adapter(layer, hidden, weight, torch.arange(5), temperature=1.0, chunk_size=2)
    out.logprobs.sum().backward()

    assert reductions == [tree] * 6  # three chunks forward, three recomputed for backward
    paths = integration.readback()["groups"]["G4"]["subpaths"]
    assert {name: path["call_count"] for name, path in paths.items()} == {
        "lm_head": 3,
        "selected_logp": 3,
    }
    assert all(path["installed_hooks"] for path in paths.values())
    assert paths["lm_head"]["actual_backend"] == "rlkernel.det_gemm.lm_head.v1"


# ------------------------------------------------------------------------ launch


AREAL_CONFIG = """
experiment_name: demo
scheduler: {type: ray}
cluster: {n_nodes: 2, n_gpus_per_node: 4, fileroot: /tmp/areal}
actor:
  backend: megatron:d1p1t4
  path: Qwen/Qwen3-8B
  scheduling_spec:
    - {task_type: worker, gpu: 1, cmd: python3 -m areal.infra.rpc.rpc_server, env_vars: {}}
rollout:
  backend: vllm:d1p1t4
  scheduling_spec:
    - {task_type: worker, gpu: 1, cmd: python3 -m areal.infra.rpc.rpc_server, env_vars: {}}
"""


@pytest.fixture()
def areal_config(tmp_path: Path) -> Path:
    path = tmp_path / "input.yaml"
    path.write_text(AREAL_CONFIG, encoding="utf-8")
    return path


def _prepare(areal_config: Path, tmp_path: Path, **kwargs) -> launch.LaunchPlan:
    options = {
        "mode": "relaxed",
        "readback_dir": str(tmp_path / "readbacks"),
        "work_dir": tmp_path / "work",
        "python": "/opt/python",
        "script": "train.py",
        **kwargs,
    }
    return launch.prepare(areal_config=areal_config, **options)


LAYOUT = {"real_vocab_size": 151643, "canonical_vocab_size": 151936}


def test_launch_writes_one_selection_for_both_sides(areal_config, tmp_path) -> None:
    plan = _prepare(areal_config, tmp_path, groups="G4,G1,G3", **LAYOUT)
    document = yaml.safe_load(plan.yaml_path.read_text(encoding="utf-8"))
    megatron = document["actor"]["megatron"]
    training = ArealConfig.from_mapping(megatron["numerics_options"])
    rollout = document["rollout"]["scheduling_spec"][0]["env_vars"]

    assert plan.injection == "native"  # auto must not pick a strategy without the LM-head hook
    assert plan.groups == ("G1", "G3", "G4") and plan.preset is None
    assert "groups:  G1,G3,G4 (group list, no preset)" in plan.describe()
    assert megatron["enable_chunked_logits"] is True and megatron["lm_head_loss_chunk_size"] > 0
    assert training.groups == plan.groups
    assert rollout["RL_KERNEL_GROUPS"] == plan.environment["RL_KERNEL_GROUPS"] == "G1,G3,G4"
    assert rollout[REAL_VOCAB_ENV] == "151643" and rollout[PADDED_VOCAB_ENV] == "151936"


def test_launch_without_g4_leaves_the_lm_head_settings_alone(areal_config, tmp_path) -> None:
    plan = _prepare(areal_config, tmp_path, groups="G1,G3")
    megatron = yaml.safe_load(plan.yaml_path.read_text())["actor"]["megatron"]

    assert set(megatron) == {"numerics_backend", "numerics_options"}
    assert plan.canonical_tp is None


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({}, "exactly one of"),
        ({"preset": "made-up"}, "unknown group preset"),
        ({"groups": "G1", "injection": "cmd"}, "requires --injection native"),
        ({"groups": "G1", "readback_dir": None}, "requires --readback-dir"),
        ({"groups": "G4"}, "relaxed mode requires both --real-vocab-size"),
        ({"groups": "G1", **LAYOUT}, "without G4 or G5"),
        ({"mode": "strict", "groups": "G1"}, "require mode=relaxed"),
    ],
)
def test_launch_refuses_before_writing_anything(areal_config, tmp_path, options, match) -> None:
    with pytest.raises(SystemExit, match=match):
        _prepare(areal_config, tmp_path, **options)
    assert not (tmp_path / "work").exists()


def test_launch_refuses_relaxed_without_a_megatron_actor(tmp_path) -> None:
    path = tmp_path / "input.yaml"
    path.write_text(AREAL_CONFIG.replace("megatron:d1p1t4", "fsdp:d4p1t1"), encoding="utf-8")
    with pytest.raises(SystemExit, match="relaxed injection requires a Megatron actor"):
        _prepare(path, tmp_path, groups="G1")


def test_off_removes_a_relaxed_configuration(areal_config, tmp_path) -> None:
    relaxed = _prepare(areal_config, tmp_path, groups="G1,G3")
    off = launch.prepare(
        areal_config=relaxed.yaml_path, mode="off", work_dir=tmp_path / "off", script="train.py"
    )
    text = off.yaml_path.read_text(encoding="utf-8")
    assert "rl_kernel" not in text and "RL_KERNEL" not in text


# ----------------------------------------------------------------------- verdict


SUBPATHS = {
    "G1": ("rmsnorm", "rope"),
    "G2": ("qkv_proj", "o_proj", "ffn"),
    "G3": ("attention_core",),
    "G4": ("lm_head", "selected_logp"),
    "G5": ("ffn_collective",),
}
MODULES = {"G2": "ffn", "G3": "attention", "G4": "logp"}


def _worker(config: ArealConfig, target: str, *, fallback=None, silent=None) -> dict:
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration

    integration = FrameworkOperatorIntegration(
        framework="fake", target=target, plan=config.plan, rl_kernel_operators={}
    )
    for name in _enabled(config):
        group = OperatorGroup(name)
        for path in SUBPATHS[name]:
            integration.record_group_hook(group, path, f"fake.{path}")
            if (name, path) == silent:
                continue
            failed = (name, path) == fallback
            integration.record_group_execution(
                group,
                path,
                f"fake.production.{path}" if failed else f"rlkernel.{path}.v1",
                fallback_reason="unsupported shape" if failed else None,
            )
        if name in MODULES:
            integration.record_installed_hook(MODULES[name], "fake")
    return integration.readback()


def _enabled(config: ArealConfig) -> tuple[str, ...]:
    assert config.plan.group_plan is not None
    return tuple(sorted(group.value for group in config.plan.group_plan.enabled_groups))


def _verdict(tmp_path: Path, config: ArealConfig, **workers):
    for target in ("training", "rollout"):
        payload = workers.get(target) or _worker(config, target)
        (tmp_path / f"{target}.json").write_text(json.dumps(payload), encoding="utf-8")
    return check_directory(tmp_path, require_strict=False, expected_groups=_enabled(config))


@pytest.mark.parametrize("groups", ["G1", "G1,G3,G4", "G2,G5", None])
def test_a_run_that_kept_its_groups_is_ready(tmp_path, groups) -> None:
    verdict = _verdict(tmp_path, _relaxed(groups))
    assert verdict.ok, verdict.failures()
    assert verdict.deviations() == []


def test_a_recorded_fallback_is_a_deviation_not_a_failure(tmp_path) -> None:
    config = _relaxed("G1,G3")
    verdict = _verdict(
        tmp_path, config, rollout=_worker(config, "rollout", fallback=("G1", "rope"))
    )
    assert verdict.ok, verdict.failures()
    assert verdict.deviations() == ["rollout.json (rollout): G1.rope fell back: unsupported shape"]


def test_a_group_missing_on_one_side_fails(tmp_path) -> None:
    config = _relaxed("G1,G3")
    verdict = _verdict(
        tmp_path,
        config,
        training=_worker(config, "training", silent=("G1", "rope")),
        rollout=_worker(_relaxed("G1"), "rollout"),
    )
    failures = "\n".join(verdict.failures())
    assert "G1.rope never ran" in failures
    assert "worker enabled groups ['G1'], launched ['G1', 'G3']" in failures


def test_a_native_group_must_stay_native() -> None:
    config = _relaxed("G1,G3")
    payload = _worker(_relaxed("G1,G2,G3"), "training")
    payload["groups"]["G2"]["enabled"] = False
    issues, _ = group_evidence(payload, _enabled(config))
    assert issues == ["native group G2 ran RL-Kernel: ffn, o_proj, qkv_proj"]


def test_a_readback_without_groups_is_no_evidence() -> None:
    assert group_evidence({"operators": {}}, ("G1",)) == (["no operator-group evidence"], [])


@pytest.mark.parametrize(("fallback", "code"), [(None, 0), (("G1", "rope"), 0), ("silent", 1)])
def test_exit_code_and_report(areal_config, tmp_path, capsys, fallback, code) -> None:
    plan = _prepare(areal_config, tmp_path, groups="G1,G3")
    plan = launch.LaunchPlan(**{**vars(plan), "expected_worker_counts": {}})
    config = _relaxed("G1,G3")
    kwargs = {"silent": ("G3", "attention_core")} if fallback == "silent" else {}
    if isinstance(fallback, tuple):
        kwargs = {"fallback": fallback}

    def run(_command, env):
        directory = Path(env["RL_KERNEL_READBACK_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        for target in ("training", "rollout"):
            payload = json.dumps(_worker(config, target, **kwargs))
            (directory / f"{target}.json").write_text(payload, encoding="utf-8")
        return 0

    assert launch.execute(plan, run=run) == code
    streams = capsys.readouterr()
    assert ("relaxed-ready" in streams.out) is (code == 0)
    assert ("deviated from its groups" in streams.err) is isinstance(fallback, tuple)
