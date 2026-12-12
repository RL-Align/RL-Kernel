# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Installation coverage for the AReaL orchestrator integration.

The routing assertions inject their own Megatron-shaped classes, so these tests
run on a CPU box with no Megatron checkout: they pin what this module owns --
off is a no-op, strict publishes all three switches before patching anything,
observe publishes the switches that mean "native" while still recording
evidence, and an unsupported route fails closed instead of falling back.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime
from rl_engine.integrations.orchestrators.areal import install as areal_install
from rl_engine.integrations.orchestrators.areal.config import (
    MODE_ENV,
    MODE_FIELD,
    READBACK_ENV,
    READBACK_FIELD,
    ArealConfig,
)
from rl_engine.integrations.orchestrators.areal.install import (
    EXPORTED_ENVIRON,
    PROVIDER_STRICT_ENV,
    export_runtime_environment,
    install_from_config,
)

CASE_ENVS = ("RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE")
EXPORTED = EXPORTED_ENVIRON


def _fake_ffn_class(name: str) -> type:
    """A fresh MLP-shaped class per test; the installer patches it in place."""

    def forward(self, hidden_states, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        return hidden_states

    return type(name, (), {"forward": forward, "__module__": "fake_megatron.mlp"})


@pytest.fixture(autouse=True)
def clean_state(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_active_integration("megatron")
    for name in (MODE_ENV, *EXPORTED):
        monkeypatch.delenv(name, raising=False)
    yield
    clear_active_integration("megatron")


def _observe(tmp_path: Path, **extra) -> ArealConfig:
    return ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: str(tmp_path), **extra})


def test_off_install_is_a_no_op() -> None:
    config = ArealConfig.from_environment()

    assert install_from_config(config) is None
    assert get_active_integration("megatron") is None
    # Nothing was exported, so a child process cannot inherit a route either.
    for name in EXPORTED:
        assert name not in os.environ, name


def test_off_install_refuses_when_an_integration_is_already_active(tmp_path: Path) -> None:
    install_from_config(
        _observe(tmp_path), attention_classes=(), ffn_classes=(_fake_ffn_class("MLP"),)
    )

    with pytest.raises(RuntimeError, match="off but a Megatron integration is already active"):
        install_from_config(ArealConfig.from_environment())


def test_observe_publishes_native_switches_and_records_evidence(tmp_path: Path) -> None:
    integration = install_from_config(
        _observe(tmp_path), attention_classes=(), ffn_classes=(_fake_ffn_class("MLP"),)
    )

    assert integration is not None
    assert os.environ["RL_KERNEL_MODE"] == "off"
    assert os.environ[PROVIDER_STRICT_ENV] == "0"
    assert os.environ["RL_KERNEL_FFN_CASE"] == "P/P"
    assert os.environ[READBACK_ENV] == str(tmp_path)
    records = sorted(tmp_path.glob("megatron-training-*.json"))
    assert len(records) == 1
    payload = json.loads(records[0].read_text(encoding="utf-8"))
    assert payload["plan"]["cases"]["ffn"]["training_implementation"] == "production"


def test_strict_publishes_all_three_switches(tmp_path: Path) -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})

    export_runtime_environment(config)

    assert os.environ["RL_KERNEL_MODE"] == "strict"
    assert os.environ[PROVIDER_STRICT_ENV] == "1"
    for name in CASE_ENVS:
        assert os.environ[name] == "R/R", name
    assert os.environ[READBACK_ENV] == str(tmp_path)


def test_strict_install_forwards_the_all_rl_kernel_plan(tmp_path: Path, monkeypatch) -> None:
    """What this module owns in strict mode is handing the all-R/R plan to the installer.

    A real strict install needs a Megatron checkout and the compiled ``_C``
    extension (attention and logp route through them), so the installer itself is
    replaced here; its own behaviour is covered by the Megatron runtime tests.
    """
    import rl_engine.integrations.orchestrators.areal.install as install_module

    seen: dict[str, object] = {}
    sentinel = object()

    def recorder(plan, **kwargs):  # noqa: ANN001, ANN003
        seen["plan"] = plan
        seen["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(install_module, "install_megatron_integration", recorder)
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})

    result = install_module.install_from_config(config, attention_classes=(), ffn_classes=())

    assert result is sentinel
    plan = seen["plan"]
    assert {module: case.case_id for module, case in plan.cases.items()} == {
        "attention": "R/R",
        "ffn": "R/R",
        "logp": "R/R",
    }


def test_export_runtime_environment_is_idempotent(tmp_path: Path) -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})

    export_runtime_environment(config)
    first = {name: os.environ.get(name) for name in EXPORTED}
    export_runtime_environment(config)

    assert {name: os.environ.get(name) for name in EXPORTED} == first


def test_reinstalling_the_same_plan_returns_the_existing_integration(tmp_path: Path) -> None:
    config = _observe(tmp_path)
    ffn_class = _fake_ffn_class("MLP")

    first = install_from_config(config, attention_classes=(), ffn_classes=(ffn_class,))
    second = install_from_config(config, attention_classes=(), ffn_classes=(ffn_class,))

    assert first is second


def test_reinstalling_with_another_plan_is_an_error(tmp_path: Path) -> None:
    ffn_class = _fake_ffn_class("MLP")
    install_from_config(_observe(tmp_path), attention_classes=(), ffn_classes=(ffn_class,))
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})

    with pytest.raises(RuntimeError, match="already installed with another plan"):
        install_from_config(strict, attention_classes=(), ffn_classes=(ffn_class,))


def test_strict_fails_closed_when_a_selected_group_has_no_supported_class() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match="no supported class was found"):
        install_from_config(config, attention_classes=(), ffn_classes=())

    # Fail closed means nothing was registered for a later caller to trip over.
    assert get_active_integration("megatron") is None


def test_a_failed_install_restores_the_environment(tmp_path: Path, monkeypatch) -> None:
    """Fail-closed must not leave the process advertising routes it never installed."""
    import rl_engine.integrations.orchestrators.areal.install as install_module

    monkeypatch.setenv("RL_KERNEL_MODE", "off")
    monkeypatch.setenv(PROVIDER_STRICT_ENV, "0")

    def exploding(plan, **kwargs):  # noqa: ANN001, ANN003
        raise RuntimeError("no supported class was found")

    monkeypatch.setattr(install_module, "install_megatron_integration", exploding)
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})

    with pytest.raises(RuntimeError, match="no supported class"):
        install_module.install_from_config(config, attention_classes=(), ffn_classes=())

    assert os.environ["RL_KERNEL_MODE"] == "off"
    assert os.environ[PROVIDER_STRICT_ENV] == "0"
    # The case variables were never set before the attempt, so they must be gone.
    for name in CASE_ENVS + (READBACK_ENV,):
        assert name not in os.environ, name


def test_a_successful_install_keeps_the_exported_environment(tmp_path: Path) -> None:
    """The rollback must only fire on failure.

    A full strict install needs Megatron and the compiled ``_C`` extension, so the
    success path is exercised in observe mode: its switches are native, but the
    export must survive exactly the same way.
    """
    config = _observe(tmp_path)

    install_from_config(config, attention_classes=(), ffn_classes=(_fake_ffn_class("MLP"),))

    assert os.environ["RL_KERNEL_MODE"] == "off"
    assert os.environ[PROVIDER_STRICT_ENV] == "0"
    for name in CASE_ENVS:
        assert os.environ[name] == "P/P"


@pytest.fixture
def strict_install_classes(monkeypatch):
    attention = _fake_ffn_class("Attention")
    ffn = _fake_ffn_class("MLP")
    head = _fake_ffn_class("LinearCrossEntropyModule")
    patch_head = megatron_runtime._patch_strict_logp_output_layer
    monkeypatch.setattr(
        megatron_runtime, "_patch_strict_logp_output_layer", lambda: patch_head(head)
    )
    monkeypatch.setattr(megatron_runtime, "_patch_strict_attention_projections", lambda: None)
    monkeypatch.setattr(megatron_runtime, "_patch_strict_rocm_rope", lambda: None)
    monkeypatch.setattr(megatron_runtime, "_patch_strict_te_rms_norm", lambda: None)
    return attention, ffn, head


def test_off_clears_stale_exports_before_a_strict_install(
    tmp_path, monkeypatch, strict_install_classes
):
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})
    export_runtime_environment(strict)
    monkeypatch.setenv(READBACK_ENV, "stale/relative")
    for name in EXPORTED_ENVIRON:
        monkeypatch.setenv(name, os.environ.get(name, "stale"))

    assert install_from_config(ArealConfig.from_mapping({MODE_FIELD: "off"})) is None
    assert all(name not in os.environ for name in EXPORTED_ENVIRON)

    attention, ffn, _ = strict_install_classes
    active = install_from_config(strict, attention_classes=(attention,), ffn_classes=(ffn,))
    published = {name: os.environ.get(name) for name in EXPORTED_ENVIRON}
    assert published["RL_KERNEL_MODE"] == "strict"

    with pytest.raises(RuntimeError, match="off but a Megatron integration is already active"):
        install_from_config(ArealConfig.from_mapping({MODE_FIELD: "off"}))

    assert get_active_integration("megatron") is active
    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == published


def test_partially_failed_export_restores_all_managed_values(tmp_path, monkeypatch):
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})
    monkeypatch.setenv(EXPORTED_ENVIRON[0], "")
    monkeypatch.setenv(EXPORTED_ENVIRON[-1], "previous")
    before = {name: os.environ.get(name) for name in EXPORTED_ENVIRON}
    failure = ValueError("partial export")

    apply_environment_updates = areal_install.apply_environment_updates

    def fail_export(environment, updates):
        if updates == before:
            apply_environment_updates(environment, updates)
            return
        for name in updates:
            environment[name] = "partial"
        raise failure

    monkeypatch.setattr(areal_install, "apply_environment_updates", fail_export)
    with pytest.raises(ValueError) as caught:
        install_from_config(strict)
    assert caught.value is failure
    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == before
    assert get_active_integration("megatron") is None


@pytest.mark.parametrize("failure_step", ["class-patch", "initialize"])
def test_failed_real_install_can_retry_on_the_same_classes(
    tmp_path, monkeypatch, strict_install_classes, failure_step
):
    from rl_engine.integrations.common import runtime as common_runtime

    strict = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})
    attention, ffn, head = strict_install_classes
    snapshot = {cls: dict(vars(cls)) for cls in strict_install_classes}
    monkeypatch.setenv("RL_KERNEL_MODE", "previous")
    monkeypatch.setenv(READBACK_ENV, "previous/relative")
    before = {name: os.environ.get(name) for name in EXPORTED_ENVIRON}
    monkeypatch.setattr(megatron_runtime, "_discover_attention_classes", lambda: (attention,))
    monkeypatch.setattr(megatron_runtime, "_discover_ffn_classes", lambda: (ffn,))
    monkeypatch.setattr(megatron_runtime, "_install_torch_dist_object_compatibility", lambda: None)
    patch_forward = megatron_runtime._patch_forward
    failure = RuntimeError("startup interrupted after patching")
    registered = []
    register = common_runtime.atexit.register

    def track_callback(callback):
        if isinstance(getattr(callback, "__self__", None), megatron_runtime.MegatronIntegration):
            registered.append(callback)
        return register(callback)

    monkeypatch.setattr(common_runtime.atexit, "register", track_callback)

    def fail_after_patch(cls, **kwargs):
        patch_forward(cls, **kwargs)
        assert cls is attention
        assert cls.forward is not snapshot[attention]["forward"]
        raise failure

    def fail_precompile(_args):
        assert attention.forward is not snapshot[attention]["forward"]
        assert ffn.forward is not snapshot[ffn]["forward"]
        assert head.forward is not snapshot[head]["forward"]
        raise failure

    with monkeypatch.context() as scoped:
        if failure_step == "class-patch":
            scoped.setattr(megatron_runtime, "_patch_forward", fail_after_patch)
        else:
            scoped.setattr(
                megatron_runtime, "_precompile_strict_attention_training", fail_precompile
            )
        with pytest.raises(RuntimeError) as caught:
            install_from_config(strict)

    assert caught.value is failure
    assert get_active_integration("megatron") is None
    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == before
    assert all(dict(vars(cls)) == attributes for cls, attributes in snapshot.items())
    assert registered == []
    assert list(tmp_path.iterdir()) == []

    assert install_from_config(strict) is get_active_integration("megatron")
    assert all(cls.forward is not attrs["forward"] for cls, attrs in snapshot.items())
    assert len(registered) == 1
    assert len(list(tmp_path.glob("megatron-training-*.json"))) == 1


def test_swallowed_nested_failure_restores_only_the_nested_savepoint():
    class Patched:
        outer = "before"
        inner = "before"

    with megatron_runtime.megatron_install_transaction() as outer:
        outer.patch_attribute(Patched, "outer", "installed")
        with pytest.raises(RuntimeError, match="inner failed"):
            with megatron_runtime.megatron_install_transaction() as inner:
                inner.patch_attribute(Patched, "outer", "inner change")
                inner.patch_attribute(Patched, "inner", "inner change")
                raise RuntimeError("inner failed")
        assert Patched.inner == "before"
        assert Patched.outer == "installed"

    assert (Patched.outer, Patched.inner) == ("installed", "before")


def test_outer_failure_restores_all_exports_cleared_by_off(monkeypatch):
    for index, name in enumerate(EXPORTED_ENVIRON):
        if index % 2 == 0:
            monkeypatch.setenv(name, "" if index == 0 else f"previous-{index}")
    before = {name: os.environ.get(name) for name in EXPORTED_ENVIRON}
    with pytest.raises(RuntimeError, match="outer failed"):
        with megatron_runtime.megatron_install_transaction():
            install_from_config(ArealConfig.from_mapping({MODE_FIELD: "off"}))
            assert all(name not in os.environ for name in EXPORTED_ENVIRON)
            raise RuntimeError("outer failed")
    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == before


def test_explicit_null_readback_clears_stale_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(READBACK_ENV, str(tmp_path))
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: None})
    assert config.readback_dir is None
    export_runtime_environment(config)
    assert "RL_KERNEL_READBACK_DIR" not in os.environ


def test_observe_clears_stale_strict_layout(monkeypatch, tmp_path):
    keys = ("RL_KERNEL_STRICT_CANONICAL_TP", "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE")
    for key in keys:
        monkeypatch.setenv(key, "8")
    export_runtime_environment(_observe(tmp_path))
    assert all(key not in os.environ for key in keys)


@pytest.mark.parametrize(
    "missing",
    ["megatron.core.transformer.linear_cross_entropy", "transformer_engine"],
)
def test_optional_logp_module_does_not_hide_a_missing_dependency(monkeypatch, missing):
    import builtins

    module = "megatron.core.transformer.linear_cross_entropy"
    real_import = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name == module:
            raise ModuleNotFoundError(f"No module named {missing}", name=missing)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_module)
    if missing == module:
        monkeypatch.setattr(megatron_runtime, "_patch_layer_alignment_diagnostics", lambda: None)
        plan = _logp_only_plan()
        integration = megatron_runtime.install_megatron_integration(
            plan, attention_classes=(), ffn_classes=()
        )
        hook = integration.readback()["installed_hooks"]["logp"]
        assert "LinearCrossEntropyModule" not in hook
        assert hook.endswith("linear_logp_provider.provider")
    else:
        with pytest.raises(ModuleNotFoundError) as caught:
            megatron_runtime._patch_strict_logp_output_layer()
        assert caught.value.name == missing


def _logp_only_plan():
    from rl_engine.runtime.plan import IntegrationPlan

    return IntegrationPlan.from_case_ids(logp="R/R")


def test_readback_write_failure_preserves_active_hook(monkeypatch, tmp_path):
    integration = install_from_config(_observe(tmp_path), attention_classes=(), ffn_classes=())
    integration.record_installed_hook("logp", "previous")
    readback = next(tmp_path.glob("megatron-training-*.json"))
    before = readback.read_bytes()

    def fail_write(*args):
        raise OSError("readback failed")

    monkeypatch.setattr(Path, "replace", fail_write)
    with pytest.raises(OSError, match="readback failed"):
        integration.record_installed_hook("logp", "replacement")
    assert integration.readback()["installed_hooks"]["logp"] == "previous"
    assert readback.read_bytes() == before
    assert list(tmp_path.iterdir()) == [readback]


def test_rollback_cleans_only_attempt_owned_readback_directories(monkeypatch, tmp_path):
    target = tmp_path / "parent" / "nested"
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(target))

    def fail_write(*args):
        raise OSError("readback failed")

    monkeypatch.setattr(Path, "replace", fail_write)
    with pytest.raises(OSError, match="readback failed"):
        install_from_config(_observe(target), attention_classes=(), ffn_classes=())
    assert get_active_integration("megatron") is None
    assert tmp_path.is_dir()
    assert not target.parent.exists()
