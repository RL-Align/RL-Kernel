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

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.integrations.common.state import (
    clear_active_integration,
    get_active_integration,
)
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_TP_FIELD,
    CANONICAL_VOCAB_FIELD,
    MODE_ENV,
    MODE_FIELD,
    READBACK_ENV,
    READBACK_FIELD,
    ArealConfig,
)
from rl_engine.integrations.orchestrators.areal.install import (
    PROVIDER_STRICT_ENV,
    assert_installation_ready,
    export_rollout_environment,
    export_runtime_environment,
    install_from_config,
)
from rl_engine.runtime.plan import Implementation

CASE_ENVS = ("RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE")
EXPORTED = ("RL_KERNEL_MODE", PROVIDER_STRICT_ENV, *CASE_ENVS, READBACK_ENV)


def _fake_ffn_class(name: str) -> type:
    """A fresh MLP-shaped class per test; the installer patches it in place."""

    def forward(self, hidden_states, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        return hidden_states

    return type(name, (), {"forward": forward, "__module__": "fake_megatron.mlp"})


@pytest.fixture(autouse=True)
def clean_state() -> None:
    """Isolate process state both ways.

    ``install_from_config`` writes ``os.environ`` directly (that is the point),
    so the fixture snapshots and restores the names it touches instead of relying
    on another test's cleanup.
    """
    watched = (MODE_ENV, *EXPORTED)
    saved = {name: os.environ.pop(name, None) for name in watched}
    clear_active_integration("megatron")
    yield
    clear_active_integration("megatron")
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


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

    class _Stub:
        """Stands in for the Megatron integration: records the plan, reports hooks."""

        def __init__(self, plan) -> None:  # noqa: ANN001
            self._plan = plan

        def readback(self):  # noqa: ANN201
            hooks = {
                module: f"stub.{module}"
                for module, case in self._plan.cases.items()
                if case.implementation_for("training") is Implementation.RL_KERNEL
            }
            return {
                "framework": "megatron",
                "target": "training",
                "plan": self._plan.to_dict(),
                "installed_hooks": hooks,
                "fallbacks": [],
                "profile_calls": {},
                "operators": {},
            }

    def recorder(plan, **kwargs):  # noqa: ANN001, ANN003
        seen["plan"] = plan
        seen["kwargs"] = kwargs
        return _Stub(plan)

    monkeypatch.setattr(install_module, "install_megatron_integration", recorder)
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})

    result = install_module.install_from_config(config, attention_classes=(), ffn_classes=())

    assert isinstance(result, _Stub)
    plan = seen["plan"]
    assert {module: case.case_id for module, case in plan.cases.items()} == {
        "attention": "R/R",
        "ffn": "R/R",
        "logp": "R/R",
    }


def test_export_runtime_environment_is_idempotent(tmp_path: Path) -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})

    export_runtime_environment(config)
    first = {name: os.environ[name] for name in EXPORTED}
    export_runtime_environment(config)

    assert {name: os.environ[name] for name in EXPORTED} == first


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


def test_startup_assertion_passes_when_every_selected_route_is_installed() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    class _Ready:
        def readback(self):  # noqa: ANN201
            return {
                "framework": "megatron",
                "target": "training",
                "plan": config.plan.to_dict(),
                "installed_hooks": {"attention": "a", "ffn": "f", "logp": "l"},
                "fallbacks": [],
                "profile_calls": {},
                "operators": {},
            }

    assert_installation_ready(config, _Ready())


def test_startup_assertion_names_the_route_that_was_not_installed() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    class _Missing:
        def readback(self):  # noqa: ANN201
            return {
                "framework": "megatron",
                "target": "training",
                "plan": config.plan.to_dict(),
                "installed_hooks": {"attention": "a", "ffn": "f"},
                "fallbacks": [],
                "profile_calls": {},
                "operators": {},
            }

    with pytest.raises(RuntimeError, match="selected route\\(s\\) not installed: logp"):
        assert_installation_ready(config, _Missing())


def test_startup_assertion_rejects_an_enabled_run_that_installed_nothing() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match="nothing was installed"):
        assert_installation_ready(config, None)


def test_a_missing_megatron_module_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    """A strict install on an older megatron must say what is missing, not just fail."""
    from rl_engine.integrations.orchestrators.areal import install

    monkeypatch.setattr(
        install,
        "initialize_from_environment",
        lambda args: (_ for _ in ()).throw(
            ModuleNotFoundError(
                "No module named 'megatron.core.transformer.linear_cross_entropy'",
                name="megatron.core.transformer.linear_cross_entropy",
            )
        ),
    )
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match="linear_cross_entropy"):
        install.install_from_config(config)


def test_strict_publishes_the_canonical_tree(tmp_path: Path) -> None:
    config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "strict",
            READBACK_FIELD: str(tmp_path),
            CANONICAL_TP_FIELD: 4,
            CANONICAL_VOCAB_FIELD: 151936,
        }
    )

    export_runtime_environment(config)

    assert os.environ[CANONICAL_TP_ENV] == "4"
    assert os.environ[CANONICAL_VOCAB_ENV] == "151936"


def test_a_mode_without_strict_kernels_clears_a_stale_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sites default to their own TP, so an inherited value must not survive."""
    monkeypatch.setenv(CANONICAL_TP_ENV, "8")

    export_runtime_environment(_observe(tmp_path))

    assert CANONICAL_TP_ENV not in os.environ


def test_the_rollout_channel_carries_the_same_tree(tmp_path: Path) -> None:
    config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "strict",
            READBACK_FIELD: str(tmp_path),
            CANONICAL_TP_FIELD: 4,
            CANONICAL_VOCAB_FIELD: 151936,
        }
    )

    values = export_rollout_environment(config)

    assert values[CANONICAL_TP_ENV] == "4"
    assert values[CANONICAL_VOCAB_ENV] == "151936"


def test_an_off_run_exports_no_tree() -> None:
    assert export_rollout_environment(ArealConfig.from_environment()) == {}
