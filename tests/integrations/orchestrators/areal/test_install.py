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

import dataclasses
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.integrations.common.state import (
    clear_active_integration,
    get_active_integration,
    set_active_integration,
)
from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.integrations.orchestrators.areal import install as install_module
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_TP_FIELD,
    CANONICAL_VOCAB_FIELD,
    MODE_ENV,
    MODE_FIELD,
    PADDED_VOCAB_ENV,
    READBACK_ENV,
    READBACK_FIELD,
    REAL_VOCAB_ENV,
    REAL_VOCAB_FIELD,
    ArealConfig,
)
from rl_engine.integrations.orchestrators.areal.install import (
    EXPORTED_ENVIRON,
    PROVIDER_STRICT_ENV,
    assert_installation_ready,
    export_rollout_environment,
    export_runtime_environment,
    install_from_config,
)
from rl_engine.runtime.plan import Implementation, IntegrationPlan

CASE_ENVS = ("RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE")
EXPORTED = (*EXPORTED_ENVIRON, READBACK_ENV)


def _fake_ffn_class(name: str) -> type:
    """A fresh MLP-shaped class per test; the installer patches it in place."""

    def forward(self, hidden_states, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        return hidden_states

    return type(name, (), {"forward": forward, "__module__": "fake_megatron.mlp"})


class _Installed:
    """Stands in for a Megatron integration whose hooked routes are exactly ``hooks``."""

    def __init__(self, plan, *hooks: str) -> None:  # noqa: ANN001
        self._payload = {
            "framework": "megatron",
            "target": "training",
            "plan": plan.to_dict(),
            "installed_hooks": {module: f"stub.{module}" for module in hooks},
            "fallbacks": [],
            "profile_calls": {},
            "operators": {},
        }

    def readback(self) -> dict:
        return self._payload


@pytest.fixture(autouse=True)
def clean_state() -> Iterator[None]:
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


def _strict(tmp_path: Path) -> ArealConfig:
    return ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})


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
    config = _strict(tmp_path)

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
    config = _strict(tmp_path)

    result = install_module.install_from_config(config, attention_classes=(), ffn_classes=())

    assert isinstance(result, _Stub)
    plan = seen["plan"]
    assert isinstance(plan, IntegrationPlan)
    assert {module: case.case_id for module, case in plan.cases.items()} == {
        "attention": "R/R",
        "ffn": "R/R",
        "logp": "R/R",
    }


def test_export_runtime_environment_is_idempotent(tmp_path: Path) -> None:
    config = _strict(tmp_path)

    export_runtime_environment(config)
    first = {name: os.environ.get(name) for name in EXPORTED}
    export_runtime_environment(config)

    assert {name: os.environ.get(name) for name in EXPORTED} == first


def test_reinstalling_an_equivalent_config_leaves_environment_untouched(tmp_path: Path) -> None:
    config = _observe(tmp_path)
    ffn_class = _fake_ffn_class("MLP")

    first = install_from_config(config, attention_classes=(), ffn_classes=(ffn_class,))
    os.environ[READBACK_ENV] = str(tmp_path / "untouched")
    before = {name: os.environ.get(name) for name in EXPORTED}

    assert install_from_config(_observe(tmp_path)) is first
    assert {name: os.environ.get(name) for name in EXPORTED} == before


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "observe"},
        {"plan": ArealConfig.from_mapping({MODE_FIELD: "off"}).plan},
        {"readback_dir": "/tmp/conflicting-path"},
        {"canonical_tp": 4},
        {"canonical_vocab_size": 256},
        {"real_vocab_size": 101},
    ],
)
def test_colocated_install_refuses_conflicting_config(
    change: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = dataclasses.replace(
        _strict(tmp_path), canonical_tp=2, canonical_vocab_size=128, real_vocab_size=100
    )

    def initialize(_args):
        integration = MegatronIntegration(config.plan, rl_kernel_operators={})
        set_active_integration("megatron", integration)
        for module in ("attention", "ffn", "logp"):
            integration.record_installed_hook(module, f"stub.{module}")
        return integration

    monkeypatch.setattr(install_module, "initialize_from_environment", initialize)
    first = install_from_config(config)
    before = {name: os.environ.get(name) for name in EXPORTED}

    with pytest.raises(RuntimeError, match="active with a different AReaL configuration"):
        install_from_config(dataclasses.replace(config, **change))

    assert get_active_integration("megatron") is first
    assert {name: os.environ.get(name) for name in EXPORTED} == before


def test_clearing_the_integration_allows_a_different_config(tmp_path: Path) -> None:
    first = install_from_config(_observe(tmp_path), attention_classes=(), ffn_classes=())
    clear_active_integration("megatron")

    second = install_from_config(_observe(tmp_path / "new"), attention_classes=(), ffn_classes=())

    assert second is not first
    assert os.environ[READBACK_ENV] == str(tmp_path / "new")


def test_install_rejects_an_active_integration_without_areal_config(tmp_path: Path) -> None:
    config = _observe(tmp_path)
    integration = MegatronIntegration(config.plan, rl_kernel_operators={})
    set_active_integration("megatron", integration)

    with pytest.raises(RuntimeError, match="installed=None"):
        install_from_config(config)

    assert get_active_integration("megatron") is integration
    assert READBACK_ENV not in os.environ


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
    config = _strict(tmp_path)

    with pytest.raises(RuntimeError, match="no supported class"):
        install_module.install_from_config(config, attention_classes=(), ffn_classes=())

    assert os.environ["RL_KERNEL_MODE"] == "off"
    assert os.environ[PROVIDER_STRICT_ENV] == "0"
    # The case variables were never set before the attempt, so they must be gone.
    for name in CASE_ENVS + (READBACK_ENV,):
        assert name not in os.environ, name


def test_a_failed_install_does_not_leave_the_vocab_pair_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rl_engine.integrations.orchestrators.areal.install as install_module

    def exploding(plan, **kwargs):  # noqa: ANN001, ANN003
        raise RuntimeError("no supported class was found")

    monkeypatch.setattr(install_module, "install_megatron_integration", exploding)
    config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "strict",
            READBACK_FIELD: str(tmp_path),
            REAL_VOCAB_FIELD: 151643,
            CANONICAL_VOCAB_FIELD: 151936,
        }
    )

    with pytest.raises(RuntimeError, match="no supported class"):
        install_from_config(config, attention_classes=(), ffn_classes=())

    assert REAL_VOCAB_ENV not in os.environ
    assert PADDED_VOCAB_ENV not in os.environ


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


def test_startup_assertion_checks_the_configured_plan() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})
    native_plan = ArealConfig.from_mapping({MODE_FIELD: "off"}).plan

    with pytest.raises(RuntimeError, match="installed Megatron plan does not match"):
        assert_installation_ready(config, _Installed(native_plan))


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


def test_a_deferred_logp_hook_is_not_asserted_upfront() -> None:
    """A host that binds the LM-head function after the build vouches for the rest only."""
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    assert_installation_ready(
        config, _Installed(config.plan, "attention", "ffn"), expected_modules=("attention", "ffn")
    )


def test_the_upfront_assertion_still_names_a_route_that_was_not_installed() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match="selected route\\(s\\) not installed: attention"):
        assert_installation_ready(
            config, _Installed(config.plan, "ffn", "logp"), expected_modules=("attention", "ffn")
        )


def test_the_upfront_assertion_narrows_the_selected_routes_and_never_adds_one() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "observe", READBACK_FIELD: "/tmp/r"})

    assert_installation_ready(
        config, _Installed(config.plan), expected_modules=("attention", "ffn")
    )


def test_install_asserts_the_logp_hook_unless_the_caller_defers_it(monkeypatch) -> None:
    import rl_engine.integrations.orchestrators.areal.install as install_module

    seen: list[dict] = []

    def installer(plan, **kwargs):  # noqa: ANN001, ANN003
        seen.append(kwargs)
        return _Installed(plan, "attention", "ffn")

    monkeypatch.setattr(install_module, "install_megatron_integration", installer)
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match="not installed: logp"):
        install_from_config(config, attention_classes=(), ffn_classes=())
    install_from_config(config, attention_classes=(), ffn_classes=(), assert_logp_hook=False)

    # Either way the installer saw the default call: no extra keyword of its own.
    assert seen == [
        {"attention_classes": (), "ffn_classes": ()},
        {"attention_classes": (), "ffn_classes": ()},
    ]


def test_installer_overrides_reach_the_installer_only_when_set(monkeypatch) -> None:
    import rl_engine.integrations.orchestrators.areal.install as install_module

    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})
    seen: list[dict] = []

    def recorder(_plan_or_args, **kwargs):  # noqa: ANN001, ANN003
        seen.append(kwargs)
        return _Installed(config.plan, "attention", "ffn", "logp")

    monkeypatch.setattr(install_module, "install_megatron_integration", recorder)
    monkeypatch.setattr(install_module, "initialize_from_environment", recorder)

    install_from_config(config, attention_classes=(), ffn_classes=())
    install_from_config(config)
    install_from_config(config, patch_logp_output_layer=False, hook_logp_id="lm_head")

    assert seen == [
        {"attention_classes": (), "ffn_classes": ()},
        {},
        {"patch_logp_output_layer": False, "hook_logp_id": "lm_head"},
    ]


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


@pytest.mark.parametrize("real", [151643, 151936])
def test_strict_publishes_the_vocab_pair(tmp_path: Path, real: int) -> None:
    config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "strict",
            READBACK_FIELD: str(tmp_path),
            REAL_VOCAB_FIELD: real,
            CANONICAL_VOCAB_FIELD: 151936,
        }
    )

    export_runtime_environment(config)

    assert os.environ[REAL_VOCAB_ENV] == str(real)
    assert os.environ[PADDED_VOCAB_ENV] == "151936"


def test_a_mode_without_strict_kernels_clears_a_stale_vocab_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(REAL_VOCAB_ENV, "151643")
    monkeypatch.setenv(PADDED_VOCAB_ENV, "151936")

    export_runtime_environment(_observe(tmp_path))

    assert REAL_VOCAB_ENV not in os.environ
    assert PADDED_VOCAB_ENV not in os.environ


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


@pytest.mark.parametrize("real", [151643, 151936])
def test_the_rollout_channel_carries_the_vocab_pair(tmp_path: Path, real: int) -> None:
    config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "strict",
            READBACK_FIELD: str(tmp_path),
            REAL_VOCAB_FIELD: real,
            CANONICAL_VOCAB_FIELD: 151936,
        }
    )

    values = export_rollout_environment(config)

    assert values[REAL_VOCAB_ENV] == str(real)
    assert values[PADDED_VOCAB_ENV] == "151936"


def test_a_strict_run_without_a_real_vocabulary_exports_no_vocab_pair(tmp_path: Path) -> None:
    config = ArealConfig.from_mapping(
        {MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path), CANONICAL_VOCAB_FIELD: 151936}
    )

    values = export_rollout_environment(config)

    assert REAL_VOCAB_ENV not in values
    assert PADDED_VOCAB_ENV not in values


def test_the_rollout_channel_refuses_a_real_vocabulary_without_its_padded_one() -> None:
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", REAL_VOCAB_FIELD: 151643})

    with pytest.raises(ValueError, match="needs rl_kernel_canonical_vocab_size"):
        export_rollout_environment(config)


@pytest.mark.parametrize("real, padded", [(0, 10), (-1, 10), (12, 10), (8, 11)])
def test_the_rollout_channel_refuses_a_pair_the_lm_head_cannot_shard(
    real: int, padded: int
) -> None:
    """``from_mapping`` refuses such a pair first; one built by hand must not slip past."""
    config = dataclasses.replace(
        ArealConfig.from_mapping({MODE_FIELD: "strict"}),
        real_vocab_size=real,
        canonical_vocab_size=padded,
    )

    with pytest.raises(ValueError, match="positive and at most the even"):
        export_rollout_environment(config)


def test_an_observe_run_carries_no_vocab_pair(tmp_path: Path) -> None:
    """Observe patches no LM head, so even a hand-built pair exports none of itself."""
    config = dataclasses.replace(
        _observe(tmp_path), real_vocab_size=151643, canonical_vocab_size=151936
    )

    values = export_rollout_environment(config)

    assert REAL_VOCAB_ENV not in values
    assert PADDED_VOCAB_ENV not in values
