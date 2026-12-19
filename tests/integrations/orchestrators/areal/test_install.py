# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Installation coverage for the AReaL orchestrator integration.

The routing assertions inject their own Megatron-shaped classes, so these tests
run on a CPU box with no Megatron checkout: they pin what this module owns --
off exports the off selection (mode=off, every group native) and removes the
strict-only toggles, strict publishes every switch before patching anything,
observe publishes its own mode with native cases plus the consistency
selection while still recording evidence, and an unsupported route fails
closed instead of falling back.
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
from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime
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
    VLLM_INTEGRATION_ENV,
    assert_installation_ready,
    export_rollout_environment,
    export_runtime_environment,
    install_from_config,
)
from rl_engine.runtime.consistency import (
    CONSISTENCY_ENV,
    ConsistencyMode,
    consistency_selection_from_environment,
    resolve_consistency,
)
from rl_engine.runtime.plan import Implementation, IntegrationPlan
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode_policy, strict_contract_enabled

CASE_ENVS = ("RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE")
# Toggles only meaningful under strict: the installer must remove them in
# observe/off so no strict-only operator survives a mode switch.
STRICT_ONLY_EXPORTS = (
    PROVIDER_STRICT_ENV,
    CANONICAL_TP_ENV,
    CANONICAL_VOCAB_ENV,
    REAL_VOCAB_ENV,
    PADDED_VOCAB_ENV,
    "RL_KERNEL_MEGATRON_STRICT_MOE",
    "RL_KERNEL_CANONICAL_CP_GRAD",
)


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
    watched = (MODE_ENV, *EXPORTED_ENVIRON)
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


def test_off_publishes_the_off_selection_and_installs_nothing() -> None:
    config = ArealConfig.from_environment()

    assert install_from_config(config) is None
    assert get_active_integration("megatron") is None
    # The off selection is exported, so a child process reads mode=off with
    # every group native instead of policy.py's absent-variable strict default.
    assert os.environ["RL_KERNEL_MODE"] == "off"
    policy = rl_kernel_mode_policy()
    assert policy.mode is RLKernelMode.OFF
    assert policy.enabled is False
    assert policy.fail_on_fallback is False
    assert strict_contract_enabled() is False
    for name in CASE_ENVS:
        assert os.environ[name] == "P/P", name
    assert os.environ[CONSISTENCY_ENV] == resolve_consistency("off").to_environment_value()
    assert consistency_selection_from_environment() == resolve_consistency("off")
    # Strict-only toggles and the readback directory are removed, so a switch
    # from strict or observe cannot leak stale behavior into a native run.
    for name in STRICT_ONLY_EXPORTS + (READBACK_ENV,):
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
    assert os.environ["RL_KERNEL_MODE"] == "observe"
    assert os.environ["RL_KERNEL_FFN_CASE"] == "P/P"
    assert os.environ[READBACK_ENV] == str(tmp_path)
    assert os.environ[CONSISTENCY_ENV] == resolve_consistency("observe").to_environment_value()
    # No strict-only toggle may survive into an observe worker.
    for name in STRICT_ONLY_EXPORTS:
        assert name not in os.environ, name
    records = sorted(tmp_path.glob("megatron-training-*.json"))
    assert len(records) == 1
    payload = json.loads(records[0].read_text(encoding="utf-8"))
    assert payload["plan"]["cases"]["ffn"]["training_implementation"] == "production"


def test_strict_publishes_all_three_switches(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RL_KERNEL_MEGATRON_STRICT_MOE", "1")
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    config = _strict(tmp_path)

    export_runtime_environment(config)

    assert os.environ["RL_KERNEL_MODE"] == "strict"
    assert os.environ[PROVIDER_STRICT_ENV] == "1"
    for name in CASE_ENVS:
        assert os.environ[name] == "R/R", name
    assert os.environ[READBACK_ENV] == str(tmp_path)
    assert os.environ[CONSISTENCY_ENV] == resolve_consistency("strict").to_environment_value()
    # Strict keeps the launcher's strict-only toggles untouched.
    assert os.environ["RL_KERNEL_MEGATRON_STRICT_MOE"] == "1"
    assert os.environ["RL_KERNEL_CANONICAL_CP_GRAD"] == "1"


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
    first = {name: os.environ.get(name) for name in EXPORTED_ENVIRON}
    export_runtime_environment(config)

    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == first


def test_reinstalling_an_equivalent_config_leaves_environment_untouched(tmp_path: Path) -> None:
    config = _observe(tmp_path)
    ffn_class = _fake_ffn_class("MLP")

    first = install_from_config(config, attention_classes=(), ffn_classes=(ffn_class,))
    os.environ[READBACK_ENV] = str(tmp_path / "untouched")
    before = {name: os.environ.get(name) for name in EXPORTED_ENVIRON}

    assert install_from_config(_observe(tmp_path)) is first
    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == before


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "observe", "selection": None},
        {
            "mode": "relaxed",
            "selection": resolve_consistency("relaxed", overrides={"attention": "rl_kernel"}),
        },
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
    before = {name: os.environ.get(name) for name in EXPORTED_ENVIRON}

    with pytest.raises(RuntimeError, match="active with a different AReaL configuration"):
        install_from_config(dataclasses.replace(config, **change))

    assert get_active_integration("megatron") is first
    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == before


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
    for name in CASE_ENVS + (READBACK_ENV, CONSISTENCY_ENV):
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

    assert os.environ["RL_KERNEL_MODE"] == "observe"
    assert PROVIDER_STRICT_ENV not in os.environ
    for name in CASE_ENVS:
        assert os.environ[name] == "P/P"
    assert consistency_selection_from_environment() == resolve_consistency("observe")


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


def test_off_switches_a_strict_export_to_the_off_selection(
    tmp_path, monkeypatch, strict_install_classes
):
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})
    monkeypatch.setenv("RL_KERNEL_MEGATRON_STRICT_MOE", "1")
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    export_runtime_environment(strict)
    monkeypatch.setenv(READBACK_ENV, "stale/relative")
    for name in EXPORTED_ENVIRON:
        monkeypatch.setenv(name, os.environ.get(name, "stale"))

    assert install_from_config(ArealConfig.from_mapping({MODE_FIELD: "off"})) is None
    assert os.environ["RL_KERNEL_MODE"] == "off"
    assert consistency_selection_from_environment() == resolve_consistency("off")
    for name in CASE_ENVS:
        assert os.environ[name] == "P/P", name
    for name in STRICT_ONLY_EXPORTS + (READBACK_ENV,):
        assert name not in os.environ, name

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

    apply_environment_updates = install_module.apply_environment_updates

    def fail_export(environment, updates):
        if updates == before:
            apply_environment_updates(environment, updates)
            return
        for name in updates:
            environment[name] = "partial"
        raise failure

    monkeypatch.setattr(install_module, "apply_environment_updates", fail_export)
    with pytest.raises(ValueError) as caught:
        install_from_config(strict)
    assert caught.value is failure
    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == before
    assert get_active_integration("megatron") is None


@pytest.mark.parametrize("failure_step", ["class-patch", "initialize", "readiness"])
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

    assert_ready = install_module.assert_installation_ready

    def fail_readiness(config, integration, **kwargs):
        assert_ready(config, integration, **kwargs)
        assert get_active_integration("megatron") is None
        assert not list(tmp_path.iterdir())
        raise failure

    with monkeypatch.context() as scoped:
        if failure_step == "class-patch":
            scoped.setattr(megatron_runtime, "_patch_forward", fail_after_patch)
        elif failure_step == "initialize":
            scoped.setattr(
                megatron_runtime, "_precompile_strict_attention_training", fail_precompile
            )
        else:
            scoped.setattr(install_module, "assert_installation_ready", fail_readiness)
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


def test_outer_failure_restores_exports_overwritten_by_off(monkeypatch):
    for index, name in enumerate(EXPORTED_ENVIRON):
        if index % 2 == 0:
            monkeypatch.setenv(name, "" if index == 0 else f"previous-{index}")
    before = {name: os.environ.get(name) for name in EXPORTED_ENVIRON}
    with pytest.raises(RuntimeError, match="outer failed"):
        with megatron_runtime.megatron_install_transaction():
            install_from_config(ArealConfig.from_mapping({MODE_FIELD: "off"}))
            assert os.environ["RL_KERNEL_MODE"] == "off"
            raise RuntimeError("outer failed")
    assert {name: os.environ.get(name) for name in EXPORTED_ENVIRON} == before


def test_explicit_null_readback_clears_stale_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(READBACK_ENV, str(tmp_path))
    config = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: None})
    assert config.readback_dir is None
    export_runtime_environment(config)
    assert READBACK_ENV not in os.environ


def test_observe_clears_stale_strict_layout(monkeypatch, tmp_path):
    keys = (
        "RL_KERNEL_STRICT_CANONICAL_TP",
        "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE",
        "RL_KERNEL_MEGATRON_STRICT_MOE",
        "RL_KERNEL_CANONICAL_CP_GRAD",
    )
    for key in keys:
        monkeypatch.setenv(key, "8")
    export_runtime_environment(_observe(tmp_path))
    assert all(key not in os.environ for key in keys)


def test_observe_selection_round_trips_with_policy_diagnostics(tmp_path: Path) -> None:
    """observe is diagnostics-enabled in the shared policy layer, not off."""
    export_runtime_environment(_observe(tmp_path))

    worker = consistency_selection_from_environment()

    assert worker == resolve_consistency("observe")
    assert worker.mode is ConsistencyMode.OBSERVE
    assert worker.diagnostics is True
    assert worker.rl_kernel_groups == ()
    assert worker.integration_plan() == resolve_consistency("observe").integration_plan()
    policy = rl_kernel_mode_policy()
    assert policy.mode is RLKernelMode.OBSERVE
    assert policy.report_only is True
    assert policy.enabled is False
    assert strict_contract_enabled() is False


def test_observe_production_entry_installs_no_strict_toggle(tmp_path, monkeypatch):
    """initialize_from_environment must see no strict MoE/CP switch under observe."""
    attention = _fake_ffn_class("Attention")
    ffn = _fake_ffn_class("MLP")
    monkeypatch.setattr(megatron_runtime, "_discover_attention_classes", lambda: (attention,))
    monkeypatch.setattr(megatron_runtime, "_discover_ffn_classes", lambda: (ffn,))
    monkeypatch.setattr(megatron_runtime, "_install_torch_dist_object_compatibility", lambda: None)
    cp_installs = []
    monkeypatch.setattr(
        megatron_runtime.canonical_cp, "install", lambda **kwargs: cp_installs.append(kwargs)
    )
    monkeypatch.setenv("RL_KERNEL_MEGATRON_STRICT_MOE", "1")
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")

    integration = install_from_config(_observe(tmp_path))

    assert integration is not None
    # The adapter removed the toggles before the production entry ran.
    assert "RL_KERNEL_MEGATRON_STRICT_MOE" not in os.environ
    assert "RL_KERNEL_CANONICAL_CP_GRAD" not in os.environ
    assert cp_installs == []
    assert list(tmp_path.glob("megatron-training-*.json"))


def test_off_inside_enclosing_transaction_discards_staged_strict(tmp_path, strict_install_classes):
    """off must not leave a staged strict install for the outer __exit__ to commit."""
    attention, ffn, _ = strict_install_classes
    strict = ArealConfig.from_mapping({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})
    off = ArealConfig.from_mapping({MODE_FIELD: "off"})
    snapshot = {cls: dict(vars(cls)) for cls in strict_install_classes}

    with megatron_runtime.megatron_install_transaction():
        staged = install_from_config(strict, attention_classes=(attention,), ffn_classes=(ffn,))
        assert staged is not None
        assert get_active_integration("megatron") is None  # staged, not published
        # Last call wins: off discards the staged strict install, so the outer
        # __exit__ commits nothing even though it exits without error.
        assert install_from_config(off) is None

    assert get_active_integration("megatron") is None
    assert all(dict(vars(cls)) == attrs for cls, attrs in snapshot.items())
    assert os.environ["RL_KERNEL_MODE"] == "off"
    for name in STRICT_ONLY_EXPORTS:
        assert name not in os.environ, name


@pytest.mark.parametrize("before_mode", ["strict", "observe"])
def test_off_after_a_mode_leaves_no_stale_exports(tmp_path, monkeypatch, before_mode):
    """Switching to off must clear stale group overrides and strict-only variables."""
    group_envs = (
        "RL_KERNEL_GROUPS",
        "RL_KERNEL_GROUP_MODE",
        "RL_KERNEL_MODEL_FAMILY",
        "RL_KERNEL_PRESET",
        "RL_KERNEL_GROUPS_VALIDATED",
    )
    for name in group_envs:
        monkeypatch.setenv(name, "stale")
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "8")
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE", "262144")
    monkeypatch.setenv("RL_KERNEL_MEGATRON_STRICT_MOE", "1")
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    export_runtime_environment(
        ArealConfig.from_mapping({MODE_FIELD: before_mode, READBACK_FIELD: str(tmp_path)})
    )
    assert os.environ["RL_KERNEL_MODE"] == before_mode
    assert CONSISTENCY_ENV in os.environ

    assert install_from_config(ArealConfig.from_mapping({MODE_FIELD: "off"})) is None

    assert os.environ["RL_KERNEL_MODE"] == "off"
    for name in CASE_ENVS:
        assert os.environ[name] == "P/P", name
    assert os.environ[CONSISTENCY_ENV] == resolve_consistency("off").to_environment_value()
    # Group settings would override the legacy P/P cases in worker processes.
    for name in group_envs:
        assert name not in os.environ, name
    managed = (
        "RL_KERNEL_MODE",
        CONSISTENCY_ENV,
        READBACK_ENV,
        VLLM_INTEGRATION_ENV,
        *CASE_ENVS,
        *group_envs,
        *STRICT_ONLY_EXPORTS,
    )
    assert set(managed) == set(EXPORTED_ENVIRON)
    for name in STRICT_ONLY_EXPORTS + (READBACK_ENV, VLLM_INTEGRATION_ENV):
        assert name not in os.environ, name
    policy = rl_kernel_mode_policy()
    assert policy.mode is RLKernelMode.OFF
    assert policy.enabled is False
    assert policy.fail_on_fallback is False
    assert strict_contract_enabled() is False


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


def test_active_megatron_hook_replacement_rolls_back_on_failed_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    plan = _logp_only_plan()

    def install(hook_id):
        return megatron_runtime.install_megatron_integration(
            plan,
            attention_classes=(),
            ffn_classes=(),
            patch_logp_output_layer=False,
            hook_logp_id=hook_id,
        )

    active = install("previous")
    path = next(tmp_path.glob("megatron-training-*.json"))
    before = path.read_bytes()

    def fail(*args):
        raise OSError("publication failed")

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="publication failed"):
            install("replacement")

    assert path.read_bytes() == before
    assert active.readback()["installed_hooks"]["logp"] == "previous"
    with pytest.raises(OSError, match="publication failed"):
        with megatron_runtime.megatron_install_transaction() as transaction:
            install("replacement")
            transaction.on_commit(fail)

    assert path.read_bytes() == before
    assert active.readback()["installed_hooks"]["logp"] == "previous"
    assert install("replacement") is active
    assert json.loads(path.read_bytes())["installed_hooks"]["logp"] == "replacement"
