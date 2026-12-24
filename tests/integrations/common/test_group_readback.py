# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from unittest.mock import Mock

import pytest

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration, UnsupportedGroupPath
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import IntegrationPlan

G1, G2, G3, G4, G5, _, _ = OperatorGroup


def _integration(plan):
    return FrameworkOperatorIntegration(
        framework="test", target="training", plan=plan, rl_kernel_operators={}
    )


@pytest.mark.parametrize("unsupported", [False, True])
def test_profile_does_not_satisfy_group_readiness_or_taint_next_call(unsupported):
    integration = _integration(IntegrationPlan.from_groups("G3"))
    integration.record_installed_hook("attention", "attention.forward")

    def attention(profile):
        if profile and unsupported:
            raise UnsupportedGroupPath("profile metadata")
        return "profile" if profile else "real"

    attention.backend_id = "rlkernel.attention"
    integration.install_operator("attention", attention)
    native = Mock(return_value="native")
    result = integration.execute("attention", native, True, profile_only=True)
    assert result == ("native" if unsupported else "profile")
    first = integration.readback()
    assert first["profile_calls"] == {"attention": 1}
    assert not first["deviated_from_preset"]
    with pytest.raises(RuntimeError, match="G3.attention_core unobserved"):
        integration.assert_groups_ready()

    assert integration.execute("attention", native, False) == "real"
    integration.assert_groups_ready()
    assert integration.readback()["groups"]["G3"]["call_count"] == 1
    assert native.call_count == int(unsupported)


def test_only_enabled_groups_require_an_installed_operator():
    integration = _integration(IntegrationPlan.from_groups("G4"))
    native = Mock(return_value="native")
    assert integration.execute("ffn", native) == "native"
    with pytest.raises(RuntimeError, match="no installed operator"):
        integration.execute("logp", native)
    native.assert_called_once_with()


def test_group_execution_requires_identifiable_backend():
    integration = _integration(IntegrationPlan.from_groups("G4"))
    operator = Mock(backend_id="")
    integration.install_operator("logp", operator)
    with pytest.raises(RuntimeError, match="no backend ID"):
        integration.record_execution("logp", operator)
    assert integration.readback()["groups"]["G4"]["call_count"] == 0
    operator.backend_id = "rlkernel.logp"
    integration.record_execution("logp", operator)
    assert integration.readback()["groups"]["G4"]["call_count"] == 1


def test_relaxed_coupled_fallback_and_unused_paths():
    integration = _integration(IntegrationPlan.from_groups("G2,G5"))
    native = Mock()
    unsupported = Mock(side_effect=UnsupportedGroupPath("bias"))
    for group, path in ((G2, "ffn"), (G5, "ffn_collective")):
        integration.record_group_hook(group, path, "hook")
    assert (
        integration.execute_group(
            G2,
            "ffn",
            unsupported,
            native,
            backend="rlkernel.ffn",
            coupled_collective="ffn_collective",
        )
        is native.return_value
    )
    native.assert_called_once_with()
    payload = integration.readback()
    assert payload["deviated_from_preset"]
    assert (
        payload["groups"]["G5"]["subpaths"]["ffn_collective"]["fallback_reason"] == "G2.ffn: bias"
    )
    assert payload["groups"]["G1"]["actual_backend"] == "unobserved"
    integration.assert_groups_ready({G2: ["ffn"], G5: ["ffn_collective"]})
    with pytest.raises(RuntimeError, match="G2.qkv_proj unobserved"):
        integration.assert_groups_ready()


@pytest.mark.parametrize("mode", ["strict", "relaxed"])
def test_collective_noop_requires_confirmed_topology(mode):
    plan = (
        IntegrationPlan.from_mode(mode)
        if mode == "strict"
        else IntegrationPlan.from_groups("G2,G5")
    )
    integration = _integration(plan)
    for group in plan.group_plan.enabled_groups:
        path = "ffn_collective" if group is G5 else "test"
        integration.record_group_hook(group, path, "hook")
        if group is not G5:
            integration.record_group_execution(group, path, "rlkernel.test")
    with pytest.raises(RuntimeError, match="G5 unobserved"):
        integration.assert_groups_ready({})
    integration.record_collective_execution(
        "ffn_collective", tp_world=1, cp_world=1, backend="none"
    )
    integration.assert_groups_ready({G5: ["ffn_collective"]})
    assert integration.readback()["groups"]["G5"]["call_count"] == 0


def test_fallback_guard():
    strict = _integration(IntegrationPlan.from_mode("strict"))
    relaxed = _integration(IntegrationPlan.from_groups("G4"))
    native = Mock()
    operator = Mock(side_effect=UnsupportedGroupPath("unsupported"))
    with pytest.raises(RuntimeError, match="strict route"):
        strict.execute_group(G4, "selected_logp", operator, native, backend="rlkernel.logp")
    native.assert_not_called()
    with pytest.raises(RuntimeError, match="missing native callback"):
        relaxed.execute_group(G4, "selected_logp", operator, None, backend="rlkernel.logp")
    assert strict.readback()["groups"]["G4"]["fallback"]
    assert relaxed.readback()["groups"]["G4"]["call_count"] == 0


@pytest.mark.parametrize("previous", [None, "old"])
def test_hook_rollback_restores_group_and_module_evidence(previous):
    integration = _integration(IntegrationPlan.from_groups("G4"))
    if previous is not None:
        integration.record_installed_hook("logp", previous)
    before = integration.readback()
    undo = []
    integration.record_installed_hook("logp", "new", on_rollback=undo.append)
    assert "new" in integration.readback()["groups"]["G4"]["installed_hooks"]
    undo.pop()()
    assert integration.readback() == before


def test_group_conflicting_backend_evidence_fails_without_native_retry():
    integration = _integration(IntegrationPlan.from_groups("G3"))
    native = Mock()

    def selected():
        return "result"

    selected.provenance = {
        "actual_backend": "rlkernel.attention",
        "execution": {"actual_backend": "test.production.attention_core"},
    }
    integration.install_operator("attention", selected)
    with pytest.raises(RuntimeError, match="conflicting backend evidence"):
        integration.execute("attention", native)
    native.assert_not_called()
    path = integration.readback()["groups"]["G3"]["subpaths"]["attention_core"]
    assert path["call_count"] == 0 and path["fallback"]
