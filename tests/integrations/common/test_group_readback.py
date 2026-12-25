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


@pytest.mark.parametrize("entry", ["execute", "record"])
@pytest.mark.parametrize("backend", [None, "  ", "rlkernel.attention.unidentified"])
def test_group_rejects_unidentified_callback(entry, backend):
    integration = _integration(IntegrationPlan.from_groups("G3"))

    def attention():
        return "result"

    if backend is not None:
        attention.backend_id = backend
    integration.install_operator("attention", attention)
    with pytest.raises(RuntimeError, match="no backend ID"):
        if entry == "execute":
            integration.execute("attention", None)
        else:
            integration.record_execution("attention", attention)
    payload = integration.readback()
    assert payload["groups"]["G3"]["call_count"] == 0
    assert not payload["operators"]


@pytest.mark.parametrize("entry", ["execute", "record", "record_with_override"])
def test_group_rejects_explicit_fallback_evidence(entry):
    integration = _integration(IntegrationPlan.from_groups("G3"))
    fallback = {"execution": {"fallback": True, "fallback_reason": "unsupported block size"}}
    attention = Mock(backend_id="rlkernel.attention", return_value="result")
    attention.provenance = {} if entry == "record" else fallback
    integration.install_operator("attention", attention)
    with pytest.raises(RuntimeError, match="unsupported block size"):
        if entry == "execute":
            integration.execute("attention", None)
        else:
            integration.record_execution(
                "attention",
                attention,
                execution_provenance=fallback if entry == "record" else {},
                call_count=7,
                execution_mode="compiled_cuda_graph",
            )
    payload = integration.readback()
    assert payload["groups"]["G3"]["call_count"] == 0
    assert not payload["operators"]
    assert payload["observed_fallbacks"] == [
        {"module": "attention", "reason": "unsupported block size"}
    ]


def test_group_dispatch_preserves_manifest_phases_and_fallback():
    from rl_engine.integrations.orchestrators.areal.manifest import build_run_manifest

    def attention():
        return "output"

    attention.backend_id = "rlkernel.attention"
    plan = IntegrationPlan.from_groups("G3")
    integration = FrameworkOperatorIntegration(
        framework="vllm", target="rollout", plan=plan, rl_kernel_operators={"attention": attention}
    )
    integration.record_installed_hook("attention", "forward")
    with pytest.raises(ValueError, match="unknown execution mode"):
        integration.record_execution("attention", attention, execution_mode="unknown")
    integration.record_execution(
        "attention", attention, execution_provenance={"profile_only": True}
    )
    attention.provenance = {"phase": "prefill", "actual_backend": "rlkernel.prefill"}
    integration.execute("attention", None)
    attention.provenance = {}
    integration.record_execution(
        "attention",
        attention,
        execution_mode="compiled_cuda_graph",
        call_count=4,
        execution_provenance={"phase": "decode", "actual_backend": "rlkernel.decode"},
    )

    def worker():
        payload = integration.readback()
        manifest = build_run_manifest(
            configuration={"integration_plan": plan.to_dict()},
            versions={},
            layout={},
            readbacks={"worker.json": payload},
        )
        return manifest["dispatch"]["workers"][0]

    integration.assert_groups_ready()
    assert integration.readback()["groups"]["G3"]["call_count"] == 5
    record = worker()
    assert record["missing_execution"] == []
    execution = record["operators"]["attention"]
    assert execution["execution_mode"] == "compiled_cuda_graph" and execution["call_count"] == 5
    assert execution["observed_backends"] == [
        {"backend": "rlkernel.prefill", "phase": "prefill"},
        {"backend": "rlkernel.decode", "phase": "decode"},
    ]
    unsupported = Mock(side_effect=UnsupportedGroupPath("unsupported attention shape"))
    integration.install_operator("attention", unsupported)
    assert integration.execute("attention", lambda: "native") == "native"
    record = worker()
    assert record["operators"]["attention"]["call_count"] == 6
    assert record["fallbacks"] == [{"module": "attention", "reason": "unsupported attention shape"}]


def test_tp_only_paths_do_not_satisfy_cp_collectives(tmp_path, monkeypatch):
    from rl_engine.validation.ablation.readback import ReadbackCollector
    from rl_engine.validation.ablation.selection import GroupSelection

    integration = _integration(IntegrationPlan.from_groups("G2,G5"))
    for name in ("qkv_proj", "o_proj", "ffn"):
        integration.record_group_hook(G2, name, name)
        integration.record_group_execution(G2, name, "rlkernel.test")
    for name in ("o_proj_collective", "logp_collective"):
        integration.record_group_hook(G5, name, name)
        integration.record_collective_execution(name, tp_world=1, cp_world=2, backend="none")
    integration.record_group_hook(G5, "ffn_collective", "ffn")
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))

    def valid():
        integration._persist_readback()
        return (
            ReadbackCollector()
            .collect(
                tmp_path,
                side="training",
                selection=GroupSelection.from_groups(["G2", "G5"]),
                tp_world=1,
                cp_world=2,
                enforce=False,
            )
            .valid
        )

    with pytest.raises(RuntimeError, match="G5.ffn_collective unobserved"):
        integration.assert_groups_ready()
    assert not valid()
    integration.record_collective_execution(
        "ffn_collective", tp_world=1, cp_world=2, backend="rlkernel.ffn.tp_cp_collective.v1"
    )
    integration.assert_groups_ready()
    assert valid()
    assert integration.readback()["groups"]["G5"]["call_count"] == 1
