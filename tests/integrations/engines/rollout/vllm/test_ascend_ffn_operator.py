# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.backends.ascend.ffn import ffn as ascend_ffn
from rl_engine.integrations.common import operators as common_operators
from rl_engine.integrations.engines.rollout.vllm import operators as vllm_operators
from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime
from rl_engine.integrations.engines.rollout.vllm.operators import VllmFFNOperator


def test_require_ffn_accelerator_accepts_npu_device_type():
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu"))
    assert common_operators._require_ffn_accelerator(tensor) == "npu"


def test_ascend_packed_observer_is_noop():
    called = []
    ascend_ffn.register_packed_inference_observer(lambda: called.append(1))
    assert called == []


def test_ascend_prepare_packed_inference_tp1_only(monkeypatch):
    monkeypatch.setattr(ascend_ffn, "_tp_world_size", lambda group: 1 if group is None else 2)
    op = ascend_ffn.Qwen3FFNOp()
    assert op.prepare_packed_inference(
        torch.zeros(4, 2), torch.zeros(2, 2), tp_group=None
    ) == (0, 1)
    with pytest.raises(RuntimeError, match="TP=1"):
        op.prepare_packed_inference(
            torch.zeros(4, 2), torch.zeros(2, 2), tp_group=object()
        )


def test_ascend_qwen3_ffn_uses_separate_linears(monkeypatch):
    calls = []

    class Gemm:
        def linear(self, activations, weight):
            calls.append(tuple(weight.shape))
            return activations @ weight.t().float()

    class SwiGLU:
        def __call__(self, gate, up):
            return gate * up

    monkeypatch.setattr(ascend_ffn, "_validate_npu_tensor", lambda *_: None)
    monkeypatch.setattr(ascend_ffn, "_gemm", Gemm)
    monkeypatch.setattr(ascend_ffn, "_swiglu", SwiGLU)

    hidden = torch.ones(2, 1, 4)
    gate = torch.ones(6, 4)
    up = torch.ones(6, 4)
    down = torch.ones(4, 6)
    output = ascend_ffn.qwen3_ffn(hidden, gate, up, down)
    assert calls == [(6, 4), (6, 4), (4, 6)]
    assert output.shape == (2, 1, 4)


def test_vllm_ffn_npu_provenance_and_packed_path(monkeypatch):
    class FakeOp:
        def prepare_packed_inference(self, fused, down, *, tp_group):
            del fused, down, tp_group
            return 0, 1

        def packed_inference_backend_id(self, handle):
            del handle
            return "none"

        def packed_inference(
            self, hidden, fused, down, *, collective_handle, tp_world_size
        ):
            del fused, collective_handle, tp_world_size
            return hidden + down.sum()

    handle = SimpleNamespace(
        provenance={},
        get=lambda *args, **kwargs: FakeOp(),
    )
    monkeypatch.setattr(
        vllm_operators,
        "_vllm_tp_coordinates",
        lambda: (1, 0, None),
    )
    operator = VllmFFNOperator(handle)
    module = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=torch.ones(8, 4)),
        down_proj=SimpleNamespace(weight=torch.ones(4, 4)),
    )
    monkeypatch.setattr(
        vllm_operators,
        "_require_ffn_accelerator",
        lambda tensor: "npu",
    )
    monkeypatch.setattr(
        vllm_operators,
        "_weight",
        lambda module, name: module.weight,
    )

    assert operator.bind_packed_inference(module) == (0, 1)

    hidden = torch.zeros(2, 4)
    out = operator(module, hidden)
    assert out.shape == hidden.shape
    assert operator.provenance["execution"]["runtime_platform"] == "npu"
    assert operator.provenance["execution"]["actual_backend"] == (
        "rlkernel.ascend.det_gemm_swiglu"
    )
    assert operator.provenance["execution"]["gate_up_projection"] == "separate_linear"


def test_register_packed_inference_observer_npu_noop(monkeypatch):
    monkeypatch.setattr(vllm_runtime, "_rollout_platform", lambda: "npu")
    # Must not raise.
    vllm_runtime._register_packed_inference_observer(lambda: None)


def test_npu_install_patches_ffn(monkeypatch):
    patched = []

    monkeypatch.setattr(vllm_runtime, "_rollout_platform", lambda: "npu")
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_qwen3_strict_model",
        lambda: patched.append("attention_model"),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_register_attention_backend",
        lambda integration: patched.append(("attention", type(integration).__name__)),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_qwen_ffn",
        lambda integration: patched.append(("ffn", type(integration).__name__)),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_sampler",
        lambda integration, *, strict_linear_logp: patched.append(
            ("sampler", strict_linear_logp)
        ),
    )

    from rl_engine.integrations.common.state import clear_active_integration
    from rl_engine.runtime.plan import IntegrationPlan

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    clear_active_integration("vllm")
    try:
        integration = vllm_runtime.install_vllm_integration(plan)
        assert ("ffn", "VllmIntegration") in patched
        assert ("sampler", False) in patched
        assert integration.plan == plan
    finally:
        clear_active_integration("vllm")
