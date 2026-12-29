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


def test_ascend_prepare_packed_inference_tp1_only(monkeypatch):
    monkeypatch.setattr(ascend_ffn, "_tp_world_size", lambda group: 1 if group is None else 2)
    monkeypatch.setattr(ascend_ffn, "_validate_npu_tensor", lambda *_: None)
    monkeypatch.setattr(ascend_ffn, "_gemm", object)
    monkeypatch.setattr(ascend_ffn, "_swiglu", object)
    op = ascend_ffn.Qwen3FFNOp()
    assert op.prepare_packed_inference(torch.zeros(4, 2), torch.zeros(2, 2), tp_group=None) == (
        0,
        1,
    )
    with pytest.raises(RuntimeError, match="TP=1"):
        op.prepare_packed_inference(torch.zeros(4, 2), torch.zeros(2, 2), tp_group=object())


@pytest.mark.parametrize("value", [0, 1])
def test_ascend_ffn_rejects_non_bool_deterministic(value):
    hidden = torch.empty(1, 4)
    weight = torch.empty(4, 4)
    with pytest.raises(TypeError, match="deterministic must be a bool"):
        ascend_ffn.qwen3_ffn(hidden, weight, weight, weight, deterministic=value)


@pytest.mark.parametrize("value", [True, 1.0])
def test_ascend_ffn_rejects_non_integer_tp_world_size(value):
    with pytest.raises(TypeError, match="tp_world_size must be an integer"):
        ascend_ffn.qwen3_ffn_packed_inference(
            torch.empty(1, 4), torch.empty(8, 4), torch.empty(4, 4), tp_world_size=value
        )


def test_ascend_ffn_rejects_empty_gate_up():
    with pytest.raises(ValueError, match="non-empty gate/up"):
        ascend_ffn._split_gate_up(torch.empty(0, 4), "fused_gate_up_weight")


def test_ascend_ffn_rejects_zero_intermediate_size(monkeypatch):
    monkeypatch.setattr(ascend_ffn, "_validate_npu_tensor", lambda *_: None)
    with pytest.raises(ValueError, match="intermediate size must be positive"):
        ascend_ffn.qwen3_ffn(
            torch.empty(1, 4), torch.empty(0, 4), torch.empty(0, 4), torch.empty(4, 0)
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


@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
@pytest.mark.parametrize("entry", ["bind", "direct", "after_bind"])
def test_vllm_ffn_npu_rejects_bias(monkeypatch, projection, entry):
    weight = SimpleNamespace(device=SimpleNamespace(type="npu"))
    module = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=weight, bias=None),
        down_proj=SimpleNamespace(weight=weight, bias=None),
    )
    monkeypatch.setattr(vllm_operators, "_weight", lambda layer, name: layer.weight)
    monkeypatch.setattr(vllm_operators, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_operators, "_vllm_tp_coordinates", lambda: (1, 0, None))
    backend = SimpleNamespace(prepare_packed_inference=lambda *args, **kwargs: (0, 1))
    operator = VllmFFNOperator(SimpleNamespace(get=lambda *args, **kwargs: backend))
    if entry == "after_bind":
        operator.bind_packed_inference(module)

    getattr(module, projection).bias = torch.zeros(8 if projection == "gate_up_proj" else 4)
    with pytest.raises(RuntimeError, match="bias-free projections"):
        if entry == "bind":
            operator.bind_packed_inference(module)
        else:
            operator(module, torch.zeros(2, 4))


def test_vllm_unbound_npu_ffn_uses_packed_projection(monkeypatch):
    import torch.nn.functional as F

    calls = []

    def linear(inputs, weight):
        assert weight.is_contiguous()
        calls.append(tuple(weight.shape))
        return F.linear(inputs, weight)

    monkeypatch.setattr(vllm_operators, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_operators, "_vllm_tp_coordinates", lambda: (1, 0, None))
    monkeypatch.setattr(ascend_ffn, "_validate_npu_tensor", lambda *_: None)
    monkeypatch.setattr(ascend_ffn, "_gemm", lambda: SimpleNamespace(linear=linear))
    monkeypatch.setattr(ascend_ffn, "_swiglu", lambda: lambda g, u: F.silu(g) * u)
    handle = SimpleNamespace(provenance={}, get=lambda *args, **kwargs: ascend_ffn.Qwen3FFNOp())
    operator = VllmFFNOperator(handle)
    hidden = torch.randn(3, 4)
    fused = torch.randn(4, 12).t()
    down = torch.randn(4, 6)
    module = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=fused), down_proj=SimpleNamespace(weight=down)
    )
    gate, up = ascend_ffn._split_gate_up(fused, "gate_up_proj")
    assert not gate.is_contiguous() and not up.is_contiguous()
    expected = F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), down)
    torch.testing.assert_close(operator(module, hidden), expected)
    assert calls == [(12, 4), (4, 6)]
    assert operator.provenance["execution"]["gate_up_projection"] == "packed_single_launch"


def test_vllm_ffn_npu_provenance_and_packed_path(monkeypatch):
    class FakeOp:
        def prepare_packed_inference(self, fused, down, *, tp_group):
            del fused, down, tp_group
            return 0, 1

        def packed_inference_backend_id(self, handle):
            del handle
            return "none"

        def packed_inference(self, hidden, fused, down, *, collective_handle, tp_world_size):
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
    assert operator.provenance["execution"]["actual_backend"] == ("rlkernel.ascend.det_gemm_swiglu")
    assert operator.provenance["execution"]["gate_up_projection"] == "packed_single_launch"


@pytest.mark.parametrize(
    "case,expected", [("P/P", []), ("R/P", []), ("P/R", ["ffn"]), ("R/R", ["ffn"])]
)
def test_ascend_install_only_selected_ffn(monkeypatch, case, expected):
    from rl_engine.runtime.plan import IntegrationPlan

    calls = []
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: calls.append("ffn"))
    monkeypatch.setattr(vllm_runtime, "_register_attention_backend", lambda *_: pytest.fail())
    monkeypatch.setattr(vllm_runtime, "_patch_sampler", lambda *a, **kw: pytest.fail())
    vllm_runtime.install_vllm_integration(IntegrationPlan.from_case_ids(ffn=case))
    assert calls == expected


def test_ascend_packed_fullgraph_and_observer(monkeypatch):
    # Emulate only the native kernels. Exercise the real custom op and fake dispatch.
    import torch.nn.functional as F

    events = []
    monkeypatch.setattr(ascend_ffn, "_PACKED_INFERENCE_OBSERVERS", [])
    ascend_ffn.register_packed_inference_observer(lambda: events.append("completed"))
    monkeypatch.setattr(ascend_ffn, "_validate_npu_tensor", lambda *_: None)
    calls = []

    def linear(activations, weight):
        assert weight.is_contiguous()
        calls.append(tuple(weight.shape))
        return F.linear(activations, weight)

    monkeypatch.setattr(ascend_ffn, "_gemm", lambda: SimpleNamespace(linear=linear))
    monkeypatch.setattr(ascend_ffn, "_swiglu", lambda: lambda g, u: F.silu(g) * u)
    hidden = torch.randn(3, 4)
    fused = torch.randn(4, 12).t()
    down = torch.randn(4, 6)
    gate, up = fused.chunk(2)
    expected = F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), down)
    packed = ascend_ffn.qwen3_ffn_packed_inference
    with pytest.raises(ValueError, match="equal gate/up"):
        torch.ops.rl_kernel.qwen3_ffn_packed_inference_ascend(hidden, fused[:-1], down, True)
    torch.testing.assert_close(packed(hidden, fused, down), expected)
    assert calls == [(12, 4), (4, 6)]
    assert not events
    compiled = torch.compile(packed, backend="eager", fullgraph=True)
    for _ in range(2):
        torch.testing.assert_close(compiled(hidden, fused, down), expected)
    assert events == ["completed"]


def test_ascend_semantic_handle(monkeypatch):
    from rl_engine.runtime.semantic_registry import OperatorResolutionError

    monkeypatch.setattr(vllm_operators, "_npu_available", lambda: True)
    operator = VllmFFNOperator()
    assert operator.backend_id == ascend_ffn.BACKEND_ID
    handle = operator._handle
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16)
    with pytest.raises(OperatorResolutionError):
        handle.get(
            tensor,
            topology={"world_size": 2, "tensor_parallel_size": 2, "context_parallel_size": 1},
        )
    instance = handle.get(
        tensor, topology={"world_size": 1, "tensor_parallel_size": 1, "context_parallel_size": 1}
    )
    assert isinstance(instance, ascend_ffn.Qwen3FFNOp)


def test_ascend_real_packed_replay(monkeypatch):
    if not common_operators._npu_available():
        pytest.skip("requires an Ascend NPU")
    from rl_engine.integrations.engines.train.megatron import operators as megatron

    state = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1, get_tensor_model_parallel_world_size=lambda: 1
    )
    monkeypatch.setattr(megatron, "_megatron_parallel_state", lambda: state)
    monkeypatch.setattr(vllm_operators, "_vllm_tp_coordinates", lambda: (1, 0, None))

    options = dict(device="npu", dtype=torch.bfloat16)
    hidden = torch.randn(16, 128, **options)
    fused = torch.randn(512, 128, **options)
    down = torch.randn(128, 256, **options)
    model = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=fused),
        down_proj=SimpleNamespace(weight=down),
    )
    train_model = SimpleNamespace(
        config=SimpleNamespace(gated_linear_unit=True),
        linear_fc1=model.gate_up_proj,
        linear_fc2=model.down_proj,
    )
    train = megatron.MegatronFFNOperator()
    op = VllmFFNOperator()
    op.bind_packed_inference(model)

    def run():
        return op(model, hidden)

    with torch.inference_mode():
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3):
                run()
        torch.npu.current_stream().wait_stream(stream)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = run()
        for _ in range(2):
            hidden.normal_()
            expected, _ = train(train_model, hidden)
            assert torch.equal(run(), expected)
            assert torch.equal(op(model, hidden[:1]), expected[:1])
            graph.replay()
            torch.npu.synchronize()
            assert torch.equal(output, expected)


def test_ascend_strict_evidence(monkeypatch):
    from rl_engine.runtime.plan import IntegrationPlan

    monkeypatch.setattr(vllm_operators, "_npu_available", lambda: True)
    op = VllmFFNOperator()
    op._set_runtime_provenance(1, "none", runtime_platform="npu")
    integration = vllm_runtime.VllmIntegration(
        IntegrationPlan.from_case_ids(ffn="P/R"), rl_kernel_operators={"ffn": op}
    )
    integration.record_installed_hook("ffn", "Qwen2MLP.forward")
    persisted = []
    monkeypatch.setattr(
        integration,
        "_persist_readback",
        lambda: persisted.append(integration.readback()["operators"]["ffn"]["execution_mode"]),
    )
    with pytest.raises(RuntimeError, match="zero calls"):
        integration.assert_strict_ready()
    integration.record_execution("ffn", op)
    integration.record_execution("ffn", op, execution_mode="compiled_npu_op")
    integration.assert_strict_ready()
    assert persisted == ["eager", "compiled_npu_op"]
