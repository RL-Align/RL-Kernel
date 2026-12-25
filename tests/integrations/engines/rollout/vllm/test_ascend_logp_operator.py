# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common import operators as common_operators
from rl_engine.integrations.common.linear_logp import LinearLogpWrapper
from rl_engine.integrations.engines.rollout.vllm import operators as vllm_operators
from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime


def test_require_logp_accelerator_accepts_npu_device_type():
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu"))
    assert common_operators._require_logp_accelerator(tensor) == "npu"


def _force_tensor_device_type(monkeypatch, device_type: str) -> None:
    """Make Tensor.device.type report an accelerator without a real device."""

    class _Device:
        type = device_type

        def __eq__(self, other: object) -> bool:
            return getattr(other, "type", None) == device_type

        def __hash__(self) -> int:
            return hash(device_type)

    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: _Device()))
    monkeypatch.setattr(
        LinearLogpWrapper,
        "_temperature_tensor",
        staticmethod(
            lambda temperature, *, rows, device: (
                None
                if temperature is None
                else torch.full((rows,), float(temperature), dtype=torch.float32)
            )
        ),
    )


def test_linear_logp_from_local_logits_npu_tp1(monkeypatch):
    calls = []

    class FakeLogp:
        def __call__(self, logits, token_ids):
            calls.append((tuple(logits.shape), tuple(token_ids.shape), float(logits[0, 0])))
            return torch.tensor([-1.25], dtype=torch.float32)

    _force_tensor_device_type(monkeypatch, "npu")
    wrapper = LinearLogpWrapper()
    monkeypatch.setattr(wrapper, "_resolve_ascend_logp", lambda: FakeLogp())
    monkeypatch.setattr(wrapper, "_tp_coordinates", lambda _group: (0, 1))

    local_logits = torch.tensor([[2.0, 3.0, 4.0, 5.0]], dtype=torch.float32)
    # Pad beyond real vocab so the Ascend path must trim before scoring.
    local_logits = torch.cat([local_logits, torch.zeros(1, 4)], dim=1)
    target_ids = torch.tensor([1], dtype=torch.long)
    result = wrapper.from_local_logits(
        local_logits,
        target_ids,
        tp_group=object(),
        vocab_start_index=0,
        global_vocab_size=8,
        real_vocab_size=4,
        temperature=2.0,
        target="rollout",
    )
    assert torch.equal(result, torch.tensor([-1.25]))
    assert calls == [((1, 4), (1,), 1.0)]
    assert wrapper.provenance["strict_entrypoint"] == "ascend_fused_logp_from_local_logits_tp1"
    assert wrapper.provenance["runtime_platform"] == "npu"
    assert wrapper.provenance["deterministic_linear_logp"] is True


def test_linear_logp_npu_fused_trims_padding_and_materializes_views(monkeypatch):
    calls = []

    class FakeLinearLogp:
        def __call__(self, hidden, weight, target_ids, bias, **kwargs):
            calls.append(
                {
                    "hidden_contiguous": hidden.is_contiguous(),
                    "weight_shape": tuple(weight.shape),
                    "weight_contiguous": weight.is_contiguous(),
                    "global_vocab_size": kwargs.get("global_vocab_size"),
                    "target": int(target_ids.reshape(-1)[0]),
                }
            )
            return torch.tensor([-0.5], dtype=torch.float32)

    _force_tensor_device_type(monkeypatch, "npu")
    wrapper = LinearLogpWrapper()
    monkeypatch.setattr(wrapper, "_resolve_ascend_linear_logp", lambda: FakeLinearLogp())
    monkeypatch.setattr(wrapper, "_tp_coordinates", lambda _group: (0, 1))

    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)[:, ::2]
    weight = torch.arange(24, dtype=torch.float32).reshape(6, 4)[:, ::2]
    target_ids = torch.tensor([1], dtype=torch.long)
    result = wrapper(
        hidden[:1],
        weight,
        target_ids,
        global_vocab_size=6,
        real_vocab_size=4,
    )

    assert torch.equal(result, torch.tensor([-0.5]))
    assert calls == [
        {
            "hidden_contiguous": True,
            "weight_shape": (4, 2),
            "weight_contiguous": True,
            "global_vocab_size": 4,
            "target": 1,
        }
    ]
    assert wrapper.provenance["strict_entrypoint"] == "ascend_fused_linear_logp_tp1"
    assert wrapper.provenance["arithmetic_contract"]["projection_profile"] == "fp32_fused_linear"


def test_linear_logp_from_local_logits_npu_rejects_tp(monkeypatch):
    _force_tensor_device_type(monkeypatch, "npu")
    wrapper = LinearLogpWrapper()
    monkeypatch.setattr(wrapper, "_tp_coordinates", lambda _group: (0, 2))
    with pytest.raises(RuntimeError, match="TP=1"):
        wrapper.from_local_logits(
            torch.zeros(1, 4),
            torch.zeros(1, dtype=torch.long),
            tp_group=object(),
            vocab_start_index=0,
            global_vocab_size=8,
            real_vocab_size=4,
        )


def test_vllm_logp_npu_uses_from_local_logits(monkeypatch):
    tensors = namedtuple("LogprobsTensors", "logprob_token_ids logprobs")

    @dataclass
    class Result:
        sampled_token_ids: torch.Tensor
        logprobs_tensors: object

    result = Result(
        torch.tensor([[1]]),
        tensors(torch.tensor([[1, 2, 3]]), torch.zeros(1, 3)),
    )
    context = SimpleNamespace(
        hidden=torch.zeros(1, 2),
        lm_head_weight=torch.zeros(4, 2),
        bias=None,
        tp_group=None,
        vocab_start_index=0,
        global_vocab_size=4,
        real_vocab_size=4,
    )
    monkeypatch.setattr(vllm_operators, "take_rollout_linear_logp_context", lambda: context)
    monkeypatch.setattr(vllm_operators, "_require_logp_accelerator", lambda *_: "npu")

    calls = []

    class Wrapper:
        backend_id = "rlkernel.linear_logp.bitwise.v1"
        provenance = {
            "deterministic_linear_logp": True,
            "actual_backend": "rlkernel.linear_logp.bitwise.v1",
            "strict_entrypoint": "ascend_fused_logp_from_local_logits_tp1",
            "runtime_platform": "npu",
        }

        def from_local_logits(self, logits, ids, **kwargs):
            calls.append(
                {
                    "logits": logits.detach().clone(),
                    "ids": ids.detach().clone(),
                    "temperature": kwargs.get("temperature"),
                    "real_vocab_size": kwargs.get("real_vocab_size"),
                }
            )
            return torch.tensor([-3.5])

    monkeypatch.setattr(vllm_operators, "LinearLogpWrapper", Wrapper)

    def native(sampler, logits, metadata, **kwargs):
        del sampler, kwargs
        logits.fill_(-100)
        return result

    op = vllm_operators.VllmLogpOperator(native, strict_linear_logp=True)
    metadata = SimpleNamespace(temperature=1.5, top_p=None, top_k=None)
    source = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    actual = op(SimpleNamespace(), source.clone(), metadata)

    assert len(calls) == 1
    assert torch.equal(calls[0]["logits"], source)
    assert torch.equal(calls[0]["ids"], torch.tensor([1]))
    assert calls[0]["temperature"] == 1.5
    assert calls[0]["real_vocab_size"] == 4
    assert torch.equal(actual.logprobs_tensors.logprobs, torch.tensor([[-3.5, 0.0, 0.0]]))
    assert op.provenance["execution"]["top_p_replay"] is False
    assert op.provenance["strict_entrypoint"] == "ascend_fused_logp_from_local_logits_tp1"


def _npu_logp_operator(monkeypatch):
    tensors = namedtuple("LogprobsTensors", "logprob_token_ids logprobs")

    @dataclass
    class Result:
        sampled_token_ids: torch.Tensor
        logprobs_tensors: object

    result = Result(
        torch.tensor([[1]]),
        tensors(torch.tensor([[1, 2, 3]]), torch.zeros(1, 3)),
    )
    context = SimpleNamespace(
        hidden=torch.zeros(1, 2),
        lm_head_weight=torch.zeros(4, 2),
        bias=None,
        tp_group=None,
        vocab_start_index=0,
        global_vocab_size=4,
        real_vocab_size=4,
    )
    monkeypatch.setattr(vllm_operators, "take_rollout_linear_logp_context", lambda: context)
    monkeypatch.setattr(vllm_operators, "_require_logp_accelerator", lambda *_: "npu")
    calls = []

    class Wrapper:
        backend_id = "rlkernel.linear_logp.bitwise.v1"
        provenance = {
            "deterministic_linear_logp": True,
            "actual_backend": "rlkernel.linear_logp.bitwise.v1",
            "strict_entrypoint": "ascend_fused_logp_from_local_logits_tp1",
            "runtime_platform": "npu",
        }

        def from_local_logits(self, logits, ids, **kwargs):
            calls.append(kwargs.get("temperature"))
            return torch.tensor([-3.5])

    monkeypatch.setattr(vllm_operators, "LinearLogpWrapper", Wrapper)

    def native(sampler, logits, metadata, **kwargs):
        del sampler, kwargs
        logits.fill_(-100)
        return result

    return vllm_operators.VllmLogpOperator(native, strict_linear_logp=True), calls


@pytest.mark.parametrize(
    ("top_p", "top_k", "match"),
    [
        (torch.tensor([0.9]), None, "top_p"),
        (None, torch.tensor([2]), "top_k"),
        (0.95, torch.tensor([-1]), "top_p"),
    ],
)
def test_vllm_logp_npu_rejects_active_top_p_top_k(monkeypatch, top_p, top_k, match):
    op, calls = _npu_logp_operator(monkeypatch)
    metadata = SimpleNamespace(temperature=1.0, top_p=top_p, top_k=top_k)
    logits = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    before = logits.clone()
    with pytest.raises(RuntimeError, match=match):
        op(SimpleNamespace(), logits, metadata)
    assert torch.equal(logits, before)
    assert calls == []


def test_vllm_logp_npu_allows_disabled_top_p_top_k(monkeypatch):
    op, calls = _npu_logp_operator(monkeypatch)
    metadata = SimpleNamespace(
        temperature=1.0,
        top_p=torch.tensor([1.0]),
        top_k=torch.tensor([-1]),
    )
    actual = op(SimpleNamespace(), torch.arange(4, dtype=torch.float32).reshape(1, 4), metadata)
    assert calls == [1.0]
    assert torch.equal(actual.logprobs_tensors.logprobs, torch.tensor([[-3.5, 0.0, 0.0]]))


@pytest.mark.parametrize(
    "temperature",
    [0.0, torch.tensor([0.0]), torch.tensor([0.0, 0.7])],
)
def test_vllm_logp_npu_maps_greedy_temperature_to_one(monkeypatch, temperature):
    op, calls = _npu_logp_operator(monkeypatch)
    metadata = SimpleNamespace(temperature=temperature, top_p=None, top_k=None)
    op(SimpleNamespace(), torch.arange(4, dtype=torch.float32).reshape(1, 4), metadata)
    scored = calls[0]
    if isinstance(temperature, torch.Tensor) and temperature.numel() > 1:
        assert torch.equal(scored, torch.tensor([1.0, 0.7]))
    else:
        assert scored == 1.0


@pytest.mark.parametrize("ffn", ["P/P", "P/R"])
def test_npu_install_patches_strict_logp(monkeypatch, ffn):
    patched = []

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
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
        "_patch_qwen_lm_head_padding",
        lambda: patched.append("lm_head_padding"),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_strict_lm_head_linear",
        lambda **kwargs: patched.append(("lm_head_linear", type(kwargs.get("det_gemm")).__name__)),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_qwen_compute_logits",
        lambda integration: patched.append(("compute_logits", type(integration).__name__)),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_sampler",
        lambda integration, *, strict_linear_logp: patched.append(("sampler", strict_linear_logp)),
    )
    # Avoid constructing the real Ascend GEMM op (needs compiled _C_npu).
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm

    class FakeDetGemm:
        pass

    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", FakeDetGemm)
    monkeypatch.setenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", "151936")
    monkeypatch.setenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", "152064")

    from rl_engine.integrations.common.state import clear_active_integration
    from rl_engine.runtime.plan import IntegrationPlan

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn=ffn, logp="P/R")
    clear_active_integration("vllm")
    try:
        integration = vllm_runtime.install_vllm_integration(plan)
        assert (("ffn", "VllmIntegration") in patched) == (ffn == "P/R")
        assert ("attention", "VllmIntegration") not in patched
        assert "lm_head_padding" in patched
        assert ("lm_head_linear", "FakeDetGemm") in patched
        assert ("compute_logits", "VllmIntegration") in patched
        assert ("sampler", True) in patched
        assert integration.plan == plan
    finally:
        clear_active_integration("vllm")


@pytest.mark.parametrize("mode,expected", [("raw_logprobs", None), ("processed_logprobs", 0.5)])
def test_npu_scores_the_requested_distribution(monkeypatch, mode, expected):
    op, calls = _npu_logp_operator(monkeypatch)
    op(SimpleNamespace(logprobs_mode=mode), torch.zeros(1, 4), SimpleNamespace(temperature=0.5))
    assert calls == [expected]
    assert op.provenance["execution"]["logprobs_mode"] == mode


@pytest.mark.parametrize(
    "options",
    [
        dict(no_penalties=False),
        dict(top_p=torch.tensor([1.0, float("nan")])),
        dict(top_p=1.1),
        dict(min_p=torch.tensor([0.1])),
        dict(presence_penalties=torch.tensor([0.1])),
        dict(frequency_penalties=torch.tensor([-0.5])),
        dict(repetition_penalties=torch.tensor([1.1])),
        dict(logitsprocs=[object()]),
        dict(logitsprocs=(object(),)),
        dict(max_num_logprobs=None, logprob_token_ids=torch.tensor([])),
        dict(allowed_token_ids_mask=torch.tensor([[True, False, False, False]])),
        dict(bad_words_token_ids={0: [[1]]}),
        dict(logitsprocs=SimpleNamespace(non_argmax_invariant=[object()])),
        dict(max_num_logprobs=-1),
    ],
)
def test_npu_rejects_unsupported_requests_before_sampling(monkeypatch, options):
    op, calls = _npu_logp_operator(monkeypatch)
    op._native_forward = lambda *args, **kw: pytest.fail("native sampler ran before validation")
    with pytest.raises(RuntimeError, match="NPU|Ascend"):
        op(SimpleNamespace(), torch.zeros(1, 4), SimpleNamespace(**options))
    assert not calls


def test_npu_reused_logits_match_reference_and_ignore_padding(monkeypatch):
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0, 1e4], [0.0, -1.0, -2.0, -3.0, 1e4]])
    ids = torch.tensor([3, 0])
    expected = logits[:, :4].log_softmax(-1)[torch.arange(2), ids]
    _force_tensor_device_type(monkeypatch, "npu")
    wrapper = LinearLogpWrapper()

    def score(values, targets):
        assert values.is_contiguous()
        return values.log_softmax(-1).gather(1, targets[:, None]).flatten()

    monkeypatch.setattr(wrapper, "_resolve_ascend_logp", lambda: score)
    kwargs = dict(tp_group=None, vocab_start_index=0, global_vocab_size=5, real_vocab_size=4)
    actual = wrapper.from_local_logits(logits, ids, **kwargs)
    assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="target_ids"):
        wrapper.from_local_logits(logits, torch.tensor([4, 0]), **kwargs)
    with pytest.raises(RuntimeError, match="LSE"):
        wrapper.from_local_logits(logits, ids, return_lse=True, **kwargs)


def test_npu_real_logp_alignment():
    if not common_operators._npu_available():
        pytest.skip("requires Ascend NPU and compiled _C_npu")
    from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp

    hidden = torch.randn(4, 128, device="npu", dtype=torch.bfloat16) * 0.1
    weight = torch.randn(256, 128, device="npu", dtype=torch.bfloat16) * 0.1
    ids = torch.tensor([0, 32, 64, 191], device="npu")
    wrapper = LinearLogpWrapper()
    kwargs = dict(tp_group=None, vocab_start_index=0, global_vocab_size=256, real_vocab_size=192)
    with torch.inference_mode():
        logits = DetGemmAscendOp().linear(hidden, weight)
        roll = wrapper.from_local_logits(logits, ids, **kwargs)
        single = wrapper.from_local_logits(logits[:1], ids[:1], **kwargs)
        assert torch.equal(single, roll[:1])
        train = wrapper(hidden, weight, ids, **kwargs)

    # The BF16 projection rounds before scoring. The fused path accumulates in FP32.
    def reference(values):
        return values.float().log_softmax(-1).gather(1, ids.cpu()[:, None]).flatten()

    torch.testing.assert_close(roll.cpu(), reference(logits[:, :192].cpu()), atol=5e-4, rtol=1e-5)
    full = hidden.cpu().float() @ weight[:192].cpu().float().T
    torch.testing.assert_close(train.cpu(), reference(full), atol=5e-4, rtol=1e-5)


@pytest.fixture
def npu_projection(monkeypatch):
    import sys

    class Method:
        def process_weights_after_loading(self, layer):
            pass

        def apply(self, layer, x, bias=None):
            pytest.fail("unexpected native LM-head")

    calls = []

    def linear(x, weight):
        calls.append(1)
        return x @ weight.T

    class Model:
        def compute_logits(self, hidden):
            if self.bypass:
                return hidden
            return Method().apply(self.lm_head, hidden)[:, :4]

    model = Model()
    model.lm_head = SimpleNamespace(
        weight=torch.randn(8, 4, dtype=torch.bfloat16),
        _rl_kernel_real_vocab_size=4,
        org_vocab_size=8,
        num_embeddings_padded=8,
        shard_indices=SimpleNamespace(padded_org_vocab_start_index=0),
    )
    hidden = torch.randn(2, 4, dtype=torch.bfloat16)
    tp = SimpleNamespace(world_size=1, device_group=None)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(
            get_tp_group=lambda: tp, get_pp_group=lambda: SimpleNamespace(is_last_rank=True)
        ),
    )
    for name in ("qwen2", "qwen3"):
        monkeypatch.setitem(
            sys.modules,
            f"vllm.model_executor.models.{name}",
            SimpleNamespace(**{name.capitalize() + "ForCausalLM": Model}),
        )
    _force_tensor_device_type(monkeypatch, "npu")
    vllm_runtime._patch_strict_lm_head_linear(
        linear_method_cls=Method, det_gemm=SimpleNamespace(linear=linear)
    )
    vllm_runtime._patch_qwen_compute_logits(SimpleNamespace(record_installed_hook=lambda *_: None))
    model.bypass = False
    return model, hidden, tp, calls


@pytest.mark.parametrize("tie", ["flag", "module", "weight"])
def test_npu_rejects_tied_embeddings_before_projection(npu_projection, tie):
    from rl_engine.integrations.common.linear_logp import take_rollout_linear_logp_context

    model, hidden, _, calls = npu_projection
    head = model.lm_head
    head._rl_kernel_real_vocab_size = head.org_vocab_size
    embedding = SimpleNamespace(weight=head.weight.clone())
    if tie == "flag":
        setattr(head, vllm_runtime._STRICT_LM_HEAD_TIED, True)
    elif tie == "module":
        embedding = head
    else:
        embedding.weight = head.weight
    model.model = SimpleNamespace(embed_tokens=embedding)

    with pytest.raises(RuntimeError, match="tied embeddings"):
        model.compute_logits(hidden)
    assert not hasattr(embedding, vllm_runtime._STRICT_PROJECTION_MARKER)
    assert not hasattr(head, vllm_runtime._STRICT_PROJECTION_MARKER)
    assert calls == []
    with pytest.raises(RuntimeError, match="no matching"):
        take_rollout_linear_logp_context()


def test_npu_projection_must_run_before_context_is_published(npu_projection):
    from rl_engine.integrations.common.linear_logp import take_rollout_linear_logp_context

    model, hidden, tp, calls = npu_projection
    assert model.compute_logits(hidden).shape == (2, 4)
    context = take_rollout_linear_logp_context()
    assert (context.real_vocab_size, context.global_vocab_size) == (4, 8)
    assert calls == [1]
    model.bypass = True
    with pytest.raises(RuntimeError, match="bypassed"):
        model.compute_logits(hidden)
    with pytest.raises(RuntimeError, match="no matching"):
        take_rollout_linear_logp_context()
    tp.world_size = 2
    with pytest.raises(RuntimeError, match="TP=1"):
        model.compute_logits(hidden)


@pytest.mark.parametrize("value", [-1.0, float("-inf"), float("inf"), float("nan")])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_npu_invalid_temperature(monkeypatch, value, as_tensor):
    temperature = torch.tensor([0.5, value]) if as_tensor else value
    op, calls = _npu_logp_operator(monkeypatch)
    op._native_forward = lambda *args, **kw: pytest.fail("sampler ran before validation")
    for mode in ("raw_logprobs", "processed_logprobs"):
        with pytest.raises(ValueError, match="temperature"):
            op(
                SimpleNamespace(logprobs_mode=mode),
                torch.zeros(1, 4),
                SimpleNamespace(temperature=temperature),
            )
    assert not calls
    with pytest.raises(ValueError, match="temperature"):
        LinearLogpWrapper._temperature_tensor(temperature, rows=2, device=torch.device("cpu"))


def test_npu_disabled_filters_and_tensor_ids():
    metadata = SimpleNamespace(
        max_num_logprobs=None,
        logprob_token_ids=torch.tensor([1, 2]),
        min_p=torch.zeros(2),
        presence_penalties=torch.zeros(2),
        frequency_penalties=torch.zeros(2),
        repetition_penalties=torch.ones(2),
        logitsprocs=[],
        top_p=torch.ones(2),
    )
    vllm_operators._reject_unsupported_npu_sampling(metadata, vocab_size=4)


def test_npu_unit_temperature_preserves_promotion(monkeypatch):
    wrapper = LinearLogpWrapper()
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    _force_tensor_device_type(monkeypatch, "npu")

    def score(values, ids):
        assert values.dtype == torch.float32
        assert torch.equal(values, logits.float())
        return torch.zeros(1)

    monkeypatch.setattr(wrapper, "_resolve_ascend_logp", lambda: score)
    monkeypatch.setattr(
        wrapper,
        "_temperature_tensor",
        lambda *a, **kw: pytest.fail("unexpected temperature allocation"),
    )
    wrapper.from_local_logits(
        logits,
        torch.tensor([1]),
        tp_group=None,
        vocab_start_index=0,
        global_vocab_size=4,
        real_vocab_size=4,
        temperature=1.0,
    )
    assert wrapper.provenance["arithmetic_contract"]["projection_profile"] == "bf16_reused_logits"


def test_npu_failed_install_restores_sampler_and_allows_retry(monkeypatch):
    import sys

    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    from rl_engine.runtime.plan import IntegrationPlan

    class Base:
        def forward(self):
            pass

    class Sampler(Base):
        pass

    monkeypatch.setitem(sys.modules, "vllm.v1.sample.sampler", SimpleNamespace(Sampler=Sampler))
    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", object)
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_lm_head_padding", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_strict_lm_head_linear", lambda **kw: None)
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_qwen_compute_logits",
        lambda integration: integration.record_installed_hook("logp", "Qwen.compute_logits"),
    )

    def fail(integration):
        assert Sampler.forward is not Base.forward
        raise RuntimeError("FFN failed")

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/R")
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", fail)
    with pytest.raises(RuntimeError, match="FFN failed"):
        vllm_runtime.install_vllm_integration(plan)
    assert "forward" not in vars(Sampler)
    assert not hasattr(Sampler, vllm_runtime._PATCH_MARKER)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda _: None)
    integration = vllm_runtime.install_vllm_integration(plan)
    assert Sampler.forward is not Base.forward
    assert integration.readback()["installed_hooks"]["logp"].split(",") == [
        "Qwen.compute_logits",
        "vllm.v1.sample.sampler.Sampler.forward",
    ]
