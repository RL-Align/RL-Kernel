# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.rollout.vllm import (
    ascend_attention,
    ascend_block_norm,
    ascend_qk,
    runtime,
)
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.runtime.plan import IntegrationPlan


def test_ascend_routes_validate_available_installers(monkeypatch):
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm

    def operator():
        return None

    operator.backend_id = "rlkernel.ascend.test"
    operator.provenance = {"runtime_platform": "npu"}

    def installer(module):
        def install(integration):
            integration.install_operator(module, operator)
            integration.record_installed_hook(module, module)
            return lambda: None

        return install

    monkeypatch.setattr(runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(runtime, "get_active_integration", lambda _: None)
    monkeypatch.setattr(runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(ascend_attention, "install_ascend_attention", installer("attention"))
    monkeypatch.setattr(ascend_qk, "install_ascend_qk", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_block_norm, "install_ascend_block_norm", lambda *_: lambda: None)
    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", object)
    monkeypatch.setattr(runtime, "_patch_qwen_lm_head_padding", lambda: None)
    monkeypatch.setattr(runtime, "_patch_strict_lm_head_linear", lambda **kw: None)
    monkeypatch.setattr(runtime, "_patch_qwen_compute_logits", lambda *_: None)
    monkeypatch.setattr(
        runtime,
        "_patch_sampler",
        lambda integration, *, strict_linear_logp: installer("logp")(integration),
    )
    monkeypatch.setattr(runtime, "_patch_qwen_ffn", installer("ffn"))

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    integration = runtime.install_vllm_integration(plan)
    for module in plan.cases:
        integration.record_execution(module, operator)
    integration.assert_strict_ready()


@pytest.mark.parametrize("head_major", [False, True])
def test_ascend_route_keeps_native_cache_writes(monkeypatch, head_major):
    class NativeImpl:
        def __init__(self, *, eager=True, runner_type="generate"):
            self.vllm_config = SimpleNamespace(
                model_config=SimpleNamespace(enforce_eager=eager, runner_type=runner_type),
                parallel_config=SimpleNamespace(world_size=1),
                speculative_config=None,
                kv_transfer_config=None,
            )
            self.attn_type = "decoder"
            self.sliding_window = self.alibi_slopes = self.sinks = None
            self.scale = 0.125
            self.use_bnsd_kv_cache = head_major

        def forward(self, query, key, value, cache, metadata, output):
            if value is not None:
                # The native writer stores the new token at the next cache position.
                for plane, token in zip(cache, (key, value), strict=True):
                    logical = plane.transpose(1, 2) if head_major else plane
                    logical[0, metadata.seq_lens_list[0] - 1] = token
            return self.forward_impl(query, key, value, cache, metadata, output)

        def forward_impl(self, *args):
            pytest.fail("native attention arithmetic was used by the strict route")

    class Backend:
        get_impl_cls = staticmethod(lambda: NativeImpl)

    class NPUPlatform:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend):
            return selected_backend

    def attend(q, k, v, *, causal, scale):
        assert causal and scale == 0.125
        out = v.mean(dim=2, keepdim=True).expand_as(q)
        return out, q.new_zeros(q.shape[:-1])

    def mock_module(name, **attributes):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    mock_module("vllm.v1.attention.backend", AttentionType=SimpleNamespace(DECODER="decoder"))
    mock_module(
        "vllm_ascend.attention.attention_v1",
        AscendAttentionBackend=Backend,
        AscendAttentionBackendImpl=NativeImpl,
    )
    mock_module("vllm_ascend.platform", NPUPlatform=NPUPlatform)
    monkeypatch.setattr(
        ascend_attention,
        "DeterministicAttentionAscendOp",
        lambda: SimpleNamespace(forward_with_lse=attend),
    )
    integration = VllmIntegration(
        IntegrationPlan.from_case_ids(attention="P/R"), rl_kernel_operators={}
    )
    ascend_attention.install_ascend_paged_attention(integration)

    native_backend = f"{Backend.__module__}.{Backend.__name__}"
    assert NPUPlatform.get_attn_backend_cls(native_backend) == native_backend
    with pytest.raises(ValueError, match="AscendFABackend"):
        NPUPlatform.get_attn_backend_cls("vllm_ascend.attention.fa3_v1.AscendFABackend")

    impl = Backend.get_impl_cls()
    with pytest.raises(ValueError, match="enforce-eager"):
        impl(eager=False)
    with pytest.raises(ValueError, match="standard causal decoder"):
        impl(runner_type="pooling")
    impl = impl()
    cache = (torch.zeros(1, 2, 1, 4), torch.zeros(1, 2, 1, 4))
    if head_major:
        cache = tuple(plane.transpose(1, 2) for plane in cache)
    q, out = torch.zeros(2, 1, 4), torch.full((2, 4), -1.0)
    metadata = SimpleNamespace(
        causal=True,
        num_actual_tokens=1,
        seq_lens_list=[1],
        actual_seq_lengths_q=[1],
        block_tables=torch.tensor([[0]]),
    )
    for length, token, expected in ((1, 2.0, 2.0), (2, 4.0, 3.0)):
        metadata.seq_lens_list[0] = length
        assert impl.forward(q, q[0], torch.full_like(q[0], token), cache, metadata, out) is out
        assert out.tolist() == [[expected] * 4, [0.0] * 4]
    integration.assert_strict_ready()
    assert integration.readback()["operators"]["attention"]["call_count"] == 2
