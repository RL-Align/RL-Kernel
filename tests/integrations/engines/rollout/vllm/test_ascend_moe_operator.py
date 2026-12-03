# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rl_engine.integrations.common.linear_logp import (
    clear_rollout_linear_logp_context,
    take_rollout_linear_logp_context,
)
from rl_engine.integrations.common.state import clear_active_integration
from rl_engine.integrations.engines.rollout.vllm import moe as vllm_moe
from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.engines.rollout.vllm.moe import (
    ASCEND_MOE_BACKEND_ID,
    STRICT_PROJECTION_MARKER,
    VllmAscendMoEOperator,
    assert_qwen_moe_rollout_hooks_active,
    extract_qwen3_moe_weights,
    pairwise_combine_slots,
    patch_qwen_moe_attention_projections,
    patch_qwen_moe_compute_logits,
    patch_qwen_moe_ffn,
    route_tokens_deterministic,
)
from rl_engine.runtime.plan import IntegrationPlan


class _FakeDetGemm:
    """CPU reference stand-in for DetGemmAscendOp.linear."""

    def linear(self, activations: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = activations.float() @ weight.float().t()
        return out.to(dtype=activations.dtype)


class _FakeSwiGLU:
    """CPU reference stand-in for SwiGLUAscendOp."""

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        out = F.silu(gate.float()) * up.float()
        return out.to(dtype=gate.dtype)


def _make_fused_moe_module(
    *,
    num_experts: int = 4,
    top_k: int = 2,
    hidden_size: int = 8,
    intermediate_size: int = 6,
    shared_intermediate_size: int = 4,
    with_shared_expert: bool = True,
    with_shared_gate: bool = True,
    renormalize: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 7,
) -> SimpleNamespace:
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * 0.25).to(dtype=dtype)

    module = SimpleNamespace(
        top_k=top_k,
        renormalize=renormalize,
        scoring_func="softmax",
        gate=SimpleNamespace(weight=rand(num_experts, hidden_size)),
        experts=SimpleNamespace(
            w13_weight=rand(num_experts, 2 * intermediate_size, hidden_size),
            w2_weight=rand(num_experts, hidden_size, intermediate_size),
        ),
    )
    if with_shared_expert:
        module.shared_expert = SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=rand(2 * shared_intermediate_size, hidden_size)
            ),
            down_proj=SimpleNamespace(weight=rand(hidden_size, shared_intermediate_size)),
        )
    if with_shared_gate:
        module.shared_expert_gate = SimpleNamespace(weight=rand(1, hidden_size))
    return module


def _reference_moe_forward(
    hidden_states: torch.Tensor,
    module: SimpleNamespace,
) -> torch.Tensor:
    """Independent FP32 reference matching the PR #716 Qwen3.6 MoE equations."""

    weights = extract_qwen3_moe_weights(module)
    orig_shape = hidden_states.shape
    x = hidden_states.reshape(-1, orig_shape[-1])
    router_logits = (x.float() @ weights.router_weight.float().t()).to(dtype=x.dtype)
    topk_w, topk_idx = route_tokens_deterministic(
        router_logits,
        top_k=weights.top_k,
        renormalize=weights.renormalize,
        scoring_func=weights.scoring_func,
    )

    out_rows = []
    for t in range(x.size(0)):
        row = x[t : t + 1]
        slot_terms = []
        for slot in range(weights.top_k):
            e = int(topk_idx[t, slot].item())
            g = (row.float() @ weights.expert_gate_weights[e].float().t()).to(dtype=x.dtype)
            u = (row.float() @ weights.expert_up_weights[e].float().t()).to(dtype=x.dtype)
            act = (F.silu(g.float()) * u.float()).to(dtype=x.dtype)
            e_out = (act.float() @ weights.expert_down_weights[e].float().t()).to(dtype=x.dtype)
            slot_terms.append(e_out.float() * topk_w[t, slot].float())
        acc = pairwise_combine_slots(torch.stack(slot_terms, dim=1))
        if weights.shared_gate_weight is not None:
            sg = (row.float() @ weights.shared_gate_weight.float().t()).to(dtype=x.dtype)
            su = (row.float() @ weights.shared_up_weight.float().t()).to(dtype=x.dtype)
            sa = (F.silu(sg.float()) * su.float()).to(dtype=x.dtype)
            s_out = (sa.float() @ weights.shared_down_weight.float().t()).to(dtype=x.dtype).float()
            if weights.shared_expert_gate_weight is not None:
                gate_v = (
                    row.float() @ weights.shared_expert_gate_weight.float().t()
                ).to(dtype=x.dtype).float()
                s_out = s_out * torch.sigmoid(gate_v)
            acc = acc + s_out
        out_rows.append(acc.to(dtype=x.dtype))
    return torch.cat(out_rows, dim=0).reshape(*orig_shape)


def test_route_tokens_deterministic_breaks_ties_by_lower_expert_id():
    # All 4 experts have identical logits -> must pick [0, 1] deterministically.
    logits = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.5, 2.0, 2.0, 0.5]], dtype=torch.bfloat16)
    weights, indices = route_tokens_deterministic(logits, top_k=2, renormalize=True)
    assert indices.tolist() == [[0, 1], [1, 2]]
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-6)

    # Underflow boundary: softmax([1000, -1000, -999]) underflows both -1000 and
    # -999 to 0.0 in FP32, so ranking must use raw logits and select [0, 2].
    underflow_logits = torch.tensor([[1000.0, -1000.0, -999.0]], dtype=torch.float32)
    _, underflow_indices = route_tokens_deterministic(
        underflow_logits, top_k=2, renormalize=True
    )
    assert underflow_indices.tolist() == [[0, 2]]

    # Sigmoid underflow boundary: [-1000, -1001] with top_k=1, renormalize=True
    # must select expert 0 with weight 1.0 (not 0/0 NaN).
    sig_logits = torch.tensor([[-1000.0, -1001.0]], dtype=torch.float32)
    sig_weights, sig_indices = route_tokens_deterministic(
        sig_logits, top_k=1, renormalize=True, scoring_func="sigmoid"
    )
    assert sig_indices.tolist() == [[0]]
    assert torch.isfinite(sig_weights).all()
    assert torch.allclose(sig_weights, torch.tensor([[1.0]], dtype=torch.float32))


def test_moe_parallel_world_sizes_fail_closed_on_query_error(monkeypatch):
    def boom():
        raise RuntimeError("process group not initialized")

    fake_dist_tp_err = SimpleNamespace(get_tensor_model_parallel_world_size=boom)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(distributed=fake_dist_tp_err))
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_dist_tp_err)
    with pytest.raises(RuntimeError, match="failed to query vLLM TP world size"):
        vllm_moe._vllm_moe_parallel_world_sizes()

    fake_dist_ep_missing = SimpleNamespace(get_tensor_model_parallel_world_size=lambda: 1)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(distributed=fake_dist_ep_missing))
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_dist_ep_missing)
    with pytest.raises(RuntimeError, match="requires vllm.distributed.get_ep_group"):
        vllm_moe._vllm_moe_parallel_world_sizes()

    fake_dist_ep_err = SimpleNamespace(
        get_tensor_model_parallel_world_size=lambda: 1,
        get_ep_group=boom,
    )
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(distributed=fake_dist_ep_err))
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_dist_ep_err)
    with pytest.raises(RuntimeError, match="failed to query vLLM EP world size"):
        vllm_moe._vllm_moe_parallel_world_sizes()


def test_extract_weights_supports_all_three_layouts():
    fused = _make_fused_moe_module()
    w_fused = extract_qwen3_moe_weights(fused)
    assert w_fused.layout == "vllm_fused_moe"
    assert len(w_fused.expert_gate_weights) == 4
    assert w_fused.shared_gate_weight is not None
    assert w_fused.shared_expert_gate_weight is not None

    # PR #716 HF transposed layout: gate_up_proj [E, H, 2*I], down_proj [E, I, H]
    hf_mod = SimpleNamespace(
        num_experts_per_tok=2,
        norm_topk_prob=True,
        gate=fused.gate,
        experts=SimpleNamespace(
            gate_up_proj=fused.experts.w13_weight.transpose(1, 2).contiguous(),
            down_proj=fused.experts.w2_weight.transpose(1, 2).contiguous(),
        ),
        shared_expert=SimpleNamespace(
            gate_proj=SimpleNamespace(weight=w_fused.shared_gate_weight),
            up_proj=SimpleNamespace(weight=w_fused.shared_up_weight),
            down_proj=SimpleNamespace(weight=w_fused.shared_down_weight),
        ),
        shared_expert_gate=fused.shared_expert_gate,
    )
    w_hf = extract_qwen3_moe_weights(hf_mod)
    assert w_hf.layout == "qwen36_hf_transposed"
    for idx in range(4):
        assert torch.equal(w_hf.expert_gate_weights[idx], w_fused.expert_gate_weights[idx])
        assert torch.equal(w_hf.expert_up_weights[idx], w_fused.expert_up_weights[idx])
        assert torch.equal(w_hf.expert_down_weights[idx], w_fused.expert_down_weights[idx])

    # Per-expert ModuleList layout
    per_expert = SimpleNamespace(
        top_k=2,
        renormalize=True,
        gate=fused.gate,
        experts=[
            SimpleNamespace(
                gate_proj=SimpleNamespace(weight=w_fused.expert_gate_weights[i]),
                up_proj=SimpleNamespace(weight=w_fused.expert_up_weights[i]),
                down_proj=SimpleNamespace(weight=w_fused.expert_down_weights[i]),
            )
            for i in range(4)
        ],
    )
    w_list = extract_qwen3_moe_weights(per_expert)
    assert w_list.layout == "per_expert_modules"
    assert w_list.shared_gate_weight is None


def test_moe_operator_matches_reference_and_is_prefill_decode_invariant(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    module = _make_fused_moe_module(num_experts=6, top_k=2, hidden_size=12, intermediate_size=8)
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)

    gen = torch.Generator().manual_seed(42)
    prefill_hidden = (torch.randn(5, 12, generator=gen) * 0.5).to(dtype=torch.bfloat16)

    prefill_out = op(module, prefill_hidden)
    ref_out = _reference_moe_forward(prefill_hidden, module)
    assert torch.equal(prefill_out, ref_out)

    # Ordinary decode (1 token at a time) must be bitwise equal to prefill rows.
    decode_rows = [op(module, prefill_hidden[i : i + 1]) for i in range(prefill_hidden.size(0))]
    decode_out = torch.cat(decode_rows, dim=0)
    assert torch.equal(prefill_out, decode_out)

    prov = op.provenance
    assert prov["runtime_platform"] == "npu"
    assert prov["operator"] == ASCEND_MOE_BACKEND_ID
    assert prov["fallback"] is False
    assert prov["execution"]["weight_layout"] == "vllm_fused_moe"
    assert prov["execution"]["num_experts"] == 6
    assert prov["execution"]["top_k"] == 2
    assert prov["execution"]["has_shared_expert"] is True
    assert prov["execution"]["has_shared_expert_gate"] is True


def test_moe_operator_fails_closed_on_multi_tp_ep_or_non_npu(monkeypatch):
    module = _make_fused_moe_module()
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hidden = torch.zeros(2, 8, dtype=torch.bfloat16)

    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "cuda")
    with pytest.raises(RuntimeError, match="requires NPU"):
        op(module, hidden)

    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (2, 1))
    with pytest.raises(RuntimeError, match="TP=1 and EP=1"):
        op(module, hidden)

    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 4))
    with pytest.raises(RuntimeError, match="TP=1 and EP=1"):
        op(module, hidden)


def test_patch_qwen_moe_ffn_respects_plan_and_records_strict_ready(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    native_calls = []

    class FakeMoeBlock:
        def __init__(self, backing: SimpleNamespace) -> None:
            self.__dict__.update(backing.__dict__)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            native_calls.append(hidden_states.shape)
            return hidden_states + 1.0

    backing = _make_fused_moe_module()
    hidden = torch.ones(3, 8, dtype=torch.bfloat16)

    # P/P must stay on native forward.
    plan_p = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    integration_p = VllmIntegration(plan_p, rl_kernel_operators={})
    patch_qwen_moe_ffn(integration_p, moe_classes=(FakeMoeBlock,))
    block_p = FakeMoeBlock(backing)
    out_p = block_p.forward(hidden)
    assert torch.equal(out_p, hidden + 1.0)
    assert len(native_calls) == 1

    # Fresh class for P/R strict Ascend route.
    class FakeStrictMoeBlock:
        def __init__(self, backing_ns: SimpleNamespace) -> None:
            self.__dict__.update(backing_ns.__dict__)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("native MoE forward must not run on R route")

    plan_r = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    integration_r = VllmIntegration(plan_r, rl_kernel_operators={})
    moe_op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hooks = patch_qwen_moe_ffn(
        integration_r,
        moe_classes=(FakeStrictMoeBlock,),
        moe_operator=moe_op,
    )
    assert len(hooks) == 1
    block_r = FakeStrictMoeBlock(backing)
    out_r = block_r.forward(hidden)
    assert torch.equal(out_r, _reference_moe_forward(hidden, backing))
    integration_r.assert_strict_ready()
    readback = integration_r.readback()
    assert readback["operators"]["ffn"]["backend_id"] == ASCEND_MOE_BACKEND_ID
    assert readback["operators"]["ffn"]["call_count"] == 1


def test_patch_qwen_moe_compute_logits_and_attention_projections():
    assert STRICT_PROJECTION_MARKER == vllm_runtime._STRICT_PROJECTION_MARKER

    class FakeMoeAttention:
        def __init__(self) -> None:
            self.qkv_proj = SimpleNamespace(weight=torch.ones(6, 4, dtype=torch.bfloat16))
            self.o_proj = SimpleNamespace(weight=torch.ones(4, 4, dtype=torch.bfloat16))

    attn_hooks = patch_qwen_moe_attention_projections(attention_classes=(FakeMoeAttention,))
    assert len(attn_hooks) == 1
    attn = FakeMoeAttention()
    assert getattr(attn.qkv_proj, STRICT_PROJECTION_MARKER) == "qkv"
    assert getattr(attn.o_proj, STRICT_PROJECTION_MARKER) == "o_proj"

    # Actually invoke the runtime-wrapped linear method to confirm strict GEMM hits.
    strict_gemm_calls = []

    class RecordingDetGemm:
        def linear(
            self, x: torch.Tensor, w: torch.Tensor, *, out: torch.Tensor | None = None
        ) -> torch.Tensor:
            del out
            strict_gemm_calls.append((tuple(x.shape), tuple(w.shape)))
            return (x.float() @ w.float().t()).to(dtype=x.dtype)

    class FakeRMSNorm:
        def __init__(self) -> None:
            pass

        def forward_native(self, x, residual=None):
            return x if residual is None else (x, residual)

    class FakeLinearMethod:
        def apply(self, layer, x, bias=None):
            raise AssertionError("native linear_method.apply must not run on marked projection")

    class FakeDummyAttention:
        def __init__(self) -> None:
            self.qkv_proj = SimpleNamespace()
            self.o_proj = SimpleNamespace()

    vllm_runtime._patch_qwen3_strict_model(
        rms_norm_cls=FakeRMSNorm,
        rotary_cls=None,
        linear_method_cls=FakeLinearMethod,
        attention_cls=FakeDummyAttention,
        row_parallel_cls=None,
        det_gemm=RecordingDetGemm(),
    )
    linear_method = FakeLinearMethod()
    qkv_out = linear_method.apply(attn.qkv_proj, torch.ones(2, 4, dtype=torch.bfloat16))
    o_out = linear_method.apply(attn.o_proj, torch.ones(2, 4, dtype=torch.bfloat16))
    assert qkv_out.shape == (2, 6)
    assert o_out.shape == (2, 4)
    assert strict_gemm_calls == [((2, 4), (6, 4)), ((2, 4), (4, 4))]

    class FakeMoeForCausalLM:
        def __init__(self) -> None:
            self.lm_head = SimpleNamespace(
                weight=torch.ones(16, 8, dtype=torch.bfloat16),
                bias=None,
                shard_indices=SimpleNamespace(padded_org_vocab_start_index=0),
                num_embeddings_padded=16,
                org_vocab_size=12,
            )

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states @ self.lm_head.weight.t()

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/R")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    hooks = patch_qwen_moe_compute_logits(
        integration,
        causal_lm_classes=(FakeMoeForCausalLM,),
        get_pp_group_fn=lambda: SimpleNamespace(is_last_rank=True),
        get_tp_group_fn=lambda: SimpleNamespace(device_group="tp0"),
    )
    assert len(hooks) == 1

    clear_rollout_linear_logp_context()
    model = FakeMoeForCausalLM()
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)
    logits = model.compute_logits(hidden)
    assert logits.shape == (2, 16)
    assert getattr(model.lm_head, STRICT_PROJECTION_MARKER) == "lm_head"
    ctx = take_rollout_linear_logp_context()
    assert ctx is not None
    assert ctx.global_vocab_size == 16
    assert ctx.real_vocab_size == 12
    assert ctx.tp_group == "tp0"


def test_pairwise_combine_slots_distinguishes_pairwise_from_left_to_right():
    # Cancellation input:
    # - Left-to-right FP32: (((1.0 + 1.0) + 1e8) + (-1e8)) == 0.0 (2.0 absorbed by 1e8)
    # - Pairwise FP32:      (1.0 + 1.0) + (1e8 + (-1e8)) == 2.0
    slots = torch.tensor([[[1.0], [1.0], [1e8], [-1e8]]], dtype=torch.float32)
    left_to_right = ((slots[:, 0] + slots[:, 1]) + slots[:, 2]) + slots[:, 3]
    pairwise = pairwise_combine_slots(slots)
    assert float(left_to_right.item()) == 0.0
    assert float(pairwise.item()) == 2.0


def test_moe_operator_works_under_inference_mode_and_reflects_expert_weight_swap(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    with torch.inference_mode():
        # Router always selects experts 0 and 1.
        router_w = torch.tensor(
            [[10.0, 0.0, 0.0, 0.0], [9.0, 0.0, 0.0, 0.0], [-5.0, 0.0, 0.0, 0.0]],
            dtype=torch.bfloat16,
        )
        experts = [
            SimpleNamespace(
                gate_proj=SimpleNamespace(weight=torch.ones(4, 4, dtype=torch.bfloat16) * 0.25),
                up_proj=SimpleNamespace(weight=torch.ones(4, 4, dtype=torch.bfloat16) * 0.25),
                down_proj=SimpleNamespace(weight=torch.ones(4, 4, dtype=torch.bfloat16) * 0.25),
            )
            for _ in range(3)
        ]
        module = SimpleNamespace(
            top_k=2,
            renormalize=True,
            scoring_func="softmax",
            gate=SimpleNamespace(weight=router_w),
            experts=experts,
        )
        hidden = torch.tensor([[1.0, 0.5, -0.5, 0.25]], dtype=torch.bfloat16)
        out_before = op(module, hidden)
        assert torch.equal(out_before, _reference_moe_forward(hidden, module))

        # Swap one routed expert's weight parameter and verify the new weight takes effect.
        experts[0].down_proj.weight = torch.ones(4, 4, dtype=torch.bfloat16) * -0.5
        out_after = op(module, hidden)
        assert torch.equal(out_after, _reference_moe_forward(hidden, module))
        assert not torch.equal(out_before, out_after)


def test_assert_qwen_moe_rollout_hooks_active_catches_missing_hooks(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    class FakeMoeBlock:
        def __init__(self, backing_ns: SimpleNamespace) -> None:
            self.__dict__.update(backing_ns.__dict__)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    moe_op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    patch_qwen_moe_ffn(integration, moe_classes=(FakeMoeBlock,), moe_operator=moe_op)

    qkv = SimpleNamespace()
    o_proj = SimpleNamespace()
    lm_head = SimpleNamespace()
    fake_model = SimpleNamespace(modules=lambda: [qkv, o_proj, lm_head])

    # Before execution and marking, assertion must fail loudly.
    with pytest.raises(RuntimeError, match="zero executions"):
        assert_qwen_moe_rollout_hooks_active(integration, model=fake_model)

    # Execute MoE block and mark projections + LM head, but attention/logp still
    # have zero execution records -> must still fail loudly.
    block = FakeMoeBlock(_make_fused_moe_module())
    block.forward(torch.ones(2, 8, dtype=torch.bfloat16))
    setattr(qkv, STRICT_PROJECTION_MARKER, "qkv")
    setattr(o_proj, STRICT_PROJECTION_MARKER, "o_proj")
    setattr(lm_head, STRICT_PROJECTION_MARKER, "lm_head")
    integration.record_installed_hook("logp", "fake.Qwen3MoeForCausalLM.compute_logits")
    with pytest.raises(RuntimeError, match="strict attention operator recorded zero executions"):
        assert_qwen_moe_rollout_hooks_active(integration, model=fake_model)

    # Record real attention and logp executions through integration.execute().
    class _FakeCallableOp:
        def __init__(self, backend_id: str) -> None:
            self.backend_id = backend_id
            self.provenance = {"runtime_platform": "npu", "fallback": False}

        def __call__(self, value: torch.Tensor) -> torch.Tensor:
            return value

    fake_attn_op = _FakeCallableOp("rlkernel.ascend.deterministic_attention")
    fake_logp_op = _FakeCallableOp("rlkernel.ascend.fused_logp")
    integration.install_operator("attention", fake_attn_op)
    integration.install_operator("logp", fake_logp_op)
    integration.execute("attention", lambda x: x, torch.zeros(1))
    integration.execute("logp", lambda x: x, torch.zeros(1))

    summary = assert_qwen_moe_rollout_hooks_active(integration, model=fake_model)
    assert summary == {
        "moe_ffn_calls": 1,
        "marked_qkv_projections": 1,
        "marked_o_projections": 1,
        "marked_lm_heads": 1,
        "attention_calls": 1,
        "logp_calls": 1,
    }


def test_install_vllm_integration_npu_wires_moe_hooks(monkeypatch):
    called = []

    monkeypatch.setattr(vllm_runtime, "_rollout_platform", lambda: "npu")
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen3_strict_model", lambda: None)
    monkeypatch.setattr(
        vllm_runtime,
        "patch_qwen_moe_attention_projections",
        lambda: called.append("moe_attn"),
    )
    monkeypatch.setattr(vllm_runtime, "_register_attention_backend", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(
        vllm_runtime,
        "patch_qwen_moe_ffn",
        lambda integration: called.append(("moe_ffn", type(integration).__name__)),
    )
    monkeypatch.setattr(vllm_runtime, "_patch_sampler", lambda *_, **__: None)

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    clear_active_integration("vllm")
    try:
        vllm_runtime.install_vllm_integration(plan)
        assert "moe_attn" in called
        assert ("moe_ffn", "VllmIntegration") in called
    finally:
        clear_active_integration("vllm")
