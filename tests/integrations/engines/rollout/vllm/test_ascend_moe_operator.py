# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import math
import struct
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
    STRICT_LM_HEAD_TIED_MARKER,
    STRICT_PROJECTION_MARKER,
    VllmAscendMoEOperator,
    assert_qwen_moe_rollout_hooks_active,
    bind_moe_rollout_block_norm,
    bind_moe_rollout_qk,
    discover_qwen_moe_attention_classes,
    discover_qwen_moe_block_classes,
    discover_qwen_moe_causal_lm_classes,
    discover_qwen_moe_model_classes,
    extract_qwen3_moe_weights,
    install_qwen_moe_ascend_attention,
    install_qwen_moe_ascend_block_norm,
    install_qwen_moe_ascend_qk,
    invalidate_qwen_moe_weight_cache,
    pairwise_combine_slots,
    patch_qwen_moe_attention_projections,
    patch_qwen_moe_compute_logits,
    patch_qwen_moe_ffn,
    patch_qwen_moe_weight_loading,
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


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _independent_pairwise_sum_f32(values: list[float]) -> float:
    level = [_f32(v) for v in values]
    while len(level) > 1:
        nxt: list[float] = []
        for idx in range(0, len(level), 2):
            if idx + 1 < len(level):
                nxt.append(_f32(level[idx] + level[idx + 1]))
            else:
                nxt.append(level[idx])
        level = nxt
    return level[0]


def _independent_cpu_route_reference(
    router_logits: torch.Tensor,
    *,
    top_k: int,
    renormalize: bool = True,
    scoring_func: str = "softmax",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent Python/FP32 router oracle (does not call production code)."""

    rows_w: list[list[float]] = []
    rows_idx: list[list[int]] = []
    for row in router_logits.to(dtype=torch.float32).tolist():
        f32_row = [_f32(v) for v in row]
        # Stable descending by raw FP32 logit; lower expert index wins ties.
        ranked = sorted(enumerate(f32_row), key=lambda item: (-item[1], item[0]))
        picked = ranked[:top_k]
        indices = [idx for idx, _ in picked]
        if scoring_func == "softmax":
            row_max = max(f32_row)
            exps = [_f32(math.exp(_f32(v - row_max))) for v in f32_row]
            denom_all = _independent_pairwise_sum_f32(exps)
            probs = [_f32(e / denom_all) for e in exps]
            weights = [probs[idx] for idx in indices]
            if renormalize:
                denom_k = _independent_pairwise_sum_f32(weights)
                weights = [_f32(w / denom_k) for w in weights]
        elif scoring_func == "sigmoid":
            if renormalize:
                log_sigs = [
                    _f32(-math.log1p(math.exp(-v)) if v >= 0.0 else v - math.log1p(math.exp(v)))
                    for _, v in picked
                ]
                m = max(log_sigs)
                exps = [_f32(math.exp(_f32(v - m))) for v in log_sigs]
                denom_k = _independent_pairwise_sum_f32(exps)
                weights = [_f32(e / denom_k) for e in exps]
            else:
                weights = [
                    _f32(
                        1.0 / (1.0 + math.exp(-v))
                        if v >= 0.0
                        else math.exp(v) / (1.0 + math.exp(v))
                    )
                    for _, v in picked
                ]
        else:
            raise ValueError(f"unsupported scoring_func {scoring_func!r}")
        rows_w.append(weights)
        rows_idx.append(indices)
    return torch.tensor(rows_w, dtype=torch.float32), torch.tensor(rows_idx, dtype=torch.long)


def _reference_moe_forward(
    hidden_states: torch.Tensor,
    module: SimpleNamespace,
) -> torch.Tensor:
    """Independent FP32 reference matching the PR #716 Qwen3.6 MoE equations."""

    weights = extract_qwen3_moe_weights(module)
    orig_shape = hidden_states.shape
    x = hidden_states.reshape(-1, orig_shape[-1])
    router_logits = (x.float() @ weights.router_weight.float().t()).to(dtype=x.dtype)
    topk_w, topk_idx = _independent_cpu_route_reference(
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

    # Sigmoid scoring is outside the Task 31 softmax contract and must fail closed.
    sig_logits = torch.tensor([[-1000.0, -1001.0]], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="moe.softmax_fixed_tree.v1"):
        route_tokens_deterministic(
            sig_logits, top_k=1, renormalize=True, scoring_func="sigmoid"
        )


def test_fixed_pairwise_router_sum_and_batch_invariance():
    # Pairwise sum distinguishes (1+1)+(1e8-1e8)=2.0 from left-to-right 0.0.
    cancel = torch.tensor([[1.0, 1.0, 1e8, -1e8]], dtype=torch.float32)
    assert float(vllm_moe._fixed_pairwise_row_sum(cancel).item()) == 2.0
    # Odd width also reduces cleanly.
    odd = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=torch.float32)
    assert float(vllm_moe._fixed_pairwise_row_sum(odd).item()) == 15.0

    gen = torch.Generator().manual_seed(99)
    logits = torch.randn(7, 9, generator=gen, dtype=torch.float32)
    for renorm in (True, False):
        batch_w, batch_idx = route_tokens_deterministic(
            logits, top_k=3, renormalize=renorm, scoring_func="softmax"
        )
        for row in range(logits.size(0)):
            single_w, single_idx = route_tokens_deterministic(
                logits[row : row + 1], top_k=3, renormalize=renorm, scoring_func="softmax"
            )
            assert torch.equal(batch_idx[row : row + 1], single_idx)
            assert torch.equal(
                batch_w[row : row + 1].view(torch.int32),
                single_w.view(torch.int32),
            )


def test_moe_operator_supports_pluggable_router_backend_and_records_provenance(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    module = _make_fused_moe_module(num_experts=4, top_k=2, hidden_size=8, intermediate_size=6)
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)

    default_op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    default_op(module, hidden)
    assert default_op.provenance["execution"]["router_backend"] == "fp32_fixed_tree_stable_topk"
    assert default_op.provenance["execution"]["router_cross_platform_exact_declared"] is False
    assert default_op.provenance["execution"]["router_runtime_value_checks"] is False

    router_calls = []

    class _CustomAscendRouter:
        backend_id = "rlkernel.ascend.moe_router.v1"
        cross_platform_exact = True

        def __call__(self, router_logits, *, top_k, renormalize, scoring_func):
            router_calls.append((tuple(router_logits.shape), top_k, renormalize, scoring_func))
            weights = torch.full((router_logits.size(0), top_k), 1.0 / top_k, dtype=torch.float32)
            indices = torch.arange(top_k, dtype=torch.long).unsqueeze(0).expand(
                router_logits.size(0), -1
            )
            return weights, indices.contiguous()

    plugged_op = VllmAscendMoEOperator(
        gemm_factory=_FakeDetGemm,
        swiglu_factory=_FakeSwiGLU,
        router_backend=_CustomAscendRouter(),
    )
    out = plugged_op(module, hidden)
    assert out.shape == hidden.shape
    assert router_calls == [((2, 4), 2, True, "softmax")]
    assert plugged_op.provenance["execution"]["router_backend"] == "rlkernel.ascend.moe_router.v1"
    assert plugged_op.provenance["execution"]["router_cross_platform_exact_declared"] is True
    assert plugged_op.provenance["execution"]["router_runtime_value_checks"] is True

    # Opt-out custom router must record router_runtime_value_checks=False in provenance.
    trusted_router = _CustomAscendRouter()
    trusted_router.skip_runtime_value_checks = True
    trusted_op = VllmAscendMoEOperator(
        gemm_factory=_FakeDetGemm,
        swiglu_factory=_FakeSwiGLU,
        router_backend=trusted_router,
    )
    trusted_op(module, hidden)
    assert trusted_op.provenance["execution"]["router_runtime_value_checks"] is False


def test_router_backend_output_contract_validation_fails_closed(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    module = _make_fused_moe_module(num_experts=4, top_k=2, hidden_size=8, intermediate_size=6)
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)

    bad_cases = [
        # Out-of-range expert ID 99 (previously silently left slot zeroed)
        (
            lambda *a, **k: (
                torch.full((2, 2), 0.5, dtype=torch.float32),
                torch.tensor([[0, 99], [1, 2]], dtype=torch.long),
            ),
            ValueError,
            "out of range",
        ),
        # Negative expert ID
        (
            lambda *a, **k: (
                torch.full((2, 2), 0.5, dtype=torch.float32),
                torch.tensor([[-1, 0], [1, 2]], dtype=torch.long),
            ),
            ValueError,
            "out of range",
        ),
        # Duplicate expert IDs within one token
        (
            lambda *a, **k: (
                torch.full((2, 2), 0.5, dtype=torch.float32),
                torch.tensor([[1, 1], [0, 2]], dtype=torch.long),
            ),
            ValueError,
            "duplicate experts",
        ),
        # Wrong shape
        (
            lambda *a, **k: (
                torch.full((2, 3), 0.5, dtype=torch.float32),
                torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long),
            ),
            ValueError,
            "shape",
        ),
        # Non-FP32 weights
        (
            lambda *a, **k: (
                torch.full((2, 2), 0.5, dtype=torch.bfloat16),
                torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
            ),
            TypeError,
            "float32",
        ),
        # NaN weights
        (
            lambda *a, **k: (
                torch.tensor([[float("nan"), 0.5], [0.5, 0.5]], dtype=torch.float32),
                torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
            ),
            ValueError,
            "finite",
        ),
        # Non-integer indices
        (
            lambda *a, **k: (
                torch.full((2, 2), 0.5, dtype=torch.float32),
                torch.tensor([[0.0, 1.0], [1.0, 2.0]], dtype=torch.float32),
            ),
            TypeError,
            "integer tensor",
        ),
        # Device mismatch (meta vs cpu)
        (
            lambda *a, **k: (
                torch.empty((2, 2), dtype=torch.float32, device="meta"),
                torch.empty((2, 2), dtype=torch.long, device="meta"),
            ),
            ValueError,
            "must stay on",
        ),
    ]
    for bad_router, exc_type, match in bad_cases:
        op = VllmAscendMoEOperator(
            gemm_factory=_FakeDetGemm,
            swiglu_factory=_FakeSwiGLU,
            router_backend=bad_router,
        )
        with pytest.raises(exc_type, match=match):
            op(module, hidden)


def test_moe_backend_bypass_reports_delegated_router_provenance(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    module = _make_fused_moe_module(num_experts=4, top_k=2, hidden_size=8, intermediate_size=6)
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)

    class _FakeFusedMoeBackend:
        backend_id = "rlkernel.ascend.fused_moe.v1"

        def __call__(self, x, weights):
            del weights
            return x * 2.0

    def _must_not_run(*_args, **_kwargs):
        raise AssertionError("router_backend must not run when moe_backend is supplied")

    op = VllmAscendMoEOperator(
        gemm_factory=_FakeDetGemm,
        swiglu_factory=_FakeSwiGLU,
        moe_backend=_FakeFusedMoeBackend(),
        router_backend=_must_not_run,
    )
    out = op(module, hidden)
    assert torch.equal(out, hidden * 2.0)
    exec_prov = op.provenance["execution"]
    assert exec_prov["actual_backend"] == "rlkernel.ascend.fused_moe.v1"
    assert exec_prov["router_backend"] == "delegated_to_moe_backend"
    assert exec_prov["router_cross_platform_exact_declared"] is False
    assert exec_prov["gemm_backend"] == "delegated_to_moe_backend"
    assert exec_prov["combine_order"] == "delegated_to_moe_backend"


def test_route_tokens_deterministic_matches_independent_cpu_oracle():
    gen = torch.Generator().manual_seed(2026)
    logits = torch.randn(6, 8, generator=gen, dtype=torch.float32)
    for renorm in (True, False):
        w_got, idx_got = route_tokens_deterministic(
            logits, top_k=3, renormalize=renorm, scoring_func="softmax"
        )
        w_ref, idx_ref = _independent_cpu_route_reference(
            logits, top_k=3, renormalize=renorm, scoring_func="softmax"
        )
        assert torch.equal(idx_got, idx_ref)
        assert torch.allclose(w_got, w_ref, atol=1e-6, rtol=1e-6)


def test_route_and_combine_zero_bit_parity_with_task31_fixed_tree_references():
    from rl_engine.contracts.operators.moe_numerical import (
        MoECombineInputs,
        MoENumericalContract,
    )
    from rl_engine.reference.moe_numerical.combine import combine_fixed_tree
    from rl_engine.reference.moe_numerical.routing import route_fixed_tree

    gen = torch.Generator().manual_seed(202612)
    for num_experts, top_k in ((4, 2), (7, 3), (8, 4), (9, 5)):
        logits = torch.randn(5, num_experts, generator=gen, dtype=torch.bfloat16)
        for renorm in (True, False):
            contract = MoENumericalContract(
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=6,
                input_dtype="bfloat16",
                output_dtype="bfloat16",
                normalize_selected_weights=renorm,
                shared_expert_mode="separate",
            )
            ref_route = route_fixed_tree(contract, logits)
            got_w, got_ids = route_tokens_deterministic(
                logits, top_k=top_k, renormalize=renorm, scoring_func="softmax"
            )
            assert torch.equal(got_ids, ref_route.expert_ids)
            assert torch.equal(
                got_w.view(torch.int32),
                ref_route.weights.view(torch.int32),
            )

            # Build per-slot BF16 expert outputs and verify exact 0-bit combine parity.
            num_tokens = logits.size(0)
            slot_outputs = (torch.randn(num_tokens, top_k, 6, generator=gen) * 0.5).to(
                dtype=torch.bfloat16
            )
            shared_out = (torch.randn(num_tokens, 6, generator=gen) * 0.25).to(
                dtype=torch.bfloat16
            )
            token_indices = torch.arange(num_tokens, dtype=torch.int64).repeat_interleave(top_k)
            slot_indices = torch.arange(top_k, dtype=torch.int64).repeat(num_tokens)
            expert_indices = got_ids.reshape(-1)
            combine_in = MoECombineInputs(
                num_tokens=num_tokens,
                expert_outputs=slot_outputs.reshape(num_tokens * top_k, 6),
                token_indices=token_indices,
                slot_indices=slot_indices,
                expert_indices=expert_indices,
                routing_expert_ids=got_ids,
                routing_weights=got_w,
                mapping_run_id="run-parity",
                shared_output=shared_out,
            )
            ref_out = combine_fixed_tree(
                contract, combine_in, expected_mapping_run_id="run-parity"
            )
            got_combined = (
                pairwise_combine_slots(slot_outputs.to(torch.float32) * got_w.unsqueeze(-1))
                + shared_out.to(torch.float32)
            ).to(dtype=torch.bfloat16)
            assert torch.equal(got_combined.view(torch.int16), ref_out.view(torch.int16))


@pytest.mark.skipif(
    not (hasattr(torch, "npu") and callable(getattr(torch.npu, "is_available", None))
         and torch.npu.is_available()),
    reason="requires Ascend NPU device",
)
def test_npu_route_tokens_batch_vs_single_raw_byte_invariance():
    gen = torch.Generator().manual_seed(77)
    logits = torch.randn(8, 256, generator=gen, dtype=torch.float32).to("npu")
    batch_w, batch_idx = route_tokens_deterministic(logits, top_k=8, renormalize=True)
    for row in range(logits.size(0)):
        single_w, single_idx = route_tokens_deterministic(
            logits[row : row + 1], top_k=8, renormalize=True
        )
        assert torch.equal(batch_idx[row : row + 1], single_idx)
        assert torch.equal(
            batch_w[row : row + 1].view(torch.int32),
            single_w.view(torch.int32),
        )


def test_vllm_ffn_bind_packed_inference_detects_npu_when_weights_on_cpu(monkeypatch):
    from rl_engine.backends.ascend.ffn import ffn as ascend_ffn
    from rl_engine.integrations.engines.rollout.vllm import operators as vllm_operators

    # Unmocked test against real ascend_ffn.Qwen3FFNOp: CPU weights at bind time
    # must defer device-bound NPU preparation without hitting _validate_npu_tensor,
    # while executing forward with unmoved CPU weights must still fail closed.
    module = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=torch.ones(8, 4, dtype=torch.bfloat16)),
        down_proj=SimpleNamespace(weight=torch.ones(4, 4, dtype=torch.bfloat16)),
    )
    monkeypatch.setattr(vllm_operators, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_operators, "_vllm_tp_coordinates", lambda: (1, 0, None))
    monkeypatch.setattr(
        vllm_operators.VllmFFNOperator,
        "_npu_resolution_tensor",
        staticmethod(
            lambda weight: SimpleNamespace(
                device=SimpleNamespace(type="npu"),
                dtype=weight.dtype,
            )
        ),
    )

    ffn_op = vllm_operators.VllmFFNOperator()
    assert ffn_op.backend_id == ascend_ffn.BACKEND_ID
    assert ffn_op.bind_packed_inference(module) == (0, 1)
    assert ffn_op._npu_prepare_deferred is True
    assert ffn_op.provenance["execution"]["runtime_platform"] == "npu"

    # Forward with weights STILL on CPU must fail closed inside real Qwen3FFNOp.
    monkeypatch.setattr(vllm_operators, "_require_ffn_accelerator", lambda _: "npu")
    fake_npu_hidden = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        dtype=torch.bfloat16,
    )
    with pytest.raises(RuntimeError, match="requires NPU fused_gate_up_weight, got cpu"):
        ffn_op(module, fake_npu_hidden)

    monkeypatch.setattr(vllm_operators, "_vllm_tp_coordinates", lambda: (2, 0, object()))
    with pytest.raises(RuntimeError, match="strict Ascend rollout FFN requires TP=1"):
        ffn_op.bind_packed_inference(module)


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
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    from rl_engine.integrations.engines.rollout.vllm import (
        ascend_attention,
        ascend_block_norm,
        ascend_qk,
    )

    called = []

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(ascend_attention, "install_ascend_attention", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_qk, "install_ascend_qk", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_block_norm, "install_ascend_block_norm", lambda *_: lambda: None)
    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", object)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_lm_head_padding", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_strict_lm_head_linear", lambda **_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_compute_logits", lambda *_: None)
    monkeypatch.setattr(
        vllm_runtime,
        "install_qwen_moe_hybrid_gdn_guard",
        lambda **kw: (
            called.append(("moe_gdn_guard", kw.get("allow_unbound_linear_attention"))),
            lambda: None,
        )[1],
    )
    monkeypatch.setattr(
        vllm_runtime,
        "install_qwen_moe_ascend_attention",
        lambda integration: (called.append(("moe_attn", type(integration).__name__)), lambda: None)[
            1
        ],
    )
    monkeypatch.setattr(
        vllm_runtime,
        "install_qwen_moe_ascend_qk",
        lambda integration: (called.append(("moe_qk", type(integration).__name__)), lambda: None)[
            1
        ],
    )
    monkeypatch.setattr(
        vllm_runtime,
        "install_qwen_moe_ascend_block_norm",
        lambda integration, **kw: (
            called.append(("moe_block_norm", type(integration).__name__)),
            lambda: None,
        )[1],
    )
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(
        vllm_runtime,
        "patch_qwen_moe_weight_loading",
        lambda: called.append("moe_weight_loading"),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "patch_qwen_moe_ffn",
        lambda integration: called.append(("moe_ffn", type(integration).__name__)),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "patch_qwen_moe_compute_logits",
        lambda integration, **kw: called.append(("moe_logits", type(integration).__name__)),
    )
    monkeypatch.setattr(vllm_runtime, "_patch_sampler", lambda *_, **__: None)

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    clear_active_integration("vllm")
    try:
        vllm_runtime.install_vllm_integration(plan)
        assert ("moe_gdn_guard", False) in called
        assert ("moe_attn", "VllmIntegration") in called
        assert ("moe_qk", "VllmIntegration") in called
        assert ("moe_block_norm", "VllmIntegration") in called
        assert "moe_weight_loading" in called
        assert ("moe_ffn", "VllmIntegration") in called
        assert ("moe_logits", "VllmIntegration") in called
    finally:
        clear_active_integration("vllm")


def test_install_qwen_moe_ascend_attention_qk_and_block_norm_instance_binding(monkeypatch):
    class FakeLinearMethod:
        pass

    class FakeBackendImpl:
        head_size = 128
        kv_cache_dtype = torch.bfloat16
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            parallel_config=SimpleNamespace(),
            compilation_config=None,
        )

        def forward_impl(self, *args, **kwargs):
            raise AssertionError("native attention forward_impl must not run")

    class FakeProjection(torch.nn.Linear):
        tp_size = 1
        quant_method = FakeLinearMethod()

    gemm_calls = []

    class RecordingGemm:
        def linear(self, x, w):
            gemm_calls.append((tuple(x.shape), tuple(w.shape)))
            return (x.float() @ w.float().t()).to(dtype=x.dtype)

    attn_calls = []

    class FakeAttnOp:
        backend_id = "rlkernel.ascend.deterministic_attention"
        provenance = {"runtime_platform": "npu", "fallback": False}

        def __call__(self, impl, *args, **kwargs):
            attn_calls.append(impl)
            return args[0]

    class FakeMoeAttention:
        def __init__(self) -> None:
            self.qkv_proj = FakeProjection(8, 24, bias=False, dtype=torch.bfloat16)
            self.o_proj = FakeProjection(8, 8, bias=False, dtype=torch.bfloat16)
            self.attn = SimpleNamespace(impl=FakeBackendImpl())
            self.q_norm = SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16))
            self.k_norm = SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16))
            self.rotary_emb = SimpleNamespace()

    class FakeMoeModel:
        def __init__(self) -> None:
            self.layers = [SimpleNamespace(input_layernorm=object(), post_attention_layernorm=None)]
            self.norm = object()

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={"attention": FakeAttnOp()})
    qk_bound = []
    block_bound = []

    orig_attn_init = FakeMoeAttention.__init__
    orig_model_init = FakeMoeModel.__init__

    restore_attn = install_qwen_moe_ascend_attention(
        integration,
        attention_classes=(FakeMoeAttention,),
        backend_cls=FakeBackendImpl,
        linear_classes=(FakeLinearMethod,),
        gemm=RecordingGemm(),
    )
    restore_qk = install_qwen_moe_ascend_qk(
        integration,
        attention_classes=(FakeMoeAttention,),
        bind_fn=lambda inst: qk_bound.append(inst),
    )
    restore_block = install_qwen_moe_ascend_block_norm(
        integration,
        model_classes=(FakeMoeModel,),
        bind_fn=lambda inst: block_bound.append(inst),
    )

    try:
        layer = FakeMoeAttention()
        assert layer.qkv_proj.skip_weight_nz_conversion is True
        assert layer.o_proj.skip_weight_nz_conversion is True
        assert getattr(layer.qkv_proj, STRICT_PROJECTION_MARKER) == "qkv"
        assert getattr(layer.o_proj, STRICT_PROJECTION_MARKER) == "o_proj"
        assert qk_bound == [layer]

        x = torch.ones(2, 8, dtype=torch.bfloat16)
        qkv, _ = layer.qkv_proj(x)
        out, _ = layer.o_proj(qkv[:, :8])
        assert qkv.shape == (2, 24)
        assert out.shape == (2, 8)
        assert gemm_calls == [((2, 8), (24, 8)), ((2, 8), (8, 8))]

        attn_out = layer.attn.impl.forward_impl(x)
        assert torch.equal(attn_out, x)
        assert attn_calls == [layer.attn.impl]

        model = FakeMoeModel()
        assert block_bound == [model]

        hooks = integration.readback()["installed_hooks"]["attention"]
        assert "FakeMoeAttention.attn.impl.forward_impl" in hooks
        assert "FakeMoeAttention.q_norm,k_norm,rotary_emb" in hooks
        assert "FakeMoeModel.ascend_block_norm" in hooks
    finally:
        restore_block()
        restore_qk()
        restore_attn()

    assert FakeMoeAttention.__init__ is orig_attn_init
    assert FakeMoeModel.__init__ is orig_model_init
    assert not hasattr(FakeMoeAttention, vllm_moe._MOE_ASCEND_ATTN_PATCH_MARKER)
    assert not hasattr(FakeMoeAttention, vllm_moe._MOE_ASCEND_QK_PATCH_MARKER)


def test_patch_qwen_moe_compute_logits_enforces_npu_logp_guards(monkeypatch):
    class FakeMoeCausalLM:
        def __init__(self, *, bypass: bool = False) -> None:
            self.bypass = bypass
            self.lm_head = SimpleNamespace(
                weight=torch.ones(8, 4, dtype=torch.bfloat16),
                bias=None,
                tp_size=1,
                shard_indices=SimpleNamespace(padded_org_vocab_start_index=0),
                num_embeddings_padded=8,
                org_vocab_size=6,
                _rl_kernel_real_vocab_size=6,
            )
            self.model = SimpleNamespace(
                embed_tokens=SimpleNamespace(weight=torch.ones(8, 4, dtype=torch.bfloat16))
            )

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if not self.bypass:
                self.lm_head._rl_kernel_det_projection = True
            return hidden_states @ self.lm_head.weight.t()

    tp = SimpleNamespace(world_size=1, device_group="tp0")
    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/R")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    patch_qwen_moe_compute_logits(
        integration,
        causal_lm_classes=(FakeMoeCausalLM,),
        get_pp_group_fn=lambda: SimpleNamespace(is_last_rank=True),
        get_tp_group_fn=lambda: tp,
    )

    hidden = torch.ones(2, 4, dtype=torch.bfloat16)
    monkeypatch.setattr(
        torch.Tensor, "device", property(lambda _self: SimpleNamespace(type="npu"))
    )

    # Rejects tied embeddings (flag, module alias, weight alias) before marking lm_head.
    for tie_mode in ("flag", "module", "weight"):
        m = FakeMoeCausalLM()
        if tie_mode == "flag":
            setattr(m.lm_head, STRICT_LM_HEAD_TIED_MARKER, True)
        elif tie_mode == "module":
            m.model.embed_tokens = m.lm_head
        else:
            m.model.embed_tokens.weight = m.lm_head.weight
        with pytest.raises(RuntimeError, match="tied embeddings"):
            m.compute_logits(hidden)
        assert not hasattr(m.lm_head, STRICT_PROJECTION_MARKER)

    # Rejects unpadded LM-head missing _rl_kernel_real_vocab_size.
    m_unpadded = FakeMoeCausalLM()
    delattr(m_unpadded.lm_head, "_rl_kernel_real_vocab_size")
    with pytest.raises(RuntimeError, match="untied, padded LM-head"):
        m_unpadded.compute_logits(hidden)

    # Rejects TP > 1.
    tp.world_size = 2
    with pytest.raises(RuntimeError, match="TP=1"):
        FakeMoeCausalLM().compute_logits(hidden)
    tp.world_size = 1

    # Rejects bypassed deterministic GEMM.
    with pytest.raises(RuntimeError, match="bypassed deterministic GEMM"):
        FakeMoeCausalLM(bypass=True).compute_logits(hidden)

    # Happy path publishes context with real/global vocab sizes.
    m_ok = FakeMoeCausalLM()
    logits = m_ok.compute_logits(hidden)
    assert logits.shape == (2, 8)
    ctx = take_rollout_linear_logp_context()
    assert ctx is not None
    assert (ctx.real_vocab_size, ctx.global_vocab_size) == (6, 8)


def test_install_vllm_integration_rolls_back_all_moe_hooks_on_failure(monkeypatch):
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    from rl_engine.integrations.engines.rollout.vllm import (
        ascend_attention,
        ascend_block_norm,
        ascend_qk,
    )

    class BaseAttn:
        def __init__(self) -> None:
            pass

    class FakeMoeAttn(BaseAttn):
        pass

    class FakeMoeModel:
        def __init__(self) -> None:
            pass

    class FakeMoeCausalLM:
        def compute_logits(self, hidden_states):
            return hidden_states

    class FakeMoeBlock:
        def forward(self, hidden_states):
            return hidden_states

    orig_model_init = FakeMoeModel.__init__
    orig_compute_logits = FakeMoeCausalLM.compute_logits
    orig_block_forward = FakeMoeBlock.forward

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(ascend_attention, "install_ascend_attention", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_qk, "install_ascend_qk", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_block_norm, "install_ascend_block_norm", lambda *_: lambda: None)
    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", object)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_lm_head_padding", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_strict_lm_head_linear", lambda **_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_compute_logits", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_sampler", lambda *_, **__: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(
        vllm_moe, "discover_qwen_moe_attention_classes", lambda: (FakeMoeAttn,)
    )
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_model_classes", lambda: (FakeMoeModel,))
    monkeypatch.setattr(
        vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: (FakeMoeCausalLM,)
    )
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: (FakeMoeBlock,))
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(
            get_pp_group=lambda: SimpleNamespace(is_last_rank=True),
            get_tp_group=lambda: SimpleNamespace(world_size=1, device_group="tp0"),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.attention.attention_v1",
        SimpleNamespace(AscendAttentionBackendImpl=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.linear",
        SimpleNamespace(UnquantizedLinearMethod=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.linear",
        SimpleNamespace(AscendUnquantizedLinearMethod=object),
    )
    monkeypatch.setattr(ascend_attention, "_projection_gemm", lambda _factory: object())
    monkeypatch.setattr(
        "rl_engine.backends.ascend.attention.deterministic_attn.DeterministicAttentionAscendOp",
        object,
    )

    def fail_set_active(_engine, _integration):
        assert FakeMoeAttn.__init__ is not BaseAttn.__init__
        assert FakeMoeModel.__init__ is not orig_model_init
        assert FakeMoeCausalLM.compute_logits is not orig_compute_logits
        assert FakeMoeBlock.forward is not orig_block_forward
        raise RuntimeError("boom at final activation")

    monkeypatch.setattr(vllm_runtime, "set_active_integration", fail_set_active)
    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    with pytest.raises(RuntimeError, match="boom at final activation"):
        vllm_runtime.install_vllm_integration(plan)

    # Every MoE class attribute and marker must be completely restored.
    assert "__init__" not in vars(FakeMoeAttn)
    assert not hasattr(FakeMoeAttn, vllm_moe._MOE_ASCEND_ATTN_PATCH_MARKER)
    assert not hasattr(FakeMoeAttn, vllm_moe._MOE_ASCEND_QK_PATCH_MARKER)
    assert FakeMoeModel.__init__ is orig_model_init
    assert FakeMoeCausalLM.compute_logits is orig_compute_logits
    assert not hasattr(FakeMoeCausalLM, vllm_moe._MOE_LOGITS_PATCH_MARKER)
    assert FakeMoeBlock.forward is orig_block_forward
    assert not hasattr(FakeMoeBlock, vllm_moe._MOE_PATCH_MARKER)


def test_weight_extraction_cache_hit_and_invalidation_on_inplace_and_swap(monkeypatch):
    fused = _make_fused_moe_module(num_experts=4, top_k=2, hidden_size=8, intermediate_size=6)
    hf_mod = SimpleNamespace(
        num_experts_per_tok=2,
        norm_topk_prob=True,
        gate=SimpleNamespace(weight=fused.gate.weight.clone()),
        experts=SimpleNamespace(
            gate_up_proj=fused.experts.w13_weight.transpose(1, 2).contiguous(),
            down_proj=fused.experts.w2_weight.transpose(1, 2).contiguous(),
        ),
    )

    split_calls = 0
    orig_split = vllm_moe._split_gate_up_2d

    def counting_split(weight, name):
        nonlocal split_calls
        split_calls += 1
        return orig_split(weight, name)

    monkeypatch.setattr(vllm_moe, "_split_gate_up_2d", counting_split)

    # First call builds zero-copy views (shared storage); second call hits cache.
    w1 = extract_qwen3_moe_weights(hf_mod)
    assert split_calls == 4
    assert w1.expert_gate_weights[0].data_ptr() == hf_mod.experts.gate_up_proj.data_ptr()
    w2 = extract_qwen3_moe_weights(hf_mod)
    assert split_calls == 4
    assert w2 is w1
    assert w2.expert_gate_weights[0] is w1.expert_gate_weights[0]

    # Exact Codex Blocker-4 repro: raw.data.add_(1.0) inside torch.inference_mode()
    # does NOT bump _version or data_ptr; zero-copy views + lazy materialization
    # must reflect updated weights bit-for-bit on the very next forward!
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hidden = torch.ones(2, 8, dtype=torch.bfloat16) * 0.5
    out_before = op(hf_mod, hidden)
    assert torch.equal(out_before, _reference_moe_forward(hidden, hf_mod))

    with torch.inference_mode():
        hf_mod.experts.gate_up_proj.data.add_(1.0)
        hf_mod.experts.down_proj.data.add_(0.5)
        out_after = op(hf_mod, hidden)
    ref_after = _reference_moe_forward(hidden, hf_mod)
    assert torch.equal(out_after, ref_after)
    assert not torch.equal(out_after, out_before)

    # Storage reassignment via param.data = new_tensor must invalidate view cache.
    with torch.inference_mode():
        hf_mod.experts.down_proj.data = torch.full_like(hf_mod.experts.down_proj, -0.25)
    w3 = extract_qwen3_moe_weights(hf_mod)
    assert split_calls == 8
    assert w3 is not w1
    assert torch.equal(
        w3.expert_down_weights[0], torch.full_like(w1.expert_down_weights[0], -0.25)
    )

    # Attribute swap to a brand-new tensor must invalidate cache immediately.
    hf_mod.experts.down_proj = torch.full_like(hf_mod.experts.down_proj, 0.75)
    w4 = extract_qwen3_moe_weights(hf_mod)
    assert split_calls == 12
    assert w4 is not w3
    assert torch.equal(
        w4.expert_down_weights[0], torch.full_like(w1.expert_down_weights[0], 0.75)
    )

    # Explicit invalidation clears cached view descriptor.
    invalidate_qwen_moe_weight_cache(hf_mod)
    w5 = extract_qwen3_moe_weights(hf_mod)
    assert split_calls == 16
    assert w5 is not w4


def test_moe_operator_fails_closed_under_graph_capture_and_matches_nonzero_baseline(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    module = _make_fused_moe_module(num_experts=8, top_k=3, hidden_size=12, intermediate_size=6)
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hidden = (torch.randn(5, 12, generator=torch.Generator().manual_seed(11)) * 0.5).to(
        dtype=torch.bfloat16
    )

    # Graph capture via NPU stream capture probe must fail closed with enforce_eager hint.
    fake_npu = SimpleNamespace(is_current_stream_capturing=lambda: True)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    with pytest.raises(RuntimeError, match="enforce_eager=True"):
        op(module, hidden)

    # Graph capture via vllm_ascend _EXTRA_CTX must also fail closed.
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(is_forward_context_available=lambda: True),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=SimpleNamespace(capturing=True)),
    )
    with pytest.raises(RuntimeError, match="enforce_eager=True"):
        op(module, hidden)

    # Graph capture via Dynamo compiling must also fail closed.
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=SimpleNamespace(capturing=False)),
    )
    monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="enforce_eager=True"):
        op(module, hidden)
    monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: False)

    # Eager argsort/bincount grouping is 0-bit identical to independent reference (including T=0).
    out = op(module, hidden)
    ref = _reference_moe_forward(hidden, module)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    empty = hidden[:0]
    assert torch.equal(op(module, empty), empty)


def test_moe_config_fails_closed_on_missing_renormalize_or_sigmoid_scoring():
    base = _make_fused_moe_module()
    # Missing renormalize / norm_topk_prob must raise rather than silently default to True.
    missing_renorm = SimpleNamespace(
        top_k=2,
        scoring_func="softmax",
        gate=base.gate,
        experts=base.experts,
    )
    with pytest.raises(RuntimeError, match="missing renormalize"):
        extract_qwen3_moe_weights(missing_renorm)

    # Non-bool renormalize must raise TypeError.
    bad_type_renorm = SimpleNamespace(
        top_k=2,
        renormalize=1,
        scoring_func="softmax",
        gate=base.gate,
        experts=base.experts,
    )
    with pytest.raises(TypeError, match="renormalize must be a bool"):
        extract_qwen3_moe_weights(bad_type_renorm)

    # Sigmoid scoring must be rejected per Task 31 softmax contract.
    sigmoid_mod = SimpleNamespace(
        top_k=2,
        renormalize=True,
        scoring_func="sigmoid",
        gate=base.gate,
        experts=base.experts,
    )
    with pytest.raises(RuntimeError, match="moe.softmax_fixed_tree.v1"):
        extract_qwen3_moe_weights(sigmoid_mod)


def test_qwen36_moe_head256_partial_mrope_gemma_norm_qwen35_discovery_and_hybrid_gdn(
    monkeypatch,
):
    from rl_engine.ops.rope.rope import apply_rope
    from rl_engine.reference.norm.rms_norm import NativeRMSNormOp

    # 1. Real vLLM 0.18.0 qwen3_5.py class discovery.
    class Qwen3_5Model:
        pass

    class Qwen3_5MoeForCausalLM:
        pass

    class Qwen3_5Attention:
        pass

    class Qwen3_5SparseMoeBlock:
        pass

    fake_qwen35 = SimpleNamespace(
        Qwen3_5Model=Qwen3_5Model,
        Qwen3_5MoeForCausalLM=Qwen3_5MoeForCausalLM,
        Qwen3_5Attention=Qwen3_5Attention,
        Qwen3_5SparseMoeBlock=Qwen3_5SparseMoeBlock,
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3_5", fake_qwen35)
    assert Qwen3_5Model in discover_qwen_moe_model_classes()
    assert Qwen3_5MoeForCausalLM in discover_qwen_moe_causal_lm_classes()
    assert Qwen3_5Attention in discover_qwen_moe_attention_classes()
    assert Qwen3_5SparseMoeBlock in discover_qwen_moe_block_classes()

    # 2. Unmocked Qwen3.6 full-attention binding: head_dim=256, rotary_dim=64,
    # theta=1e7, mrope_section=(11, 11, 10), mrope_interleaved=True, Gemma 1+w norm.
    class FakeLinearMethod:
        pass

    class FakeBackendImpl:
        head_size = 256
        kv_cache_dtype = torch.bfloat16
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            parallel_config=SimpleNamespace(),
            compilation_config=None,
        )

        def forward_impl(self, *args, **kwargs):
            raise AssertionError("native attention must not run")

    class FakeProjection(torch.nn.Linear):
        tp_size = 1
        quant_method = FakeLinearMethod()

    class GemmaRMSNorm:
        def __init__(self, dim: int) -> None:
            self.weight = torch.full((dim,), 0.25, dtype=torch.bfloat16)
            self.variance_epsilon = 1e-6
            self.zero_centered_gamma = True

    class Qwen36FullAttn:
        def __init__(self) -> None:
            self.qkv_proj = FakeProjection(16, 512, bias=False, dtype=torch.bfloat16)
            self.o_proj = FakeProjection(256, 16, bias=False, dtype=torch.bfloat16)
            self.attn = SimpleNamespace(impl=FakeBackendImpl())
            self.q_norm = GemmaRMSNorm(256)
            self.k_norm = GemmaRMSNorm(256)
            self.rotary_emb = SimpleNamespace(
                head_size=256,
                rotary_dim=64,
                partial_rotary_factor=0.25,
                is_neox_style=True,
                base=10_000_000.0,
                scaling_factor=1.0,
                mrope_section=(11, 11, 10),
                mrope_interleaved=True,
            )

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    integration = VllmIntegration(
        plan,
        rl_kernel_operators={
            "attention": SimpleNamespace(
                backend_id="rlkernel.ascend.deterministic_attention",
                provenance={"runtime_platform": "npu"},
                __call__=lambda _impl, x: x,
            )
        },
    )
    restore_attn = install_qwen_moe_ascend_attention(
        integration,
        attention_classes=(Qwen36FullAttn,),
        backend_cls=FakeBackendImpl,
        linear_classes=(FakeLinearMethod,),
        gemm=_FakeDetGemm(),
    )
    native_rms = NativeRMSNormOp()
    restore_qk = install_qwen_moe_ascend_qk(
        integration,
        attention_classes=(Qwen36FullAttn,),
        bind_fn=lambda inst: bind_moe_rollout_qk(inst, norm_op=native_rms, rope_op=apply_rope),
    )

    try:
        full_attn = Qwen36FullAttn()
        assert full_attn.qkv_proj.skip_weight_nz_conversion is True
        assert getattr(full_attn.qkv_proj, STRICT_PROJECTION_MARKER) == "qkv"
        assert getattr(full_attn.o_proj, STRICT_PROJECTION_MARKER) == "o_proj"

        # Gemma 1+w QK norm: effective gamma is (1.0 + 0.25) = 1.25.
        q_in = torch.randn(3, 2, 256, dtype=torch.bfloat16)
        q_normed = full_attn.q_norm.forward(q_in)
        expected_q = native_rms(q_in, torch.full((256,), 1.25, dtype=torch.bfloat16), eps=1e-6)
        assert torch.equal(q_normed, expected_q)

        # Partial MRoPE (rotary_dim=64, head_dim=256, theta=1e7, int64 positions):
        # [:64] rotates and [64:] passes through bitwise unchanged.
        q_flat = torch.randn(3, 2 * 256, dtype=torch.bfloat16)
        k_flat = torch.randn(3, 256, dtype=torch.bfloat16)
        pos_1d = torch.tensor([0, 5, 17], dtype=torch.int64)
        q_rot1, k_rot1 = full_attn.rotary_emb.forward(pos_1d, q_flat, k_flat)
        pos_3d = pos_1d.unsqueeze(0).expand(3, -1).contiguous()
        q_rot3, k_rot3 = full_attn.rotary_emb.forward(pos_3d, q_flat, k_flat)
        assert torch.equal(q_rot1, q_rot3)
        assert torch.equal(k_rot1, k_rot3)
        assert torch.equal(
            q_rot1.unflatten(-1, (2, 256))[..., 64:],
            q_flat.unflatten(-1, (2, 256))[..., 64:],
        )
        assert not torch.equal(
            q_rot1.unflatten(-1, (2, 256))[1:, :, :64],
            q_flat.unflatten(-1, (2, 256))[1:, :, :64],
        )

        # 3. Hybrid model: layer 0 is linear_attention (GDN), layer 1 is full_attention.
        gdn_layer = SimpleNamespace(
            layer_type="linear_attention",
            linear_attn=SimpleNamespace(),
            input_layernorm=GemmaRMSNorm(16),
            post_attention_layernorm=GemmaRMSNorm(16),
        )
        full_layer = SimpleNamespace(
            layer_type="full_attention",
            self_attn=full_attn,
            input_layernorm=GemmaRMSNorm(16),
            post_attention_layernorm=GemmaRMSNorm(16),
        )
        lm_head = SimpleNamespace()
        setattr(lm_head, STRICT_PROJECTION_MARKER, "lm_head")
        hybrid_model = SimpleNamespace(
            layers=[gdn_layer, full_layer],
            norm=GemmaRMSNorm(16),
            modules=lambda: [full_attn.qkv_proj, full_attn.o_proj, lm_head],
        )
        with pytest.raises(RuntimeError, match="unbound linear_attention_layers"):
            bind_moe_rollout_block_norm(hybrid_model, rms_op=native_rms)
        bind_moe_rollout_block_norm(
            hybrid_model, rms_op=native_rms, allow_unbound_linear_attention=True
        )
        assert getattr(hybrid_model, vllm_moe._MOE_LAYER_BINDING_ATTR) == {
            "full_attention_layers": (1,),
            "linear_attention_layers": (0,),
        }
        # Block norm supports Gemma 1+w + BF16 residual without mutating residual.
        x_res = torch.ones(2, 16, dtype=torch.bfloat16) * 0.5
        skip = torch.ones(2, 16, dtype=torch.bfloat16) * 0.25
        normed, updated = hybrid_model.norm.forward(x_res, skip)
        assert torch.equal(updated, x_res + skip)
        assert torch.equal(
            normed,
            native_rms(updated, torch.full((16,), 1.25, dtype=torch.bfloat16), eps=1e-6),
        )

        # Full-attention binder must refuse a hybrid linear-attention (GDN) layer.
        with pytest.raises(RuntimeError, match="linear-attention"):
            vllm_moe._bind_moe_attention_layer(
                gdn_layer, FakeBackendImpl, (FakeLinearMethod,), _FakeDetGemm(), integration
            )

        # Strict check must fail closed on unbound hybrid GDN layers unless opted in.
        class _CallableOp:
            def __init__(self, backend_id: str) -> None:
                self.backend_id = backend_id
                self.provenance = {"runtime_platform": "npu"}

            def __call__(self, *args, **kwargs):
                return args[0] if args else None

        fake_moe_op = _CallableOp(ASCEND_MOE_BACKEND_ID)
        fake_logp_op = _CallableOp("rlkernel.ascend.fused_logp")
        integration.install_operator("ffn", fake_moe_op)
        integration.install_operator("logp", fake_logp_op)
        integration.record_installed_hook("logp", "Qwen3_5MoeForCausalLM.compute_logits")
        integration.record_execution("attention", integration._rl_kernel_operators["attention"])
        integration.record_execution("ffn", fake_moe_op)
        integration.record_execution("logp", fake_logp_op)
        with pytest.raises(RuntimeError, match="unbound hybrid linear-attention"):
            assert_qwen_moe_rollout_hooks_active(integration, model=hybrid_model)
        summary = assert_qwen_moe_rollout_hooks_active(
            integration, model=hybrid_model, allow_unbound_linear_attention=True
        )
        assert summary["unbound_linear_attention_layers"] == (0,)
    finally:
        restore_qk()
        restore_attn()


def test_ascend_fused_moe_transposed_w13_w2_and_fractal_nz_rejection(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    # Build canonical FusedMoE (including tricky 2*I == H case: H=8, I=4 -> 2*I=8)
    # and exact AscendUnquantizedFusedMoEMethod.process_weights_after_loading
    # transposed layout: w13 [E, H, 2*I], w2 [E, I, H].
    canonical = _make_fused_moe_module(
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=4,
        with_shared_expert=False,
        with_shared_gate=False,
    )
    ascend_post_load = SimpleNamespace(
        top_k=2,
        renormalize=True,
        scoring_func="softmax",
        gate=SimpleNamespace(weight=canonical.gate.weight.clone()),
        experts=SimpleNamespace(
            w13_weight=canonical.experts.w13_weight.transpose(1, 2).contiguous(),
            w2_weight=canonical.experts.w2_weight.transpose(1, 2).contiguous(),
        ),
    )
    weights = extract_qwen3_moe_weights(ascend_post_load)
    assert weights.layout == "vllm_ascend_fused_moe_transposed"
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hidden = torch.randn(3, 8, generator=torch.Generator().manual_seed(31)).to(torch.bfloat16)
    assert torch.equal(op(ascend_post_load, hidden), op(canonical, hidden))

    # patch_qwen_moe_ffn hooks experts.quant_method.process_weights_after_loading
    # at MoE block __init__ time so real vLLM-Ascend weight loading stays ND.
    class FakeQuantMethod:
        def process_weights_after_loading(self, layer):
            layer.w13_weight = layer.w13_weight.transpose(1, 2).contiguous()
            layer.w2_weight = layer.w2_weight.transpose(1, 2).contiguous()

    class FakeAscendMoeBlock:
        def __init__(self) -> None:
            self.gate = SimpleNamespace(weight=canonical.gate.weight.clone())
            self.experts = SimpleNamespace(
                quant_method=FakeQuantMethod(),
                w13_weight=canonical.experts.w13_weight.clone(),
                w2_weight=canonical.experts.w2_weight.clone(),
            )

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    patch_qwen_moe_ffn(integration, moe_classes=(FakeAscendMoeBlock,), moe_operator=op)
    blk = FakeAscendMoeBlock()
    assert hasattr(FakeQuantMethod, vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER)
    blk.experts.quant_method.process_weights_after_loading(blk.experts)
    assert blk.experts.w13_weight.shape == ascend_post_load.experts.w13_weight.shape

    # FRACTAL_NZ (format 29) reported by torch_npu.get_npu_format must fail closed.
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            _rl_kernel_test_hook=True,
            get_npu_format=lambda t: 29 if t is ascend_post_load.experts.w13_weight else 2,
        ),
    )
    with pytest.raises(RuntimeError, match="canonical ND weight format"):
        extract_qwen3_moe_weights(ascend_post_load)

    # Explicit enable_nz flag on experts must also fail closed.
    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)
    ascend_post_load.experts.enable_nz = True
    with pytest.raises(RuntimeError, match="FRACTAL_NZ"):
        extract_qwen3_moe_weights(ascend_post_load)


def test_graph_capture_probe_error_and_enforce_eager_false_fail_closed(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    module = _make_fused_moe_module(num_experts=4, top_k=2, hidden_size=8, intermediate_size=6)
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)

    # Probe raising an exception must NEVER be swallowed as False (must fail closed).
    def broken_probe():
        raise RuntimeError("aclrtStreamIsCapturing failed")

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=broken_probe),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="failed to verify npu stream graph-capture state"):
        op(module, hidden)

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
        raising=False,
    )

    # enforce_eager=False on module.vllm_config must fail closed immediately.
    module.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=None,
    )
    with pytest.raises(RuntimeError, match="enforce_eager=True"):
        op(module, hidden)

    # Active cudagraph_mode on vllm.config.get_current_vllm_config must fail closed.
    module.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        compilation_config=SimpleNamespace(cudagraph_mode="FULL_DECODE_ONLY"),
    )
    with pytest.raises(RuntimeError, match="cudagraph_mode"):
        op(module, hidden)

    # _validate_moe_attention_impl must also reject enforce_eager=False.
    class FakeBackendImpl:
        head_size = 256
        kv_cache_dtype = torch.bfloat16
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            parallel_config=SimpleNamespace(),
            compilation_config=SimpleNamespace(cudagraph_mode="FULL_DECODE_ONLY"),
        )

        def forward_impl(self):
            pass

    with pytest.raises(RuntimeError, match="enforce_eager=True"):
        vllm_moe._validate_moe_attention_impl(FakeBackendImpl(), FakeBackendImpl)


def test_inherited_model_init_rollback_leaves_no_local_init_attr(monkeypatch):
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    from rl_engine.integrations.engines.rollout.vllm import (
        ascend_attention,
        ascend_block_norm,
        ascend_qk,
    )

    class BaseMoeModel:
        def __init__(self) -> None:
            pass

    class SubMoeModel(BaseMoeModel):
        pass

    assert "__init__" not in vars(SubMoeModel)

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(ascend_attention, "install_ascend_attention", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_qk, "install_ascend_qk", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_block_norm, "install_ascend_block_norm", lambda *_: lambda: None)
    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", object)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_lm_head_padding", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_strict_lm_head_linear", lambda **_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_compute_logits", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_sampler", lambda *_, **__: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_attention_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_model_classes", lambda: (SubMoeModel,))
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: ())

    def fail_activate(_engine, _integration):
        assert "__init__" in vars(SubMoeModel)
        raise RuntimeError("abort install")

    monkeypatch.setattr(vllm_runtime, "set_active_integration", fail_activate)
    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    with pytest.raises(RuntimeError, match="abort install"):
        vllm_runtime.install_vllm_integration(plan)

    assert "__init__" not in vars(SubMoeModel)
    assert SubMoeModel.__init__ is BaseMoeModel.__init__


def test_mrope_scaling_factor_none_and_interleaved_nonuniform_3d_reference_parity():
    from rl_engine.ops.rope.rope import apply_rope
    from rl_engine.reference.norm.rms_norm import NativeRMSNormOp

    # Independent FP32 upstream interleaved MRoPE reference (vLLM 0.18.0 qwen3_5).
    def upstream_interleaved_mrope_ref(
        x_flat: torch.Tensor,
        positions_3d: torch.Tensor,
        *,
        head_dim: int,
        rotary_dim: int,
        theta: float,
        section: tuple[int, int, int],
    ) -> torch.Tensor:
        half = rotary_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        angles_by_axis = [
            positions_3d[axis].to(torch.float32).unsqueeze(-1) * inv_freq for axis in range(3)
        ]
        # Interleaved frequency slot assignment: T default, H at 1,4,7,..., W at 2,5,8,...
        angles = angles_by_axis[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            idx = slice(offset, section[axis] * 3, 3)
            angles[:, idx] = angles_by_axis[axis][:, idx]
        cos = torch.cos(angles).unsqueeze(1)  # [T, 1, half]
        sin = torch.sin(angles).unsqueeze(1)  # [T, 1, half]

        heads = x_flat.unflatten(-1, (-1, head_dim))
        rot = heads[..., :rotary_dim].float()
        x1, x2 = rot[..., :half], rot[..., half:]
        rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x_flat.dtype)
        return torch.cat((rotated, heads[..., rotary_dim:]), dim=-1).flatten(1)

    layer = SimpleNamespace(
        q_norm=SimpleNamespace(weight=torch.ones(256, dtype=torch.bfloat16), eps=1e-6),
        k_norm=SimpleNamespace(weight=torch.ones(256, dtype=torch.bfloat16), eps=1e-6),
        rotary_emb=SimpleNamespace(
            head_size=256,
            rotary_dim=64,
            partial_rotary_factor=0.25,
            is_neox_style=True,
            base=10_000_000.0,
            scaling_factor=None,  # vLLM 0.18.0 default MRoPE passes scaling_factor=None
            mrope_section=(11, 11, 10),
            mrope_interleaved=True,
        ),
    )
    bind_moe_rollout_qk(layer, norm_op=NativeRMSNormOp(), rope_op=apply_rope)

    gen = torch.Generator().manual_seed(202604)
    q_flat = torch.randn(3, 2 * 256, generator=gen, dtype=torch.bfloat16)
    k_flat = torch.randn(3, 256, generator=gen, dtype=torch.bfloat16)

    # Distinct non-uniform [3, T] positions across T, H, W axes!
    pos_3d = torch.tensor(
        [[0, 5, 17], [2, 11, 3], [9, 1, 23]],
        dtype=torch.int64,
    )
    q_got, k_got = layer.rotary_emb.forward(pos_3d, q_flat, k_flat)
    q_ref = upstream_interleaved_mrope_ref(
        q_flat, pos_3d, head_dim=256, rotary_dim=64, theta=10_000_000.0, section=(11, 11, 10)
    )
    k_ref = upstream_interleaved_mrope_ref(
        k_flat, pos_3d, head_dim=256, rotary_dim=64, theta=10_000_000.0, section=(11, 11, 10)
    )
    assert torch.equal(q_got, q_ref)
    assert torch.equal(k_got, k_ref)
    # Untouched unrotated tail [64:256] must stay bitwise identical.
    assert torch.equal(
        q_got.unflatten(-1, (2, 256))[..., 64:], q_flat.unflatten(-1, (2, 256))[..., 64:]
    )
    # Distinct 3D axes must differ from 1D T-only positions.
    q_1d, k_1d = layer.rotary_emb.forward(pos_3d[0], q_flat, k_flat)
    assert not torch.equal(q_got, q_1d)
    assert torch.equal(
        q_1d,
        upstream_interleaved_mrope_ref(
            q_flat,
            pos_3d[0].unsqueeze(0).expand(3, -1),
            head_dim=256,
            rotary_dim=64,
            theta=10_000_000.0,
            section=(11, 11, 10),
        ),
    )

    # Non-float/unsupported scaling_factor must still fail closed.
    bad_layer = SimpleNamespace(
        q_norm=layer.q_norm,
        k_norm=layer.k_norm,
        rotary_emb=SimpleNamespace(
            head_size=256,
            rotary_dim=64,
            is_neox_style=True,
            base=10_000_000.0,
            scaling_factor={"type": "yarn", "factor": 2.0},
        ),
    )
    with pytest.raises(RuntimeError, match="scaling_factor=1.0 or None"):
        bind_moe_rollout_qk(bad_layer, norm_op=NativeRMSNormOp(), rope_op=apply_rope)


def test_qwen35_conditional_generation_delegates_language_model_lm_head_without_double_wrap(
    monkeypatch,
):
    from contextlib import ExitStack

    projection_calls = []

    class FakeCausalLM:
        def __init__(self) -> None:
            self.qkv_proj = SimpleNamespace()
            self.o_proj = SimpleNamespace()
            setattr(self.qkv_proj, STRICT_PROJECTION_MARKER, "qkv")
            setattr(self.o_proj, STRICT_PROJECTION_MARKER, "o_proj")
            self.model = SimpleNamespace(
                embed_tokens=SimpleNamespace(weight=torch.ones(16, 8, dtype=torch.bfloat16)),
                layers=[
                    SimpleNamespace(
                        layer_type="full_attention",
                        self_attn=SimpleNamespace(qkv_proj=self.qkv_proj, o_proj=self.o_proj),
                    )
                ],
            )
            self.lm_head = SimpleNamespace(
                weight=torch.ones(16, 8, dtype=torch.bfloat16) * 0.5,
                bias=None,
                tp_size=1,
                shard_indices=SimpleNamespace(padded_org_vocab_start_index=0),
                num_embeddings_padded=16,
                org_vocab_size=12,
                _rl_kernel_real_vocab_size=12,
            )

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states * 2.0

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            projection_calls.append(tuple(hidden_states.shape))
            self.lm_head._rl_kernel_det_projection = True
            return hidden_states @ self.lm_head.weight.t()

    class FakeConditionalGeneration:
        """Realistic vLLM 0.18.0 Qwen3_5MoeForConditionalGeneration wrapper.

        Has ``self.language_model`` ONLY — NO ``lm_head`` or ``model`` on outer.
        """

        def __init__(self) -> None:
            self.language_model = FakeCausalLM()

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.language_model.forward(hidden_states)

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.language_model.compute_logits(hidden_states)

    orig_cg = FakeConditionalGeneration.compute_logits
    orig_lm = FakeCausalLM.compute_logits
    tp = SimpleNamespace(world_size=1, device_group="tp0")
    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    integration = VllmIntegration(plan, rl_kernel_operators={})

    with ExitStack() as undo:
        token = vllm_runtime._install_undo.set(undo)
        try:
            hooks = patch_qwen_moe_compute_logits(
                integration,
                causal_lm_classes=(FakeConditionalGeneration, FakeCausalLM),
                get_pp_group_fn=lambda: SimpleNamespace(is_last_rank=True),
                get_tp_group_fn=lambda: tp,
            )
            assert len(hooks) == 2

            outer = FakeConditionalGeneration()
            assert not hasattr(outer, "lm_head")
            assert not hasattr(outer, "model")

            hidden = torch.ones(2, 8, dtype=torch.bfloat16)
            monkeypatch.setattr(
                torch.Tensor, "device", property(lambda _self: SimpleNamespace(type="npu"))
            )
            clear_rollout_linear_logp_context()
            h_out = outer.forward(hidden)
            logits = outer.compute_logits(h_out)
            assert logits.shape == (2, 16)
            assert projection_calls == [(2, 8)]  # zero double-wrapping
            assert getattr(outer.language_model.lm_head, STRICT_PROJECTION_MARKER) == "lm_head"

            ctx = take_rollout_linear_logp_context()
            assert ctx is not None
            assert (ctx.real_vocab_size, ctx.global_vocab_size) == (12, 16)

            # Hook-activity check traverses outer.language_model cleanly.
            class _Op:
                def __init__(self, bid: str) -> None:
                    self.backend_id = bid
                    self.provenance = {"runtime_platform": "npu"}

                def __call__(self, x):
                    return x

            for slot, bid in (
                ("attention", "rlkernel.ascend.deterministic_attention"),
                ("ffn", ASCEND_MOE_BACKEND_ID),
                ("logp", "rlkernel.ascend.fused_logp"),
            ):
                op = _Op(bid)
                integration.install_operator(slot, op)
                integration.record_execution(slot, op)
            summary = assert_qwen_moe_rollout_hooks_active(integration, model=outer)
            assert summary["marked_lm_heads"] == 1
            assert summary["marked_qkv_projections"] == 1
            assert summary["marked_o_projections"] == 1
        finally:
            vllm_runtime._install_undo.reset(token)

    # Exiting ExitStack without pop_all rolls back both classes cleanly.
    assert FakeConditionalGeneration.compute_logits is orig_cg
    assert FakeCausalLM.compute_logits is orig_lm
    assert not hasattr(FakeConditionalGeneration, vllm_moe._MOE_LOGITS_PATCH_MARKER)
    assert not hasattr(FakeCausalLM, vllm_moe._MOE_LOGITS_PATCH_MARKER)


def test_gemma_unit_offset_rmsnorm_fp32_precision_matches_upstream_0ulp():
    from rl_engine.ops.rope.rope import apply_rope
    from rl_engine.reference.norm.rms_norm import NativeRMSNormOp, shape_invariant_rstd

    # Concrete BF16 input + small non-dyadic BF16 weight that diverges by 1 ULP
    # when (1.0 + weight.float()) is rounded to BF16 before multiplication.
    x_256 = torch.tensor([[0.6328125] + [1.0] * 255], dtype=torch.bfloat16)
    w_256 = torch.full((256,), 0.003, dtype=torch.bfloat16)  # 0.0030059814453125
    eps = 1e-6

    rstd = shape_invariant_rstd(x_256.float(), eps).unsqueeze(-1)
    upstream_fp32_ref = ((x_256.float() * rstd) * (1.0 + w_256.float())).to(torch.bfloat16)
    early_bf16_buggy = (
        (x_256.float() * rstd) * (1.0 + w_256.float()).to(torch.bfloat16).float()
    ).to(torch.bfloat16)
    # Prove the test case actually discriminates the early-BF16 rounding bug!
    assert not torch.equal(upstream_fp32_ref, early_bf16_buggy)
    assert upstream_fp32_ref[0, 0].item() != early_bf16_buggy[0, 0].item()

    class GemmaRMSNorm:
        def __init__(self, weight: torch.Tensor) -> None:
            self.weight = weight.clone()
            self.variance_epsilon = eps
            self.zero_centered_gamma = True

    # 1. Verify QK-Norm (q_norm and k_norm) matches upstream FP32 to 0 ULP.
    qk_layer = SimpleNamespace(
        q_norm=GemmaRMSNorm(w_256),
        k_norm=GemmaRMSNorm(w_256),
        rotary_emb=SimpleNamespace(
            head_size=256,
            rotary_dim=64,
            is_neox_style=True,
            base=10_000_000.0,
            scaling_factor=None,
        ),
    )
    bind_moe_rollout_qk(qk_layer, norm_op=NativeRMSNormOp(), rope_op=apply_rope)
    q_out = qk_layer.q_norm.forward(x_256.unsqueeze(1))
    k_out = qk_layer.k_norm.forward(x_256.unsqueeze(1))
    assert torch.equal(q_out.view(torch.int16), upstream_fp32_ref.unsqueeze(1).view(torch.int16))
    assert torch.equal(k_out.view(torch.int16), upstream_fp32_ref.unsqueeze(1).view(torch.int16))

    # 2. Verify Block-Norm (input_layernorm, post_attention_layernorm, final norm)
    # both plain and with BF16 residual add match upstream FP32 to 0 ULP.
    model = SimpleNamespace(
        layers=[
            SimpleNamespace(
                layer_type="full_attention",
                input_layernorm=GemmaRMSNorm(w_256),
                post_attention_layernorm=GemmaRMSNorm(w_256),
            )
        ],
        norm=GemmaRMSNorm(w_256),
    )
    bind_moe_rollout_block_norm(model, rms_op=NativeRMSNormOp())
    in_out = model.layers[0].input_layernorm.forward(x_256)
    post_out = model.layers[0].post_attention_layernorm.forward(x_256)
    assert torch.equal(in_out.view(torch.int16), upstream_fp32_ref.view(torch.int16))
    assert torch.equal(post_out.view(torch.int16), upstream_fp32_ref.view(torch.int16))

    half_x = (x_256 * 0.5).to(torch.bfloat16)
    res_part = (x_256 - half_x).to(torch.bfloat16)
    final_out, updated = model.norm.forward(half_x, res_part)
    expected_updated = half_x + res_part
    expected_rstd = shape_invariant_rstd(expected_updated.float(), eps).unsqueeze(-1)
    expected_final = (
        (expected_updated.float() * expected_rstd) * (1.0 + w_256.float())
    ).to(torch.bfloat16)
    assert torch.equal(updated.view(torch.int16), expected_updated.view(torch.int16))
    assert torch.equal(final_out.view(torch.int16), expected_final.view(torch.int16))


@pytest.mark.parametrize("nz_env", [("VLLM_ASCEND_ENABLE_NZ", "2"), ("FUSED_MC2", "1")])
def test_ascend_process_weights_after_loading_nz_cast_to_nd_and_unqueryable_format_fail_closed(
    monkeypatch, nz_env
):
    from contextlib import ExitStack

    monkeypatch.setenv(nz_env[0], nz_env[1])
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    # Simulated torch_npu format registry keyed by data_ptr (like CANN storage format).
    format_by_ptr: dict[int, int] = {}

    def fake_npu_format_cast(tensor: torch.Tensor, fmt: int) -> torch.Tensor:
        out = tensor.clone().contiguous()
        format_by_ptr[int(out.data_ptr())] = int(fmt)
        return out

    def fake_get_npu_format(tensor: torch.Tensor) -> int:
        return format_by_ptr.get(int(tensor.data_ptr()), 2)

    fake_torch_npu = SimpleNamespace(
        _rl_kernel_test_hook=True,
        npu_format_cast=fake_npu_format_cast,
        get_npu_format=fake_get_npu_format,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    class AscendUnquantizedFusedMoEMethod:
        """Realistic vLLM-Ascend 0.18.0 loader converting w13/w2 to FRACTAL_NZ (29)."""

        def process_weights_after_loading(self, layer):
            w13_t = layer.w13_weight.data.transpose(1, 2).contiguous()
            w2_t = layer.w2_weight.data.transpose(1, 2).contiguous()
            layer.w13_weight = torch.nn.Parameter(
                fake_npu_format_cast(w13_t, 29), requires_grad=False
            )
            layer.w2_weight = torch.nn.Parameter(
                fake_npu_format_cast(w2_t, 29), requires_grad=False
            )
            layer.is_nz_format = True
            self.use_nz = True

    canonical = _make_fused_moe_module(
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=6,
        with_shared_expert=False,
        with_shared_gate=False,
    )
    orig_process = AscendUnquantizedFusedMoEMethod.process_weights_after_loading

    # (a) Patched load converts FRACTAL_NZ back to verified ND and executes cleanly.
    with ExitStack() as undo:
        token = vllm_runtime._install_undo.set(undo)
        try:
            hooks = patch_qwen_moe_weight_loading(
                quant_method_classes=(AscendUnquantizedFusedMoEMethod,)
            )
            assert len(hooks) == 1
            method = AscendUnquantizedFusedMoEMethod()
            experts = SimpleNamespace(
                quant_method=method,
                w13_weight=torch.nn.Parameter(
                    canonical.experts.w13_weight.clone(), requires_grad=False
                ),
                w2_weight=torch.nn.Parameter(
                    canonical.experts.w2_weight.clone(), requires_grad=False
                ),
            )
            method.process_weights_after_loading(experts)
            assert fake_get_npu_format(experts.w13_weight) == 2
            assert fake_get_npu_format(experts.w2_weight) == 2
            assert experts.is_nz_format is False
            assert method.use_nz is False

            moe_block = SimpleNamespace(
                top_k=2,
                renormalize=True,
                scoring_func="softmax",
                gate=SimpleNamespace(weight=canonical.gate.weight.clone()),
                experts=experts,
            )
            op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
            hidden = torch.randn(3, 8, generator=torch.Generator().manual_seed(5)).to(
                torch.bfloat16
            )
            assert torch.equal(op(moe_block, hidden), op(canonical, hidden))

            # (b) External post-load NZ mutation fails closed at forward.
            format_by_ptr[int(experts.w13_weight.data_ptr())] = 29
            with pytest.raises(RuntimeError, match="canonical ND weight format"):
                op(moe_block, hidden)
            format_by_ptr[int(experts.w13_weight.data_ptr())] = 2

            # (c) Unqueryable NPU format (missing or raising get_npu_format) fails closed!
            monkeypatch.setitem(
                sys.modules, "torch_npu", SimpleNamespace(_rl_kernel_test_hook=True)
            )
            with pytest.raises(RuntimeError, match="get_npu_format is unavailable"):
                op(moe_block, hidden)

            def broken_fmt(_t):
                raise RuntimeError("aclGetTensorFormat failed")

            monkeypatch.setitem(
                sys.modules,
                "torch_npu",
                SimpleNamespace(_rl_kernel_test_hook=True, get_npu_format=broken_fmt),
            )
            with pytest.raises(RuntimeError, match="failed to query NPU weight format"):
                op(moe_block, hidden)
        finally:
            vllm_runtime._install_undo.reset(token)

    # (d) Uninstall via ExitStack restores process_weights_after_loading cleanly.
    assert AscendUnquantizedFusedMoEMethod.process_weights_after_loading is orig_process
    assert not hasattr(
        AscendUnquantizedFusedMoEMethod, vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER
    )


def test_production_install_and_forward_fail_closed_on_hybrid_gdn_unless_opted_in(monkeypatch):
    from rl_engine.reference.norm.rms_norm import NativeRMSNormOp

    class FakeNorm:
        def __init__(self) -> None:
            self.weight = torch.ones(16, dtype=torch.bfloat16)
            self.variance_epsilon = 1e-6
            self.zero_centered_gamma = True

    class HybridQwen35Model:
        def __init__(self) -> None:
            self.layers = [
                SimpleNamespace(
                    layer_type="linear_attention",
                    linear_attn=SimpleNamespace(),
                    input_layernorm=FakeNorm(),
                    post_attention_layernorm=FakeNorm(),
                ),
                SimpleNamespace(
                    layer_type="full_attention",
                    self_attn=SimpleNamespace(),
                    input_layernorm=FakeNorm(),
                    post_attention_layernorm=FakeNorm(),
                ),
            ]
            self.norm = FakeNorm()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    # Pre-existing hybrid instance created before patching.
    preexisting = HybridQwen35Model()
    orig_init = HybridQwen35Model.__init__
    orig_fwd = HybridQwen35Model.forward

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={})

    # Production default (allow_unbound_linear_attention=False):
    # BOTH instantiation (__init__) AND forward() must fail closed automatically!
    restore_strict = install_qwen_moe_ascend_block_norm(
        integration,
        model_classes=(HybridQwen35Model,),
        bind_fn=lambda inst: bind_moe_rollout_block_norm(
            inst, rms_op=NativeRMSNormOp(), allow_unbound_linear_attention=False
        ),
    )
    try:
        with pytest.raises(RuntimeError, match="unbound linear_attention_layers \\(0,\\)"):
            HybridQwen35Model()
        with pytest.raises(RuntimeError, match="unbound linear_attention_layers \\(0,\\)"):
            preexisting.forward(torch.ones(2, 16, dtype=torch.bfloat16))
    finally:
        restore_strict()

    assert HybridQwen35Model.__init__ is orig_init
    assert HybridQwen35Model.forward is orig_fwd


    assert not hasattr(HybridQwen35Model, vllm_moe._MOE_MODEL_FWD_PATCH_MARKER)

    # Explicit opt-in allow_unbound_linear_attention=True allows selective binding & forward.
    restore_optin = install_qwen_moe_ascend_block_norm(
        integration,
        model_classes=(HybridQwen35Model,),
        bind_fn=lambda inst: bind_moe_rollout_block_norm(
            inst, rms_op=NativeRMSNormOp(), allow_unbound_linear_attention=True
        ),
        allow_unbound_linear_attention=True,
    )
    try:
        inst = HybridQwen35Model()
        assert getattr(inst, vllm_moe._MOE_LAYER_BINDING_ATTR) == {
            "full_attention_layers": (1,),
            "linear_attention_layers": (0,),
        }
        x = torch.ones(2, 16, dtype=torch.bfloat16)
        assert torch.equal(inst.forward(x), x)
    finally:
        restore_optin()

    assert HybridQwen35Model.__init__ is orig_init
    assert HybridQwen35Model.forward is orig_fwd


@pytest.mark.parametrize(
    "plan_kwargs",
    [
        {"attention": "P/R", "ffn": "P/P", "logp": "P/P"},
        {"attention": "R/P", "ffn": "P/P", "logp": "P/P"},
        {"attention": "P/P", "ffn": "P/P", "logp": "P/P"},
    ],
)
def test_runtime_install_vllm_integration_hybrid_gdn_enforced_across_all_plans(
    monkeypatch, plan_kwargs
):
    from rl_engine.integrations.engines.rollout.vllm import (
        ascend_attention,
        ascend_qk,
    )

    class BaseHybridModel:
        def __init__(self, *, hybrid: bool = True) -> None:
            self.layers = [
                SimpleNamespace(
                    layer_type="linear_attention" if hybrid else "full_attention",
                    linear_attn=SimpleNamespace() if hybrid else None,
                    self_attn=None if hybrid else SimpleNamespace(),
                ),
                SimpleNamespace(
                    layer_type="full_attention",
                    self_attn=SimpleNamespace(),
                ),
            ]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class SubHybridQwen35Model(BaseHybridModel):
        pass

    assert "__init__" not in vars(SubHybridQwen35Model)
    assert "forward" not in vars(SubHybridQwen35Model)

    preexisting_hybrid = SubHybridQwen35Model(hybrid=True)
    pure_full_attn = SubHybridQwen35Model(hybrid=False)

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(ascend_attention, "install_ascend_attention", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_qk, "install_ascend_qk", lambda *_: lambda: None)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_attention_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(
        vllm_moe, "discover_qwen_moe_model_classes", lambda: (SubHybridQwen35Model,)
    )

    plan = IntegrationPlan.from_case_ids(**plan_kwargs)
    clear_active_integration("vllm")

    # 1. Production default (allow_unbound_linear_attention=False) via runtime.py:
    #    MUST reject hybrid GDN at construction AND forward, allow pure full-attn,
    #    and uninstall() must restore inherited __init__ and forward cleanly!
    integration = vllm_runtime.install_vllm_integration(plan)
    try:
        with pytest.raises(RuntimeError, match="unbound linear_attention_layers \\(0,\\)"):
            SubHybridQwen35Model(hybrid=True)
        with pytest.raises(RuntimeError, match="unbound linear_attention_layers \\(0,\\)"):
            preexisting_hybrid.forward(torch.ones(2, 8, dtype=torch.bfloat16))

        # Pure full-attention MoE model passes cleanly under every plan.
        pure_new = SubHybridQwen35Model(hybrid=False)
        x = torch.ones(2, 8, dtype=torch.bfloat16)
        assert torch.equal(pure_new.forward(x), x)
        assert torch.equal(pure_full_attn.forward(x), x)
    finally:
        integration.uninstall()

    assert "__init__" not in vars(SubHybridQwen35Model)
    assert "forward" not in vars(SubHybridQwen35Model)
    assert not hasattr(SubHybridQwen35Model, vllm_moe._MOE_GDN_GUARD_INIT_MARKER)
    assert not hasattr(SubHybridQwen35Model, vllm_moe._MOE_GDN_GUARD_FWD_MARKER)
    assert vllm_runtime.get_active_integration("vllm") is None

    # 2. Explicit opt-in allow_unbound_linear_attention=True via runtime.py permits
    #    construction + forward() cleanly and uninstall() restores everything.
    optin_integration = vllm_runtime.install_vllm_integration(
        plan, allow_unbound_linear_attention=True
    )
    try:
        inst = SubHybridQwen35Model(hybrid=True)
        x = torch.ones(2, 8, dtype=torch.bfloat16)
        assert torch.equal(inst.forward(x), x)
        assert torch.equal(preexisting_hybrid.forward(x), x)
    finally:
        optin_integration.uninstall()

    assert "__init__" not in vars(SubHybridQwen35Model)
    assert "forward" not in vars(SubHybridQwen35Model)
    assert vllm_runtime.get_active_integration("vllm") is None


def test_outer_moe_block_weight_cache_invalidation_across_experts_errors_and_uninstall(
    monkeypatch,
):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))
    invalidate_qwen_moe_weight_cache(None)

    format_by_ptr: dict[int, int] = {}

    def fake_npu_format_cast(tensor: torch.Tensor, fmt: int) -> torch.Tensor:
        out = tensor.clone().contiguous()
        format_by_ptr[int(out.data_ptr())] = int(fmt)
        return out

    def fake_get_npu_format(tensor: torch.Tensor) -> int:
        return format_by_ptr.get(int(tensor.data_ptr()), 2)

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            _rl_kernel_test_hook=True,
            npu_format_cast=fake_npu_format_cast,
            get_npu_format=fake_get_npu_format,
        ),
    )

    class FakeExperts:
        def __init__(self, w13: torch.Tensor, w2: torch.Tensor, quant_method: object) -> None:
            self.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
            self.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
            self.quant_method = quant_method

    class FakeOuterMoeBlock:
        def __init__(self, canonical: SimpleNamespace, quant_method: object) -> None:
            self.top_k = canonical.top_k
            self.renormalize = canonical.renormalize
            self.scoring_func = canonical.scoring_func
            self.gate = SimpleNamespace(weight=canonical.gate.weight.clone())
            self.experts = FakeExperts(
                canonical.experts.w13_weight, canonical.experts.w2_weight, quant_method
            )

    class FakeQuantMethod:
        def process_weights_after_loading(self, layer):
            w13_t = layer.w13_weight.data.transpose(1, 2).contiguous()
            w2_t = layer.w2_weight.data.transpose(1, 2).contiguous()
            layer.w13_weight = torch.nn.Parameter(
                fake_npu_format_cast(w13_t, 29), requires_grad=False
            )
            layer.w2_weight = torch.nn.Parameter(
                fake_npu_format_cast(w2_t, 29), requires_grad=False
            )
            layer.is_nz_format = True

    canonical = _make_fused_moe_module(
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=6,
        with_shared_expert=False,
        with_shared_gate=False,
    )
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hidden = torch.randn(2, 8, generator=torch.Generator().manual_seed(77)).to(torch.bfloat16)

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_model_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: ())
    monkeypatch.setattr(
        vllm_moe, "discover_qwen_moe_quant_method_classes", lambda: (FakeQuantMethod,)
    )

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    clear_active_integration("vllm")
    integration = vllm_runtime.install_vllm_integration(plan)
    try:
        method = FakeQuantMethod()
        outer_block = FakeOuterMoeBlock(canonical, method)

        # (a) Populate outer MoE block cache via forward, then call
        #     process_weights_after_loading(experts) -> MUST immediately evict
        #     the outer MoE block entry BEFORE any next lookup!
        op(outer_block, hidden)
        assert hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert id(outer_block) in vllm_moe._MOE_OUTER_REFS
        assert id(outer_block.experts) in vllm_moe._MOE_EXPERTS_TO_OUTERS

        method.process_weights_after_loading(outer_block.experts)
        assert not hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert id(outer_block) not in vllm_moe._MOE_OUTER_REFS
        assert id(outer_block.experts) not in vllm_moe._MOE_EXPERTS_TO_OUTERS

        # (b) Re-populate outer block cache, then invalidate via inner experts ->
        #     MUST immediately evict outer MoE block entry!
        op(outer_block, hidden)
        assert hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        invalidate_qwen_moe_weight_cache(outer_block.experts)
        assert not hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert id(outer_block) not in vllm_moe._MOE_OUTER_REFS
        assert id(outer_block.experts) not in vllm_moe._MOE_EXPERTS_TO_OUTERS

        # (c) Re-populate, then replace experts weight with invalid shape AND
        #     FRACTAL_NZ -> lookup MUST raise AND evict prior outer-block cache!
        extract_qwen3_moe_weights(outer_block)
        assert hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        saved_w13 = outer_block.experts.w13_weight
        outer_block.experts.w13_weight = torch.ones(4, 3, 3, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="do not match router gate"):
            extract_qwen3_moe_weights(outer_block)
        assert not hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert id(outer_block) not in vllm_moe._MOE_OUTER_REFS

        # Same check for FRACTAL_NZ mutation on experts weight.
        outer_block.experts.w13_weight = saved_w13
        extract_qwen3_moe_weights(outer_block)
        assert hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        format_by_ptr[int(saved_w13.data_ptr())] = 29
        with pytest.raises(RuntimeError, match="canonical ND weight format"):
            extract_qwen3_moe_weights(outer_block)
        assert not hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert id(outer_block) not in vllm_moe._MOE_OUTER_REFS
        format_by_ptr[int(saved_w13.data_ptr())] = 2

        # (d) Re-populate before uninstall() -> uninstall() MUST clear outer
        #     block cache AND empty the entire reverse-link registry!
        extract_qwen3_moe_weights(outer_block)
        assert hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert len(vllm_moe._MOE_OUTER_REFS) == 1
        assert len(vllm_moe._MOE_EXPERTS_TO_OUTERS) == 1
    finally:
        integration.uninstall()

    assert not hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
    assert len(vllm_moe._MOE_OUTER_REFS) == 0
    assert len(vllm_moe._MOE_OUTER_TO_EXPERTS) == 0
    assert len(vllm_moe._MOE_EXPERTS_TO_OUTERS) == 0
    assert len(vllm_moe._MOE_EXPERTS_REFS) == 0
    assert not hasattr(FakeQuantMethod, vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER)


def test_process_weights_after_loading_failure_still_invalidates_outer_cache_and_registries(
    monkeypatch,
):
    invalidate_qwen_moe_weight_cache(None)

    class FailingQuantMethod:
        def process_weights_after_loading(self, layer):
            raise RuntimeError("boom inside native process_weights_after_loading")

    class FakeExperts:
        def __init__(self, w13: torch.Tensor, w2: torch.Tensor, quant_method: object) -> None:
            self.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
            self.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
            self.quant_method = quant_method

    class FakeOuterMoeBlock:
        def __init__(self, canonical: SimpleNamespace, quant_method: object) -> None:
            self.top_k = canonical.top_k
            self.renormalize = canonical.renormalize
            self.scoring_func = canonical.scoring_func
            self.gate = SimpleNamespace(weight=canonical.gate.weight.clone())
            self.experts = FakeExperts(
                canonical.experts.w13_weight, canonical.experts.w2_weight, quant_method
            )

    canonical = _make_fused_moe_module(
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=6,
        with_shared_expert=False,
        with_shared_gate=False,
    )
    orig_loader = FailingQuantMethod.process_weights_after_loading

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_model_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: ())
    monkeypatch.setattr(
        vllm_moe, "discover_qwen_moe_quant_method_classes", lambda: (FailingQuantMethod,)
    )

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    clear_active_integration("vllm")
    integration = vllm_runtime.install_vllm_integration(plan)
    try:
        method = FailingQuantMethod()
        outer_block = FakeOuterMoeBlock(canonical, method)

        # Positional call raising RuntimeError must still evict outer cache & registries.
        extract_qwen3_moe_weights(outer_block)
        assert hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert len(vllm_moe._MOE_OUTER_REFS) == 1
        assert len(vllm_moe._MOE_EXPERTS_TO_OUTERS) == 1

        with pytest.raises(RuntimeError, match="boom inside native process_weights_after_loading"):
            method.process_weights_after_loading(outer_block.experts)

        assert not hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert len(vllm_moe._MOE_OUTER_REFS) == 0
        assert len(vllm_moe._MOE_OUTER_TO_EXPERTS) == 0
        assert len(vllm_moe._MOE_EXPERTS_TO_OUTERS) == 0
        assert len(vllm_moe._MOE_EXPERTS_REFS) == 0

        # Keyword layer= call raising RuntimeError must also evict outer cache & registries.
        extract_qwen3_moe_weights(outer_block)
        assert hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        with pytest.raises(RuntimeError, match="boom inside native process_weights_after_loading"):
            method.process_weights_after_loading(layer=outer_block.experts)

        assert not hasattr(outer_block, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
        assert len(vllm_moe._MOE_OUTER_REFS) == 0
        assert len(vllm_moe._MOE_OUTER_TO_EXPERTS) == 0
        assert len(vllm_moe._MOE_EXPERTS_TO_OUTERS) == 0
        assert len(vllm_moe._MOE_EXPERTS_REFS) == 0
    finally:
        integration.uninstall()

    assert FailingQuantMethod.process_weights_after_loading is orig_loader
    assert vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER not in vars(FailingQuantMethod)


def test_outer_experts_object_swap_with_same_tensors_resyncs_and_evicts_cache():
    invalidate_qwen_moe_weight_cache(None)

    class FakeExperts:
        def __init__(self, w13: torch.Tensor, w2: torch.Tensor) -> None:
            self.w13_weight = w13
            self.w2_weight = w2

    class FakeOuterMoeBlock:
        def __init__(self, canonical: SimpleNamespace, experts: FakeExperts) -> None:
            self.top_k = canonical.top_k
            self.renormalize = canonical.renormalize
            self.scoring_func = canonical.scoring_func
            self.gate = SimpleNamespace(weight=canonical.gate.weight.clone())
            self.experts = experts

    canonical = _make_fused_moe_module(
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=6,
        with_shared_expert=False,
        with_shared_gate=False,
    )
    shared_w13 = canonical.experts.w13_weight.clone()
    shared_w2 = canonical.experts.w2_weight.clone()

    # Ordering (i): populate -> swap outer.experts (same tensors) -> lookup ->
    # verify old_experts removed & new_experts registered -> invalidate(new_experts).
    old_experts = FakeExperts(shared_w13, shared_w2)
    new_experts = FakeExperts(shared_w13, shared_w2)
    outer = FakeOuterMoeBlock(canonical, old_experts)

    extract_qwen3_moe_weights(outer)
    assert id(old_experts) in vllm_moe._MOE_EXPERTS_TO_OUTERS
    assert id(old_experts) in vllm_moe._MOE_EXPERTS_REFS
    assert vllm_moe._MOE_OUTER_TO_EXPERTS[id(outer)] == id(old_experts)

    outer.experts = new_experts
    extract_qwen3_moe_weights(outer)
    assert id(old_experts) not in vllm_moe._MOE_EXPERTS_TO_OUTERS
    assert id(old_experts) not in vllm_moe._MOE_EXPERTS_REFS
    assert vllm_moe._MOE_OUTER_TO_EXPERTS[id(outer)] == id(new_experts)
    assert id(outer) in vllm_moe._MOE_EXPERTS_TO_OUTERS[id(new_experts)]
    assert id(new_experts) in vllm_moe._MOE_EXPERTS_REFS

    invalidate_qwen_moe_weight_cache(new_experts)
    assert not hasattr(outer, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
    assert len(vllm_moe._MOE_OUTER_REFS) == 0
    assert len(vllm_moe._MOE_OUTER_TO_EXPERTS) == 0
    assert len(vllm_moe._MOE_EXPERTS_TO_OUTERS) == 0
    assert len(vllm_moe._MOE_EXPERTS_REFS) == 0

    # Ordering (ii): populate -> swap outer.experts (same tensors) -> WITHOUT
    # any intervening lookup call invalidate(new_experts) -> outer cache &
    # old_experts registry entries MUST be immediately cleared!
    old_experts_2 = FakeExperts(shared_w13, shared_w2)
    new_experts_2 = FakeExperts(shared_w13, shared_w2)
    outer_2 = FakeOuterMoeBlock(canonical, old_experts_2)

    extract_qwen3_moe_weights(outer_2)
    assert hasattr(outer_2, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
    assert id(old_experts_2) in vllm_moe._MOE_EXPERTS_TO_OUTERS

    outer_2.experts = new_experts_2
    invalidate_qwen_moe_weight_cache(new_experts_2)
    assert not hasattr(outer_2, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
    assert id(old_experts_2) not in vllm_moe._MOE_EXPERTS_TO_OUTERS
    assert id(old_experts_2) not in vllm_moe._MOE_EXPERTS_REFS
    assert len(vllm_moe._MOE_OUTER_REFS) == 0
    assert len(vllm_moe._MOE_OUTER_TO_EXPERTS) == 0
    assert len(vllm_moe._MOE_EXPERTS_TO_OUTERS) == 0
    assert len(vllm_moe._MOE_EXPERTS_REFS) == 0


def test_vllm_integration_uninstall_best_effort_full_cleanup_on_callback_errors(monkeypatch):
    invalidate_qwen_moe_weight_cache(None)

    class HybridModel:
        def __init__(self, *, hybrid: bool = True) -> None:
            self.layers = [
                SimpleNamespace(
                    layer_type="linear_attention" if hybrid else "full_attention",
                    linear_attn=SimpleNamespace() if hybrid else None,
                    self_attn=None if hybrid else SimpleNamespace(),
                )
            ]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    orig_init = HybridModel.__init__
    orig_fwd = HybridModel.forward
    canonical = _make_fused_moe_module(
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=6,
        with_shared_expert=False,
        with_shared_gate=False,
    )

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_model_classes", lambda: (HybridModel,))
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_attention_classes", lambda: ())

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    clear_active_integration("vllm")

    # Case 1: Single failing callback registered last (executes first in LIFO).
    # Must re-raise that exact error AND still restore GDN guard, clear active
    # integration, and clear MoE weight cache!
    integration = vllm_runtime.install_vllm_integration(plan)
    extract_qwen3_moe_weights(canonical)
    assert hasattr(canonical, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
    assert vllm_runtime.get_active_integration("vllm") is integration

    def boom_single() -> None:
        raise ValueError("single uninstall failure")

    integration.register_uninstall(boom_single)

    with pytest.raises(ValueError, match="single uninstall failure"):
        integration.uninstall()

    assert HybridModel.__init__ is orig_init
    assert HybridModel.forward is orig_fwd
    assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(HybridModel)
    assert vllm_moe._MOE_GDN_GUARD_FWD_MARKER not in vars(HybridModel)
    assert vllm_runtime.get_active_integration("vllm") is None
    assert not hasattr(canonical, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
    assert len(vllm_moe._MOE_OUTER_REFS) == 0
    # Repeated uninstall() is a clean idempotent no-op.
    integration.uninstall()

    # Case 2: Multiple failing callbacks must still execute every callback and
    # raise a RuntimeError summarizing all failures chained from the first.
    integration_multi = vllm_runtime.install_vllm_integration(plan)
    ran_cleanup = False

    def ok_cleanup() -> None:
        nonlocal ran_cleanup
        ran_cleanup = True

    def boom_second() -> None:
        raise KeyError("second failure")

    def boom_first() -> None:
        raise ValueError("first failure")

    integration_multi.register_uninstall(ok_cleanup)
    integration_multi.register_uninstall(boom_second)
    integration_multi.register_uninstall(boom_first)

    with pytest.raises(RuntimeError, match="encountered 2 errors") as exc_info:
        integration_multi.uninstall()

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert "first failure" in str(exc_info.value)
    assert "second failure" in str(exc_info.value)
    assert ran_cleanup is True
    assert HybridModel.__init__ is orig_init
    assert HybridModel.forward is orig_fwd
    assert vllm_runtime.get_active_integration("vllm") is None
    integration_multi.uninstall()


def test_own_class_patching_hierarchy_gdn_guard_and_sibling_patches(monkeypatch):
    from rl_engine.integrations.engines.rollout.vllm import (
        ascend_attention,
        ascend_block_norm,
        ascend_qk,
    )

    call_log: list[str] = []

    def _make_layers(hybrid: bool) -> list[SimpleNamespace]:
        if hybrid:
            return [
                SimpleNamespace(
                    layer_type="linear_attention",
                    linear_attn=SimpleNamespace(),
                    self_attn=None,
                    input_layernorm=torch.nn.RMSNorm(8, eps=1e-6, dtype=torch.bfloat16),
                    post_attention_layernorm=torch.nn.RMSNorm(8, eps=1e-6, dtype=torch.bfloat16),
                ),
            ]
        return [
            SimpleNamespace(
                layer_type="full_attention",
                linear_attn=None,
                self_attn=SimpleNamespace(),
                input_layernorm=torch.nn.RMSNorm(8, eps=1e-6, dtype=torch.bfloat16),
                post_attention_layernorm=torch.nn.RMSNorm(8, eps=1e-6, dtype=torch.bfloat16),
            ),
        ]

    class ParentModel:
        def __init__(self, *, hybrid: bool = True) -> None:
            call_log.append("Parent.__init__")
            self.layers = _make_layers(hybrid)
            self.norm = torch.nn.RMSNorm(8, eps=1e-6, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            call_log.append("Parent.forward")
            return x + 1.0

    class ChildNoSuper(ParentModel):
        def __init__(self, *, hybrid: bool = True) -> None:
            call_log.append("ChildNoSuper.__init__")
            self.layers = _make_layers(hybrid)
            self.norm = torch.nn.RMSNorm(8, eps=1e-6, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            call_log.append("ChildNoSuper.forward")
            return x + 2.0

    class ChildWithSuper(ParentModel):
        def __init__(self, *, hybrid: bool = True, add_gdn_after_super: bool = False) -> None:
            super().__init__(hybrid=hybrid and not add_gdn_after_super)
            call_log.append("ChildWithSuper.__init__")
            if add_gdn_after_super:
                self.layers.append(_make_layers(True)[0])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            call_log.append("ChildWithSuper.forward")
            return super().forward(x) + 3.0

    class ChildInherited(ParentModel):
        pass

    orig_parent_init, orig_parent_fwd = ParentModel.__init__, ParentModel.forward
    orig_nosuper_init, orig_nosuper_fwd = ChildNoSuper.__init__, ChildNoSuper.forward
    orig_super_init, orig_super_fwd = ChildWithSuper.__init__, ChildWithSuper.forward
    assert "__init__" not in vars(ChildInherited)
    assert "forward" not in vars(ChildInherited)

    # Pre-existing hybrid instances to verify forward() rejection independently.
    pre_parent = ParentModel(hybrid=True)
    pre_nosuper = ChildNoSuper(hybrid=True)
    pre_super = ChildWithSuper(hybrid=True)
    pre_inherited = ChildInherited(hybrid=True)

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(ascend_attention, "install_ascend_attention", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_qk, "install_ascend_qk", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_block_norm, "install_ascend_block_norm", lambda *_: lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_attention_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_quant_method_classes", lambda: ())
    monkeypatch.setattr(
        vllm_moe,
        "discover_qwen_moe_model_classes",
        lambda: (ParentModel, ChildNoSuper, ChildWithSuper, ChildInherited),
    )

    from rl_engine.integrations.common import ascend_block_norm as common_bn

    monkeypatch.setattr(
        common_bn,
        "_op",
        lambda: lambda x, w, *, eps: torch.nn.functional.rms_norm(
            x.float(), (x.shape[-1],), w.float(), eps
        ).to(x.dtype),
    )

    for plan_kwargs in (
        {"attention": "P/P", "ffn": "P/P", "logp": "P/P"},
        {"attention": "P/R", "ffn": "P/R", "logp": "P/P"},
    ):
        clear_active_integration("vllm")
        integration = vllm_runtime.install_vllm_integration(
            IntegrationPlan.from_case_ids(**plan_kwargs)
        )
        try:
            # All 4 classes MUST reject hybrid GDN at construction and forward.
            for cls in (ParentModel, ChildNoSuper, ChildWithSuper, ChildInherited):
                with pytest.raises(RuntimeError, match="unbound linear_attention_layers"):
                    cls(hybrid=True)
            # ChildWithSuper adding GDN layer AFTER super().__init__() MUST also fail!
            with pytest.raises(RuntimeError, match="unbound linear_attention_layers"):
                ChildWithSuper(hybrid=True, add_gdn_after_super=True)
            x = torch.zeros(2, 8, dtype=torch.bfloat16)
            for inst in (pre_parent, pre_nosuper, pre_super, pre_inherited):
                with pytest.raises(RuntimeError, match="unbound linear_attention_layers"):
                    inst.forward(x)

            # Non-GDN models execute cleanly with exact single execution (no double super()).
            call_log.clear()
            p_ok = ParentModel(hybrid=False)
            assert torch.equal(p_ok.forward(x), x + 1.0)
            assert call_log == ["Parent.__init__", "Parent.forward"]

            call_log.clear()
            ns_ok = ChildNoSuper(hybrid=False)
            assert torch.equal(ns_ok.forward(x), x + 2.0)
            assert call_log == ["ChildNoSuper.__init__", "ChildNoSuper.forward"]

            call_log.clear()
            ws_ok = ChildWithSuper(hybrid=False)
            assert torch.equal(ws_ok.forward(x), x + 4.0)
            assert call_log == [
                "Parent.__init__",
                "ChildWithSuper.__init__",
                "ChildWithSuper.forward",
                "Parent.forward",
            ]

            call_log.clear()
            inh_ok = ChildInherited(hybrid=False)
            assert torch.equal(inh_ok.forward(x), x + 1.0)
            assert call_log == ["Parent.__init__", "Parent.forward"]
        finally:
            integration.uninstall()

        # Verify completely clean restoration across all 4 classes.
        assert ParentModel.__init__ is orig_parent_init
        assert ParentModel.forward is orig_parent_fwd
        assert ChildNoSuper.__init__ is orig_nosuper_init
        assert ChildNoSuper.forward is orig_nosuper_fwd
        assert ChildWithSuper.__init__ is orig_super_init
        assert ChildWithSuper.forward is orig_super_fwd
        assert "__init__" not in vars(ChildInherited)
        assert "forward" not in vars(ChildInherited)
        for cls in (ParentModel, ChildNoSuper, ChildWithSuper, ChildInherited):
            assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(cls)
            assert vllm_moe._MOE_GDN_GUARD_FWD_MARKER not in vars(cls)
            assert vllm_moe._MOE_MODEL_FWD_PATCH_MARKER not in vars(cls)

    # Sibling class-patching audit: verify subclass overriding method without super()
    # is NOT bypassed in patch_qwen_moe_weight_loading, patch_qwen_moe_ffn,
    # patch_qwen_moe_compute_logits, and install_qwen_moe_ascend_qk.
    class BaseQM:
        def process_weights_after_loading(self, layer):
            layer.loaded_by = "base"

    class SubQM(BaseQM):
        def process_weights_after_loading(self, layer):
            layer.loaded_by = "sub"

    class BaseMoE:
        def forward(self, hidden_states):
            return hidden_states + 1.0

    class SubMoE(BaseMoE):
        def forward(self, hidden_states):
            return hidden_states + 2.0

    class SubMoEWithSuper(BaseMoE):
        def forward(self, hidden_states):
            return super().forward(hidden_states) + 3.0

    orig_base_qm = BaseQM.process_weights_after_loading
    orig_sub_qm = SubQM.process_weights_after_loading
    orig_base_moe = BaseMoE.forward
    orig_sub_moe = SubMoE.forward
    orig_sub_super_moe = SubMoEWithSuper.forward

    from contextlib import ExitStack

    plan_p = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    integ_sib = VllmIntegration(plan_p, rl_kernel_operators={})
    with ExitStack() as undo:
        tok = vllm_runtime._install_undo.set(undo)
        try:
            patched_qm = vllm_moe.patch_qwen_moe_weight_loading(
                quant_method_classes=(BaseQM, SubQM)
            )
            assert len(patched_qm) == 2

            # Verify SubQM's process_weights_after_loading also invalidates cache!
            invalidate_qwen_moe_weight_cache(None)
            c_mod = _make_fused_moe_module(
                num_experts=4,
                top_k=2,
                hidden_size=8,
                intermediate_size=6,
                with_shared_expert=False,
                with_shared_gate=False,
            )
            extract_qwen3_moe_weights(c_mod)
            assert hasattr(c_mod, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
            SubQM().process_weights_after_loading(c_mod.experts)
            assert c_mod.experts.loaded_by == "sub"
            assert not hasattr(c_mod, vllm_moe._MOE_WEIGHT_CACHE_ATTR)

            patched_moe = vllm_moe.patch_qwen_moe_ffn(
                integ_sib, moe_classes=(BaseMoE, SubMoE, SubMoEWithSuper)
            )
            assert len(patched_moe) == 3
            x_in = torch.zeros(2, 4, dtype=torch.bfloat16)
            assert torch.equal(SubMoE().forward(x_in), x_in + 2.0)
            assert integ_sib.readback()["operators"]["ffn"]["call_count"] == 1
            # SubMoEWithSuper calls super().forward -> must count ONCE, not twice!
            assert torch.equal(SubMoEWithSuper().forward(x_in), x_in + 4.0)
            assert integ_sib.readback()["operators"]["ffn"]["call_count"] == 2

            # Verify install_qwen_moe_ascend_qk handles Parent + Subclass without
            # false "already installed" or silent bypass.
            bound_qk: list[str] = []

            class BaseAttn:
                def __init__(self) -> None:
                    self.tag = "base"

            class SubAttnNoSuper(BaseAttn):
                def __init__(self) -> None:
                    self.tag = "sub"

            class SubAttnInherited(BaseAttn):
                pass

            orig_base_attn = BaseAttn.__init__
            orig_sub_attn = SubAttnNoSuper.__init__
            restore_qk = vllm_moe.install_qwen_moe_ascend_qk(
                integ_sib,
                attention_classes=(BaseAttn, SubAttnNoSuper, SubAttnInherited),
                bind_fn=lambda inst: bound_qk.append(inst.tag),
            )
            try:
                BaseAttn()
                SubAttnNoSuper()
                SubAttnInherited()
                assert bound_qk == ["base", "sub", "base"]
            finally:
                restore_qk()
            assert BaseAttn.__init__ is orig_base_attn
            assert SubAttnNoSuper.__init__ is orig_sub_attn
            assert "__init__" not in vars(SubAttnInherited)
        finally:
            vllm_runtime._install_undo.reset(tok)

    assert BaseQM.process_weights_after_loading is orig_base_qm
    assert SubQM.process_weights_after_loading is orig_sub_qm
    assert BaseMoE.forward is orig_base_moe
    assert SubMoE.forward is orig_sub_moe
    assert SubMoEWithSuper.forward is orig_sub_super_moe


def test_per_class_restore_isolation_and_base_exception_cleanup(monkeypatch):
    # (a) Per-class GDN restore isolation: if SecondModel restoration raises
    #     RuntimeError, FirstModel.__init__ and FirstModel.forward MUST still
    #     be restored cleanly!
    fail_second_restore = False

    class FailingRestoreMeta(type):
        def __setattr__(cls, name: str, value: object) -> None:
            if fail_second_restore and name == "forward":
                raise RuntimeError("second class forward restore failed")
            super().__setattr__(name, value)

    class FirstModel:
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class SecondModel(metaclass=FailingRestoreMeta):
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    orig_first_init, orig_first_fwd = FirstModel.__init__, FirstModel.forward
    orig_second_init = SecondModel.__init__

    restore = vllm_moe.install_qwen_moe_hybrid_gdn_guard(
        model_classes=(FirstModel, SecondModel)
    )
    assert FirstModel.__init__ is not orig_first_init
    assert FirstModel.forward is not orig_first_fwd

    fail_second_restore = True
    with pytest.raises(RuntimeError, match="second class forward restore failed"):
        restore()
    fail_second_restore = False

    # FirstModel MUST be completely restored even though SecondModel.forward failed!
    assert FirstModel.__init__ is orig_first_init
    assert FirstModel.forward is orig_first_fwd
    assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(FirstModel)
    assert vllm_moe._MOE_GDN_GUARD_FWD_MARKER not in vars(FirstModel)
    # SecondModel.__init__ (independent restorer) MUST also have been restored!
    assert SecondModel.__init__ is orig_second_init
    assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(SecondModel)

    # (b) BaseException (KeyboardInterrupt) during VllmIntegration.uninstall():
    #     all remaining rollback callbacks MUST still run AND KeyboardInterrupt
    #     MUST be re-raised directly (never swallowed or downgraded).
    invalidate_qwen_moe_weight_cache(None)

    class GuardModel:
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    orig_guard_init, orig_guard_fwd = GuardModel.__init__, GuardModel.forward
    canonical = _make_fused_moe_module(
        num_experts=4,
        top_k=2,
        hidden_size=8,
        intermediate_size=6,
        with_shared_expert=False,
        with_shared_gate=False,
    )

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_model_classes", lambda: (GuardModel,))
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_attention_classes", lambda: ())

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    clear_active_integration("vllm")
    integration = vllm_runtime.install_vllm_integration(plan)
    extract_qwen3_moe_weights(canonical)
    assert hasattr(canonical, vllm_moe._MOE_WEIGHT_CACHE_ATTR)

    def secondary_error() -> None:
        raise ValueError("secondary exception during uninstall")

    def keyboard_interrupt() -> None:
        raise KeyboardInterrupt("user interrupt during uninstall")

    integration.register_uninstall(secondary_error)
    integration.register_uninstall(keyboard_interrupt)

    with pytest.raises(KeyboardInterrupt, match="user interrupt during uninstall"):
        integration.uninstall()

    assert vllm_runtime.get_active_integration("vllm") is None
    assert GuardModel.__init__ is orig_guard_init
    assert GuardModel.forward is orig_guard_fwd
    assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(GuardModel)
    assert vllm_moe._MOE_GDN_GUARD_FWD_MARKER not in vars(GuardModel)
    assert not hasattr(canonical, vllm_moe._MOE_WEIGHT_CACHE_ATTR)
    assert len(vllm_moe._MOE_OUTER_REFS) == 0
    assert len(vllm_moe._MOE_EXPERTS_TO_OUTERS) == 0
    # Repeated uninstall() is a clean no-op.
    integration.uninstall()


def test_subclass_appending_layers_after_super_init_incremental_binding(monkeypatch):
    from rl_engine.integrations.common import ascend_block_norm as common_bn

    monkeypatch.setattr(
        common_bn,
        "_op",
        lambda: lambda x, w, *, eps: torch.nn.functional.rms_norm(
            x.float(), (x.shape[-1],), w.float(), eps
        ).to(x.dtype),
    )

    class GemmaRMSNorm(torch.nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.full((hidden_size,), 0.0030059814453125, dtype=torch.bfloat16)
            )
            self.variance_epsilon = eps
            self.zero_centered_gamma = True

        def forward(
            self, x: torch.Tensor, residual: torch.Tensor | None = None
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            # Unbound sentinel: returns zeros so bound deterministic FP32 norm is obvious.
            if residual is None:
                return torch.zeros_like(x)
            return torch.zeros_like(x), x + residual

    def _make_full_layer() -> SimpleNamespace:
        return SimpleNamespace(
            layer_type="full_attention",
            linear_attn=None,
            self_attn=SimpleNamespace(),
            input_layernorm=GemmaRMSNorm(8, eps=1e-6),
            post_attention_layernorm=GemmaRMSNorm(8, eps=1e-6),
        )

    def _make_gdn_layer() -> SimpleNamespace:
        return SimpleNamespace(
            layer_type="linear_attention",
            linear_attn=SimpleNamespace(),
            self_attn=None,
            input_layernorm=GemmaRMSNorm(8, eps=1e-6),
            post_attention_layernorm=GemmaRMSNorm(8, eps=1e-6),
        )

    layer0_fwd_after_parent: list[object] = []

    class ParentModel:
        def __init__(self) -> None:
            self.layers = [_make_full_layer()]
            self.norm = GemmaRMSNorm(8, eps=1e-6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class ChildModel(ParentModel):
        def __init__(self, *, append_gdn: bool = False, replace_norm: bool = False) -> None:
            super().__init__()
            layer0_fwd_after_parent.append(self.layers[0].input_layernorm.forward)
            if append_gdn:
                self.layers.append(_make_gdn_layer())
            else:
                self.layers.append(_make_full_layer())
            if replace_norm:
                self.norm = GemmaRMSNorm(8, eps=1e-6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x)

    orig_parent_init, orig_parent_fwd = ParentModel.__init__, ParentModel.forward
    orig_child_init, orig_child_fwd = ChildModel.__init__, ChildModel.forward

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    integ = VllmIntegration(plan, rl_kernel_operators={})
    restore = vllm_moe.install_qwen_moe_ascend_block_norm(
        integ, model_classes=(ParentModel, ChildModel)
    )
    try:
        model = ChildModel(append_gdn=False, replace_norm=True)
        # Layer 0 must NOT be double-wrapped (exact same bound method object).
        assert len(layer0_fwd_after_parent) == 1
        assert model.layers[0].input_layernorm.forward == layer0_fwd_after_parent[0]
        assert getattr(model.layers[0].input_layernorm.forward, "_rlk_moe_rmsnorm_bound", False)
        # Newly appended layer 1 AND replaced model.norm MUST be bound!
        assert getattr(model.layers[1].input_layernorm.forward, "_rlk_moe_rmsnorm_bound", False)
        assert getattr(
            model.layers[1].post_attention_layernorm.forward, "_rlk_moe_rmsnorm_bound", False
        )
        assert getattr(model.norm.forward, "_rlk_moe_rmsnorm_bound", False)
        assert getattr(model, vllm_moe._MOE_LAYER_BINDING_ATTR) == {
            "full_attention_layers": (0, 1),
            "linear_attention_layers": (),
        }

        # Verify exact 0-ULP FP32 Gemma 1+w RMSNorm parity on layer 0, layer 1, and norm.
        x = torch.full((2, 8), 0.6328125, dtype=torch.bfloat16)
        w = model.layers[1].input_layernorm.weight
        x_f = x.float()
        rstd = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + 1e-6)
        expected = ((x_f * rstd) * (1.0 + w.float())).to(torch.bfloat16)

        assert torch.equal(model.layers[0].input_layernorm(x), expected)
        assert torch.equal(model.layers[1].input_layernorm(x), expected)
        assert torch.equal(model.layers[1].post_attention_layernorm(x), expected)
        assert torch.equal(model.norm(x), expected)

        # Appending a GDN layer after super().__init__() MUST still fail closed!
        with pytest.raises(RuntimeError, match="unbound linear_attention_layers \\(1,\\)"):
            ChildModel(append_gdn=True)
    finally:
        restore()

    assert ParentModel.__init__ is orig_parent_init
    assert ParentModel.forward is orig_parent_fwd
    assert ChildModel.__init__ is orig_child_init
    assert ChildModel.forward is orig_child_fwd


def test_worker_sampler_own_class_patching_and_subclass_override_restore(monkeypatch):
    from rl_engine.integrations.engines.rollout.vllm.adapter import BestEffortUndoStack

    class BaseWorkerSampler:
        def __call__(self, logits, metadata):
            return ("base", logits)

    class SubWorkerSampler(BaseWorkerSampler):
        def __call__(self, logits, metadata):
            return ("sub", logits)

    class SubInheritedWorkerSampler(BaseWorkerSampler):
        pass

    orig_base_call = BaseWorkerSampler.__call__
    orig_sub_call = SubWorkerSampler.__call__

    fake_sampler_mod = SimpleNamespace(Sampler=BaseWorkerSampler)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.v1", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.v1.worker", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample.sampler", fake_sampler_mod)
    monkeypatch.setattr(vllm_runtime, "_record_native_ffn_graph_completion", lambda *_: True)

    plan_p = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    integ_base = VllmIntegration(plan_p, rl_kernel_operators={})
    integ_sub = VllmIntegration(plan_p, rl_kernel_operators={})

    with BestEffortUndoStack(label="worker sampler test") as undo:
        tok = vllm_runtime._install_undo.set(undo)
        try:
            vllm_runtime._patch_worker_sampler(integ_base, strict_linear_logp=False)
            assert vllm_runtime._PATCH_MARKER in vars(BaseWorkerSampler)

            # Overriding subclass must NOT be falsely rejected due to inherited marker.
            fake_sampler_mod.Sampler = SubWorkerSampler
            vllm_runtime._patch_worker_sampler(integ_sub, strict_linear_logp=False)
            assert vllm_runtime._PATCH_MARKER in vars(SubWorkerSampler)

            x = torch.zeros(2, 4)
            assert BaseWorkerSampler()(x, None) == ("base", x)
            assert SubWorkerSampler()(x, None) == ("sub", x)
            assert integ_base.readback()["operators"]["logp"]["call_count"] == 1
            assert integ_sub.readback()["operators"]["logp"]["call_count"] == 1

            # Re-patching SubWorkerSampler itself or an inheriting subclass without override
            # MUST still fail closed as already patched.
            with pytest.raises(RuntimeError, match="already RL-Kernel patched"):
                vllm_runtime._patch_worker_sampler(integ_sub, strict_linear_logp=False)
            fake_sampler_mod.Sampler = SubInheritedWorkerSampler
            with pytest.raises(RuntimeError, match="already RL-Kernel patched"):
                vllm_runtime._patch_worker_sampler(integ_sub, strict_linear_logp=False)
        finally:
            vllm_runtime._install_undo.reset(tok)

    assert BaseWorkerSampler.__call__ is orig_base_call
    assert SubWorkerSampler.__call__ is orig_sub_call
    assert vllm_runtime._PATCH_MARKER not in vars(BaseWorkerSampler)
    assert vllm_runtime._PATCH_MARKER not in vars(SubWorkerSampler)
    assert "__call__" not in vars(SubInheritedWorkerSampler)


def test_guarded_undo_preserves_external_method_replacement_on_uninstall(monkeypatch):
    class TargetMoEBlock:
        def __init__(self) -> None:
            pass

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    class TargetQuantMethod:
        def process_weights_after_loading(self, layer):
            return layer

    class TargetModel:
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 2.0

    orig_moe_fwd = TargetMoEBlock.forward
    orig_qm_loader = TargetQuantMethod.process_weights_after_loading
    orig_model_init = TargetModel.__init__
    orig_model_fwd = TargetModel.forward

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_attention_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: (TargetMoEBlock,))
    monkeypatch.setattr(
        vllm_moe, "discover_qwen_moe_quant_method_classes", lambda: (TargetQuantMethod,)
    )
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_model_classes", lambda: (TargetModel,))

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    clear_active_integration("vllm")
    integration = vllm_runtime.install_vllm_integration(plan)

    assert TargetMoEBlock.forward is not orig_moe_fwd
    assert TargetQuantMethod.process_weights_after_loading is not orig_qm_loader
    assert TargetModel.__init__ is not orig_model_init
    assert TargetModel.forward is not orig_model_fwd

    # External code replaces TargetMoEBlock.forward and TargetModel.forward after install.
    def external_moe_forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 99.0

    def external_model_forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 88.0

    TargetMoEBlock.forward = external_moe_forward
    TargetModel.forward = external_model_forward

    integration.uninstall()

    # External replacements MUST be preserved untouched (never clobbered back to original).
    assert TargetMoEBlock.forward is external_moe_forward
    assert TargetModel.forward is external_model_forward
    # Non-replaced patches and active integration MUST still be cleanly restored!
    assert TargetQuantMethod.process_weights_after_loading is orig_qm_loader
    assert TargetModel.__init__ is orig_model_init
    assert vllm_moe._MOE_PATCH_MARKER not in vars(TargetMoEBlock)
    assert vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER not in vars(TargetQuantMethod)
    assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(TargetModel)
    assert vllm_moe._MOE_GDN_GUARD_FWD_MARKER not in vars(TargetModel)
    assert vllm_runtime.get_active_integration("vllm") is None


def test_best_effort_undo_stack_and_mid_install_rollback_preserve_original_exception():
    from rl_engine.integrations.engines.rollout.vllm.adapter import BestEffortUndoStack

    # (a) BestEffortUndoStack.__exit__ MUST preserve exact original Exception
    #     or BaseException (KeyboardInterrupt / SystemExit / ValueError) even
    #     when a cleanup callback raises RuntimeError, while still running every
    #     remaining cleanup callback and attaching structured error details.
    for orig_exc in (
        KeyboardInterrupt("ctrl-c in body"),
        SystemExit(3),
        ValueError("original body failure"),
    ):
        ran: list[str] = []
        with pytest.raises(type(orig_exc)) as exc_info:
            with BestEffortUndoStack(label="unit rollback") as undo:
                undo.callback(ran.append, "early")

                def boom_cleanup() -> None:
                    ran.append("boom")
                    raise RuntimeError("cleanup secondary failure")

                undo.callback(boom_cleanup)
                undo.callback(ran.append, "late")
                raise orig_exc

        assert exc_info.value is orig_exc
        assert ran == ["late", "boom", "early"]
        cleanup_errors = getattr(exc_info.value, "_rlk_cleanup_errors", ())
        assert len(cleanup_errors) == 1
        assert isinstance(cleanup_errors[0], RuntimeError)
        assert "cleanup secondary failure" in str(cleanup_errors[0])
        notes = getattr(exc_info.value, "__notes__", [])
        assert any("cleanup secondary failure" in note for note in notes)

    # (b) Mid-install rollback in moe.py when a restore callback fails MUST
    #     still restore other patched classes and re-raise the exact original
    #     install failure (including KeyboardInterrupt) with cleanup summary.
    fail_second_restore = False

    class SecondFailRestoreMeta(type):
        def __setattr__(cls, name: str, value: object) -> None:
            if fail_second_restore and name == "forward":
                raise RuntimeError("second restore boom")
            super().__setattr__(name, value)

    class ThirdFailInstallMeta(type):
        def __setattr__(cls, name: str, value: object) -> None:
            nonlocal fail_second_restore
            if name == "__init__":
                # Arm SecondModel restore failure right as ThirdModel fails install.
                fail_second_restore = True
                raise KeyboardInterrupt("install interrupted on third")
            super().__setattr__(name, value)

    class FirstModel:
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class SecondModel(metaclass=SecondFailRestoreMeta):
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class ThirdModel(metaclass=ThirdFailInstallMeta):
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    orig_first_init, orig_first_fwd = FirstModel.__init__, FirstModel.forward
    orig_second_init = SecondModel.__init__
    orig_third_init, orig_third_fwd = ThirdModel.__init__, ThirdModel.forward

    with pytest.raises(KeyboardInterrupt, match="install interrupted on third") as ki_info:
        vllm_moe.install_qwen_moe_hybrid_gdn_guard(
            model_classes=(FirstModel, SecondModel, ThirdModel)
        )
    fail_second_restore = False

    # Original KeyboardInterrupt preserved with secondary restore error attached!
    cleanup_errors = getattr(ki_info.value, "_rlk_cleanup_errors", ())
    assert len(cleanup_errors) == 1
    assert isinstance(cleanup_errors[0], RuntimeError)
    assert "second restore boom" in str(cleanup_errors[0])
    assert any("second restore boom" in n for n in getattr(ki_info.value, "__notes__", []))
    # FirstModel (and SecondModel.__init__ + ThirdModel) MUST be completely clean!
    assert FirstModel.__init__ is orig_first_init
    assert FirstModel.forward is orig_first_fwd
    assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(FirstModel)
    assert vllm_moe._MOE_GDN_GUARD_FWD_MARKER not in vars(FirstModel)
    assert SecondModel.__init__ is orig_second_init
    assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(SecondModel)
    assert ThirdModel.__init__ is orig_third_init
    assert ThirdModel.forward is orig_third_fwd
    assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(ThirdModel)
    assert vllm_moe._MOE_GDN_GUARD_FWD_MARKER not in vars(ThirdModel)


def test_transactional_patch_order_rolls_back_cleanly_on_base_exception_at_every_step(
    monkeypatch,
):
    from rl_engine.integrations.engines.rollout.vllm.adapter import BestEffortUndoStack

    # Helper metaclass that records exact setattr order and can inject
    # KeyboardInterrupt on any chosen attribute write.
    def _make_fault_meta(state: dict[str, object]) -> type:
        class FaultMeta(type):
            def __setattr__(cls, name: str, value: object) -> None:
                writes = state["writes"]
                assert isinstance(writes, list)
                writes.append((cls.__name__, name))
                if state["fail_cls"] == cls.__name__ and state["fail_attr"] == name:
                    raise KeyboardInterrupt(f"injected interrupt on {cls.__name__}.{name}")
                super().__setattr__(name, value)

        return FaultMeta

    # 1. GDN guard: inject KeyboardInterrupt on (a) __init__ write, (b) marker
    #    write (between wrapper and marker!), (c) forward marker write, and
    #    (d) second class write. Every case must leave ZERO orphan markers or
    #    wrappers, and retry must immediately succeed and enforce GDN!
    for fail_cls, fail_attr in (
        ("FirstGdn", "__init__"),
        ("FirstGdn", vllm_moe._MOE_GDN_GUARD_INIT_MARKER),
        ("FirstGdn", vllm_moe._MOE_GDN_GUARD_FWD_MARKER),
        ("SecondGdn", "__init__"),
    ):
        state: dict[str, object] = {"writes": [], "fail_cls": fail_cls, "fail_attr": fail_attr}
        FaultMeta = _make_fault_meta(state)

        class FirstGdn(metaclass=FaultMeta):
            def __init__(self, *, hybrid: bool = False) -> None:
                self.layers = (
                    [SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace())]
                    if hybrid
                    else []
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class SecondGdn(metaclass=FaultMeta):
            def __init__(self, *, hybrid: bool = False) -> None:
                self.layers = (
                    [SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace())]
                    if hybrid
                    else []
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        orig_1_init, orig_1_fwd = FirstGdn.__init__, FirstGdn.forward
        orig_2_init, orig_2_fwd = SecondGdn.__init__, SecondGdn.forward

        with pytest.raises(
            KeyboardInterrupt, match=f"injected interrupt on {fail_cls}.{fail_attr}"
        ):
            vllm_moe.install_qwen_moe_hybrid_gdn_guard(model_classes=(FirstGdn, SecondGdn))

        # Verify wrapper-before-marker ordering when marker write was reached.
        writes = state["writes"]
        assert isinstance(writes, list)
        if fail_attr == vllm_moe._MOE_GDN_GUARD_INIT_MARKER:
            assert writes.index(("FirstGdn", "__init__")) < writes.index(
                ("FirstGdn", vllm_moe._MOE_GDN_GUARD_INIT_MARKER)
            )
        if fail_attr == vllm_moe._MOE_GDN_GUARD_FWD_MARKER:
            assert writes.index(("FirstGdn", "forward")) < writes.index(
                ("FirstGdn", vllm_moe._MOE_GDN_GUARD_FWD_MARKER)
            )

        # ZERO orphan wrapper or marker on either class!
        assert FirstGdn.__init__ is orig_1_init
        assert FirstGdn.forward is orig_1_fwd
        assert SecondGdn.__init__ is orig_2_init
        assert SecondGdn.forward is orig_2_fwd
        for cls in (FirstGdn, SecondGdn):
            assert vllm_moe._MOE_GDN_GUARD_INIT_MARKER not in vars(cls)
            assert vllm_moe._MOE_GDN_GUARD_FWD_MARKER not in vars(cls)

        # Retry immediately succeeds and enforces GDN on both classes!
        state["fail_cls"] = None
        state["fail_attr"] = None
        restore = vllm_moe.install_qwen_moe_hybrid_gdn_guard(model_classes=(FirstGdn, SecondGdn))
        try:
            with pytest.raises(RuntimeError, match="unbound linear_attention_layers"):
                FirstGdn(hybrid=True)
            with pytest.raises(RuntimeError, match="unbound linear_attention_layers"):
                SecondGdn(hybrid=True)
        finally:
            restore()
        assert FirstGdn.__init__ is orig_1_init
        assert SecondGdn.__init__ is orig_2_init

    # 2. Block norm & QK & runtime _patch_class_attr / _patch_class_method:
    #    inject KeyboardInterrupt on marker write (after wrapper write) and
    #    verify zero orphan wrapper/marker and clean retry.
    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    integ = VllmIntegration(plan, rl_kernel_operators={})

    # 2a. install_qwen_moe_ascend_block_norm interrupted on forward marker write.
    bn_state: dict[str, object] = {
        "writes": [],
        "fail_cls": "BnModel",
        "fail_attr": vllm_moe._MOE_MODEL_FWD_PATCH_MARKER,
    }
    BnMeta = _make_fault_meta(bn_state)

    class BnModel(metaclass=BnMeta):
        def __init__(self, *, hybrid: bool = False) -> None:
            self.layers = (
                [SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace())]
                if hybrid
                else []
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    orig_bn_init, orig_bn_fwd = BnModel.__init__, BnModel.forward
    with pytest.raises(KeyboardInterrupt, match="BnModel"):
        vllm_moe.install_qwen_moe_ascend_block_norm(
            integ, model_classes=(BnModel,), bind_fn=lambda inst: None
        )
    assert BnModel.__init__ is orig_bn_init
    assert BnModel.forward is orig_bn_fwd
    assert vllm_moe._MOE_MODEL_FWD_PATCH_MARKER not in vars(BnModel)
    bn_state["fail_cls"] = None
    restore_bn = vllm_moe.install_qwen_moe_ascend_block_norm(
        integ, model_classes=(BnModel,), bind_fn=lambda inst: None
    )
    try:
        with pytest.raises(RuntimeError, match="unbound linear_attention_layers"):
            BnModel(hybrid=True)
    finally:
        restore_bn()
    assert BnModel.__init__ is orig_bn_init
    assert BnModel.forward is orig_bn_fwd

    # 2b. install_qwen_moe_ascend_qk interrupted on marker write (after __init__ write).
    qk_state: dict[str, object] = {
        "writes": [],
        "fail_cls": "QkAttn",
        "fail_attr": vllm_moe._MOE_ASCEND_QK_PATCH_MARKER,
    }
    QkMeta = _make_fault_meta(qk_state)

    class QkAttn(metaclass=QkMeta):
        def __init__(self) -> None:
            self.bound = False

    orig_qk_init = QkAttn.__init__
    with pytest.raises(KeyboardInterrupt, match="QkAttn"):
        vllm_moe.install_qwen_moe_ascend_qk(
            integ, attention_classes=(QkAttn,), bind_fn=lambda inst: setattr(inst, "bound", True)
        )
    assert QkAttn.__init__ is orig_qk_init
    assert vllm_moe._MOE_ASCEND_QK_PATCH_MARKER not in vars(QkAttn)
    qk_state["fail_cls"] = None
    restore_qk = vllm_moe.install_qwen_moe_ascend_qk(
        integ, attention_classes=(QkAttn,), bind_fn=lambda inst: setattr(inst, "bound", True)
    )
    try:
        assert QkAttn().bound is True
    finally:
        restore_qk()
    assert QkAttn.__init__ is orig_qk_init

    # 2c. runtime._patch_class_method (and _patch_class_attr) interrupted on
    #     marker write inside BestEffortUndoStack rolls back wrapper cleanly!
    rt_state: dict[str, object] = {
        "writes": [],
        "fail_cls": "RtTarget",
        "fail_attr": vllm_runtime._PATCH_MARKER,
    }
    RtMeta = _make_fault_meta(rt_state)

    class RtTarget(metaclass=RtMeta):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    orig_rt_fwd = RtTarget.forward
    with pytest.raises(KeyboardInterrupt, match="RtTarget"):
        with BestEffortUndoStack(label="rt test") as undo:
            tok = vllm_runtime._install_undo.set(undo)
            try:
                vllm_runtime._patch_class_method(
                    RtTarget,
                    "forward",
                    lambda self, x: x + 1.0,
                    vllm_runtime._PATCH_MARKER,
                    orig_rt_fwd,
                )
            finally:
                vllm_runtime._install_undo.reset(tok)
    assert RtTarget.forward is orig_rt_fwd
    assert vllm_runtime._PATCH_MARKER not in vars(RtTarget)
    rt_state["fail_cls"] = None
    with BestEffortUndoStack(label="rt retry") as undo:
        tok = vllm_runtime._install_undo.set(undo)
        try:
            vllm_runtime._patch_class_method(
                RtTarget,
                "forward",
                lambda self, x: x + 1.0,
                vllm_runtime._PATCH_MARKER,
                orig_rt_fwd,
            )
            assert torch.equal(RtTarget().forward(torch.zeros(2)), torch.ones(2))
        finally:
            vllm_runtime._install_undo.reset(tok)
    assert RtTarget.forward is orig_rt_fwd
    assert vllm_runtime._PATCH_MARKER not in vars(RtTarget)


def test_safe_cleanup_error_formatting_and_full_base_exception_aggregation():
    from rl_engine.integrations.engines.rollout.vllm.adapter import (
        BestEffortUndoStack,
        run_best_effort_cleanup,
    )

    class HostileStrError(Exception):
        def __str__(self) -> str:
            raise SystemExit(99)

    # (a) BestEffortUndoStack.__exit__ with original KeyboardInterrupt while
    #     cleanup raises SystemExit + KeyboardInterrupt + ValueError + hostile
    #     __str__() raising SystemExit -> original KeyboardInterrupt re-raises
    #     verbatim and ALL 4 cleanup errors are recorded safely without crash.
    orig_ki = KeyboardInterrupt("original body interrupt")
    with pytest.raises(KeyboardInterrupt) as exc_info:
        with BestEffortUndoStack(label="hostile rollback") as undo:
            # Registered FIFO -> executed LIFO: SystemExit, KeyboardInterrupt,
            # ValueError, HostileStrError.
            def raise_hostile() -> None:
                raise HostileStrError()

            def raise_val() -> None:
                raise ValueError("cleanup val error")

            def raise_ki2() -> None:
                raise KeyboardInterrupt("secondary ki")

            def raise_sysexit() -> None:
                raise SystemExit(7)

            undo.callback(raise_hostile)
            undo.callback(raise_val)
            undo.callback(raise_ki2)
            undo.callback(raise_sysexit)
            raise orig_ki

    assert exc_info.value is orig_ki
    cleanup_errors = getattr(orig_ki, "_rlk_cleanup_errors", ())
    assert [type(err) for err in cleanup_errors] == [
        SystemExit,
        KeyboardInterrupt,
        ValueError,
        HostileStrError,
    ]
    notes = "\n".join(getattr(orig_ki, "__notes__", ()))
    assert "SystemExit: 7" in notes
    assert "KeyboardInterrupt: secondary ki" in notes
    assert "ValueError: cleanup val error" in notes
    assert "HostileStrError: <__str__ failed with SystemExit>" in notes

    # (b) Normal close()/run_best_effort_cleanup raising ValueError +
    #     SystemExit + KeyboardInterrupt + HostileStrError -> first
    #     BaseException (SystemExit) re-raises AND all 3 remaining errors are
    #     attached safely onto it!
    with pytest.raises(SystemExit) as se_info:
        with BestEffortUndoStack(label="normal close") as undo_normal:
            undo_normal.callback(raise_hostile)
            undo_normal.callback(raise_ki2)
            undo_normal.callback(raise_sysexit)
            undo_normal.callback(raise_val)

    assert se_info.value.code == 7
    remaining = getattr(se_info.value, "_rlk_cleanup_errors", ())
    assert [type(err) for err in remaining] == [ValueError, KeyboardInterrupt, HostileStrError]
    se_notes = "\n".join(getattr(se_info.value, "__notes__", ()))
    assert "ValueError: cleanup val error" in se_notes
    assert "KeyboardInterrupt: secondary ki" in se_notes
    assert "HostileStrError: <__str__ failed with SystemExit>" in se_notes

    # (c) Multiple Exception-only errors including HostileStrError -> raises
    #     RuntimeError safely formatted and chained from errors[0].
    with pytest.raises(
        RuntimeError, match="HostileStrError: <__str__ failed with SystemExit>"
    ) as rt:
        run_best_effort_cleanup((raise_hostile, raise_val), label="multi exc")
    assert isinstance(rt.value.__cause__, ValueError)
    assert [type(err) for err in getattr(rt.value, "_rlk_cleanup_errors", ())] == [
        ValueError,
        HostileStrError,
    ]


def test_ascend_block_norm_install_and_moe_caller_transactional_on_hostile_setattr():
    from rl_engine.integrations.common import ascend_block_norm as common_bn

    # Hostile metaclass: ACTUALLY mutates cls.__dict__ FIRST, then raises KeyboardInterrupt!
    def _make_mutate_then_interrupt_meta(armed: list[bool]) -> type:
        class MutateThenInterruptMeta(type):
            def __setattr__(cls, name: str, value: object) -> None:
                super().__setattr__(name, value)
                if armed[0] and name == "__init__":
                    raise KeyboardInterrupt("hostile post-mutate interrupt on __init__")

        return MutateThenInterruptMeta

    # (a1) Direct ascend_block_norm.install on owned-__init__ class.
    armed_owned = [True]
    MetaOwned = _make_mutate_then_interrupt_meta(armed_owned)

    class HostileOwned(metaclass=MetaOwned):
        def __init__(self) -> None:
            self.bound = False

    orig_owned_init = HostileOwned.__init__
    with pytest.raises(KeyboardInterrupt, match="hostile post-mutate interrupt"):
        common_bn.install(HostileOwned, lambda inst: setattr(inst, "bound", True))

    assert HostileOwned.__init__ is orig_owned_init
    assert not getattr(HostileOwned.__init__, "_rlk_block_norm", False)

    armed_owned[0] = False
    restore_owned = common_bn.install(HostileOwned, lambda inst: setattr(inst, "bound", True))
    try:
        assert HostileOwned().bound is True
    finally:
        restore_owned()
    assert HostileOwned.__init__ is orig_owned_init

    # (a2) Direct ascend_block_norm.install on inherited-__init__ subclass.
    armed_sub = [True]
    MetaSub = _make_mutate_then_interrupt_meta(armed_sub)

    class BaseForSub(metaclass=MetaSub):
        def __init__(self) -> None:
            self.bound = False

    class HostileSub(BaseForSub):
        pass

    assert "__init__" not in vars(HostileSub)
    with pytest.raises(KeyboardInterrupt, match="hostile post-mutate interrupt"):
        common_bn.install(HostileSub, lambda inst: setattr(inst, "bound", True))

    assert "__init__" not in vars(HostileSub)
    assert not getattr(HostileSub.__init__, "_rlk_block_norm", False)

    armed_sub[0] = False
    restore_sub = common_bn.install(HostileSub, lambda inst: setattr(inst, "bound", True))
    try:
        assert HostileSub().bound is True
    finally:
        restore_sub()
    assert "__init__" not in vars(HostileSub)

    # (b) install_qwen_moe_ascend_block_norm with hostile __setattr__ on __init__.
    armed_moe = [True]
    MetaMoe = _make_mutate_then_interrupt_meta(armed_moe)

    class HostileMoEModel(metaclass=MetaMoe):
        def __init__(self) -> None:
            self.layers = []
            self.bound = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    orig_moe_init = HostileMoEModel.__init__
    orig_moe_fwd = HostileMoEModel.forward
    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    integ = VllmIntegration(plan, rl_kernel_operators={})

    with pytest.raises(KeyboardInterrupt, match="hostile post-mutate interrupt"):
        vllm_moe.install_qwen_moe_ascend_block_norm(
            integ,
            model_classes=(HostileMoEModel,),
            bind_fn=lambda inst: setattr(inst, "bound", True),
        )

    assert HostileMoEModel.__init__ is orig_moe_init
    assert HostileMoEModel.forward is orig_moe_fwd
    assert not getattr(HostileMoEModel.__init__, "_rlk_block_norm", False)
    assert vllm_moe._MOE_MODEL_FWD_PATCH_MARKER not in vars(HostileMoEModel)

    armed_moe[0] = False
    restore_moe = vllm_moe.install_qwen_moe_ascend_block_norm(
        integ,
        model_classes=(HostileMoEModel,),
        bind_fn=lambda inst: setattr(inst, "bound", True),
    )
    try:
        assert HostileMoEModel().bound is True
    finally:
        restore_moe()
    assert HostileMoEModel.__init__ is orig_moe_init
    assert HostileMoEModel.forward is orig_moe_fwd


def test_runtime_direct_patch_helpers_transactional_rollback_across_all_five_sites(monkeypatch):
    def _make_fault_meta(state: dict[str, object]) -> type:
        class FaultMeta(type):
            def __setattr__(cls, name: str, value: object) -> None:
                if state["fail_cls"] == cls.__name__ and state["fail_attr"] == name:
                    raise KeyboardInterrupt(f"interrupt on {cls.__name__}.{name}")
                super().__setattr__(name, value)

        return FaultMeta

    # 1. _patch_qwen3_layer_alignment_diagnostics: interrupt on Qwen3Attention marker
    #    AFTER Qwen3DecoderLayer.__init__/forward/marker and Qwen3Attention.forward!
    diag_state: dict[str, object] = {
        "fail_cls": "FakeQwen3Attention",
        "fail_attr": vllm_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER,
    }
    DiagMeta = _make_fault_meta(diag_state)

    class FakeQwen3DecoderLayer(metaclass=DiagMeta):
        def __init__(self, *args, **kwargs) -> None:
            pass

        def forward(self, *args, **kwargs):
            return ("dec", args)

    class FakeQwen3Attention(metaclass=DiagMeta):
        def forward(self, *args, **kwargs):
            return ("attn", args)

    class FakeStrictRocmAttnRuntime(metaclass=DiagMeta):
        @staticmethod
        def _gather_paged_row(*args, **kwargs):
            return ("gather", args)

    orig_dec_init = FakeQwen3DecoderLayer.__init__
    orig_dec_fwd = FakeQwen3DecoderLayer.forward
    orig_attn_fwd = FakeQwen3Attention.forward
    orig_gather = vars(FakeStrictRocmAttnRuntime)["_gather_paged_row"]

    monkeypatch.setattr(vllm_runtime, "_alignment_diagnostics_enabled", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.qwen3",
        SimpleNamespace(
            Qwen3DecoderLayer=FakeQwen3DecoderLayer,
            Qwen3Attention=FakeQwen3Attention,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "rl_engine.backends.rocm.attention.strict_runtime",
        SimpleNamespace(StrictRocmAttentionRuntime=FakeStrictRocmAttnRuntime),
    )

    with pytest.raises(KeyboardInterrupt, match="FakeQwen3Attention"):
        vllm_runtime._patch_qwen3_layer_alignment_diagnostics()
    assert FakeQwen3DecoderLayer.__init__ is orig_dec_init
    assert FakeQwen3DecoderLayer.forward is orig_dec_fwd
    assert vllm_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER not in vars(FakeQwen3DecoderLayer)
    assert FakeQwen3Attention.forward is orig_attn_fwd
    assert vllm_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER not in vars(FakeQwen3Attention)
    assert vars(FakeStrictRocmAttnRuntime)["_gather_paged_row"] is orig_gather

    diag_state["fail_cls"] = None
    vllm_runtime._patch_qwen3_layer_alignment_diagnostics()
    assert vllm_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER in vars(FakeQwen3DecoderLayer)
    assert vllm_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER in vars(FakeQwen3Attention)
    # Second call must be an idempotent no-op (no double-wrapping).
    patched_dec_fwd = FakeQwen3DecoderLayer.forward
    vllm_runtime._patch_qwen3_layer_alignment_diagnostics()
    assert FakeQwen3DecoderLayer.forward is patched_dec_fwd

    # 2. _patch_strict_rocm_rotary_embedding: interrupt on marker write.
    rope_state: dict[str, object] = {
        "fail_cls": "FakeRocmRotary",
        "fail_attr": vllm_runtime._STRICT_ROCM_ROPE_PATCH_MARKER,
    }
    RopeMeta = _make_fault_meta(rope_state)

    class FakeRocmRotary(metaclass=RopeMeta):
        def forward_cuda(self, positions, query, key=None):
            return query, key

    orig_rope_fwd = FakeRocmRotary.forward_cuda
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    monkeypatch.setitem(
        sys.modules,
        "rl_engine.backends.rocm.rope.rope",
        SimpleNamespace(RocmDeterministicRoPEOp=lambda: SimpleNamespace()),
    )

    with pytest.raises(KeyboardInterrupt, match="FakeRocmRotary"):
        vllm_runtime._patch_strict_rocm_rotary_embedding(FakeRocmRotary)
    assert FakeRocmRotary.forward_cuda is orig_rope_fwd
    assert "_rl_kernel_prepare_strict_rocm_tables" not in vars(FakeRocmRotary)
    assert vllm_runtime._STRICT_ROCM_ROPE_PATCH_MARKER not in vars(FakeRocmRotary)

    rope_state["fail_cls"] = None
    vllm_runtime._patch_strict_rocm_rotary_embedding(FakeRocmRotary)
    assert vllm_runtime._STRICT_ROCM_ROPE_PATCH_MARKER in vars(FakeRocmRotary)
    patched_rope_fwd = FakeRocmRotary.forward_cuda
    vllm_runtime._patch_strict_rocm_rotary_embedding(FakeRocmRotary)
    assert FakeRocmRotary.forward_cuda is patched_rope_fwd

    # 3. _patch_rocm_weight_cache_refresh: interrupt on marker write.
    wk_state: dict[str, object] = {
        "fail_cls": "FakeRocmWorker",
        "fail_attr": vllm_runtime._STRICT_WEIGHT_CACHE_REFRESH_MARKER,
    }
    WkMeta = _make_fault_meta(wk_state)

    class FakeRocmWorker(metaclass=WkMeta):
        def finish_weight_update(self) -> None:
            pass

    orig_wk_finish = FakeRocmWorker.finish_weight_update
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu_worker",
        SimpleNamespace(Worker=FakeRocmWorker),
    )
    monkeypatch.setitem(
        sys.modules,
        "rl_engine.backends.rocm.gemm.det_gemm",
        SimpleNamespace(refresh_cached_weight_transposes=lambda params: None),
    )

    with pytest.raises(KeyboardInterrupt, match="FakeRocmWorker"):
        vllm_runtime._patch_rocm_weight_cache_refresh()
    assert FakeRocmWorker.finish_weight_update is orig_wk_finish
    assert vllm_runtime._STRICT_WEIGHT_CACHE_REFRESH_MARKER not in vars(FakeRocmWorker)

    wk_state["fail_cls"] = None
    vllm_runtime._patch_rocm_weight_cache_refresh()
    assert vllm_runtime._STRICT_WEIGHT_CACHE_REFRESH_MARKER in vars(FakeRocmWorker)
    patched_wk = FakeRocmWorker.finish_weight_update
    vllm_runtime._patch_rocm_weight_cache_refresh()
    assert FakeRocmWorker.finish_weight_update is patched_wk

    # 4. _patch_qwen3_strict_model: interrupt on rms_norm_cls marker AND on
    #    attention_cls marker (after linear_method_cls.apply & attention_cls.__init__).
    sm_state: dict[str, object] = {
        "fail_cls": "FakeRmsNorm",
        "fail_attr": vllm_runtime._STRICT_RMS_NORM_INIT_MARKER,
    }
    SmMeta = _make_fault_meta(sm_state)

    class FakeLinearMethod(metaclass=SmMeta):
        def apply(self, layer, x, bias=None):
            return x

    class FakeRmsNorm(metaclass=SmMeta):
        def __init__(self) -> None:
            pass

        def forward_native(self, x, residual=None):
            return x

        def forward_cuda(self, x, residual=None):
            return x

    class FakeStrictAttn(metaclass=SmMeta):
        def __init__(self) -> None:
            pass

        def forward(self, positions, hidden_states):
            return hidden_states

    orig_lin_apply = FakeLinearMethod.apply
    orig_rms_init = FakeRmsNorm.__init__
    orig_rms_cuda = FakeRmsNorm.forward_cuda
    orig_sa_init = FakeStrictAttn.__init__
    orig_sa_fwd = FakeStrictAttn.forward

    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(KeyboardInterrupt, match="FakeRmsNorm"):
        vllm_runtime._patch_qwen3_strict_model(
            linear_method_cls=FakeLinearMethod,
            rms_norm_cls=FakeRmsNorm,
            attention_cls=FakeStrictAttn,
            det_gemm=lambda x, w: x,
        )
    assert FakeRmsNorm.__init__ is orig_rms_init
    assert FakeRmsNorm.forward_cuda is orig_rms_cuda
    assert vllm_runtime._STRICT_RMS_NORM_INIT_MARKER not in vars(FakeRmsNorm)
    assert FakeLinearMethod.apply is orig_lin_apply
    assert FakeStrictAttn.__init__ is orig_sa_init

    # Now fail on attention_cls marker AFTER linear_method_cls.apply and attention_cls.__init__!
    sm_state["fail_cls"] = "FakeStrictAttn"
    sm_state["fail_attr"] = vllm_runtime._STRICT_MODEL_PATCH_MARKER
    with pytest.raises(KeyboardInterrupt, match="FakeStrictAttn"):
        vllm_runtime._patch_qwen3_strict_model(
            linear_method_cls=FakeLinearMethod,
            rms_norm_cls=FakeRmsNorm,
            attention_cls=FakeStrictAttn,
            det_gemm=lambda x, w: x,
        )
    assert FakeLinearMethod.apply is orig_lin_apply
    assert FakeStrictAttn.__init__ is orig_sa_init
    assert FakeStrictAttn.forward is orig_sa_fwd
    assert vllm_runtime._STRICT_MODEL_PATCH_MARKER not in vars(FakeStrictAttn)

    sm_state["fail_cls"] = None
    vllm_runtime._patch_qwen3_strict_model(
        linear_method_cls=FakeLinearMethod,
        rms_norm_cls=FakeRmsNorm,
        attention_cls=FakeStrictAttn,
        det_gemm=lambda x, w: x,
    )
    assert vllm_runtime._STRICT_MODEL_PATCH_MARKER in vars(FakeStrictAttn)
    patched_sa_init = FakeStrictAttn.__init__
    vllm_runtime._patch_qwen3_strict_model(
        linear_method_cls=FakeLinearMethod,
        rms_norm_cls=FakeRmsNorm,
        attention_cls=FakeStrictAttn,
        det_gemm=lambda x, w: x,
    )
    assert FakeStrictAttn.__init__ is patched_sa_init

    # 5. _patch_tokens_api_top_logprobs: interrupt on marker write.
    tok_state: dict[str, object] = {
        "fail_cls": "FakeServingTokens",
        "fail_attr": vllm_runtime._STRICT_TOKENS_LOGPROBS_PATCH_MARKER,
    }
    TokMeta = _make_fault_meta(tok_state)

    class FakeServingTokens(metaclass=TokMeta):
        def _create_tokens_logprobs(self, *args, **kwargs):
            return []

    orig_tok_lp = FakeServingTokens._create_tokens_logprobs
    for mod_name in (
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.chat_completion",
        "vllm.entrypoints.serve",
        "vllm.entrypoints.serve.disagg",
    ):
        monkeypatch.setitem(sys.modules, mod_name, SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "vllm.entrypoints.openai.chat_completion.protocol",
        SimpleNamespace(ChatCompletionLogProb=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.entrypoints.serve.disagg.serving",
        SimpleNamespace(ServingTokens=FakeServingTokens),
    )

    with pytest.raises(KeyboardInterrupt, match="FakeServingTokens"):
        vllm_runtime._patch_tokens_api_top_logprobs()
    assert FakeServingTokens._create_tokens_logprobs is orig_tok_lp
    assert vllm_runtime._STRICT_TOKENS_LOGPROBS_PATCH_MARKER not in vars(FakeServingTokens)

    tok_state["fail_cls"] = None
    vllm_runtime._patch_tokens_api_top_logprobs()
    assert vllm_runtime._STRICT_TOKENS_LOGPROBS_PATCH_MARKER in vars(FakeServingTokens)
    patched_tok_lp = FakeServingTokens._create_tokens_logprobs
    vllm_runtime._patch_tokens_api_top_logprobs()
    assert FakeServingTokens._create_tokens_logprobs is patched_tok_lp


def test_standalone_moe_patch_helpers_always_transactional_with_install_undo_none():
    assert vllm_runtime._install_undo.get() is None

    def _make_fault_meta(state: dict[str, object]) -> type:
        class FaultMeta(type):
            def __setattr__(cls, name: str, value: object) -> None:
                if state["fail_cls"] == cls.__name__ and state["fail_attr"] == name:
                    raise KeyboardInterrupt(f"interrupt on {cls.__name__}.{name}")
                super().__setattr__(name, value)

        return FaultMeta

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    integ = VllmIntegration(
        plan,
        rl_kernel_operators={
            "attention": SimpleNamespace(
                backend_id="rlkernel.ascend.deterministic_attention", provenance={}
            )
        },
    )

    # 1. patch_qwen_moe_weight_loading (multi-class, _install_undo=None):
    #    interrupt on QM2 marker rolls back BOTH QM1 and QM2!
    qm_state: dict[str, object] = {
        "fail_cls": "StandaloneQM2",
        "fail_attr": vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER,
    }
    QmMeta = _make_fault_meta(qm_state)

    class StandaloneQM1(metaclass=QmMeta):
        def process_weights_after_loading(self, layer):
            return layer

    class StandaloneQM2(metaclass=QmMeta):
        def process_weights_after_loading(self, layer):
            return layer

    orig_qm1 = StandaloneQM1.process_weights_after_loading
    orig_qm2 = StandaloneQM2.process_weights_after_loading
    with pytest.raises(KeyboardInterrupt, match="StandaloneQM2"):
        vllm_moe.patch_qwen_moe_weight_loading(
            quant_method_classes=(StandaloneQM1, StandaloneQM2)
        )
    assert StandaloneQM1.process_weights_after_loading is orig_qm1
    assert StandaloneQM2.process_weights_after_loading is orig_qm2
    assert vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER not in vars(StandaloneQM1)
    assert vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER not in vars(StandaloneQM2)
    qm_state["fail_cls"] = None
    assert (
        len(
            vllm_moe.patch_qwen_moe_weight_loading(
                quant_method_classes=(StandaloneQM1, StandaloneQM2)
            )
        )
        == 2
    )

    # 2. patch_qwen_moe_ffn (_install_undo=None): interrupt on forward marker
    #    AFTER __init__ + marker already succeeded -> rolls back BOTH!
    ffn_state: dict[str, object] = {
        "fail_cls": "StandaloneMoE",
        "fail_attr": vllm_moe._MOE_PATCH_MARKER,
    }
    FfnMeta = _make_fault_meta(ffn_state)

    class StandaloneMoE(metaclass=FfnMeta):
        def __init__(self) -> None:
            pass

        def forward(self, hidden_states):
            return hidden_states

    orig_moe_init = StandaloneMoE.__init__
    orig_moe_fwd = StandaloneMoE.forward
    with pytest.raises(KeyboardInterrupt, match="StandaloneMoE"):
        vllm_moe.patch_qwen_moe_ffn(integ, moe_classes=(StandaloneMoE,))
    assert StandaloneMoE.__init__ is orig_moe_init
    assert StandaloneMoE.forward is orig_moe_fwd
    assert vllm_moe._MOE_INIT_PATCH_MARKER not in vars(StandaloneMoE)
    assert vllm_moe._MOE_PATCH_MARKER not in vars(StandaloneMoE)
    ffn_state["fail_cls"] = None
    assert len(vllm_moe.patch_qwen_moe_ffn(integ, moe_classes=(StandaloneMoE,))) == 1

    # 3. patch_qwen_moe_compute_logits (_install_undo=None): interrupt on marker.
    lp_state: dict[str, object] = {
        "fail_cls": "StandaloneLM",
        "fail_attr": vllm_moe._MOE_LOGITS_PATCH_MARKER,
    }
    LpMeta = _make_fault_meta(lp_state)

    class StandaloneLM(metaclass=LpMeta):
        def compute_logits(self, hidden_states):
            return hidden_states

    orig_lm = StandaloneLM.compute_logits
    dummy_group = lambda: SimpleNamespace(is_last_rank=True, world_size=1, device_group=None)
    with pytest.raises(KeyboardInterrupt, match="StandaloneLM"):
        vllm_moe.patch_qwen_moe_compute_logits(
            integ,
            causal_lm_classes=(StandaloneLM,),
            get_pp_group_fn=dummy_group,
            get_tp_group_fn=dummy_group,
        )
    assert StandaloneLM.compute_logits is orig_lm
    assert vllm_moe._MOE_LOGITS_PATCH_MARKER not in vars(StandaloneLM)
    lp_state["fail_cls"] = None
    assert (
        len(
            vllm_moe.patch_qwen_moe_compute_logits(
                integ,
                causal_lm_classes=(StandaloneLM,),
                get_pp_group_fn=dummy_group,
                get_tp_group_fn=dummy_group,
            )
        )
        == 1
    )

    # 4. patch_qwen_moe_attention_projections (_install_undo=None): interrupt on marker.
    ap_state: dict[str, object] = {
        "fail_cls": "StandaloneAttnProj",
        "fail_attr": vllm_moe._MOE_ATTN_PATCH_MARKER,
    }
    ApMeta = _make_fault_meta(ap_state)

    class StandaloneAttnProj(metaclass=ApMeta):
        def __init__(self) -> None:
            pass

    orig_ap_init = StandaloneAttnProj.__init__
    with pytest.raises(KeyboardInterrupt, match="StandaloneAttnProj"):
        vllm_moe.patch_qwen_moe_attention_projections(attention_classes=(StandaloneAttnProj,))
    assert StandaloneAttnProj.__init__ is orig_ap_init
    assert vllm_moe._MOE_ATTN_PATCH_MARKER not in vars(StandaloneAttnProj)
    ap_state["fail_cls"] = None
    assert (
        len(
            vllm_moe.patch_qwen_moe_attention_projections(
                attention_classes=(StandaloneAttnProj,)
            )
        )
        == 1
    )

    # 5. install_qwen_moe_ascend_attention direct path: interrupt on marker.
    aa_state: dict[str, object] = {
        "fail_cls": "StandaloneAscendAttn",
        "fail_attr": vllm_moe._MOE_ASCEND_ATTN_PATCH_MARKER,
    }
    AaMeta = _make_fault_meta(aa_state)

    class StandaloneAscendAttn(metaclass=AaMeta):
        def __init__(self) -> None:
            pass

    orig_aa_init = StandaloneAscendAttn.__init__
    with pytest.raises(KeyboardInterrupt, match="StandaloneAscendAttn"):
        vllm_moe.install_qwen_moe_ascend_attention(
            integ,
            attention_classes=(StandaloneAscendAttn,),
            backend_cls=object,
            linear_classes=(object,),
            gemm=SimpleNamespace(linear=lambda x, w: x),
        )
    assert StandaloneAscendAttn.__init__ is orig_aa_init
    assert vllm_moe._MOE_ASCEND_ATTN_PATCH_MARKER not in vars(StandaloneAscendAttn)
    aa_state["fail_cls"] = None
    restore_aa = vllm_moe.install_qwen_moe_ascend_attention(
        integ,
        attention_classes=(StandaloneAscendAttn,),
        backend_cls=object,
        linear_classes=(object,),
        gemm=SimpleNamespace(linear=lambda x, w: x),
    )
    try:
        assert vllm_moe._MOE_ASCEND_ATTN_PATCH_MARKER in vars(StandaloneAscendAttn)
    finally:
        restore_aa()
    assert StandaloneAscendAttn.__init__ is orig_aa_init


def test_patch_qwen3_strict_model_single_outer_transaction_rolls_back_all_classes(monkeypatch):
    for mutate_before_raise in (False, True):
        state: dict[str, object] = {
            "fail_cls": "StrictAttnAll",
            "fail_attr": vllm_runtime._STRICT_MODEL_PATCH_MARKER,
        }

        class FaultMeta(type):
            def __setattr__(cls, name: str, value: object) -> None:
                if state["fail_cls"] == cls.__name__ and state["fail_attr"] == name:
                    if mutate_before_raise:
                        super().__setattr__(name, value)
                    raise KeyboardInterrupt(f"interrupt on {cls.__name__}.{name}")
                super().__setattr__(name, value)

        class RowParallelAll(metaclass=FaultMeta):
            def forward(self, input_):
                return input_

        class RmsNormAll(metaclass=FaultMeta):
            def __init__(self) -> None:
                pass

            def forward_native(self, x, residual=None):
                return x

            def forward_cuda(self, x, residual=None):
                return x

        class RotaryAll(metaclass=FaultMeta):
            def __init__(self) -> None:
                pass

            def forward_cuda(self, positions, query, key=None):
                return query, key

        class LinearMethodAll(metaclass=FaultMeta):
            def apply(self, layer, x, bias=None):
                return x

        class StrictAttnAll(metaclass=FaultMeta):
            def __init__(self) -> None:
                pass

            def forward(self, positions, hidden_states):
                return hidden_states

        all_classes = (RowParallelAll, RmsNormAll, RotaryAll, LinearMethodAll, StrictAttnAll)
        snapshots = {cls.__name__: dict(vars(cls)) for cls in all_classes}

        monkeypatch.setattr(torch.version, "hip", "6.2.0")
        monkeypatch.setitem(
            sys.modules,
            "rl_engine.backends.rocm.rope.rope",
            SimpleNamespace(RocmDeterministicRoPEOp=lambda: SimpleNamespace()),
        )
        monkeypatch.setitem(
            sys.modules,
            "rl_engine.backends.rocm.gemm.det_gemm",
            SimpleNamespace(
                det_gemm_linear_all_reduce_inference=lambda *a, **kw: None,
                register_det_gemm_all_reduce_staging=lambda *a, **kw: 0,
                row_parallel_reduce_from_slot=lambda *a, **kw: None,
            ),
        )

        # Interrupt on the final attention_cls marker write AFTER RowParallel,
        # RMSNorm, Rotary (both ROCm forward_cuda and __init__), LinearMethod,
        # and Attention.__init__ have already been written!
        with pytest.raises(KeyboardInterrupt, match="StrictAttnAll"):
            vllm_runtime._patch_qwen3_strict_model(
                row_parallel_cls=RowParallelAll,
                rms_norm_cls=RmsNormAll,
                rotary_cls=RotaryAll,
                linear_method_cls=LinearMethodAll,
                attention_cls=StrictAttnAll,
                det_gemm=lambda x, w: x,
            )

        # EVERY SINGLE CLASS must match its exact pre-install vars(cls)!
        for cls in all_classes:
            assert dict(vars(cls)) == snapshots[cls.__name__]

        # Retry without fault: all 5 classes install cleanly and stay idempotent.
        state["fail_cls"] = None
        vllm_runtime._patch_qwen3_strict_model(
            row_parallel_cls=RowParallelAll,
            rms_norm_cls=RmsNormAll,
            rotary_cls=RotaryAll,
            linear_method_cls=LinearMethodAll,
            attention_cls=StrictAttnAll,
            det_gemm=lambda x, w: x,
        )
        assert vllm_runtime._STRICT_ROW_PARALLEL_PATCH_MARKER in vars(RowParallelAll)
        assert vllm_runtime._STRICT_RMS_NORM_INIT_MARKER in vars(RmsNormAll)
        assert vllm_runtime._STRICT_ROCM_ROPE_PATCH_MARKER in vars(RotaryAll)
        assert vllm_runtime._STRICT_ROTARY_INIT_MARKER in vars(RotaryAll)
        assert vllm_runtime._STRICT_MODEL_PATCH_MARKER in vars(StrictAttnAll)

        patched_methods = (
            RowParallelAll.forward,
            RmsNormAll.__init__,
            RmsNormAll.forward_cuda,
            RotaryAll.__init__,
            RotaryAll.forward_cuda,
            LinearMethodAll.apply,
            StrictAttnAll.__init__,
        )
        vllm_runtime._patch_qwen3_strict_model(
            row_parallel_cls=RowParallelAll,
            rms_norm_cls=RmsNormAll,
            rotary_cls=RotaryAll,
            linear_method_cls=LinearMethodAll,
            attention_cls=StrictAttnAll,
            det_gemm=lambda x, w: x,
        )
        assert (
            RowParallelAll.forward,
            RmsNormAll.__init__,
            RmsNormAll.forward_cuda,
            RotaryAll.__init__,
            RotaryAll.forward_cuda,
            LinearMethodAll.apply,
            StrictAttnAll.__init__,
        ) == patched_methods


def test_transfer_to_keeps_local_rollback_active_when_outer_callback_fails():
    from rl_engine.integrations.engines.rollout.vllm.adapter import BestEffortUndoStack

    # (a) Inject RuntimeError and KeyboardInterrupt (both before and after
    #     recording the callback) from outer.callback(...) during
    #     patch_qwen_moe_weight_loading(_install_undo=outer) / _moe_patch_transaction.
    for exc_factory, record_before_raise in (
        (lambda: RuntimeError("outer callback rejected"), False),
        (lambda: KeyboardInterrupt("outer callback interrupted"), False),
        (lambda: KeyboardInterrupt("hostile outer recorded then interrupted"), True),
    ):

        class HandoffQM:
            def process_weights_after_loading(self, layer):
                return layer

        snapshot = dict(vars(HandoffQM))
        recorded_by_hostile: list[object] = []

        class FailingOuter:
            def callback(self, fn, *args, **kwargs):
                if record_before_raise:
                    recorded_by_hostile.append(lambda: fn(*args, **kwargs))
                raise exc_factory()

        outer_fail = FailingOuter()
        tok = vllm_runtime._install_undo.set(outer_fail)
        try:
            with pytest.raises((RuntimeError, KeyboardInterrupt)):
                vllm_moe.patch_qwen_moe_weight_loading(quant_method_classes=(HandoffQM,))
        finally:
            vllm_runtime._install_undo.reset(tok)

        # Wrapper AND marker MUST be completely rolled back (exact pre-install vars)!
        assert dict(vars(HandoffQM)) == snapshot

        # Even if hostile outer recorded transferred.close before raising,
        # running it later is a clean idempotent no-op.
        for cb in recorded_by_hostile:
            assert callable(cb)
            cb()
        assert dict(vars(HandoffQM)) == snapshot

        # Retrying with a working outer stack MUST install cleanly (not skipped!)
        # and uninstall cleanly on close.
        with BestEffortUndoStack(label="working outer") as outer_ok:
            tok2 = vllm_runtime._install_undo.set(outer_ok)
            try:
                installed = vllm_moe.patch_qwen_moe_weight_loading(
                    quant_method_classes=(HandoffQM,)
                )
                assert len(installed) == 1
                assert vllm_moe._MOE_PROCESS_WEIGHTS_PATCH_MARKER in vars(HandoffQM)
            finally:
                vllm_runtime._install_undo.reset(tok2)
        assert dict(vars(HandoffQM)) == snapshot

    # (b) Nested transferred.close() raising multiple errors (including
    #     BaseException) flattens all cleanup errors cleanly without loss or dupes.
    outer = BestEffortUndoStack(label="outer cleanup")
    inner = BestEffortUndoStack(label="inner cleanup")

    def outer_fail_cb() -> None:
        raise KeyError("outer_err")

    def inner_val_cb() -> None:
        raise ValueError("inner_val")

    def inner_ki_cb() -> None:
        raise KeyboardInterrupt("inner_ki")

    outer.callback(outer_fail_cb)
    inner.callback(inner_val_cb)
    inner.callback(inner_ki_cb)
    inner.transfer_to(outer)

    with pytest.raises(KeyboardInterrupt, match="inner_ki") as exc_info:
        outer.close()
    nested_errs = getattr(exc_info.value, "_rlk_cleanup_errors", ())
    assert [type(e) for e in nested_errs] == [ValueError, KeyError]


def test_graph_capture_probe_outside_vllm_forward_context_and_unexpected_error_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False
    )
    monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: False)

    module = _make_fused_moe_module(num_experts=4, top_k=2, hidden_size=8, intermediate_size=4)
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hidden = (torch.randn(3, 8, generator=torch.Generator().manual_seed(77)) * 0.5).to(
        dtype=torch.bfloat16
    )

    proxy_reads = {"count": 0}

    class _NoCtxProxy:
        def __getattr__(self, name: str):
            proxy_reads["count"] += 1
            raise AssertionError(
                "Forward context is not set. Please use `set_forward_context` to set the "
                "forward context."
            )

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=_NoCtxProxy()),
    )

    # (a) With is_forward_context_available() == False, _EXTRA_CTX is not even queried.
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(is_forward_context_available=lambda: False),
    )
    out_a = op(module, hidden)
    assert proxy_reads["count"] == 0
    assert out_a.shape == hidden.shape

    # (b) Without is_forward_context_available, AssertionError("Forward context is not set")
    #     is treated as no active forward context (False) so MoE forward still succeeds.
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace())
    out_b = op(module, hidden)
    assert proxy_reads["count"] >= 1
    assert torch.equal(out_b, out_a)

    # (c) Unexpected RuntimeError or unrelated AssertionError from _EXTRA_CTX still fails closed.
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(is_forward_context_available=lambda: True),
    )

    class _BrokenRuntimeProxy:
        def __getattr__(self, name: str):
            raise RuntimeError("broken forward-context proxy")

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=_BrokenRuntimeProxy()),
    )
    with pytest.raises(RuntimeError, match="enforce_eager=True"):
        op(module, hidden)

    class _UnexpectedAssertProxy:
        def __getattr__(self, name: str):
            raise AssertionError("corrupted capture state")

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=_UnexpectedAssertProxy()),
    )
    with pytest.raises(RuntimeError, match="enforce_eager=True"):
        op(module, hidden)


def test_ffn_dispatcher_record_execution_and_nullable_installer_undo(
    monkeypatch: pytest.MonkeyPatch,
):
    from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
    from rl_engine.integrations.engines.rollout.vllm.moe import _VllmAscendFFNDispatcher

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")

    class _StubOp:
        def __init__(self, backend_id: str) -> None:
            self.backend_id = backend_id
            self.provenance = {"backend_id": backend_id}

        def __call__(self, *args, **kwargs):
            return None

    dense_op = _StubOp("rlkernel.ffn.ascend_dense")
    moe_op = _StubOp("rlkernel.ffn.ascend_moe")
    unrelated_op = _StubOp("rlkernel.ffn.unrelated")
    dispatcher = _VllmAscendFFNDispatcher(dense_operator=dense_op, moe_operator=moe_op)

    integration = VllmIntegration(plan, rl_kernel_operators={"ffn": dispatcher})
    integration.record_execution("ffn", dense_op)
    assert integration._readbacks["ffn"].backend_id == "rlkernel.ffn.ascend_dense"
    integration.record_execution("ffn", moe_op)
    assert integration._readbacks["ffn"].backend_id == "rlkernel.ffn.ascend_moe"
    integration.record_execution("ffn", dispatcher)
    with pytest.raises(RuntimeError, match="did not use the installed RL-Kernel operator"):
        integration.record_execution("ffn", unrelated_op)

    # (b) install_vllm_integration with a mocked installer returning None installs & uninstalls
    #     cleanly without TypeError or leaked class patches.
    clear_active_integration("vllm")

    class _DummyMoEBlock:
        def __init__(self) -> None:
            pass

        def forward(self, hidden_states):
            return hidden_states

    block_snap = dict(vars(_DummyMoEBlock))
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_block_classes", lambda: (_DummyMoEBlock,))
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_attention_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_model_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_causal_lm_classes", lambda: ())
    monkeypatch.setattr(vllm_moe, "discover_qwen_moe_quant_method_classes", lambda: ())
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_attention.install_ascend_attention",
        lambda _integration: None,
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_qk.install_ascend_qk",
        lambda _integration: None,
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_block_norm.install_ascend_block_norm",
        lambda _integration: None,
    )
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda _integration: None)

    plan_attn_ffn = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    installed = vllm_runtime.install_vllm_integration(plan_attn_ffn)
    try:
        assert vllm_moe._MOE_PATCH_MARKER in vars(_DummyMoEBlock)
    finally:
        installed.uninstall()
    assert dict(vars(_DummyMoEBlock)) == block_snap


def test_vllm_ascend_019_routed_experts_discovery_and_megamoe_weight_list_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    from rl_engine.integrations.engines.rollout.vllm.adapter import BestEffortUndoStack

    class AscendUnquantizedFusedMoEMethod:
        def process_weights_after_loading(self, layer):
            layer.w13_weight_list = [w.clone() for w in layer.w13_weight.data.unbind(dim=0)]
            layer.w2_weight_list = [w.clone() for w in layer.w2_weight.data.unbind(dim=0)]
            del layer.w13_weight
            del layer.w2_weight

    fake_routed_mod = SimpleNamespace(
        AscendUnquantizedFusedMoEMethod=AscendUnquantizedFusedMoEMethod
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.routed_experts", fake_routed_mod)

    discovered = vllm_moe.discover_qwen_moe_quant_method_classes()
    assert AscendUnquantizedFusedMoEMethod in discovered

    with BestEffortUndoStack(label="megamoe loader test") as undo:
        tok = vllm_runtime._install_undo.set(undo)
        try:
            patched = vllm_moe.patch_qwen_moe_weight_loading(
                quant_method_classes=(AscendUnquantizedFusedMoEMethod,)
            )
            assert len(patched) == 1

            layer = SimpleNamespace(
                w13_weight=torch.nn.Parameter(torch.randn(4, 8, 6, dtype=torch.bfloat16)),
                w2_weight=torch.nn.Parameter(torch.randn(4, 6, 4, dtype=torch.bfloat16)),
            )
            method = AscendUnquantizedFusedMoEMethod()
            with pytest.raises(RuntimeError, match="w13_weight_list/w2_weight_list"):
                method.process_weights_after_loading(layer)

            # Weight extraction on an already-unbound megamoe block also fails closed clearly.
            moe_block = SimpleNamespace(
                gate=SimpleNamespace(weight=torch.randn(4, 6, dtype=torch.bfloat16)),
                experts=layer,
                top_k=2,
                renormalize=True,
            )
            with pytest.raises(RuntimeError, match="enable_fused_mc2=False"):
                vllm_moe.extract_qwen3_moe_weights(moe_block)
        finally:
            vllm_runtime._install_undo.reset(tok)


def test_round9_nits_hostile_getattr_cleanup_and_ffn_dispatcher_tx_rollback():
    from rl_engine.integrations.engines.rollout.vllm.adapter import (
        BestEffortUndoStack,
        VllmIntegration,
        run_best_effort_cleanup,
    )
    from rl_engine.runtime.plan import IntegrationPlan

    # (a) Hostile cleanup exception whose __getattr__ raises SystemExit cannot
    #     abort remaining cleanup callbacks or mask the original BaseException.
    class HostileGetAttrError(Exception):
        def __getattr__(self, name: str):
            raise SystemExit(88)

    ran: list[str] = []
    orig_ki = KeyboardInterrupt("keep me intact")
    with pytest.raises(KeyboardInterrupt) as exc_info:
        with BestEffortUndoStack(label="hostile getattr") as undo:
            undo.callback(lambda: ran.append("later_cleanup_still_ran"))

            def raise_hostile_attr() -> None:
                raise HostileGetAttrError("bad attr")

            undo.callback(raise_hostile_attr)
            raise orig_ki
    assert exc_info.value is orig_ki
    assert ran == ["later_cleanup_still_ran"]
    assert [type(e) for e in getattr(orig_ki, "_rlk_cleanup_errors", ())] == [HostileGetAttrError]

    ran_normal: list[str] = []
    with pytest.raises(HostileGetAttrError):
        run_best_effort_cleanup(
            (
                lambda: ran_normal.append("second"),
                lambda: (_ for _ in ()).throw(HostileGetAttrError("solo")),
            ),
            label="normal hostile getattr",
        )
    assert ran_normal == ["second"]

    # (b) patch_qwen_moe_ffn rolls back integration._rl_kernel_operators["ffn"]
    #     when outer handoff registration fails (both with and without prior dense_op).
    class _RollbackMoEBlock:
        def __init__(self) -> None:
            pass

        def forward(self, hidden_states):
            return hidden_states

    class _FailingOuter:
        def callback(self, fn, *args, **kwargs):
            raise RuntimeError("outer handoff rejected")

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    orig_dense = lambda mod, x: x  # noqa: E731
    for initial_ops, expected_after in (({"ffn": orig_dense}, orig_dense), ({}, None)):
        integration = VllmIntegration(plan, rl_kernel_operators=initial_ops)
        snap = dict(vars(_RollbackMoEBlock))
        tok = vllm_runtime._install_undo.set(_FailingOuter())
        try:
            with pytest.raises(RuntimeError, match="outer handoff rejected"):
                vllm_moe.patch_qwen_moe_ffn(integration, moe_classes=(_RollbackMoEBlock,))
        finally:
            vllm_runtime._install_undo.reset(tok)
        assert dict(vars(_RollbackMoEBlock)) == snap
        if expected_after is None:
            assert "ffn" not in integration._rl_kernel_operators
        else:
            assert integration._rl_kernel_operators.get("ffn") is expected_after


def test_discover_respects_stubbed_parent_package_and_idempotent_moe_install(
    monkeypatch: pytest.MonkeyPatch,
):
    from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration

    # (a) When a test replaces vllm.model_executor.models with a non-package stub
    #     (no __path__), stale cached submodules in sys.modules are ignored.
    class _StaleQwen3MoeAttn:
        pass

    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.qwen3_moe",
        SimpleNamespace(Qwen3MoeAttention=_StaleQwen3MoeAttn),
    )
    assert _StaleQwen3MoeAttn not in vllm_moe.discover_qwen_moe_attention_classes()

    # (b) Calling install_qwen_moe_ascend_attention / qk / block_norm twice without
    #     uninstalling (as Dense Task 36 route tests do) is idempotent and cleanly
    #     restored when the first restorer runs.
    class _IdemAttn:
        def __init__(self) -> None:
            pass

    class _IdemModel:
        def __init__(self) -> None:
            self.layers = []

    attn_snap = dict(vars(_IdemAttn))
    model_snap = dict(vars(_IdemModel))
    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    integ1 = VllmIntegration(plan, rl_kernel_operators={"attention": lambda *a, **k: None})
    integ2 = VllmIntegration(plan, rl_kernel_operators={"attention": lambda *a, **k: None})

    r_attn1 = vllm_moe.install_qwen_moe_ascend_attention(
        integ1,
        attention_classes=(_IdemAttn,),
        backend_cls=object,
        linear_classes=(object,),
        gemm=object(),
    )
    r_attn2 = vllm_moe.install_qwen_moe_ascend_attention(
        integ2,
        attention_classes=(_IdemAttn,),
        backend_cls=object,
        linear_classes=(object,),
        gemm=object(),
    )
    r_qk1 = vllm_moe.install_qwen_moe_ascend_qk(
        integ1, attention_classes=(_IdemAttn,), bind_fn=lambda _: None
    )
    r_qk2 = vllm_moe.install_qwen_moe_ascend_qk(
        integ2, attention_classes=(_IdemAttn,), bind_fn=lambda _: None
    )
    r_bn1 = vllm_moe.install_qwen_moe_ascend_block_norm(
        integ1, model_classes=(_IdemModel,), bind_fn=lambda _: None
    )
    r_bn2 = vllm_moe.install_qwen_moe_ascend_block_norm(
        integ2, model_classes=(_IdemModel,), bind_fn=lambda _: None
    )
    assert "_IdemAttn.attn.impl.forward_impl" in integ2.readback()["installed_hooks"]["attention"]
    assert "_IdemAttn.q_norm,k_norm,rotary_emb" in integ2.readback()["installed_hooks"]["attention"]
    assert "_IdemModel.ascend_block_norm" in integ2.readback()["installed_hooks"]["attention"]
    r_bn2()
    r_bn1()
    r_qk2()
    r_qk1()
    r_attn2()
    r_attn1()
    assert dict(vars(_IdemAttn)) == attn_snap
    assert dict(vars(_IdemModel)) == model_snap


def test_graph_capture_assertion_matching_is_exact_and_fails_closed_on_lookalikes(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False
    )
    monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: False)

    module = _make_fused_moe_module(num_experts=4, top_k=2, hidden_size=8, intermediate_size=4)
    op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    hidden = (torch.randn(2, 8, generator=torch.Generator().manual_seed(91)) * 0.5).to(
        dtype=torch.bfloat16
    )

    def _make_assert_proxy(message: str):
        class _AssertProxy:
            def __getattr__(self, name: str):
                raise AssertionError(message)

        return _AssertProxy()

    # (a) Exact known unset-forward-context messages return False when
    #     is_forward_context_available is absent.
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace())
    for exact_msg in (
        "Forward context is not set",
        "Forward context is not set.",
        "Forward context is not set. Please use `set_forward_context` to set the forward context.",
        "Forward context is not set. Please use set_forward_context to set the forward context.",
    ):
        monkeypatch.setitem(
            sys.modules,
            "vllm_ascend.ascend_forward_context",
            SimpleNamespace(_EXTRA_CTX=_make_assert_proxy(exact_msg)),
        )
        assert vllm_moe._is_graph_capturing(device_type="npu") is False
        assert op(module, hidden).shape == hidden.shape

    # (b) When is_forward_context_available() == True, even the exact unset
    #     message indicates a contradictory/corrupted state and MUST fail closed.
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(is_forward_context_available=lambda: True),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=_make_assert_proxy("Forward context is not set")),
    )
    with pytest.raises(RuntimeError, match="enforce_eager=True"):
        op(module, hidden)

    # (c) Lookalike AssertionError("Forward context is not setup correctly")
    #     MUST fail closed BOTH when is_forward_context_available returns True
    #     AND when is_forward_context_available is missing.
    lookalike = "Forward context is not setup correctly"
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_forward_context",
        SimpleNamespace(_EXTRA_CTX=_make_assert_proxy(lookalike)),
    )
    for fwd_ctx_mod in (
        SimpleNamespace(is_forward_context_available=lambda: True),
        SimpleNamespace(),
    ):
        monkeypatch.setitem(sys.modules, "vllm.forward_context", fwd_ctx_mod)
        with pytest.raises(RuntimeError, match="enforce_eager=True"):
            vllm_moe._is_graph_capturing(device_type="npu")
        with pytest.raises(RuntimeError, match="enforce_eager=True"):
            op(module, hidden)


def test_repeated_same_integration_install_records_zero_duplicate_hooks_and_clean_uninstall():
    from rl_engine.integrations.engines.rollout.vllm.adapter import (
        BestEffortUndoStack,
        VllmIntegration,
    )

    class _SameAttn:
        def __init__(self) -> None:
            pass

    class _SameModel:
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x):
            return x

    class _SameMoEBlock:
        def __init__(self) -> None:
            pass

        def forward(self, x):
            return x

    class _SameCausalLM:
        def compute_logits(self, h):
            return h

    snaps = {
        cls: dict(vars(cls))
        for cls in (_SameAttn, _SameModel, _SameMoEBlock, _SameCausalLM)
    }

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    integration = VllmIntegration(
        plan, rl_kernel_operators={"attention": lambda *a, **k: None}
    )
    # Seed a Dense QK hook to ensure comma-containing QK hooks coexist without
    # dropping tokens on first install OR duplicating on second install.
    integration.record_installed_hook("attention", "Qwen3Attention.q_norm,k_norm,rotary_emb")

    record_calls: list[tuple[str, str]] = []
    orig_record = integration.record_installed_hook

    def _spy_record(slot: str, hook_id: str) -> None:
        record_calls.append((slot, hook_id))
        orig_record(slot, hook_id)

    integration.record_installed_hook = _spy_record  # type: ignore[method-assign]

    with BestEffortUndoStack(label="same-integration uninstall") as undo:
        tok = vllm_runtime._install_undo.set(undo)
        try:
            undo.callback(
                vllm_moe.install_qwen_moe_ascend_attention(
                    integration,
                    attention_classes=(_SameAttn,),
                    backend_cls=object,
                    linear_classes=(object,),
                    gemm=object(),
                )
            )
            undo.callback(
                vllm_moe.install_qwen_moe_ascend_qk(
                    integration, attention_classes=(_SameAttn,), bind_fn=lambda _: None
                )
            )
            undo.callback(
                vllm_moe.install_qwen_moe_ascend_block_norm(
                    integration, model_classes=(_SameModel,), bind_fn=lambda _: None
                )
            )
            undo.callback(
                vllm_moe.install_qwen_moe_hybrid_gdn_guard(
                    model_classes=(_SameModel,), causal_lm_classes=(_SameCausalLM,)
                )
            )
            vllm_moe.patch_qwen_moe_ffn(integration, moe_classes=(_SameMoEBlock,))
            vllm_moe.patch_qwen_moe_compute_logits(
                integration,
                causal_lm_classes=(_SameCausalLM,),
                get_pp_group_fn=lambda: SimpleNamespace(is_last_rank=True),
                get_tp_group_fn=lambda: SimpleNamespace(world_size=1, device_group="tp0"),
            )
            hooks_after_first = dict(integration.readback()["installed_hooks"])
            dispatcher_after_first = integration._rl_kernel_operators["ffn"]
            moe_op_after_first = dispatcher_after_first._moe_operator
            calls_after_first = len(record_calls)

            # Second consecutive install against the EXACT same integration must
            # be strictly idempotent: zero duplicate hooks, zero redundant
            # record_installed_hook calls, and same dispatcher/MoE operator.
            undo.callback(
                vllm_moe.install_qwen_moe_ascend_attention(
                    integration,
                    attention_classes=(_SameAttn,),
                    backend_cls=object,
                    linear_classes=(object,),
                    gemm=object(),
                )
            )
            undo.callback(
                vllm_moe.install_qwen_moe_ascend_qk(
                    integration, attention_classes=(_SameAttn,), bind_fn=lambda _: None
                )
            )
            undo.callback(
                vllm_moe.install_qwen_moe_ascend_block_norm(
                    integration, model_classes=(_SameModel,), bind_fn=lambda _: None
                )
            )
            undo.callback(
                vllm_moe.install_qwen_moe_hybrid_gdn_guard(
                    model_classes=(_SameModel,), causal_lm_classes=(_SameCausalLM,)
                )
            )
            vllm_moe.patch_qwen_moe_ffn(integration, moe_classes=(_SameMoEBlock,))
            vllm_moe.patch_qwen_moe_compute_logits(
                integration,
                causal_lm_classes=(_SameCausalLM,),
                get_pp_group_fn=lambda: SimpleNamespace(is_last_rank=True),
                get_tp_group_fn=lambda: SimpleNamespace(world_size=1, device_group="tp0"),
            )
            assert integration.readback()["installed_hooks"] == hooks_after_first
            assert len(record_calls) == calls_after_first
            assert integration._rl_kernel_operators["ffn"] is dispatcher_after_first
            assert dispatcher_after_first._moe_operator is moe_op_after_first

            qk_entry = f"{_SameAttn.__module__}.{_SameAttn.__name__}.q_norm,k_norm,rotary_emb"
            dense_qk = "Qwen3Attention.q_norm,k_norm,rotary_emb"
            assert hooks_after_first["attention"].count(qk_entry) == 1
            assert hooks_after_first["attention"].count(dense_qk) == 1
        finally:
            vllm_runtime._install_undo.reset(tok)
        undo.transfer_to_registrar(integration.register_uninstall)

    # Single uninstall() cleanly restores every class and hook/operator.
    integration.uninstall()
    for cls, before in snaps.items():
        assert dict(vars(cls)) == before
    assert integration.readback()["installed_hooks"] == {
        "attention": "Qwen3Attention.q_norm,k_norm,rotary_emb"
    }
    assert "ffn" not in integration._rl_kernel_operators


def test_direct_patch_qwen_moe_ffn_and_siblings_rollback_on_persist_readback_oserror(
    monkeypatch: pytest.MonkeyPatch,
):
    from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration

    assert vllm_runtime._install_undo.get() is None

    def _make_failing_integration(plan: IntegrationPlan, initial_ops: dict):
        integration = VllmIntegration(plan, rl_kernel_operators=initial_ops)
        fail_flag = {"fail": True}

        def _persist() -> None:
            if fail_flag["fail"]:
                raise OSError("simulated readback disk full")

        integration._persist_readback = _persist  # type: ignore[method-assign]
        return integration, fail_flag

    # (a) Direct patch_qwen_moe_ffn without outer undo stack rolls back
    #     dispatcher, _rl_kernel_operators["ffn"], hooks, and class patches
    #     when _persist_readback raises OSError, and retry succeeds cleanly.
    class _DirectFfnBlock:
        def __init__(self) -> None:
            pass

        def forward(self, x):
            return x

    ffn_snap = dict(vars(_DirectFfnBlock))
    orig_dense = lambda mod, x: x  # noqa: E731
    plan_ffn = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    integ_ffn, ffn_fail = _make_failing_integration(plan_ffn, {"ffn": orig_dense})

    with pytest.raises(OSError, match="simulated readback disk full"):
        vllm_moe.patch_qwen_moe_ffn(integ_ffn, moe_classes=(_DirectFfnBlock,))
    assert dict(vars(_DirectFfnBlock)) == ffn_snap
    assert integ_ffn._rl_kernel_operators.get("ffn") is orig_dense
    assert "ffn" not in integ_ffn.readback()["installed_hooks"]

    # Retry succeeds once _persist_readback stops failing.
    ffn_fail["fail"] = False
    installed_ffn = vllm_moe.patch_qwen_moe_ffn(integ_ffn, moe_classes=(_DirectFfnBlock,))
    assert len(installed_ffn) == 1
    assert isinstance(integ_ffn._rl_kernel_operators["ffn"], vllm_moe._VllmAscendFFNDispatcher)
    assert "ffn" in integ_ffn.readback()["installed_hooks"]

    # (b) Direct patch_qwen_moe_compute_logits rolls back class & hook on OSError.
    class _DirectCausalLM:
        def compute_logits(self, h):
            return h

    lm_snap = dict(vars(_DirectCausalLM))
    plan_logp = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/R")
    integ_logp, logp_fail = _make_failing_integration(plan_logp, {})
    pp_fn = lambda: SimpleNamespace(is_last_rank=True)  # noqa: E731
    tp_fn = lambda: SimpleNamespace(world_size=1, device_group="tp0")  # noqa: E731

    with pytest.raises(OSError, match="simulated readback disk full"):
        vllm_moe.patch_qwen_moe_compute_logits(
            integ_logp,
            causal_lm_classes=(_DirectCausalLM,),
            get_pp_group_fn=pp_fn,
            get_tp_group_fn=tp_fn,
        )
    assert dict(vars(_DirectCausalLM)) == lm_snap
    assert "logp" not in integ_logp.readback()["installed_hooks"]

    logp_fail["fail"] = False
    installed_logp = vllm_moe.patch_qwen_moe_compute_logits(
        integ_logp,
        causal_lm_classes=(_DirectCausalLM,),
        get_pp_group_fn=pp_fn,
        get_tp_group_fn=tp_fn,
    )
    assert len(installed_logp) == 1
    assert "logp" in integ_logp.readback()["installed_hooks"]

    # (c) Direct install_qwen_moe_ascend_attention / qk / block_norm roll back
    #     operator, hooks, and class patches on _persist_readback OSError.
    class _DirectAttn:
        def __init__(self) -> None:
            pass

    class _DirectModel:
        def __init__(self) -> None:
            self.layers = []

        def forward(self, x):
            return x

    attn_snap = dict(vars(_DirectAttn))
    model_snap = dict(vars(_DirectModel))
    monkeypatch.setattr(
        "rl_engine.backends.ascend.attention.deterministic_attn.DeterministicAttentionAscendOp",
        object,
    )
    plan_attn = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
    integ_attn, attn_fail = _make_failing_integration(plan_attn, {})

    with pytest.raises(OSError, match="simulated readback disk full"):
        vllm_moe.install_qwen_moe_ascend_attention(
            integ_attn,
            attention_classes=(_DirectAttn,),
            backend_cls=object,
            linear_classes=(object,),
            gemm=object(),
        )
    assert dict(vars(_DirectAttn)) == attn_snap
    assert "attention" not in integ_attn._rl_kernel_operators
    assert "attention" not in integ_attn.readback()["installed_hooks"]

    with pytest.raises(OSError, match="simulated readback disk full"):
        vllm_moe.install_qwen_moe_ascend_qk(
            integ_attn, attention_classes=(_DirectAttn,), bind_fn=lambda _: None
        )
    assert dict(vars(_DirectAttn)) == attn_snap
    assert "attention" not in integ_attn.readback()["installed_hooks"]

    with pytest.raises(OSError, match="simulated readback disk full"):
        vllm_moe.install_qwen_moe_ascend_block_norm(
            integ_attn, model_classes=(_DirectModel,), bind_fn=lambda _: None
        )
    assert dict(vars(_DirectModel)) == model_snap
    assert "attention" not in integ_attn.readback()["installed_hooks"]

    attn_fail["fail"] = False
    r_a = vllm_moe.install_qwen_moe_ascend_attention(
        integ_attn,
        attention_classes=(_DirectAttn,),
        backend_cls=object,
        linear_classes=(object,),
        gemm=object(),
    )
    r_q = vllm_moe.install_qwen_moe_ascend_qk(
        integ_attn, attention_classes=(_DirectAttn,), bind_fn=lambda _: None
    )
    r_b = vllm_moe.install_qwen_moe_ascend_block_norm(
        integ_attn, model_classes=(_DirectModel,), bind_fn=lambda _: None
    )
    try:
        assert "attention" in integ_attn._rl_kernel_operators
        assert "attention" in integ_attn.readback()["installed_hooks"]
    finally:
        r_b()
        r_q()
        r_a()
    assert dict(vars(_DirectAttn)) == attn_snap
    assert dict(vars(_DirectModel)) == model_snap
    assert "attention" not in integ_attn._rl_kernel_operators
    assert "attention" not in integ_attn.readback()["installed_hooks"]
