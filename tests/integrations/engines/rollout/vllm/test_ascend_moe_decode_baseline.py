# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rl_engine.integrations.engines.rollout.vllm import moe as vllm_moe
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.engines.rollout.vllm.moe import (
    STRICT_PROJECTION_MARKER,
    VllmAscendMoEOperator,
    patch_qwen_moe_ffn,
)
from rl_engine.integrations.engines.rollout.vllm.moe_decode_baseline import (
    BASELINE_SCHEMA_VERSION,
    DecodeStepOutput,
    OrdinaryMoEDecodeConfig,
    PagedKVStepState,
    ProjectionExecutionCounter,
    VllmAscendDecodeBaselineWorkerExtension,
    build_vllm_ordinary_decode_step_fn,
    compare_decode_reports_bitwise,
    gather_paged_kv_exact,
    run_ordinary_moe_decode_baseline,
    run_vllm_ordinary_moe_decode_baseline,
    validate_paged_kv_step,
    verify_decode_against_dense_reference,
)
from rl_engine.runtime.plan import IntegrationPlan


class _FakeDetGemm:
    def linear(self, activations: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = activations.float() @ weight.float().t()
        return out.to(dtype=activations.dtype)


class _FakeSwiGLU:
    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        out = F.silu(gate.float()) * up.float()
        return out.to(dtype=gate.dtype)


def test_config_rejects_speculation_pd_and_multi_tp_ep():
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=4)
    assert cfg.to_dict()["speculative_decoding"] is False
    assert cfg.to_dict()["pd_disaggregation"] is False

    with pytest.raises(ValueError, match="speculative_decoding=False"):
        OrdinaryMoEDecodeConfig(
            model_id="Qwen3.6-35B-A3B", max_new_tokens=4, speculative_decoding=True
        )
    with pytest.raises(ValueError, match="pd_disaggregation=False"):
        OrdinaryMoEDecodeConfig(
            model_id="Qwen3.6-35B-A3B", max_new_tokens=4, pd_disaggregation=True
        )
    with pytest.raises(RuntimeError, match="TP=1 and EP=1"):
        OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=4, tp_world_size=2)
    with pytest.raises(RuntimeError, match="TP=1 and EP=1"):
        OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=4, ep_world_size=4)
    with pytest.raises(ValueError, match="unsupported graph_mode"):
        OrdinaryMoEDecodeConfig(
            model_id="Qwen3.6-35B-A3B", max_new_tokens=4, graph_mode="cudagraph_magic"
        )


def test_validate_paged_kv_step_catches_position_drift_and_slot_collision():
    block_tables = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    prefill = PagedKVStepState(
        phase="prefill",
        block_tables=block_tables,
        actual_seq_lens=(3, 2),
        query_lens=(3, 2),
        cache_positions=(2, 1),
        block_size=2,
        num_blocks=4,
    )
    validate_paged_kv_step(prefill, expected_prev_seq_lens=(0, 0))

    # Valid ordinary decode step (+1 token per request).
    decode_ok = PagedKVStepState(
        phase="decode",
        block_tables=block_tables,
        actual_seq_lens=(4, 3),
        query_lens=(1, 1),
        cache_positions=(3, 2),
        block_size=2,
        num_blocks=4,
    )
    validate_paged_kv_step(decode_ok, expected_prev_seq_lens=(3, 2))

    # Cache position drift must fail.
    decode_bad_pos = PagedKVStepState(
        phase="decode",
        block_tables=block_tables,
        actual_seq_lens=(4, 3),
        query_lens=(1, 1),
        cache_positions=(4, 2),
        block_size=2,
        num_blocks=4,
    )
    with pytest.raises(ValueError, match="cache_position=4 != expected prev_seq_len=3"):
        validate_paged_kv_step(decode_bad_pos, expected_prev_seq_lens=(3, 2))

    # Ordinary decode rejects multi-token speculative draft steps (query_len > 1).
    decode_multi_q = PagedKVStepState(
        phase="decode",
        block_tables=block_tables,
        actual_seq_lens=(5, 3),
        query_lens=(2, 1),
        cache_positions=(3, 2),
        block_size=2,
        num_blocks=4,
    )
    with pytest.raises(ValueError, match="ordinary decode requires query_len=1"):
        validate_paged_kv_step(decode_multi_q, expected_prev_seq_lens=(3, 2))

    # Physical KV slot collision between two requests must fail.
    colliding_tables = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    decode_collide = PagedKVStepState(
        phase="decode",
        block_tables=colliding_tables,
        actual_seq_lens=(3, 3),
        query_lens=(1, 1),
        cache_positions=(2, 2),
        block_size=2,
        num_blocks=4,
    )
    with pytest.raises(RuntimeError, match="paged KV slot collision"):
        validate_paged_kv_step(decode_collide, expected_prev_seq_lens=(2, 2))


def test_gather_paged_kv_exact_ignores_dirty_padded_slots():
    # block_size=4, 2 pages = 8 slots; actual_seq_len=5.
    # Fill unused slots [5, 6, 7] with NaN to ensure exact gather never reads them.
    hkv, head_dim = 2, 4
    k_ref = torch.arange(5 * hkv * head_dim, dtype=torch.float32).reshape(5, hkv, head_dim)
    v_ref = (k_ref + 100.0).clone()

    # Token-major layout: [num_blocks, block_size, Hkv, D]
    k_cache_tm = torch.full((4, 4, hkv, head_dim), float("nan"), dtype=torch.float32)
    v_cache_tm = torch.full((4, 4, hkv, head_dim), float("nan"), dtype=torch.float32)
    # Place page 0 at physical block 3, page 1 at physical block 1.
    k_cache_tm[3, 0:4] = k_ref[0:4]
    v_cache_tm[3, 0:4] = v_ref[0:4]
    k_cache_tm[1, 0:1] = k_ref[4:5]
    v_cache_tm[1, 0:1] = v_ref[4:5]

    block_row = torch.tensor([3, 1, 0], dtype=torch.int32)
    k_out, v_out = gather_paged_kv_exact(
        k_cache_tm, v_cache_tm, block_row, actual_seq_len=5, use_bnsd=False
    )
    assert torch.isfinite(k_out).all()
    assert torch.isfinite(v_out).all()
    assert torch.equal(k_out, k_ref.permute(1, 0, 2))
    assert torch.equal(v_out, v_ref.permute(1, 0, 2))

    # BNSD layout: [num_blocks, Hkv, block_size, D]
    k_cache_bnsd = k_cache_tm.permute(0, 2, 1, 3).contiguous()
    v_cache_bnsd = v_cache_tm.permute(0, 2, 1, 3).contiguous()
    k_out_b, v_out_b = gather_paged_kv_exact(
        k_cache_bnsd, v_cache_bnsd, block_row, actual_seq_len=5, use_bnsd=True
    )
    assert torch.equal(k_out_b, k_out)
    assert torch.equal(v_out_b, v_out)


def test_projection_execution_counter_requires_real_qkv_o_and_lm_head_calls():
    counter = ProjectionExecutionCounter()
    qkv = SimpleNamespace()
    o_proj = SimpleNamespace()
    lm_head = SimpleNamespace()
    setattr(qkv, STRICT_PROJECTION_MARKER, "qkv")
    setattr(o_proj, STRICT_PROJECTION_MARKER, "o_proj")
    setattr(lm_head, STRICT_PROJECTION_MARKER, "lm_head")

    with pytest.raises(RuntimeError, match="qkv, o_proj, lm_head"):
        counter.assert_executed()

    counter.record_layer(qkv)
    with pytest.raises(RuntimeError, match="o_proj, lm_head"):
        counter.assert_executed()

    counter.record_layer(o_proj)
    counter.record_layer(lm_head)
    assert counter.assert_executed() == {"qkv": 1, "o_proj": 1, "lm_head": 1}


def test_end_to_end_tiny_moe_prefill_and_ordinary_decode_matches_dense_recompute(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    gen = torch.Generator().manual_seed(123)
    vocab_size, hidden_size, hkv, head_dim = 16, 8, 2, 4
    num_experts, top_k, inter_size, block_size = 4, 2, 6, 2

    def rand(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * 0.25).to(dtype=torch.bfloat16)

    embed_w = rand(vocab_size, hidden_size)
    qkv_w = rand(3 * hidden_size, hidden_size)
    o_w = rand(hidden_size, hidden_size)
    lm_head_w = rand(vocab_size, hidden_size)
    gemm = _FakeDetGemm()

    class TinyMoeBlock:
        def __init__(self) -> None:
            self.top_k = top_k
            self.renormalize = True
            self.scoring_func = "softmax"
            self.gate = SimpleNamespace(weight=rand(num_experts, hidden_size))
            self.experts = SimpleNamespace(
                w13_weight=rand(num_experts, 2 * inter_size, hidden_size),
                w2_weight=rand(num_experts, hidden_size, inter_size),
            )
            self.shared_expert = SimpleNamespace(
                gate_up_proj=SimpleNamespace(weight=rand(2 * inter_size, hidden_size)),
                down_proj=SimpleNamespace(weight=rand(hidden_size, inter_size)),
            )
            self.shared_expert_gate = SimpleNamespace(weight=rand(1, hidden_size))

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("native MoE forward must not run in R route")

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    moe_op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    patch_qwen_moe_ffn(integration, moe_classes=(TinyMoeBlock,), moe_operator=moe_op)

    class _CausalAttnOp:
        backend_id = "rlkernel.ascend.deterministic_attention"
        provenance = {"runtime_platform": "npu", "fallback": False}

        def __call__(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            # q: [1, H, Sq, D], k/v: [1, H, Sk, D]
            sq, sk = q.size(2), k.size(2)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (head_dim**-0.5)
            # Right-aligned causal mask (offset = sk - sq) matching Ascend attention.
            q_pos = torch.arange(sk - sq, sk).unsqueeze(1)
            k_pos = torch.arange(sk).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            return torch.matmul(probs, v.float()).to(dtype=q.dtype)

    class _FusedLogpOp:
        backend_id = "rlkernel.ascend.fused_logp"
        provenance = {"runtime_platform": "npu", "fallback": False}

        def __call__(self, logits: torch.Tensor, token_id: int) -> float:
            log_probs = F.log_softmax(logits.float(), dim=-1)
            return float(log_probs[token_id].item())

    attn_op = _CausalAttnOp()
    logp_op = _FusedLogpOp()
    integration.install_operator("attention", attn_op)
    integration.install_operator("logp", logp_op)
    integration.record_installed_hook("logp", "tiny.Qwen3MoeForCausalLM.compute_logits")

    qkv_mod = SimpleNamespace(weight=qkv_w)
    o_mod = SimpleNamespace(weight=o_w)
    lm_head_mod = SimpleNamespace(weight=lm_head_w)
    setattr(qkv_mod, STRICT_PROJECTION_MARKER, "qkv")
    setattr(o_mod, STRICT_PROJECTION_MARKER, "o_proj")
    setattr(lm_head_mod, STRICT_PROJECTION_MARKER, "lm_head")
    moe_block = TinyMoeBlock()
    fake_model = SimpleNamespace(modules=lambda: [qkv_mod, o_mod, lm_head_mod, moe_block])

    prompt = (1, 4, 7)
    max_new_tokens = 4
    config = OrdinaryMoEDecodeConfig(
        model_id="Qwen3.6-35B-A3B-reduced",
        max_new_tokens=max_new_tokens,
        block_size=block_size,
        temperature=0.0,
        graph_mode="eager",
    )

    def run_once():
        # Allocate 8 physical blocks of size 2; poison unused slots with NaN.
        num_blocks = 8
        k_cache = torch.full(
            (num_blocks, block_size, hkv, head_dim), float("nan"), dtype=torch.bfloat16
        )
        v_cache = torch.full(
            (num_blocks, block_size, hkv, head_dim), float("nan"), dtype=torch.bfloat16
        )
        block_tables = torch.tensor([[5, 2, 7, 1]], dtype=torch.int32)
        seq_len_state = [0]
        counter = ProjectionExecutionCounter()

        def step_fn(phase: str, step_idx: int, step_inputs):
            del step_idx
            toks = torch.tensor(step_inputs[0], dtype=torch.long)
            h = embed_w.index_select(0, toks)  # [Sq, H]
            sq = int(h.size(0))

            qkv = gemm.linear(h, qkv_mod.weight)
            counter.record_layer(qkv_mod)
            q, k, v = qkv.chunk(3, dim=-1)
            q_h = q.view(sq, hkv, head_dim)
            k_h = k.view(sq, hkv, head_dim)
            v_h = v.view(sq, hkv, head_dim)

            start_pos = seq_len_state[0]
            for offset in range(sq):
                pos = start_pos + offset
                page_id = int(block_tables[0, pos // block_size].item())
                k_cache[page_id, pos % block_size] = k_h[offset]
                v_cache[page_id, pos % block_size] = v_h[offset]
            new_len = start_pos + sq
            seq_len_state[0] = new_len

            k_dense, v_dense = gather_paged_kv_exact(
                k_cache, v_cache, block_tables[0], actual_seq_len=new_len, use_bnsd=False
            )
            q_4d = q_h.permute(1, 0, 2).unsqueeze(0)
            attn_out = integration.execute(
                "attention",
                lambda *_a: None,
                q_4d,
                k_dense.unsqueeze(0),
                v_dense.unsqueeze(0),
            )
            attn_flat = attn_out.squeeze(0).permute(1, 0, 2).reshape(sq, hidden_size)
            o_out = gemm.linear(attn_flat, o_mod.weight)
            counter.record_layer(o_mod)
            resid = (h.float() + o_out.float()).to(dtype=torch.bfloat16)
            moe_out = moe_block.forward(resid)
            final_h = (resid.float() + moe_out.float()).to(dtype=torch.bfloat16)

            last_logits = gemm.linear(final_h[-1:], lm_head_mod.weight)[0]
            counter.record_layer(lm_head_mod)
            next_tok = int(torch.argmax(last_logits.float()).item())
            lp = integration.execute("logp", lambda *_a: 0.0, last_logits, next_tok)

            kv_state = PagedKVStepState(
                phase=phase,
                block_tables=block_tables,
                actual_seq_lens=(new_len,),
                query_lens=(sq,),
                cache_positions=(new_len - 1,),
                block_size=block_size,
                num_blocks=num_blocks,
            )
            return DecodeStepOutput(token_ids=(next_tok,), target_logprobs=(lp,), kv_state=kv_state)

        return run_ordinary_moe_decode_baseline(
            config,
            [prompt],
            step_fn,
            integration=integration,
            model=fake_model,
            projection_counter=counter,
        )

    report_1 = run_once()
    report_2 = run_once()

    assert report_1.schema_version == BASELINE_SCHEMA_VERSION
    assert len(report_1.generated_token_ids[0]) == max_new_tokens
    assert [s.cache_positions[0] for s in report_1.steps] == [2, 3, 4, 5]
    assert report_1.projection_counts == {"qkv": 4, "o_proj": 4, "lm_head": 4}
    assert report_1.performance.prefill_tokens == 3
    assert report_1.performance.decode_tokens == 3
    assert report_1.performance.device_verified is False

    # Repeat run must be bitwise identical across all steps.
    cmp_repeat = compare_decode_reports_bitwise(report_1, report_2)
    assert cmp_repeat["passed"] is True

    # Full-sequence dense recompute over prompt + generated[:-1] must match
    # every paged prefill/decode step logprob bit-for-bit.
    full_seq = list(prompt) + list(report_1.generated_token_ids[0][:-1])
    full_h = embed_w.index_select(0, torch.tensor(full_seq, dtype=torch.long))
    full_qkv = gemm.linear(full_h, qkv_mod.weight)
    fq, fk, fv = full_qkv.chunk(3, dim=-1)
    s_total = len(full_seq)
    f_attn = attn_op(
        fq.view(s_total, hkv, head_dim).permute(1, 0, 2).unsqueeze(0),
        fk.view(s_total, hkv, head_dim).permute(1, 0, 2).unsqueeze(0),
        fv.view(s_total, hkv, head_dim).permute(1, 0, 2).unsqueeze(0),
    )
    f_o = gemm.linear(
        f_attn.squeeze(0).permute(1, 0, 2).reshape(s_total, hidden_size), o_mod.weight
    )
    f_resid = (full_h.float() + f_o.float()).to(dtype=torch.bfloat16)
    f_moe = moe_op(moe_block, f_resid)
    f_final = (f_resid.float() + f_moe.float()).to(dtype=torch.bfloat16)
    f_logits = gemm.linear(f_final, lm_head_mod.weight)

    dense_logprobs = []
    for step_idx, gen_tok in enumerate(report_1.generated_token_ids[0]):
        pos = len(prompt) - 1 + step_idx
        dense_logprobs.append(logp_op(f_logits[pos], gen_tok))

    dense_cmp = verify_decode_against_dense_reference(report_1, [dense_logprobs], atol=0.0)
    assert dense_cmp["passed"] is True
    assert dense_cmp["max_abs_error"] == 0.0
    assert isinstance(report_1.to_dict(), dict)


def test_compare_decode_reports_bitwise_localizes_signed_zero_and_token_mismatch():
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=1)
    block_tables = torch.tensor([[0]], dtype=torch.int32)
    kv = PagedKVStepState(
        phase="prefill",
        block_tables=block_tables,
        actual_seq_lens=(2,),
        query_lens=(2,),
        cache_positions=(1,),
        block_size=16,
        num_blocks=2,
    )
    rep_pos_zero = run_ordinary_moe_decode_baseline(
        cfg, [(1, 2)], lambda *_: DecodeStepOutput((5,), (0.0,), kv)
    )
    rep_neg_zero = run_ordinary_moe_decode_baseline(
        cfg, [(1, 2)], lambda *_: DecodeStepOutput((5,), (-0.0,), kv)
    )
    diff = compare_decode_reports_bitwise(rep_pos_zero, rep_neg_zero)
    assert diff["passed"] is False
    assert diff["first_mismatch"]["field"] == "target_logprob_fp32_bits"

    rep_diff_tok = run_ordinary_moe_decode_baseline(
        cfg, [(1, 2)], lambda *_: DecodeStepOutput((6,), (0.0,), kv)
    )
    diff_tok = compare_decode_reports_bitwise(rep_pos_zero, rep_diff_tok)
    assert diff_tok["passed"] is False
    assert diff_tok["first_mismatch"]["field"] == "token_id"


def test_runner_rejects_non_finite_logprob():
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=1)
    kv = PagedKVStepState(
        phase="prefill",
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        actual_seq_lens=(2,),
        query_lens=(2,),
        cache_positions=(1,),
        block_size=16,
        num_blocks=2,
    )
    with pytest.raises(RuntimeError, match="non-finite target logprob"):
        run_ordinary_moe_decode_baseline(
            cfg, [(1, 2)], lambda *_: DecodeStepOutput((5,), (math.nan,), kv)
        )


def test_validate_paged_kv_step_catches_history_overwrite_and_allows_shared_prefix():
    # Regression: block_size=2, first 2 tokens live on page 0. Decoding token 3
    # with erroneous block table [0, 0] would overwrite historical slot 0.
    overwrite_state = PagedKVStepState(
        phase="decode",
        block_tables=torch.tensor([[0, 0]], dtype=torch.int32),
        actual_seq_lens=(3,),
        query_lens=(1,),
        cache_positions=(2,),
        block_size=2,
        num_blocks=4,
    )
    with pytest.raises(RuntimeError, match="overwrites live history slot 0"):
        validate_paged_kv_step(overwrite_state, expected_prev_seq_lens=(2,))

    # Read-only shared prefix on page 0 across two requests is valid as long as
    # each request writes its new decode token to a distinct fresh page.
    shared_prefix_ok = PagedKVStepState(
        phase="decode",
        block_tables=torch.tensor([[0, 1], [0, 2]], dtype=torch.int32),
        actual_seq_lens=(3, 3),
        query_lens=(1, 1),
        cache_positions=(2, 2),
        block_size=2,
        num_blocks=4,
    )
    validate_paged_kv_step(shared_prefix_ok, expected_prev_seq_lens=(2, 2))


def test_runner_rejects_underreported_prefill_query_len():
    # Prompt has 4 tokens, but step_fn reports only 3 tokens processed.
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=1, block_size=4)
    short_kv = PagedKVStepState(
        phase="prefill",
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        actual_seq_lens=(3,),
        query_lens=(3,),
        cache_positions=(2,),
        block_size=4,
        num_blocks=2,
    )
    with pytest.raises(ValueError, match="query_len=3 != expected input length 4"):
        run_ordinary_moe_decode_baseline(
            cfg, [(1, 2, 3, 4)], lambda *_: DecodeStepOutput((9,), (-0.5,), short_kv)
        )


def test_runner_synchronizes_device_timing_and_resets_peak_memory():
    events: list[str] = []
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=2, block_size=4)

    def step_fn(phase: str, step_idx: int, step_inputs):
        events.append(f"step:{phase}:{step_idx}")
        actual = len(step_inputs[0]) if phase == "prefill" else 3
        q_len = len(step_inputs[0])
        kv = PagedKVStepState(
            phase=phase,
            block_tables=torch.tensor([[0]], dtype=torch.int32),
            actual_seq_lens=(actual,),
            query_lens=(q_len,),
            cache_positions=(actual - 1,),
            block_size=4,
            num_blocks=2,
        )
        return DecodeStepOutput((7 + step_idx,), (-0.25,), kv)

    report = run_ordinary_moe_decode_baseline(
        cfg,
        [(1, 2)],
        step_fn,
        sync_device=lambda: events.append("sync"),
        reset_peak_memory=lambda: events.append("reset_mem"),
        memory_probe=lambda: (4096, "mock_npu", True),
    )
    assert events == [
        "reset_mem",
        "sync",
        "step:prefill:0",
        "sync",
        "sync",
        "step:decode:1",
        "sync",
    ]
    assert report.performance.timing_synchronized is True
    assert report.performance.memory_reset_before_run is True
    assert report.performance.peak_memory_bytes == 4096
    assert report.performance.device_verified is True


class _FakeBlockTable:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._cpu = tensor

    def get_cpu_tensor(self) -> torch.Tensor:
        return self._cpu


class _FakeAttnMetadataBuilder:
    def build(self, common_prefix_len: int, common_attn_metadata, fast_build: bool = False):
        del common_prefix_len, fast_build
        return SimpleNamespace(
            block_tables=common_attn_metadata.block_table_tensor.clone(),
            query_start_loc_cpu=common_attn_metadata.query_start_loc_cpu.clone(),
            seq_lens_cpu=common_attn_metadata.seq_lens_cpu.clone(),
            seq_lens_cpu_upper_bound=common_attn_metadata.seq_lens_cpu_upper_bound,
            slot_mapping=common_attn_metadata.slot_mapping.clone(),
            num_actual_tokens=int(common_attn_metadata.query_start_loc_cpu[-1].item()),
            num_decodes=common_attn_metadata.num_decodes,
        )


class _FakeVllmV1Worker(VllmAscendDecodeBaselineWorkerExtension):
    """Minimal vLLM V1 worker simulating live KV pages, positions, and slot_mapping."""

    def __init__(
        self,
        *,
        block_size: int = 2,
        num_blocks: int = 16,
        position_drift_on_decode: int = 0,
        corrupt_slot_on_decode: bool = False,
        static_pad_upper_bound: int | None = None,
    ) -> None:
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.position_drift_on_decode = position_drift_on_decode
        self.corrupt_slot_on_decode = corrupt_slot_on_decode
        self.static_pad_upper_bound = static_pad_upper_bound
        self.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=block_size, num_gpu_blocks=num_blocks)
        )
        self._next_page = 0
        self._req_pages: dict[str, list[int]] = {}
        self._req_len: dict[str, int] = {}
        self._builder = _FakeAttnMetadataBuilder()
        self.model_runner = SimpleNamespace(
            vllm_config=self.vllm_config,
            attn_metadata_builder=self._builder,
            input_batch=SimpleNamespace(req_ids=[], req_id_to_index={}, block_table=None),
            positions_cpu=None,
            last_attn_metadata=None,
        )
        self.executed_steps: list[dict[str, object]] = []

    def _ensure_pages(self, req_id: str, total_len: int) -> list[int]:
        pages = self._req_pages.setdefault(req_id, [])
        needed = (total_len + self.block_size - 1) // self.block_size
        while len(pages) < needed:
            pages.append(self._next_page)
            self._next_page += 1
        return pages

    def execute_model(self, scheduler_output):
        if getattr(scheduler_output, "total_num_scheduled_tokens", 0) == 0:
            return None

        req_ids: list[str] = list(scheduler_output.batch_order)
        num_sched = scheduler_output.num_scheduled_tokens
        prev_computed: dict[str, int] = {}
        for req in getattr(scheduler_output, "scheduled_new_reqs", ()):
            prev_computed[req.req_id] = int(req.num_computed_tokens)
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            for rid, comp in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
                prev_computed[rid] = int(comp)

        max_pages = 1
        seq_lens: list[int] = []
        starts: list[int] = [0]
        positions: list[int] = []
        slots: list[int] = []
        for rid in req_ids:
            q_len = int(num_sched[rid])
            prev_len = int(prev_computed[rid])
            actual_len = prev_len + q_len
            pages = self._ensure_pages(rid, actual_len)
            max_pages = max(max_pages, len(pages))
            seq_lens.append(actual_len)
            starts.append(starts[-1] + q_len)
            is_decode = prev_len > 0
            for offset in range(q_len):
                logical_pos = prev_len + offset
                pos_val = logical_pos + (self.position_drift_on_decode if is_decode else 0)
                positions.append(pos_val)
                page_id = pages[logical_pos // self.block_size]
                phys_slot = page_id * self.block_size + (logical_pos % self.block_size)
                if self.corrupt_slot_on_decode and is_decode:
                    phys_slot = 0
                slots.append(phys_slot)
            self._req_len[rid] = actual_len

        bt_rows = []
        for rid in req_ids:
            pages = self._req_pages[rid]
            bt_rows.append(pages + [-1] * (max_pages - len(pages)))
        bt_tensor = torch.tensor(bt_rows, dtype=torch.int32)

        self.model_runner.input_batch.req_ids = list(req_ids)
        self.model_runner.input_batch.req_id_to_index = {
            rid: idx for idx, rid in enumerate(req_ids)
        }
        self.model_runner.input_batch.block_table = SimpleNamespace(
            block_tables=[_FakeBlockTable(bt_tensor)]
        )
        self.model_runner.positions_cpu = torch.tensor(positions, dtype=torch.int32)

        upper = (
            torch.tensor([self.static_pad_upper_bound] * len(req_ids), dtype=torch.int32)
            if self.static_pad_upper_bound is not None
            else None
        )
        common_meta = SimpleNamespace(
            block_table_tensor=bt_tensor,
            query_start_loc_cpu=torch.tensor(starts, dtype=torch.int32),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
            seq_lens_cpu_upper_bound=upper,
            slot_mapping=torch.tensor(slots, dtype=torch.int32),
            num_decodes=sum(1 for rid in req_ids if prev_computed[rid] > 0),
        )
        self.model_runner.last_attn_metadata = self._builder.build(0, common_meta)
        self.executed_steps.append(
            {"req_ids": tuple(req_ids), "num_scheduled_tokens": dict(num_sched)}
        )
        return SimpleNamespace(req_ids=req_ids)


class _FakePersistentVllmLLM:
    """Simulates vLLM V1 LLM.generate running 1 persistent request across N steps."""

    def __init__(
        self,
        worker: _FakeVllmV1Worker,
        *,
        swap_order_on_step1: bool = False,
        inject_empty_step: bool = False,
        block_callable_rpc: bool = False,
        reopen_request_on_decode: bool = False,
        fake_prefill_on_decode_same_id: bool = False,
    ) -> None:
        self.worker = worker
        self.swap_order_on_step1 = swap_order_on_step1
        self.inject_empty_step = inject_empty_step
        self.block_callable_rpc = block_callable_rpc
        self.reopen_request_on_decode = reopen_request_on_decode
        self.fake_prefill_on_decode_same_id = fake_prefill_on_decode_same_id
        self.generate_calls: list[dict[str, object]] = []

    def collective_rpc(self, method):
        if callable(method):
            if self.block_callable_rpc:
                raise RuntimeError("callable collective_rpc disabled without insecure pickle")
            return [method(self.worker)]
        fn = getattr(self.worker, method)
        return [fn()]

    def generate(self, prompts, *, sampling_params, use_tqdm=False):
        del use_tqdm
        max_tokens = int(sampling_params["max_tokens"])
        assert sampling_params["logprobs"] == 1
        self.generate_calls.append(
            {
                "prompts": [list(p["prompt_token_ids"]) for p in prompts],
                "max_tokens": max_tokens,
            }
        )
        req_ids = [f"req-{idx}" for idx in range(len(prompts))]
        seqs = [list(p["prompt_token_ids"]) for p in prompts]
        gen_tokens: list[list[int]] = [[] for _ in prompts]
        gen_lps: list[list[dict[int, object]]] = [[] for _ in prompts]
        computed = [0 for _ in prompts]

        for step_idx in range(max_tokens):
            if self.inject_empty_step and step_idx == 1:
                self.worker.execute_model(
                    SimpleNamespace(
                        total_num_scheduled_tokens=0,
                        num_scheduled_tokens={},
                        batch_order=[],
                    )
                )

            order = list(range(len(prompts)))
            if self.swap_order_on_step1 and step_idx == 1 and len(order) > 1:
                order.reverse()

            if step_idx == 0:
                sched = SimpleNamespace(
                    total_num_scheduled_tokens=sum(len(s) for s in seqs),
                    batch_order=[req_ids[i] for i in order],
                    num_scheduled_tokens={req_ids[i]: len(seqs[i]) for i in order},
                    scheduled_new_reqs=[
                        SimpleNamespace(req_id=req_ids[i], num_computed_tokens=0) for i in order
                    ],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                )
            elif self.reopen_request_on_decode:
                new_ids = [f"reopened-{step_idx}-{i}" for i in range(len(prompts))]
                sched = SimpleNamespace(
                    total_num_scheduled_tokens=sum(len(seqs[i]) for i in order),
                    batch_order=[new_ids[i] for i in order],
                    num_scheduled_tokens={new_ids[i]: len(seqs[i]) for i in order},
                    scheduled_new_reqs=[
                        SimpleNamespace(req_id=new_ids[i], num_computed_tokens=0) for i in order
                    ],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                )
            elif self.fake_prefill_on_decode_same_id:
                sched = SimpleNamespace(
                    total_num_scheduled_tokens=sum(len(seqs[i]) for i in order),
                    batch_order=[req_ids[i] for i in order],
                    num_scheduled_tokens={req_ids[i]: len(seqs[i]) for i in order},
                    scheduled_new_reqs=[
                        SimpleNamespace(req_id=req_ids[i], num_computed_tokens=0) for i in order
                    ],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                )
            else:
                sched = SimpleNamespace(
                    total_num_scheduled_tokens=len(order),
                    batch_order=[req_ids[i] for i in order],
                    num_scheduled_tokens={req_ids[i]: 1 for i in order},
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=SimpleNamespace(
                        req_ids=[req_ids[i] for i in order],
                        num_computed_tokens=[computed[i] for i in order],
                    ),
                )

            self.worker.execute_model(sched)
            for i in range(len(prompts)):
                next_tok = (seqs[i][-1] + 1) % 32
                lp_val = -0.1 * (len(seqs[i]) + step_idx)
                gen_tokens[i].append(next_tok)
                gen_lps[i].append({next_tok: SimpleNamespace(logprob=lp_val)})
                computed[i] = len(seqs[i]) if step_idx == 0 else computed[i] + 1
                seqs[i].append(next_tok)

        return [
            SimpleNamespace(
                request_id=req_ids[i],
                outputs=[SimpleNamespace(token_ids=gen_tokens[i], logprobs=gen_lps[i])],
            )
            for i in range(len(prompts))
        ]


def _make_dict_params(config: OrdinaryMoEDecodeConfig) -> dict[str, object]:
    return {
        "max_tokens": config.max_new_tokens,
        "temperature": config.temperature,
        "logprobs": 1,
        "ignore_eos": True,
    }


def test_run_vllm_persistent_request_captures_real_worker_kv_across_prefill_and_decode():
    worker = _FakeVllmV1Worker(block_size=2, num_blocks=16)
    orig_execute = worker.execute_model
    orig_build = worker.model_runner.attn_metadata_builder.build
    llm = _FakePersistentVllmLLM(worker, swap_order_on_step1=True, inject_empty_step=True)
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=2)

    report = run_vllm_ordinary_moe_decode_baseline(
        llm,
        cfg,
        [(2, 5, 8), (10, 11)],
        sampling_params_factory=_make_dict_params,
    )

    # Exactly ONE multi-token generate() call, never repeated generate(max_tokens=1).
    assert len(llm.generate_calls) == 1
    assert llm.generate_calls[0]["max_tokens"] == 3
    assert llm.generate_calls[0]["prompts"] == [[2, 5, 8], [10, 11]]

    # Same persistent request IDs continuously across 1 prefill + 2 single-token decode steps.
    assert report.request_ids == ("req-0", "req-1")
    assert [s.phase for s in report.steps] == ["prefill", "decode", "decode"]
    assert [s.request_ids for s in report.steps] == [
        ("req-0", "req-1"),
        ("req-0", "req-1"),
        ("req-0", "req-1"),
    ]
    assert [s.query_lens for s in report.steps] == [(3, 2), (1, 1), (1, 1)]
    assert [s.cache_positions for s in report.steps] == [(2, 1), (3, 2), (4, 3)]
    assert [s.actual_seq_lens for s in report.steps] == [(3, 2), (4, 3), (5, 4)]
    assert report.generated_token_ids == ((9, 10, 11), (12, 13, 14))
    assert report.performance.prefill_tokens == 5
    assert report.performance.decode_tokens == 4
    assert report.performance.device_verified is False

    # Worker hooks must be cleanly restored after the run.
    assert worker.execute_model == orig_execute
    assert worker.model_runner.attn_metadata_builder.build == orig_build
    payload = report.to_dict()
    assert payload["request_ids"] == ["req-0", "req-1"]
    assert payload["steps"][0]["query_lens"] == [3, 2]
    assert payload["steps"][1]["query_lens"] == [1, 1]


def test_run_vllm_rejects_max_tokens_1_reopened_request_and_repeated_prefill():
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=2)

    # 1. SamplingParams(max_tokens=1) is rejected upfront.
    worker = _FakeVllmV1Worker(block_size=2, num_blocks=16)
    llm = _FakePersistentVllmLLM(worker)
    with pytest.raises(ValueError, match="max_tokens=3, got max_tokens=1"):
        run_vllm_ordinary_moe_decode_baseline(
            llm,
            cfg,
            [(2, 5)],
            sampling_params_factory=lambda c: {"max_tokens": 1, "logprobs": 1},
        )

    # 2. Reopening a new request_id on decode steps fails closed.
    worker_reopen = _FakeVllmV1Worker(block_size=2, num_blocks=16)
    llm_reopen = _FakePersistentVllmLLM(worker_reopen, reopen_request_on_decode=True)
    with pytest.raises(RuntimeError, match="do not match persistent request_ids"):
        run_vllm_ordinary_moe_decode_baseline(
            llm_reopen, cfg, [(2, 5)], sampling_params_factory=_make_dict_params
        )

    # 3. Repeating prefill with the same request_id fails closed.
    worker_reprefill = _FakeVllmV1Worker(block_size=2, num_blocks=16)
    llm_reprefill = _FakePersistentVllmLLM(
        worker_reprefill, fake_prefill_on_decode_same_id=True
    )
    with pytest.raises(ValueError, match="worker observed phase='prefill', expected 'decode'"):
        run_vllm_ordinary_moe_decode_baseline(
            llm_reprefill, cfg, [(2, 5)], sampling_params_factory=_make_dict_params
        )

    # 4. build_vllm_ordinary_decode_step_fn refuses generate()-only LLM objects.
    with pytest.raises(TypeError, match="requires a vLLM LLMEngine"):
        build_vllm_ordinary_decode_step_fn(llm, cfg)


@pytest.mark.parametrize("split_field", ["blocks_per_phys_block", "blocks_per_kv_block"])
def test_worker_normalizes_expanded_kernel_block_ids_across_pages(split_field):
    class Worker(_FakeVllmV1Worker):
        def execute_model(self, scheduler_output):
            result = super().execute_model(scheduler_output)
            runner = self.model_runner
            table = runner.input_batch.block_table.block_tables[0]
            setattr(table, split_field, 2)
            pages = runner.last_attn_metadata.block_tables
            runner.last_attn_metadata.block_tables = (
                pages.unsqueeze(-1) * 2 + torch.arange(2)
            ).flatten(1)
            return result

    worker = Worker(block_size=4)
    worker._next_page = 1
    cfg = OrdinaryMoEDecodeConfig(model_id="four-layer", max_new_tokens=3, block_size=4)
    report = run_vllm_ordinary_moe_decode_baseline(
        _FakePersistentVllmLLM(worker), cfg, [(1, 4, 7, 12)],
        sampling_params_factory=_make_dict_params,
    )
    assert [step.cache_positions for step in report.steps] == [(3,), (4,), (5,)]


def test_worker_uses_host_slot_positions_when_attention_positions_are_stale():
    class Worker(_FakeVllmV1Worker):
        def execute_model(self, scheduler_output):
            result = super().execute_model(scheduler_output)
            runner = self.model_runner
            runner.positions = SimpleNamespace(np=runner.positions_cpu.numpy())
            runner.last_attn_metadata.positions = torch.zeros_like(runner.positions_cpu)
            return result

    llm = _FakePersistentVllmLLM(Worker())
    cfg = OrdinaryMoEDecodeConfig(model_id="four-layer", max_new_tokens=3, block_size=2)
    report = run_vllm_ordinary_moe_decode_baseline(
        llm, cfg, [(1, 4, 7, 12, 19, 23, 42)], sampling_params_factory=_make_dict_params
    )
    assert [step.cache_positions for step in report.steps] == [(6,), (7,), (8,)]


def test_worker_kv_capture_catches_position_drift_slot_mismatch_and_supports_static_pad():
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=2)

    # Worker RoPE/cache position drift on decode must be caught from worker positions_cpu.
    worker_drift = _FakeVllmV1Worker(block_size=2, num_blocks=16, position_drift_on_decode=1)
    llm_drift = _FakePersistentVllmLLM(worker_drift)
    with pytest.raises(ValueError, match="cache_position=3 != expected prev_seq_len=2"):
        run_vllm_ordinary_moe_decode_baseline(
            llm_drift, cfg, [(2, 5)], sampling_params_factory=_make_dict_params
        )

    # Worker slot_mapping mismatch against block_tables must be caught.
    worker_bad_slot = _FakeVllmV1Worker(block_size=2, num_blocks=16, corrupt_slot_on_decode=True)
    llm_bad_slot = _FakePersistentVllmLLM(worker_bad_slot)
    with pytest.raises(RuntimeError, match="paged KV slot_mapping mismatch"):
        run_vllm_ordinary_moe_decode_baseline(
            llm_bad_slot, cfg, [(2, 5)], sampling_params_factory=_make_dict_params
        )

    # ACL-graph static pad upper bound is captured separately from actual_seq_lens,
    # and extension-method RPC fallback works when callable RPC is disabled.
    cfg_pad = OrdinaryMoEDecodeConfig(
        model_id="Qwen3.6-35B-A3B",
        max_new_tokens=3,
        block_size=2,
        graph_mode="acl_graph_static_pad",
    )
    worker_pad = _FakeVllmV1Worker(block_size=2, num_blocks=16, static_pad_upper_bound=8)
    llm_pad = _FakePersistentVllmLLM(worker_pad, block_callable_rpc=True)
    report = run_vllm_ordinary_moe_decode_baseline(
        llm_pad, cfg_pad, [(2, 5)], sampling_params_factory=_make_dict_params
    )
    assert [s.actual_seq_lens for s in report.steps] == [(2,), (3,), (4,)]
    assert [s.cache_positions for s in report.steps] == [(1,), (2,), (3,)]


def test_persistent_llm_engine_add_request_once_and_step_loop():
    worker = _FakeVllmV1Worker(block_size=2, num_blocks=16)

    class FakeLLMEngine:
        def __init__(self, target_worker: _FakeVllmV1Worker) -> None:
            self.model_executor = SimpleNamespace(driver_worker=target_worker)
            self.added_requests: list[tuple[str, list[int], int]] = []
            self._active: dict[str, dict[str, object]] = {}

        def add_request(self, request_id: str, prompt, params):
            seq = list(prompt["prompt_token_ids"])
            max_tokens = int(params["max_tokens"])
            self.added_requests.append((request_id, list(seq), max_tokens))
            self._active[request_id] = {
                "seq": seq,
                "max_tokens": max_tokens,
                "computed": 0,
                "gen_tokens": [],
                "gen_lps": [],
            }

        def has_unfinished_requests(self) -> bool:
            return any(
                len(st["gen_tokens"]) < int(st["max_tokens"]) for st in self._active.values()
            )

        def step(self):
            req_ids = list(self._active.keys())
            new_reqs = []
            cached_ids = []
            cached_comp = []
            num_sched = {}
            for rid in req_ids:
                st = self._active[rid]
                comp = int(st["computed"])
                if comp == 0:
                    q_len = len(st["seq"])
                    new_reqs.append(SimpleNamespace(req_id=rid, num_computed_tokens=0))
                else:
                    q_len = 1
                    cached_ids.append(rid)
                    cached_comp.append(comp)
                num_sched[rid] = q_len

            sched = SimpleNamespace(
                total_num_scheduled_tokens=sum(num_sched.values()),
                batch_order=req_ids,
                num_scheduled_tokens=num_sched,
                scheduled_new_reqs=new_reqs,
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=cached_ids, num_computed_tokens=cached_comp
                ),
            )
            self.model_executor.driver_worker.execute_model(sched)

            outputs = []
            for rid in req_ids:
                st = self._active[rid]
                seq = st["seq"]
                next_tok = (seq[-1] + 2) % 32
                lp_val = -0.2 * (len(st["gen_tokens"]) + 1)
                st["gen_tokens"].append(next_tok)
                st["gen_lps"].append({next_tok: SimpleNamespace(logprob=lp_val)})
                st["computed"] = len(seq) if int(st["computed"]) == 0 else int(st["computed"]) + 1
                seq.append(next_tok)
                outputs.append(
                    SimpleNamespace(
                        request_id=rid,
                        finished=len(st["gen_tokens"]) >= int(st["max_tokens"]),
                        outputs=[
                            SimpleNamespace(
                                token_ids=list(st["gen_tokens"]),
                                logprobs=list(st["gen_lps"]),
                            )
                        ],
                    )
                )
            return outputs

    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=2)
    engine = FakeLLMEngine(worker)
    report = run_vllm_ordinary_moe_decode_baseline(
        engine, cfg, [(1, 3, 5)], sampling_params_factory=_make_dict_params
    )
    # add_request called ONCE for the whole 3-token generation (1 prefill + 2 decode).
    assert len(engine.added_requests) == 1
    assert engine.added_requests[0][2] == 3
    assert [s.phase for s in report.steps] == ["prefill", "decode", "decode"]
    assert [s.request_ids for s in report.steps] == [
        ("moe-decode-baseline-0",),
        ("moe-decode-baseline-0",),
        ("moe-decode-baseline-0",),
    ]
    assert [s.query_lens for s in report.steps] == [(3,), (1,), (1,)]

    # Also test step_fn adapter over LLMEngine via run_ordinary_moe_decode_baseline.
    worker2 = _FakeVllmV1Worker(block_size=2, num_blocks=16)
    engine2 = FakeLLMEngine(worker2)
    step_fn = build_vllm_ordinary_decode_step_fn(
        engine2, cfg, sampling_params_factory=_make_dict_params
    )
    report2 = run_ordinary_moe_decode_baseline(cfg, [(1, 3, 5)], step_fn)
    assert len(engine2.added_requests) == 1
    assert report2.request_ids == ("moe-decode-baseline-0",)
    assert [s.query_lens for s in report2.steps] == [(3,), (1,), (1,)]


def test_peak_memory_uses_worker_process_and_refuses_unverified_driver_memory(monkeypatch):
    driver_events: list[str] = []

    class FakeDriverNPU:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def synchronize() -> None:
            driver_events.append("driver_sync")

        @staticmethod
        def reset_peak_memory_stats() -> None:
            driver_events.append("driver_reset")

        @staticmethod
        def max_memory_allocated() -> int:
            driver_events.append("driver_read")
            return 111

    monkeypatch.setattr(torch, "npu", FakeDriverNPU, raising=False)

    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=2, block_size=4)
    kv_prefill = PagedKVStepState(
        phase="prefill",
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        actual_seq_lens=(2,),
        query_lens=(2,),
        cache_positions=(1,),
        block_size=4,
        num_blocks=2,
    )
    kv_decode = PagedKVStepState(
        phase="decode",
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        actual_seq_lens=(3,),
        query_lens=(1,),
        cache_positions=(2,),
        block_size=4,
        num_blocks=2,
    )

    def _step(phase, step_idx, _inputs):
        del step_idx
        return DecodeStepOutput((5,), (-0.1,), kv_prefill if phase == "prefill" else kv_decode)

    # 1. Without an in-process NPU model, driver torch.npu must NOT be reported as verified.
    rep_unverified = run_ordinary_moe_decode_baseline(cfg, [(1, 2)], _step, model=None)
    assert rep_unverified.performance.device_verified is False
    assert rep_unverified.performance.peak_memory_bytes is None
    assert rep_unverified.performance.memory_source == "driver_process_unverified"
    assert driver_events == []

    # 2. With a verified in-process NPU model, default hooks sync, reset, and read NPU peak.
    in_proc_npu_model = SimpleNamespace(
        parameters=lambda: [SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(2, 2))]
    )
    rep_in_proc = run_ordinary_moe_decode_baseline(cfg, [(1, 2)], _step, model=in_proc_npu_model)
    assert rep_in_proc.performance.device_verified is True
    assert rep_in_proc.performance.peak_memory_bytes == 111
    assert rep_in_proc.performance.memory_source == "in_process.torch.npu.max_memory_allocated"
    assert rep_in_proc.performance.memory_reset_before_run is True
    assert rep_in_proc.performance.timing_synchronized is True
    assert "driver_reset" in driver_events
    assert "driver_read" in driver_events

    # 3. Separate-worker vLLM RPC returns worker peak memory (987654321), NOT driver (111).
    worker = _FakeVllmV1Worker(block_size=4, num_blocks=8)
    llm = _FakePersistentVllmLLM(worker)
    orig_rpc = llm.collective_rpc

    def _remote_worker_rpc(method):
        res = orig_rpc(method)
        if getattr(method, "__name__", "") == "_worker_finish_decode_baseline_trace":
            res[0]["memory"] = {
                "peak_memory_bytes": 987654321,
                "memory_source": "worker.torch.npu.max_memory_allocated",
                "device_verified": True,
                "memory_reset_before_run": True,
                "worker_pid": 42424,
            }
        return res

    llm.collective_rpc = _remote_worker_rpc
    rep_remote = run_vllm_ordinary_moe_decode_baseline(
        llm, cfg, [(1, 2)], sampling_params_factory=_make_dict_params
    )
    assert rep_remote.performance.peak_memory_bytes == 987654321
    assert rep_remote.performance.memory_source == "worker.torch.npu.max_memory_allocated"
    assert rep_remote.performance.device_verified is True
    assert rep_remote.performance.memory_reset_before_run is True
    assert rep_remote.performance.worker_pid == 42424

    # 4. If worker cannot supply peak memory, report stays unverified (never driver's 111).
    worker_no_mem = _FakeVllmV1Worker(block_size=4, num_blocks=8)
    llm_no_mem = _FakePersistentVllmLLM(worker_no_mem)
    orig_rpc_2 = llm_no_mem.collective_rpc

    def _remote_worker_no_mem_rpc(method):
        res = orig_rpc_2(method)
        if getattr(method, "__name__", "") == "_worker_finish_decode_baseline_trace":
            res[0]["memory"] = {
                "peak_memory_bytes": None,
                "memory_source": "worker_npu_unavailable",
                "device_verified": False,
                "memory_reset_before_run": False,
                "worker_pid": 42425,
            }
        return res

    llm_no_mem.collective_rpc = _remote_worker_no_mem_rpc
    rep_no_mem = run_vllm_ordinary_moe_decode_baseline(
        llm_no_mem, cfg, [(1, 2)], sampling_params_factory=_make_dict_params
    )
    assert rep_no_mem.performance.peak_memory_bytes is None
    assert rep_no_mem.performance.device_verified is False
    assert rep_no_mem.performance.memory_source == "worker_npu_unavailable"
    assert rep_no_mem.performance.worker_pid == 42425

    # 5. Direct in-worker trace session uses worker torch.npu for reset, sync, and peak read.
    driver_events.clear()
    worker_npu_live = _FakeVllmV1Worker(block_size=4, num_blocks=8)
    llm_npu_live = _FakePersistentVllmLLM(worker_npu_live)
    rep_worker_npu = run_vllm_ordinary_moe_decode_baseline(
        llm_npu_live, cfg, [(1, 2)], sampling_params_factory=_make_dict_params
    )
    assert rep_worker_npu.performance.peak_memory_bytes == 111
    assert rep_worker_npu.performance.memory_source == "worker.torch.npu.max_memory_allocated"
    assert rep_worker_npu.performance.device_verified is True
    assert rep_worker_npu.performance.memory_reset_before_run is True
    assert rep_worker_npu.performance.timing_synchronized is True
    assert driver_events[0] == "driver_reset"
    assert driver_events.count("driver_sync") >= 4
    assert driver_events[-1] == "driver_read"


def test_vllm_018_internal_suffixed_request_ids_map_to_external_outputs_and_detect_reopen():
    """Regression (P1): vLLM 0.18.0 adds an 8-hex random suffix to internal worker req_ids."""

    class _FakeVllm018Processor:
        def __init__(self, suffixes: list[str]) -> None:
            self._suffixes = list(suffixes)

        def process_inputs(self, request_id: str, prompt, params):
            del prompt, params
            suffix = self._suffixes.pop(0)
            return None, SimpleNamespace(request_id=f"{request_id}-{suffix}")

    class _FakeVllm018LLM:
        def __init__(
            self,
            worker: _FakeVllmV1Worker,
            *,
            suffixes: list[str],
            expose_processor: bool = True,
            swap_order_on_step1: bool = False,
            change_suffix_on_decode: bool = False,
        ) -> None:
            self.worker = worker
            self._suffixes = list(suffixes)
            self._swap_order_on_step1 = swap_order_on_step1
            self._change_suffix_on_decode = change_suffix_on_decode
            if expose_processor:
                self.llm_engine = SimpleNamespace(
                    processor=_FakeVllm018Processor(suffixes)
                )

        def collective_rpc(self, method, *, kwargs=None):
            call_kwargs = dict(kwargs) if kwargs else {}
            if callable(method):
                return [method(self.worker, **call_kwargs)]
            return [getattr(self.worker, method)(**call_kwargs)]

        def generate(self, prompts, *, sampling_params, use_tqdm=False):
            del use_tqdm
            max_tokens = int(sampling_params["max_tokens"])
            external_ids = [str(i) for i in range(len(prompts))]
            if hasattr(self, "llm_engine"):
                internal_ids = []
                for ext_id, prompt in zip(external_ids, prompts, strict=True):
                    _, core_req = self.llm_engine.processor.process_inputs(
                        ext_id, prompt, sampling_params
                    )
                    internal_ids.append(core_req.request_id)
            else:
                internal_ids = [
                    f"{ext}-{suf}"
                    for ext, suf in zip(external_ids, self._suffixes, strict=True)
                ]

            seqs = [list(p["prompt_token_ids"]) for p in prompts]
            gen_tokens: list[list[int]] = [[] for _ in prompts]
            gen_lps: list[list[dict[int, object]]] = [[] for _ in prompts]
            computed = [0 for _ in prompts]

            for step_idx in range(max_tokens):
                order = list(range(len(prompts)))
                if self._swap_order_on_step1 and step_idx == 1 and len(order) > 1:
                    order.reverse()
                step_internal_ids = list(internal_ids)
                if self._change_suffix_on_decode and step_idx == 1:
                    step_internal_ids = [f"{ext}-99887766" for ext in external_ids]

                if step_idx == 0:
                    sched = SimpleNamespace(
                        total_num_scheduled_tokens=sum(len(s) for s in seqs),
                        batch_order=[step_internal_ids[i] for i in order],
                        num_scheduled_tokens={
                            step_internal_ids[i]: len(seqs[i]) for i in order
                        },
                        scheduled_new_reqs=[
                            SimpleNamespace(req_id=step_internal_ids[i], num_computed_tokens=0)
                            for i in order
                        ],
                        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                    )
                else:
                    sched = SimpleNamespace(
                        total_num_scheduled_tokens=len(order),
                        batch_order=[step_internal_ids[i] for i in order],
                        num_scheduled_tokens={step_internal_ids[i]: 1 for i in order},
                        scheduled_new_reqs=[],
                        scheduled_cached_reqs=SimpleNamespace(
                            req_ids=[step_internal_ids[i] for i in order],
                            num_computed_tokens=[computed[i] for i in order],
                        ),
                    )
                self.worker.execute_model(sched)
                for i in range(len(prompts)):
                    next_tok = (seqs[i][-1] + 1) % 32
                    lp_val = -0.15 * (step_idx + 1)
                    gen_tokens[i].append(next_tok)
                    gen_lps[i].append({next_tok: SimpleNamespace(logprob=lp_val)})
                    computed[i] = len(seqs[i]) if step_idx == 0 else computed[i] + 1
                    seqs[i].append(next_tok)

            return [
                SimpleNamespace(
                    request_id=external_ids[i],
                    outputs=[SimpleNamespace(token_ids=gen_tokens[i], logprobs=gen_lps[i])],
                )
                for i in range(len(prompts))
            ]

    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=2)

    # 1. With engine processor hook: external "0"/"1" map to internal "0-ab12cd34"/"1-ef567890"
    #    across 1 prefill + 2 single-token decode steps (including order swap on decode step 1).
    worker_a = _FakeVllmV1Worker(block_size=2, num_blocks=16)
    llm_a = _FakeVllm018LLM(
        worker_a,
        suffixes=["ab12cd34", "ef567890"],
        expose_processor=True,
        swap_order_on_step1=True,
    )
    orig_process_inputs = llm_a.llm_engine.processor.process_inputs
    rep_a = run_vllm_ordinary_moe_decode_baseline(
        llm_a, cfg, [(2, 5, 8), (10, 11)], sampling_params_factory=_make_dict_params
    )
    assert llm_a.llm_engine.processor.process_inputs == orig_process_inputs
    assert rep_a.request_ids == ("0", "1")
    assert rep_a.worker_request_ids == ("0-ab12cd34", "1-ef567890")
    assert [s.phase for s in rep_a.steps] == ["prefill", "decode", "decode"]
    assert [s.request_ids for s in rep_a.steps] == [("0", "1"), ("0", "1"), ("0", "1")]
    assert [s.worker_request_ids for s in rep_a.steps] == [
        ("0-ab12cd34", "1-ef567890"),
        ("0-ab12cd34", "1-ef567890"),
        ("0-ab12cd34", "1-ef567890"),
    ]
    assert [s.query_lens for s in rep_a.steps] == [(3, 2), (1, 1), (1, 1)]
    assert rep_a.to_dict()["worker_request_ids"] == ["0-ab12cd34", "1-ef567890"]

    # 2. Without exposed processor: suffix bijection resolves step 0 and checks exact internal
    #    IDs across decode steps 1 and 2.
    worker_b = _FakeVllmV1Worker(block_size=2, num_blocks=16)
    llm_b = _FakeVllm018LLM(worker_b, suffixes=["1122aabb"], expose_processor=False)
    rep_b = run_vllm_ordinary_moe_decode_baseline(
        llm_b, cfg, [(4, 6)], sampling_params_factory=_make_dict_params
    )
    assert rep_b.request_ids == ("0",)
    assert rep_b.worker_request_ids == ("0-1122aabb",)
    assert [s.phase for s in rep_b.steps] == ["prefill", "decode", "decode"]

    # 3. If decode step 1 receives a NEW random suffix (reopened request), it MUST fail closed.
    worker_c = _FakeVllmV1Worker(block_size=2, num_blocks=16)
    llm_c = _FakeVllm018LLM(
        worker_c,
        suffixes=["ab12cd34"],
        expose_processor=True,
        change_suffix_on_decode=True,
    )
    with pytest.raises(RuntimeError, match="do not match persistent request_ids"):
        run_vllm_ordinary_moe_decode_baseline(
            llm_c, cfg, [(4, 6)], sampling_params_factory=_make_dict_params
        )


def test_hybrid_qwen36_multi_attention_groups_selects_full_attention_over_gdn():
    """Regression (P2): hybrid GDN + FullAttention models must verify full-attention paged KV."""

    class MambaSpec:
        def __init__(self, block_size: int) -> None:
            self.block_size = block_size

    class FullAttentionSpec:
        def __init__(self, block_size: int) -> None:
            self.block_size = block_size

    class GDNAttentionMetadataBuilder:
        def build(self, common_prefix_len: int, common_attn_metadata, fast_build: bool = False):
            del common_prefix_len, common_attn_metadata, fast_build
            # Deliberately bogus GDN state metadata that must NOT shadow full-attention KV.
            return SimpleNamespace(
                block_tables=torch.tensor([[999]], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, 99], dtype=torch.int32),
                seq_lens_cpu=torch.tensor([99], dtype=torch.int32),
                slot_mapping=torch.tensor([999], dtype=torch.int32),
            )

    class RlKernelAscendAttentionMetadataBuilder(_FakeAttnMetadataBuilder):
        pass

    class _HybridQwen36Worker(_FakeVllmV1Worker):
        def __init__(self, *, include_full_attention: bool = True) -> None:
            super().__init__(block_size=2, num_blocks=16)
            self.gdn_builder = GDNAttentionMetadataBuilder()
            self.full_attn_builder = RlKernelAscendAttentionMetadataBuilder()
            self.include_full_attention = include_full_attention

            gdn_spec = MambaSpec(block_size=128)
            full_spec = FullAttentionSpec(block_size=2)
            if include_full_attention:
                kv_groups = [
                    SimpleNamespace(
                        kv_cache_spec=gdn_spec,
                        layer_names=["model.layers.0.linear_attn"],
                    ),
                    SimpleNamespace(
                        kv_cache_spec=full_spec,
                        layer_names=["model.layers.3.self_attn"],
                    ),
                ]
                attn_groups = [
                    [
                        SimpleNamespace(
                            kv_cache_spec=gdn_spec,
                            metadata_builder=self.gdn_builder,
                            layer_names=["model.layers.0.linear_attn"],
                        )
                    ],
                    [
                        SimpleNamespace(
                            kv_cache_spec=full_spec,
                            metadata_builder=self.full_attn_builder,
                            layer_names=["model.layers.3.self_attn"],
                        )
                    ],
                ]
            else:
                kv_groups = [
                    SimpleNamespace(
                        kv_cache_spec=gdn_spec,
                        layer_names=["model.layers.0.linear_attn"],
                    )
                ]
                attn_groups = [
                    [
                        SimpleNamespace(
                            kv_cache_spec=gdn_spec,
                            metadata_builder=self.gdn_builder,
                            layer_names=["model.layers.0.linear_attn"],
                        )
                    ]
                ]

            self.model_runner.attn_metadata_builder = None
            self.model_runner.kv_cache_config = SimpleNamespace(
                num_blocks=16, kv_cache_groups=kv_groups
            )
            self.model_runner.attn_groups = attn_groups

        def execute_model(self, scheduler_output):
            if getattr(scheduler_output, "total_num_scheduled_tokens", 0) == 0:
                return None
            # GDN group 0 executes FIRST in every step!
            gdn_meta = self.gdn_builder.build(0, SimpleNamespace())
            self._builder = self.full_attn_builder
            result = super().execute_model(scheduler_output)
            # Also make MultiGroupBlockTable place GDN table at index 0 and FullAttn at index 1.
            full_bt = self.model_runner.input_batch.block_table.block_tables[0]
            gdn_bt = _FakeBlockTable(torch.tensor([[999]], dtype=torch.int32))
            self.model_runner.input_batch.block_table = SimpleNamespace(
                block_tables=[gdn_bt, full_bt]
            )
            self.model_runner.last_attn_metadata = {
                "model.layers.0.linear_attn": gdn_meta,
                "model.layers.3.self_attn": self.model_runner.last_attn_metadata,
            }
            return result

    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=2)

    # 1. Auto-selection skips GDN group 0 and validates FullAttention group 1.
    hybrid_worker = _HybridQwen36Worker(include_full_attention=True)
    orig_gdn_build = hybrid_worker.gdn_builder.build
    orig_full_build = hybrid_worker.full_attn_builder.build
    llm = _FakePersistentVllmLLM(hybrid_worker)
    report = run_vllm_ordinary_moe_decode_baseline(
        llm, cfg, [(1, 4, 7)], sampling_params_factory=_make_dict_params
    )
    assert hybrid_worker.gdn_builder.build == orig_gdn_build
    assert hybrid_worker.full_attn_builder.build == orig_full_build
    assert report.kv_cache_group_id == 1
    assert [s.kv_cache_group_id for s in report.steps] == [1, 1, 1]
    assert report.attention_group_summary["kv_cache_group_id"] == 1
    assert report.attention_group_summary["spec_type"] == "FullAttentionSpec"
    assert report.attention_group_summary["total_kv_cache_groups"] == 2
    assert report.to_dict()["kv_cache_group_id"] == 1
    assert report.to_dict()["attention_group_summary"]["spec_type"] == "FullAttentionSpec"

    # 2. GDN-only worker (no full-attention group) must fail closed.
    gdn_only_worker = _HybridQwen36Worker(include_full_attention=False)
    llm_gdn_only = _FakePersistentVllmLLM(gdn_only_worker)
    with pytest.raises(RuntimeError, match="no full-attention paged KV cache group found"):
        run_vllm_ordinary_moe_decode_baseline(
            llm_gdn_only, cfg, [(1, 4, 7)], sampling_params_factory=_make_dict_params
        )


def test_plan_aware_verification_allows_ffn_r_with_production_attention_and_logp(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    class _MiniMoe:
        def __init__(self) -> None:
            self.top_k = 2
            self.renormalize = True
            self.scoring_func = "softmax"
            self.gate = SimpleNamespace(weight=torch.ones(4, 8, dtype=torch.bfloat16) * 0.1)
            self.experts = SimpleNamespace(
                w13_weight=torch.ones(4, 12, 8, dtype=torch.bfloat16) * 0.1,
                w2_weight=torch.ones(4, 8, 6, dtype=torch.bfloat16) * 0.1,
            )

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("native MoE forward must not run on FFN=R")

    # Matches Task 38's A3 real-model validation plan: FFN=R, Attention=P, LogP=P.
    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    moe_op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    patch_qwen_moe_ffn(integration, moe_classes=(_MiniMoe,), moe_operator=moe_op)

    moe_block = _MiniMoe()
    fake_model = SimpleNamespace(modules=lambda: [moe_block])
    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B-4L", max_new_tokens=2, block_size=4)

    def step_fn(phase: str, step_idx: int, step_inputs):
        seq_len = len(step_inputs[0]) if phase == "prefill" else 3
        _ = moe_block.forward(torch.ones(len(step_inputs[0]), 8, dtype=torch.bfloat16))
        kv = PagedKVStepState(
            phase=phase,
            block_tables=torch.tensor([[0]], dtype=torch.int32),
            actual_seq_lens=(seq_len,),
            query_lens=(len(step_inputs[0]),),
            cache_positions=(seq_len - 1,),
            block_size=4,
            num_blocks=2,
            request_ids=("req-0",),
        )
        return DecodeStepOutput((5 + step_idx,), (-0.25,), kv)

    report = run_ordinary_moe_decode_baseline(
        cfg,
        [(1, 2)],
        step_fn,
        integration=integration,
        model=fake_model,
    )
    routing = report.operator_routing
    assert routing["ffn"]["requested"] == "rl_kernel"
    assert routing["ffn"]["actual"] == vllm_moe.ASCEND_MOE_BACKEND_ID
    assert routing["ffn"]["call_count"] == 2
    assert routing["ffn"]["router_backend"] == "fp32_fixed_tree_stable_topk"
    assert routing["ffn"]["router_runtime_value_checks"] is False
    assert routing["attention"]["requested"] == "production"
    assert routing["logp"]["requested"] == "production"
    assert "operator_routing" in report.to_dict()


def test_build_vllm_llm_kwargs_enforces_eager_and_forbids_speculation_pd_or_megamoe():
    from rl_engine.integrations.engines.rollout import vllm as vllm_pkg

    cfg_eager = OrdinaryMoEDecodeConfig(
        model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=16, graph_mode="eager"
    )
    kw_eager = vllm_pkg.build_vllm_llm_kwargs(cfg_eager, model_path="/models/qwen36-4l")
    assert kw_eager["model"] == "/models/qwen36-4l"
    assert kw_eager["enforce_eager"] is True
    assert kw_eager["tensor_parallel_size"] == 1
    assert kw_eager["block_size"] == 16
    assert kw_eager["worker_extension_cls"].endswith("VllmAscendDecodeBaselineWorkerExtension")

    cfg_graph = OrdinaryMoEDecodeConfig(
        model_id="Qwen3.6-35B-A3B",
        max_new_tokens=3,
        block_size=16,
        graph_mode="acl_graph_static_pad",
    )
    with pytest.raises(ValueError, match="enforce_eager=True"):
        vllm_pkg.build_vllm_llm_kwargs(cfg_graph)

    for bad_key in (
        "speculative_config",
        "speculative_model",
        "kv_transfer_config",
        "enable_expert_parallel",
    ):
        with pytest.raises(ValueError, match="forbids vLLM option"):
            vllm_pkg.build_vllm_llm_kwargs(cfg_eager, extra_kwargs={bad_key: {"enabled": True}})

    with pytest.raises(ValueError, match="enforce_eager=False"):
        vllm_pkg.build_vllm_llm_kwargs(cfg_eager, extra_kwargs={"enforce_eager": False})

    with pytest.raises(ValueError, match="cudagraph_mode"):
        vllm_pkg.build_vllm_llm_kwargs(
            cfg_eager,
            extra_kwargs={"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}},
        )

    # NONE cudagraph_mode is allowed alongside enforce_eager=True.
    kw_none_graph = vllm_pkg.build_vllm_llm_kwargs(
        cfg_eager, extra_kwargs={"compilation_config": {"cudagraph_mode": "NONE"}}
    )
    assert kw_none_graph["enforce_eager"] is True

    with pytest.raises(ValueError, match="enable_fused_mc2"):
        vllm_pkg.build_vllm_llm_kwargs(cfg_eager, extra_kwargs={"enable_fused_mc2": True})

    with pytest.raises(ValueError, match="additional_config.enable_fused_mc2"):
        vllm_pkg.build_vllm_llm_kwargs(
            cfg_eager,
            extra_kwargs={"additional_config": {"enable_fused_mc2": True}},
        )

    with pytest.raises(ValueError, match="additional_config.megamoe"):
        vllm_pkg.build_vllm_llm_kwargs(
            cfg_eager,
            extra_kwargs={"additional_config": {"megamoe": True}},
        )


@pytest.mark.parametrize("increment", [0, 3])
def test_benchmark_counts_only_worker_calls_during_generation(monkeypatch, increment):
    from benchmarks.e2e import ascend_moe_decode_baseline as cli
    from rl_engine.integrations.common import state
    from rl_engine.integrations.engines.rollout.vllm.moe import ASCEND_MOE_BACKEND_ID

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    count = 5  # Warmup already ran.
    integration = SimpleNamespace(plan=plan, readback=lambda: {
        "operators": {name: {"backend_id": backend, "call_count": count}
                      for name, backend in (("ffn", ASCEND_MOE_BACKEND_ID),
                                            ("attention", "production"), ("logp", "production"))}
    })
    monkeypatch.setattr(state, "get_active_integration", lambda framework: integration)

    class LLM(_FakePersistentVllmLLM):
        def apply_model(self, fn):
            return [fn(SimpleNamespace())]

        def generate(self, *args, **kwargs):
            nonlocal count
            count += increment
            return super().generate(*args, **kwargs)

    def run():
        return cli.execute_decode_baseline_benchmark(
            model_path="/tmp/fake", config=OrdinaryMoEDecodeConfig(
                model_id="four-layer", max_new_tokens=3, block_size=4),
            plan=plan, prompt_token_ids=[(1, 4, 7)], repeats=2,
            llm_factory=lambda _: LLM(_FakeVllmV1Worker(block_size=4)),
            env_configurator=None, integration_installer=lambda _: object(),
            sampling_params_factory=_make_dict_params,
        )

    if increment:
        report, repeat, _ = run()
        assert repeat["passed"] and report.operator_routing["ffn"]["call_count"] == increment
    else:
        with pytest.raises(RuntimeError, match="worker route mismatch"):
            run()


def test_benchmark_cli_executes_repeats_and_persists_baseline_json(tmp_path):
    import json

    from benchmarks.e2e import ascend_moe_decode_baseline as bench_cli

    prompts = bench_cli.parse_prompt_token_ids(["1,4,7"])
    assert prompts == ((1, 4, 7),)

    cfg = OrdinaryMoEDecodeConfig(
        model_id="Qwen3.6-35B-A3B-4L", max_new_tokens=3, block_size=4, graph_mode="eager"
    )
    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    seen_llm_kwargs: list[dict] = []

    def fake_llm_factory(llm_kwargs):
        seen_llm_kwargs.append(dict(llm_kwargs))
        worker = _FakeVllmV1Worker(block_size=4, num_blocks=8)
        return _FakePersistentVllmLLM(worker)

    out_file = tmp_path / "task47_baseline.json"
    report, repeat_cmp, written_path = bench_cli.execute_decode_baseline_benchmark(
        model_path="/tmp/fake-qwen36-4l",
        config=cfg,
        plan=plan,
        prompt_token_ids=prompts,
        repeats=2,
        output_path=out_file,
        llm_factory=fake_llm_factory,
        env_configurator=None,
        integration_installer=None,
        sampling_params_factory=_make_dict_params,
    )
    assert seen_llm_kwargs[0]["enforce_eager"] is True
    assert repeat_cmp is not None and repeat_cmp["passed"] is True
    assert written_path == out_file and out_file.exists()

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["schema_version"] == BASELINE_SCHEMA_VERSION
    assert payload["config"]["model_id"] == "Qwen3.6-35B-A3B-4L"
    assert payload["generated_token_ids"] == [list(seq) for seq in report.generated_token_ids]
    assert payload["repeat_comparison"]["passed"] is True
    assert payload["metadata"]["model_path"] == "/tmp/fake-qwen36-4l"
    assert payload["metadata"]["llm_kwargs"]["enforce_eager"] is True
    assert payload["config"]["allow_unbound_linear_attention"] is False
    assert payload["metadata"]["allow_unbound_linear_attention"] is False


def test_hybrid_gdn_guard_fail_closed_default_and_explicit_opt_in(monkeypatch):
    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    class _MiniMoe:
        def __init__(self) -> None:
            self.top_k = 2
            self.renormalize = True
            self.scoring_func = "softmax"
            self.gate = SimpleNamespace(weight=torch.ones(4, 8, dtype=torch.bfloat16) * 0.1)
            self.experts = SimpleNamespace(
                w13_weight=torch.ones(4, 12, 8, dtype=torch.bfloat16) * 0.1,
                w2_weight=torch.ones(4, 8, 6, dtype=torch.bfloat16) * 0.1,
            )

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("native MoE forward must not run on FFN=R")

    class _HybridQwen35ConditionalGen:
        def __init__(self, moe_block: _MiniMoe) -> None:
            qkv = SimpleNamespace()
            o_proj = SimpleNamespace()
            lm_head = SimpleNamespace()
            setattr(qkv, STRICT_PROJECTION_MARKER, "qkv")
            setattr(o_proj, STRICT_PROJECTION_MARKER, "o_proj")
            setattr(lm_head, STRICT_PROJECTION_MARKER, "lm_head")
            layers = [
                SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace()),
                SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace()),
                SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace()),
                SimpleNamespace(
                    layer_type="full_attention",
                    self_attn=SimpleNamespace(qkv_proj=qkv, o_proj=o_proj),
                    mlp=moe_block,
                ),
            ]
            self.language_model = SimpleNamespace(
                model=SimpleNamespace(layers=layers),
                lm_head=lm_head,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    # 1. PR #916 install_qwen_moe_hybrid_gdn_guard rejects hybrid model by default.
    restore_fail_closed = vllm_moe.install_qwen_moe_hybrid_gdn_guard(
        model_classes=(),
        causal_lm_classes=(_HybridQwen35ConditionalGen,),
        allow_unbound_linear_attention=False,
    )
    try:
        with pytest.raises(RuntimeError, match="unbound linear_attention_layers"):
            _HybridQwen35ConditionalGen(_MiniMoe())
    finally:
        restore_fail_closed()

    # 2. Explicit opt-in allows construction and forward.
    restore_opt_in = vllm_moe.install_qwen_moe_hybrid_gdn_guard(
        model_classes=(),
        causal_lm_classes=(_HybridQwen35ConditionalGen,),
        allow_unbound_linear_attention=True,
    )
    try:
        hybrid_model = _HybridQwen35ConditionalGen(_MiniMoe())
        assert hybrid_model.forward(torch.ones(1)).shape == (1,)
    finally:
        restore_opt_in()

    # 3. Baseline runner fails closed by default even under P/P attention + P/R FFN.
    plan_ffn_only = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    integration = VllmIntegration(plan_ffn_only, rl_kernel_operators={})
    moe_op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    patch_qwen_moe_ffn(integration, moe_classes=(_MiniMoe,), moe_operator=moe_op)
    moe_block = _MiniMoe()
    hybrid_model = _HybridQwen35ConditionalGen(moe_block)

    def _step(phase: str, step_idx: int, step_inputs):
        seq_len = len(step_inputs[0]) if phase == "prefill" else 3
        _ = moe_block.forward(torch.ones(len(step_inputs[0]), 8, dtype=torch.bfloat16))
        kv = PagedKVStepState(
            phase=phase,
            block_tables=torch.tensor([[0]], dtype=torch.int32),
            actual_seq_lens=(seq_len,),
            query_lens=(len(step_inputs[0]),),
            cache_positions=(seq_len - 1,),
            block_size=4,
            num_blocks=2,
            request_ids=("req-0",),
        )
        return DecodeStepOutput((5 + step_idx,), (-0.25,), kv)

    cfg_default = OrdinaryMoEDecodeConfig(
        model_id="Qwen3.6-35B-A3B-4L", max_new_tokens=2, block_size=4
    )
    assert cfg_default.allow_unbound_linear_attention is False
    with pytest.raises(RuntimeError, match="unbound linear-attention"):
        run_ordinary_moe_decode_baseline(
            cfg_default, [(1, 2)], _step, integration=integration, model=hybrid_model
        )

    # 4. Explicit opt-in succeeds and records unbound layers + opt-in state.
    cfg_opt_in = OrdinaryMoEDecodeConfig(
        model_id="Qwen3.6-35B-A3B-4L",
        max_new_tokens=2,
        block_size=4,
        allow_unbound_linear_attention=True,
    )
    report = run_ordinary_moe_decode_baseline(
        cfg_opt_in, [(1, 2)], _step, integration=integration, model=hybrid_model
    )
    assert report.hook_summary["unbound_linear_attention_layers"] == (0, 1, 2)
    assert report.hook_summary["allow_unbound_linear_attention"] is True
    assert report.to_dict()["config"]["allow_unbound_linear_attention"] is True

    # 5. Policy mismatch between installed integration and config fails closed.
    integration._allow_unbound_linear_attention = False
    with pytest.raises(RuntimeError, match="does not match requested"):
        run_ordinary_moe_decode_baseline(
            cfg_opt_in, [(1, 2)], _step, integration=integration, model=hybrid_model
        )


def test_plan_aware_hooks_comma_qk_dedup_and_ffn_dispatcher_routing(monkeypatch):
    from rl_engine.integrations.engines.rollout.vllm.moe_decode_baseline import (
        _parse_installed_hook_entries,
        _verify_integration_and_projections,
    )

    monkeypatch.setattr(vllm_moe, "_require_ffn_accelerator", lambda _: "npu")
    monkeypatch.setattr(vllm_moe, "_vllm_moe_parallel_world_sizes", lambda: (1, 1))

    # Comma-containing QK hook entries must stay intact and deduplicated.
    raw = (
        "Qwen3Attention.attn.impl.forward_impl,"
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeAttention.attn.impl.forward_impl,"
        "Qwen3Attention.q_norm,k_norm,rotary_emb,"
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeAttention.q_norm,k_norm,rotary_emb,"
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeAttention.q_norm,k_norm,rotary_emb,"
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeModel.ascend_block_norm"
    )
    assert _parse_installed_hook_entries(raw) == (
        "Qwen3Attention.attn.impl.forward_impl",
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeAttention.attn.impl.forward_impl",
        "Qwen3Attention.q_norm,k_norm,rotary_emb",
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeAttention.q_norm,k_norm,rotary_emb",
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeModel.ascend_block_norm",
    )

    class _FakeDenseFFN:
        backend_id = "rlkernel.ascend.dense_ffn"
        provenance = {"runtime_platform": "npu", "fallback": False}

        def __call__(self, module, hidden_states):
            del module
            return hidden_states

    class _FakeMoEBlock:
        def __init__(self) -> None:
            self.top_k = 2
            self.renormalize = True
            self.scoring_func = "softmax"
            self.gate = SimpleNamespace(weight=torch.ones(4, 8, dtype=torch.bfloat16) * 0.1)
            self.experts = SimpleNamespace(
                w13_weight=torch.ones(4, 12, 8, dtype=torch.bfloat16) * 0.1,
                w2_weight=torch.ones(4, 8, 6, dtype=torch.bfloat16) * 0.1,
            )

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("native MoE forward must not run")

    plan = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    dense_op = _FakeDenseFFN()
    integration.install_operator("ffn", dense_op)
    moe_op = VllmAscendMoEOperator(gemm_factory=_FakeDetGemm, swiglu_factory=_FakeSwiGLU)
    patch_qwen_moe_ffn(integration, moe_classes=(_FakeMoEBlock,), moe_operator=moe_op)

    dispatcher = integration._rl_kernel_operators["ffn"]
    assert dispatcher.matches_operator(dense_op)
    assert dispatcher.matches_operator(moe_op)
    assert dispatcher.matches_operator(dispatcher)

    # record_execution accepts both dense and MoE sub-operators via matches_operator.
    integration.record_execution("ffn", dense_op)
    moe_block = _FakeMoEBlock()
    _ = moe_block.forward(torch.ones(2, 8, dtype=torch.bfloat16))
    integration.record_execution("ffn", moe_op)

    class _AttnOp:
        backend_id = "rlkernel.ascend.deterministic_attention"
        provenance = {"runtime_platform": "npu", "fallback": False}

        def __call__(self, *args):
            return args

    class _LogpOp:
        backend_id = "rlkernel.ascend.linear_logp"
        provenance = {
            "runtime_platform": "npu",
            "fallback": False,
            "strict_entrypoint": "ascend_fused_logp_from_local_logits_tp1",
            "execution": {"logprobs_mode": "processed_logprobs"},
        }

        def __call__(self, *args):
            return args

    attn_op = _AttnOp()
    logp_op = _LogpOp()
    integration.install_operator("attention", attn_op)
    integration.install_operator("logp", logp_op)
    integration.record_execution("attention", attn_op)
    integration.record_execution("logp", logp_op)
    integration.record_installed_hook("attention", raw)
    integration.record_installed_hook(
        "logp",
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeForConditionalGeneration.compute_logits,"
        "vllm.v1.sample.sampler.Sampler.forward",
    )

    qkv = SimpleNamespace()
    o_proj = SimpleNamespace()
    lm_head = SimpleNamespace()
    setattr(qkv, STRICT_PROJECTION_MARKER, "qkv")
    setattr(o_proj, STRICT_PROJECTION_MARKER, "o_proj")
    setattr(lm_head, STRICT_PROJECTION_MARKER, "lm_head")
    attn_layer = SimpleNamespace(
        qkv_proj=qkv,
        o_proj=o_proj,
        _rl_kernel_ascend_attention_bound=True,
        _rl_kernel_ascend_qk_bound=True,
    )
    backbone = SimpleNamespace(
        layers=[SimpleNamespace(layer_type="full_attention", self_attn=attn_layer, mlp=moe_block)],
        _rl_kernel_ascend_block_norm_bound=True,
        _rl_kernel_moe_layer_binding={"full_attention_layers": (0,), "linear_attention_layers": ()},
    )
    model = SimpleNamespace(language_model=SimpleNamespace(model=backbone, lm_head=lm_head))

    hooks, _, routing = _verify_integration_and_projections(
        integration=integration, model=model, projection_counter=None
    )
    assert hooks["bound_ascend_attention_layers"] == 1
    assert hooks["bound_ascend_qk_layers"] == 1
    assert hooks["bound_ascend_block_norm_models"] == 1
    assert hooks["moe_layer_binding"] == {
        "full_attention_layers": [0],
        "linear_attention_layers": [],
    }
    assert (
        "vllm.model_executor.models.qwen3_5.Qwen3_5MoeAttention.q_norm,k_norm,rotary_emb"
        in routing["attention"]["installed_hooks"]
    )
    assert routing["ffn"]["actual"] == vllm_moe.ASCEND_MOE_BACKEND_ID
    assert routing["ffn"]["call_count"] == 3
    assert routing["ffn"]["weight_layout"] == "vllm_fused_moe"
    assert routing["logp"]["strict_entrypoint"] == "ascend_fused_logp_from_local_logits_tp1"
    assert routing["logp"]["logprobs_mode"] == "processed_logprobs"


def test_ascend_logp_sampling_guard_eager_plan_guard_and_cli_flags():
    from benchmarks.e2e import ascend_moe_decode_baseline as bench_cli
    from rl_engine.integrations.engines.rollout.vllm import validate_ascend_decode_plan_config

    plan_logp_r = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/R")
    plan_ffn_r = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    plan_all_p = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")

    # #1375 Ascend LogP rejects top_p < 1.0 and top_k > 0.
    cfg_top_p = OrdinaryMoEDecodeConfig(model_id="qwen36", max_new_tokens=2, top_p=0.9)
    with pytest.raises(ValueError, match="top_p"):
        validate_ascend_decode_plan_config(cfg_top_p, plan_logp_r)

    cfg_top_k = OrdinaryMoEDecodeConfig(model_id="qwen36", max_new_tokens=2, top_k=50)
    with pytest.raises(ValueError, match="top_k"):
        validate_ascend_decode_plan_config(cfg_top_k, plan_logp_r)

    # Full-vocab sampling (top_p=1.0, top_k=-1) passes with greedy or non-zero temperature.
    cfg_ok = OrdinaryMoEDecodeConfig(
        model_id="qwen36", max_new_tokens=2, temperature=0.7, top_p=1.0, top_k=-1
    )
    validate_ascend_decode_plan_config(cfg_ok, plan_logp_r)
    validate_ascend_decode_plan_config(cfg_top_p, plan_all_p)

    # RL-Kernel FFN/Attention requires graph_mode="eager".
    cfg_graph = OrdinaryMoEDecodeConfig(
        model_id="qwen36", max_new_tokens=2, graph_mode="acl_graph_static_pad"
    )
    with pytest.raises(ValueError, match="enforce_eager=True"):
        validate_ascend_decode_plan_config(cfg_graph, plan_ffn_r)

    # CLI enforces eager graph mode and exposes --allow-unbound-linear-attention.
    parser = bench_cli.build_arg_parser()
    parsed_default = parser.parse_args(["--model-path", "/m", "--prompt-token-ids", "1,2"])
    assert parsed_default.graph_mode == "eager"
    assert parsed_default.allow_unbound_linear_attention is False

    parsed_opt_in = parser.parse_args(
        ["--model-path", "/m", "--prompt-token-ids", "1,2", "--allow-unbound-linear-attention"]
    )
    assert parsed_opt_in.allow_unbound_linear_attention is True

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--model-path",
                "/m",
                "--prompt-token-ids",
                "1,2",
                "--graph-mode",
                "acl_graph_static_pad",
            ]
        )


def test_benchmark_ascend_unhooked_pp_routes_and_uninstall_cleanup(monkeypatch):
    from benchmarks.e2e import ascend_moe_decode_baseline as cli
    from rl_engine.integrations.common import state
    from rl_engine.integrations.engines.rollout.vllm.moe import ASCEND_MOE_BACKEND_ID

    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="P/P")
    ffn_count = 4  # Warmup calls before benchmark.
    uninstall_calls: list[str] = []
    seen_allow_flags: list[bool] = []

    class _FakeAscendIntegration:
        framework = "vllm"

        def __init__(self, *, allow_unbound: bool) -> None:
            self.plan = plan
            self._allow_unbound_linear_attention = allow_unbound

        def readback(self):
            # Matches PR #916 (77d1fe47e) on Ascend: P/P attention & logp have NO hooks
            # and NO entries in readback()["operators"]; only R-routed ffn records calls.
            return {
                "installed_hooks": {"ffn": "vllm.model_executor.models.qwen3_5.MoE.forward"},
                "operators": {
                    "ffn": {
                        "backend_id": ASCEND_MOE_BACKEND_ID,
                        "call_count": ffn_count,
                        "provenance": {"fallback": False, "execution": {}},
                    }
                },
            }

        def uninstall(self) -> None:
            uninstall_calls.append("uninstalled")
            state.clear_active_integration("vllm")

    def _installer(target_plan, *, allow_unbound_linear_attention: bool = False):
        assert target_plan == plan
        seen_allow_flags.append(allow_unbound_linear_attention)
        inst = _FakeAscendIntegration(allow_unbound=allow_unbound_linear_attention)
        state.set_active_integration("vllm", inst)
        return inst

    class _LLM(_FakePersistentVllmLLM):
        def __init__(self, worker, *, fail_on_generate: bool = False) -> None:
            super().__init__(worker)
            self._fail = fail_on_generate

        def apply_model(self, fn):
            return [fn(SimpleNamespace())]

        def generate(self, *args, **kwargs):
            nonlocal ffn_count
            if self._fail:
                raise RuntimeError("boom during generate")
            ffn_count += 6
            return super().generate(*args, **kwargs)

    state.clear_active_integration("vllm")
    cfg = OrdinaryMoEDecodeConfig(
        model_id="Qwen3.6-35B-A3B-4L",
        max_new_tokens=3,
        block_size=4,
        allow_unbound_linear_attention=True,
    )
    report, repeat_cmp, _ = cli.execute_decode_baseline_benchmark(
        model_path="/tmp/fake",
        config=cfg,
        plan=plan,
        prompt_token_ids=[(1, 4, 7)],
        repeats=2,
        llm_factory=lambda _: _LLM(_FakeVllmV1Worker(block_size=4)),
        env_configurator=None,
        integration_installer=_installer,
        sampling_params_factory=_make_dict_params,
    )
    assert seen_allow_flags == [True]
    assert uninstall_calls == ["uninstalled"]
    assert state.get_active_integration("vllm") is None
    assert repeat_cmp is not None and repeat_cmp["passed"] is True
    assert report.operator_routing["ffn"]["call_count"] == 6
    assert report.operator_routing["attention"] == {
        "requested": "production",
        "actual": None,
        "call_count": 0,
        "installed_hooks": [],
    }
    assert report.operator_routing["logp"] == {
        "requested": "production",
        "actual": None,
        "call_count": 0,
        "installed_hooks": [],
    }

    # Uninstall must also execute when generation raises, without masking the original error.
    uninstall_calls.clear()
    with pytest.raises(RuntimeError, match="boom during generate"):
        cli.execute_decode_baseline_benchmark(
            model_path="/tmp/fake",
            config=cfg,
            plan=plan,
            prompt_token_ids=[(1, 4, 7)],
            repeats=1,
            llm_factory=lambda _: _LLM(_FakeVllmV1Worker(block_size=4), fail_on_generate=True),
            env_configurator=None,
            integration_installer=_installer,
            sampling_params_factory=_make_dict_params,
        )
    assert uninstall_calls == ["uninstalled"]
    assert state.get_active_integration("vllm") is None

    # Pre-existing active integration owned by caller must NOT be uninstalled.
    uninstall_calls.clear()
    preexisting = _FakeAscendIntegration(allow_unbound=True)
    state.set_active_integration("vllm", preexisting)
    try:
        cli.execute_decode_baseline_benchmark(
            model_path="/tmp/fake",
            config=cfg,
            plan=plan,
            prompt_token_ids=[(1, 4, 7)],
            repeats=1,
            llm_factory=lambda _: _LLM(_FakeVllmV1Worker(block_size=4)),
            env_configurator=None,
            integration_installer=lambda _p, *, allow_unbound_linear_attention=False: preexisting,
            sampling_params_factory=_make_dict_params,
        )
        assert uninstall_calls == []
        assert state.get_active_integration("vllm") is preexisting
    finally:
        state.clear_active_integration("vllm")

    # 1-arg installer stub must fail closed when allow_unbound_linear_attention=True.
    with pytest.raises(TypeError, match="allow_unbound_linear_attention"):
        cli.execute_decode_baseline_benchmark(
            model_path="/tmp/fake",
            config=cfg,
            plan=plan,
            prompt_token_ids=[(1, 4, 7)],
            repeats=1,
            llm_factory=lambda _: _LLM(_FakeVllmV1Worker(block_size=4)),
            env_configurator=None,
            integration_installer=lambda _p: object(),
            sampling_params_factory=_make_dict_params,
        )


def test_qwen36_vllm_ascend_019_head_dim_256_mrope_gemma_norm_and_nd_loading(monkeypatch):
    import sys
    import types

    import numpy as np

    # 1. gather_paged_kv_exact handles Qwen3.6 head_dim=256 in token-major and BNSD layouts.
    hkv, head_dim, block_size = 2, 256, 4
    k_ref = torch.randn(5, hkv, head_dim, dtype=torch.bfloat16)
    v_ref = torch.randn(5, hkv, head_dim, dtype=torch.bfloat16)
    k_tm = torch.full((4, block_size, hkv, head_dim), float("nan"), dtype=torch.bfloat16)
    v_tm = torch.full((4, block_size, hkv, head_dim), float("nan"), dtype=torch.bfloat16)
    k_tm[2, 0:4] = k_ref[0:4]
    v_tm[2, 0:4] = v_ref[0:4]
    k_tm[0, 0:1] = k_ref[4:5]
    v_tm[0, 0:1] = v_ref[4:5]
    k_out, v_out = gather_paged_kv_exact(
        k_tm, v_tm, torch.tensor([2, 0], dtype=torch.int32), actual_seq_len=5, use_bnsd=False
    )
    assert k_out.shape == (hkv, 5, head_dim)
    assert torch.equal(k_out, k_ref.permute(1, 0, 2))
    k_b, v_b = gather_paged_kv_exact(
        k_tm.permute(0, 2, 1, 3).contiguous(),
        v_tm.permute(0, 2, 1, 3).contiguous(),
        torch.tensor([2, 0], dtype=torch.int32),
        actual_seq_len=5,
        use_bnsd=True,
    )
    assert torch.equal(k_b, k_out) and torch.equal(v_b, v_out)

    # 2. Worker accepts 2-D [3, T] MRoPE host positions when all 3 text axes match,
    #    and rejects divergent MRoPE axes.
    class _MRoPEWorker(_FakeVllmV1Worker):
        def __init__(self, *, diverge: bool = False) -> None:
            super().__init__(block_size=2, num_blocks=16)
            self._diverge = diverge

        def execute_model(self, scheduler_output):
            res = super().execute_model(scheduler_output)
            pos_1d = self.model_runner.positions_cpu.numpy()
            pos_3d = np.stack([pos_1d, pos_1d, pos_1d + (1 if self._diverge else 0)], axis=0)
            self.model_runner.positions = SimpleNamespace(np=pos_3d)
            return res

    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=2)
    rep_mrope = run_vllm_ordinary_moe_decode_baseline(
        _FakePersistentVllmLLM(_MRoPEWorker(diverge=False)),
        cfg,
        [(1, 4, 7)],
        sampling_params_factory=_make_dict_params,
    )
    assert [s.cache_positions for s in rep_mrope.steps] == [(2,), (3,), (4,)]
    with pytest.raises(RuntimeError, match="identical MRoPE position axes"):
        run_vllm_ordinary_moe_decode_baseline(
            _FakePersistentVllmLLM(_MRoPEWorker(diverge=True)),
            cfg,
            [(1, 4, 7)],
            sampling_params_factory=_make_dict_params,
        )

    # 3. Qwen3.6 head_dim=256 / 64-dim partial MRoPE + Gemma 1+w RMSNorm bind cleanly.
    rope_calls: list[dict[str, object]] = []

    def _fake_rope_op(rows, pos, *, theta, layout, rotary_dim, cos=None, sin=None):
        rope_calls.append(
            {
                "shape": tuple(rows.shape),
                "theta": theta,
                "layout": layout,
                "rotary_dim": rotary_dim,
                "cos_shape": None if cos is None else tuple(cos.shape),
                "pos_is_none": pos is None,
            }
        )
        return rows

    q_norm = SimpleNamespace(
        weight=torch.zeros(256, dtype=torch.bfloat16),
        variance_epsilon=1e-6,
        zero_centered_gamma=True,
    )
    k_norm = SimpleNamespace(
        weight=torch.zeros(256, dtype=torch.bfloat16),
        variance_epsilon=1e-6,
        zero_centered_gamma=True,
    )
    rotary = SimpleNamespace(
        head_size=256,
        rotary_dim=64,
        is_neox_style=True,
        base=10_000_000.0,
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
    )
    attn_layer = SimpleNamespace(q_norm=q_norm, k_norm=k_norm, rotary_emb=rotary)
    vllm_moe.bind_moe_rollout_qk(
        attn_layer,
        norm_op=lambda x, w, eps: x,
        rope_op=_fake_rope_op,
    )
    q_in = torch.ones(2, 2 * 256, dtype=torch.bfloat16)
    k_in = torch.ones(2, 2 * 256, dtype=torch.bfloat16)
    # With Gemma 1+w and weight=0, unit input normalizes to ~1.0 (not 0.0).
    q_normed = attn_layer.q_norm.forward(q_in.view(2, 2, 256))
    assert torch.allclose(q_normed.float(), torch.ones_like(q_normed.float()), atol=1e-2)
    mrope_pos = torch.tensor([[0, 1], [0, 1], [0, 1]], dtype=torch.int64)
    q_rot, k_rot = attn_layer.rotary_emb.forward(mrope_pos, q_in, k_in)
    assert q_rot.shape == q_in.shape and k_rot.shape == k_in.shape
    assert rope_calls[0]["rotary_dim"] == 64
    assert rope_calls[0]["cos_shape"] == (2, 32)
    assert rope_calls[0]["pos_is_none"] is True

    # 4. vllm-ascend 0.19+ routed_experts.AscendUnquantizedFusedMoEMethod discovery,
    #    FRACTAL_NZ -> ND conversion, and megamoe *_weight_list fail-closed rejection.
    class AscendUnquantizedFusedMoEMethod:
        def process_weights_after_loading(self, layer):
            layer.w13_weight._is_fractal_nz = True
            layer.w2_weight._is_fractal_nz = True

    AscendUnquantizedFusedMoEMethod.__module__ = "vllm_ascend.ops.fused_moe.routed_experts"

    fake_pkg_root = types.ModuleType("vllm_ascend")
    fake_pkg_root.__path__ = []
    fake_ops = types.ModuleType("vllm_ascend.ops")
    fake_ops.__path__ = []
    fake_fused = types.ModuleType("vllm_ascend.ops.fused_moe")
    fake_fused.__path__ = []
    fake_routed = types.ModuleType("vllm_ascend.ops.fused_moe.routed_experts")
    fake_routed.AscendUnquantizedFusedMoEMethod = AscendUnquantizedFusedMoEMethod
    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu._rl_kernel_test_hook = True
    fake_torch_npu.get_npu_format = lambda t: 29 if getattr(t, "_is_fractal_nz", False) else 2

    def _cast_nd(tensor, fmt):
        assert fmt == 2
        out = tensor.clone()
        return out

    fake_torch_npu.npu_format_cast = _cast_nd
    monkeypatch.setitem(sys.modules, "vllm_ascend", fake_pkg_root)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops", fake_ops)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe", fake_fused)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.routed_experts", fake_routed)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    discovered = vllm_moe.discover_qwen_moe_quant_method_classes()
    assert AscendUnquantizedFusedMoEMethod in discovered
    patched = vllm_moe.patch_qwen_moe_weight_loading()
    assert any(
        "vllm_ascend.ops.fused_moe.routed_experts.AscendUnquantizedFusedMoEMethod" in entry
        for entry in patched
    )

    method = AscendUnquantizedFusedMoEMethod()
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(torch.randn(2, 8, 4, dtype=torch.bfloat16)),
        w2_weight=torch.nn.Parameter(torch.randn(2, 4, 4, dtype=torch.bfloat16)),
    )
    method.process_weights_after_loading(layer)
    assert not getattr(layer.w13_weight, "_is_fractal_nz", False)
    assert not getattr(layer.w2_weight, "_is_fractal_nz", False)

    # Megamoe *_weight_list without w13_weight/w2_weight must fail closed.
    class _MegaMoeMethod:
        def process_weights_after_loading(self, target_layer):
            target_layer.w13_weight_list = [torch.randn(8, 4, dtype=torch.bfloat16)]
            target_layer.w2_weight_list = [torch.randn(4, 4, dtype=torch.bfloat16)]

    vllm_moe.patch_qwen_moe_weight_loading(quant_method_classes=(_MegaMoeMethod,))
    with pytest.raises(RuntimeError, match="megamoe"):
        _MegaMoeMethod().process_weights_after_loading(SimpleNamespace())
