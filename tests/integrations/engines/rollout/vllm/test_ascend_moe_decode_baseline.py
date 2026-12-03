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


def test_run_vllm_ordinary_moe_decode_baseline_consumes_vllm_outputs():
    seen_prompts: list[list[int]] = []

    class FakeLLM:
        def generate(self, prompts, *, sampling_params, use_tqdm=False):
            del use_tqdm
            assert sampling_params["max_tokens"] == 1
            assert sampling_params["logprobs"] == 1
            out = []
            for p in prompts:
                seq = list(p["prompt_token_ids"])
                seen_prompts.append(seq)
                next_tok = (seq[-1] + 1) % 32
                lp_val = -0.1 * len(seq)
                comp = SimpleNamespace(
                    token_ids=[next_tok],
                    logprobs=[{next_tok: SimpleNamespace(logprob=lp_val)}],
                )
                out.append(SimpleNamespace(outputs=[comp]))
            return out

    cfg = OrdinaryMoEDecodeConfig(model_id="Qwen3.6-35B-A3B", max_new_tokens=3, block_size=2)

    def kv_extractor(_llm, phase: str, _step_idx: int, q_lens, actual_lens):
        return PagedKVStepState(
            phase=phase,
            block_tables=torch.tensor([[0, 1, 2]], dtype=torch.int32),
            actual_seq_lens=tuple(actual_lens),
            query_lens=tuple(q_lens),
            cache_positions=tuple(a - 1 for a in actual_lens),
            block_size=2,
            num_blocks=4,
        )

    report = run_vllm_ordinary_moe_decode_baseline(
        FakeLLM(),
        cfg,
        [(2, 5)],
        kv_state_extractor=kv_extractor,
        sampling_params_factory=lambda c: {
            "max_tokens": 1,
            "temperature": c.temperature,
            "logprobs": 1,
        },
    )
    assert seen_prompts == [[2, 5], [2, 5, 6], [2, 5, 6, 7]]
    assert report.generated_token_ids == ((6, 7, 8),)
    assert [s.cache_positions[0] for s in report.steps] == [1, 2, 3]
    assert report.performance.prefill_tokens == 2
    assert report.performance.decode_tokens == 2
