# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1 Miles mode switch & independent logp audit (RFC #924 item 42)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.integrations.miles.k31_mode_switch import (
    MilesK31Mode,
    MilesModeSwitchError,
    compare_independent_logprobs,
    compare_independent_logprobs_ref,
    current_miles_k31_switch,
    has_cuda_kernels,
    independent_selected_logp,
    independent_selected_logp_ref,
    is_k31_model_family,
    miles_k31_mode_context,
    resolve_miles_k31_mode,
)
from rl_engine.runtime.policy import RLKernelMode

CUDA_AVAILABLE = torch.cuda.is_available() and has_cuda_kernels()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires K3.1 item 42 CUDA kernels")


def test_mode_resolution_and_zero_regression_model_guard(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_MILES_K31_MODE", raising=False)
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    # Default is opt-in OFF (zero regression!)
    assert resolve_miles_k31_mode() == MilesK31Mode.OFF
    assert resolve_miles_k31_mode("native") == MilesK31Mode.OFF
    assert resolve_miles_k31_mode("audit") == MilesK31Mode.AUDIT
    assert resolve_miles_k31_mode("strict") == MilesK31Mode.STRICT
    assert resolve_miles_k31_mode(RLKernelMode.STRICT) == MilesK31Mode.STRICT
    with pytest.raises(MilesModeSwitchError):
        resolve_miles_k31_mode("relaxed_unknown")

    assert is_k31_model_family("moonshotai/Kimi-K3.1-Pro")
    assert not is_k31_model_family("Qwen/Qwen3-32B")
    assert not is_k31_model_family("deepseek-ai/DeepSeek-V3")

    # Non-K3.1 model stays strictly passthrough even when STRICT is requested
    with miles_k31_mode_context("strict", "Qwen/Qwen3-32B") as sw:
        assert current_miles_k31_switch() is sw
        assert sw.passthrough is True
        assert sw.dispatch_backend == "miles_native_passthrough"
        sw.record_fallback("attention", "ignored_for_non_k31")
    assert current_miles_k31_switch() is None


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("vocab", [20480, 3333])
def test_independent_selected_logp_accuracy_and_batch_invariance(dtype, vocab):
    torch.manual_seed(42)
    t_cnt = 32
    logits = (torch.randn((t_cnt, vocab), device="cuda") * 2.0).to(dtype).contiguous()
    token_ids = torch.randint(0, vocab, (t_cnt,), device="cuda", dtype=torch.int64)
    token_ids[5] = -100  # masked padding token

    logp, lse = independent_selected_logp(logits, token_ids, use_cuda_kernel=True)
    ref_logp, ref_lse = independent_selected_logp_ref(logits, token_ids)
    assert float((logp - ref_logp).abs().max().item()) < 2e-5
    assert float((lse - ref_lse).abs().max().item()) < 2e-5
    assert float(logp[5].item()) == 0.0

    # Batch-row permutation & batch-size invariance -> EXACT 0-bit diff!
    perm = torch.randperm(t_cnt, device="cuda", dtype=torch.int64)
    logp_p, _ = independent_selected_logp(logits[perm].contiguous(), token_ids[perm].contiguous())
    inv = torch.argsort(perm)
    assert torch.equal(logp_p[inv].view(torch.int32), logp.view(torch.int32))

    # Single-row batch (B=1) vs B=32 -> EXACT 0-bit diff!
    logp_single, _ = independent_selected_logp(
        logits[7:8].contiguous(), token_ids[7:8].contiguous()
    )
    assert torch.equal(logp_single.view(torch.int32), logp[7:8].view(torch.int32))


@requires_cuda
def test_compare_independent_logprobs_and_alias_rejection():
    torch.manual_seed(4242)
    t_lp = -torch.rand((256,), device="cuda", dtype=torch.float32) * 5.0
    r_lp = t_lp.clone()
    mask = torch.ones((256,), device="cuda", dtype=torch.bool)
    mask[:16] = False

    # Aliased pointer MUST be rejected fail-closed
    with pytest.raises(MilesModeSwitchError):
        compare_independent_logprobs(t_lp, t_lp, mask, require_independent_storage=True)

    # Bit-exact match
    c0 = compare_independent_logprobs(t_lp, r_lp, mask, use_cuda_kernel=True)
    assert c0.is_bit_exact and c0.active_tokens == 240 and c0.independent_storage_verified

    # Controlled drift in active and inactive positions
    r_drift = r_lp.clone()
    r_drift[3] += 10.0  # inactive -> must be ignored!
    r_drift[42] += 0.015
    r_drift[100] -= 0.03
    got = compare_independent_logprobs(t_lp, r_drift, mask, use_cuda_kernel=True)
    ref = compare_independent_logprobs_ref(t_lp, r_drift, mask)
    assert got.active_tokens == ref.active_tokens == 240
    assert got.bitwise_mismatches == ref.bitwise_mismatches == 2
    assert got.first_bad_token == ref.first_bad_token == 42
    assert abs(got.max_abs_diff - ref.max_abs_diff) < 1e-6
    assert abs(got.max_kl_proxy - ref.max_kl_proxy) < 1e-5


@requires_cuda
def test_mode_switch_off_audit_strict_end_to_end():
    torch.manual_seed(99)
    # Separate projections model independent trainer and rollout forwards on a fixed fixture.
    hidden = torch.randn((32, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((128, 20480), device="cuda", dtype=torch.bfloat16)
    logits = hidden @ weight
    toks = torch.randint(0, 20480, (32,), device="cuda", dtype=torch.int64)
    rollout_logp, _ = independent_selected_logp(hidden @ weight, toks)

    # 1. OFF mode -> passthrough
    with miles_k31_mode_context("off", "moonshotai/Kimi-K3.1-Pro") as sw:
        prov = sw.audit_step_logprobs(
            trainer_logits=logits, token_ids=toks, rollout_logp=rollout_logp
        )
        assert prov.passthrough is True and prov.logp_audit is None

    # 2. STRICT mode aligned -> passes 0-bit diff with independent recompute verified
    with miles_k31_mode_context("strict", "moonshotai/Kimi-K3.1-Pro") as sw:
        prov = sw.audit_step_logprobs(
            trainer_logits=logits, token_ids=toks, rollout_logp=rollout_logp
        )
        assert prov.k31_active is True and prov.strict_gate_passed is True
        assert prov.logp_audit["bitwise_mismatches"] == 0
        assert prov.logp_audit["independent_storage_verified"] is True

        # Fallback rejected fail-closed in STRICT mode
        with pytest.raises(MilesModeSwitchError):
            sw.record_fallback("dsa_sparse_attn", "fallback_to_eager")

    # 3. STRICT mode with drifted rollout logp -> fail-closed!
    drifted = rollout_logp.clone()
    drifted[10] += 1e-3
    with miles_k31_mode_context("strict", "moonshotai/Kimi-K3.1-Pro") as sw:
        with pytest.raises(MilesModeSwitchError):
            sw.audit_step_logprobs(trainer_logits=logits, token_ids=toks, rollout_logp=drifted)

    # 4. AUDIT mode with drifted rollout logp + fallback -> reports without crashing
    with miles_k31_mode_context("audit", "moonshotai/Kimi-K3.1-Pro") as sw:
        sw.record_fallback("dsa_sparse_attn", "audit_only_fallback")
        prov = sw.audit_step_logprobs(trainer_logits=logits, token_ids=toks, rollout_logp=drifted)
        assert prov.k31_active is True and prov.strict_gate_passed is False
        assert prov.fallback_events == 1
        assert prov.logp_audit["bitwise_mismatches"] == 1
        assert prov.logp_audit["first_bad_token"] == 10


@requires_cuda
def test_offset_alias_and_reference_ids():
    x = torch.arange(6, dtype=torch.float32, device="cuda")
    for compare in (compare_independent_logprobs, compare_independent_logprobs_ref):
        with pytest.raises(MilesModeSwitchError, match="aliases"):
            compare(x[1:], x[:-1])
        with pytest.raises(MilesModeSwitchError, match="active_mask"):
            compare(x, x.clone(), x[:1])
    ids = torch.tensor([1, 0], dtype=torch.int32)
    got, _ = independent_selected_logp(x.view(2, 3), ids, use_cuda_kernel=False)
    ref, _ = independent_selected_logp(x.view(2, 3), ids)
    torch.testing.assert_close(got, ref)
    assert not is_k31_model_family("test/kimi-k3.10")
