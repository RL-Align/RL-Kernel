# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unit tests for Qwen4-35B-A3B CUDA BF16 E2E acceptance harness (QW4-61)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
HARNESS_DIR = REPO_ROOT / "scripts" / "verl_e2e_qwen4"
sys.path.insert(0, str(HARNESS_DIR))

import harness  # noqa: E402

from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair  # noqa: E402

_SHA = "a" * 64


def _pair(
    *,
    kv_fp4: bool = True,
    rollout_kv_fp4: bool | None = None,
    expert_dtype: str = "bfloat16",
) -> PrecisionPair:
    r_kv = kv_fp4 if rollout_kv_fp4 is None else rollout_kv_fp4
    train = Endpoint(
        kv_fp4=kv_fp4,
        kv_recipe_id=harness.DEFAULT_KV_RECIPE_ID if kv_fp4 else None,
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256=_SHA,
    )
    rollout = Endpoint(
        kv_fp4=r_kv,
        kv_recipe_id=harness.DEFAULT_KV_RECIPE_ID if r_kv else None,
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256=_SHA,
    )
    return PrecisionPair(
        train=train,
        rollout=rollout,
        rollout_expert_dtype=expert_dtype,
        backend="cuda",
        monokernel="disabled",
    )


def _spec(
    arm: str,
    engine: str,
    pair: PrecisionPair | None = None,
    *,
    rollout_corr: bool = False,
    sp: int = 2,
) -> harness.MatchSpec:
    return harness.MatchSpec(
        arm_name=arm,
        model_engine=engine,
        checkpoint_sha256=_SHA,
        grpo_config={"lr": 1e-6, "group_size": 8, "seed": 42},
        parallelism={"fsdp": 8, "ep": 8, "sp": sp, "ple": 8, "tp": 4},
        prompt_set_sha256="b" * 64,
        sampling={"temperature": 1.0, "top_k": 20, "top_p": 0.95},
        precision=_pair() if pair is None else pair,
        rollout_correction_enabled=rollout_corr,
        r3_replay_enabled=True,
    )


def test_validate_ab_pair_accepts_matched_release_profile():
    res = harness.validate_ab_pair(_spec("A", "veomni"), _spec("B", "rlkernel"))
    assert res["valid"] is True
    assert res["profile"] == "BF16_KV_FP4"
    assert res["release_gate"] is True


def test_validate_ab_pair_diagnostic_kv_fp4_off():
    p_off = _pair(kv_fp4=False)
    with pytest.raises(ValueError, match="requires release profile BF16_KV_FP4"):
        harness.validate_ab_pair(_spec("A", "veomni", p_off), _spec("B", "rlkernel", p_off))
    res = harness.validate_ab_pair(
        _spec("A", "veomni", p_off),
        _spec("B", "rlkernel", p_off),
        require_release_profile=False,
    )
    assert res["diagnostic_only"] is True
    assert res["release_gate"] is False


def test_validate_ab_pair_rejects_mismatches_and_lowbit_experts():
    # Parallelism mismatch
    with pytest.raises(ValueError, match="parallelism.sp"):
        harness.validate_ab_pair(_spec("A", "veomni", sp=2), _spec("B", "rlkernel", sp=1))

    # Rollout correction disallowed on strict Path B
    with pytest.raises(ValueError, match="rollout correction"):
        harness.validate_ab_pair(_spec("A", "veomni"), _spec("B", "rlkernel", rollout_corr=True))

    # MXFP4 / MXFP8 rollout experts rejected
    p_mxfp4 = _pair(expert_dtype="mxfp4")
    with pytest.raises(ValueError, match="comparison_only"):
        harness.validate_ab_pair(_spec("A", "veomni", p_mxfp4), _spec("B", "rlkernel", p_mxfp4))

    # One-sided KV-FP4 (MIXED_APPROX) rejected
    p_mixed = _pair(kv_fp4=True, rollout_kv_fp4=False)
    with pytest.raises(ValueError, match="MIXED_APPROX"):
        harness.validate_ab_pair(_spec("A", "veomni", p_mixed), _spec("B", "rlkernel", p_mixed))


def test_evaluate_teacher_forced_parity():
    a = torch.tensor([-1.5, -0.25, -3.0, -0.5], dtype=torch.float32)
    r_ok = harness.evaluate_teacher_forced_parity(a, a.clone())
    assert r_ok.strict_pass is True
    assert r_ok.bit_mismatch_count == 0
    assert r_ok.k3_kl == 0.0

    # 1-ULP FP32 difference must fail strict bitwise gate
    b = a.clone()
    b[0] = torch.nextafter(b[0], torch.tensor(0.0, dtype=torch.float32))
    r_ulp = harness.evaluate_teacher_forced_parity(a, b)
    assert r_ulp.strict_pass is False
    assert r_ulp.bit_mismatch_count == 1
    assert r_ulp.mismatch_rate == pytest.approx(0.25)

    # Rollout correction flag prevents claiming strict pass even with 0 mismatch
    r_corr = harness.evaluate_teacher_forced_parity(a, a.clone(), rollout_correction_applied=True)
    assert r_corr.strict_pass is False
    assert r_corr.rollout_correction_applied is True

    # NaN rejected
    c = a.clone()
    c[1] = float("nan")
    r_nan = harness.evaluate_teacher_forced_parity(a, c)
    assert r_nan.all_finite is False
    assert r_nan.strict_pass is False


def test_summarize_ab_perf_threshold():
    a = [harness.StepPerfMetrics(1, 10.0, 6.0, 1.0, 2.5, 0.5, 1000, 60.0)]
    b_fast = [harness.StepPerfMetrics(1, 10.5, 6.2, 1.1, 2.7, 0.5, 1000, 62.0)]
    res_ok = harness.summarize_ab_perf(a, b_fast)
    assert res_ok["meets_90pct_planning_threshold"] is True
    assert res_ok["path_b_vs_a_throughput_ratio"] == pytest.approx(10.0 / 10.5)

    b_slow = [harness.StepPerfMetrics(1, 12.5, 7.5, 1.5, 3.0, 0.5, 1000, 65.0)]
    res_low = harness.summarize_ab_perf(a, b_slow)
    assert res_low["meets_90pct_planning_threshold"] is False


def test_launcher_dry_run_both_arms():
    assert harness.PINNED_VERL_REVISION == "73b8661"
    script = HARNESS_DIR / "run_qwen4_e2e_ab.sh"
    env = dict(os.environ)
    env.update(
        {
            "DRY_RUN": "1",
            "STAGE": "ab_10step",
            "ARM": "both",
            "KV_FP4": "on",
        }
    )
    proc = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, check=True
    )
    assert "trainer.seed=" not in proc.stdout
    assert "actor_rollout_ref.rollout.kv_cache_dtype=" not in proc.stdout
    assert "model_engine=veomni" in proc.stdout
    assert "model_engine=rlkernel" in proc.stdout
    assert "RL_KERNEL_QWEN4_ROLLOUT=strict" in proc.stdout
    for engine in ("veomni", "rlkernel"):
        assert f"actor_rollout_ref.actor.{engine}.seed=42" in proc.stdout
        assert f"actor_rollout_ref.actor.{engine}.param_offload=true" in proc.stdout
        assert f"actor_rollout_ref.actor.{engine}.optimizer_offload=true" in proc.stdout
        assert f"actor_rollout_ref.actor.{engine}.ulysses_parallel_size=2" in proc.stdout
        assert f"actor_rollout_ref.actor.{engine}.expert_parallel_size=8" in proc.stdout
        assert f"actor_rollout_ref.actor.{engine}.ple_parallel_size=8" in proc.stdout
        assert f"actor_rollout_ref.actor.{engine}.freeze_ple_embeddings=true" in proc.stdout
        assert f"actor_rollout_ref.actor.{engine}.router_replay.mode=R3" in proc.stdout
    assert "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=nvfp4" in proc.stdout
    assert "actor_rollout_ref.rollout.disable_log_stats=false" in proc.stdout
    assert proc.stdout.count("data.train_batch_size=64") == 2
    assert proc.stdout.count("actor_rollout_ref.actor.ppo_mini_batch_size=64") == 2
    assert proc.stdout.count("actor_rollout_ref.rollout.n=8") == 2


def test_qw4_07_recipe_and_qw4_53_strict_gate_integration():
    assert harness.DEFAULT_KV_RECIPE_ID == "e4m3-per16/vllm-90d317c0"
    assert callable(harness.compare_with_qw4_65)

    wv = {
        "trainer_mode": "sync_colocate",
        "actor_weight_version": 1,
        "rollout_weight_version": 1,
        "refit_acked": True,
        "actor_weight_sha256": _SHA,
        "rollout_weight_sha256": _SHA,
    }
    a = torch.tensor([-1.5, -0.25, -3.0, -0.5], dtype=torch.float32)
    r_ok = harness.evaluate_strict_gate_with_qw4_53(
        rollout_logprobs=a,
        actor_logprobs=a.clone(),
        weight_version=wv,
        precision_pair=_pair(),
        require_traces=False,
    )
    assert r_ok["passed"] is True
    assert r_ok["logprobs"]["mismatch_count"] == 0

    b = a.clone()
    b[0] = torch.nextafter(b[0], torch.tensor(0.0, dtype=torch.float32))
    r_fail = harness.evaluate_strict_gate_with_qw4_53(
        rollout_logprobs=b,
        actor_logprobs=a,
        weight_version=wv,
        precision_pair=_pair(),
        require_traces=False,
    )
    assert r_fail["passed"] is False
    assert r_fail["logprobs"]["mismatch_count"] == 1
