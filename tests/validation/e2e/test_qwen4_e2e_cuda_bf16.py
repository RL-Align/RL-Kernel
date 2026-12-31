# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unit tests for Qwen4-35B-A3B CUDA BF16 E2E acceptance harness (QW4-61)."""

from __future__ import annotations

import copy
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.e2e.qwen4_perf import _ACTOR_FIELDS, _VLLM_FIELDS
from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair

REPO_ROOT = Path(__file__).resolve().parents[3]
HARNESS_DIR = REPO_ROOT / "scripts" / "verl_e2e_qwen4"


def _load_harness():
    spec = importlib.util.spec_from_file_location("qw4_61_e2e_harness", HARNESS_DIR / "harness.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


harness = _load_harness()

_SHA = "a" * 64


def _pair(
    *,
    kv_fp4: bool = True,
    rollout_kv_fp4: bool | None = None,
    expert_dtype: str = "bfloat16",
    gdn_state_dtype: str = "float32",
    kv_recipe_id: str | None = None,
    backend: str = "cuda",
    monokernel: str = "disabled",
) -> PrecisionPair:
    r_kv = kv_fp4 if rollout_kv_fp4 is None else rollout_kv_fp4
    recipe = harness.DEFAULT_KV_RECIPE_ID if kv_recipe_id is None else kv_recipe_id
    train = Endpoint(
        kv_fp4=kv_fp4,
        kv_recipe_id=recipe if kv_fp4 else None,
        gdn_state_dtype=gdn_state_dtype,
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256=_SHA,
    )
    rollout = Endpoint(
        kv_fp4=r_kv,
        kv_recipe_id=recipe if r_kv else None,
        gdn_state_dtype=gdn_state_dtype,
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
        backend=backend,
        monokernel=monokernel,
    )


def _spec(
    arm: str,
    engine: str,
    pair: PrecisionPair | None = None,
    *,
    rollout_corr: bool = False,
    qsa_replay: bool = True,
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
        qsa_replay_enabled=qsa_replay,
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
    assert res["valid"] is True
    assert res["profile"] == "BF16_KV_FP4_OFF"
    assert res["diagnostic_only"] is True
    assert res["release_gate"] is False


def test_validate_ab_pair_rejects_mismatches_and_lowbit_experts():
    # Parallelism mismatch
    with pytest.raises(ValueError, match="parallelism.sp"):
        harness.validate_ab_pair(_spec("A", "veomni", sp=2), _spec("B", "rlkernel", sp=1))

    # QSA replay mismatch (symmetric)
    with pytest.raises(ValueError, match="qsa_replay_enabled"):
        harness.validate_ab_pair(
            _spec("A", "veomni", qsa_replay=True),
            _spec("B", "rlkernel", qsa_replay=False),
        )

    # Rollout correction disallowed on both arms
    with pytest.raises(ValueError, match="rollout correction"):
        harness.validate_ab_pair(_spec("A", "veomni", rollout_corr=True), _spec("B", "rlkernel"))
    with pytest.raises(ValueError, match="rollout correction"):
        harness.validate_ab_pair(_spec("A", "veomni"), _spec("B", "rlkernel", rollout_corr=True))

    # Full PrecisionPair equality catches same-profile endpoint/recipe/backend mismatches
    p_fp32_gdn = _pair(gdn_state_dtype="float32")
    p_bf16_gdn = _pair(gdn_state_dtype="bfloat16")
    with pytest.raises(ValueError, match="precision mismatch"):
        harness.validate_ab_pair(
            _spec("A", "veomni", p_fp32_gdn),
            _spec("B", "rlkernel", p_bf16_gdn),
        )
    p_other_recipe = _pair(kv_recipe_id="e4m3-per16/other-v2")
    with pytest.raises(ValueError, match="precision mismatch"):
        harness.validate_ab_pair(
            _spec("A", "veomni", p_fp32_gdn),
            _spec("B", "rlkernel", p_other_recipe),
        )
    p_rocm_mono = _pair(backend="rocm", monokernel="verified")
    with pytest.raises(ValueError, match="precision mismatch"):
        harness.validate_ab_pair(
            _spec("A", "veomni", p_fp32_gdn),
            _spec("B", "rlkernel", p_rocm_mono),
        )
    # Homogeneous non-CUDA backend/monokernel pair also rejected by QW4-61 CUDA gate
    with pytest.raises(ValueError, match="requires CUDA backend"):
        harness.validate_ab_pair(
            _spec("A", "veomni", p_rocm_mono),
            _spec("B", "rlkernel", p_rocm_mono),
        )

    # MXFP4 and MXFP8 rollout experts rejected
    for expert_dtype in ("mxfp4", "mxfp8"):
        p_lowbit = _pair(expert_dtype=expert_dtype)
        with pytest.raises(ValueError, match="comparison_only"):
            harness.validate_ab_pair(
                _spec("A", "veomni", p_lowbit), _spec("B", "rlkernel", p_lowbit)
            )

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

    # Numerically equal but bitwise distinct signed zeros must still fail
    z_pos = torch.tensor([0.0], dtype=torch.float32)
    z_neg = torch.tensor([-0.0], dtype=torch.float32)
    r_zero = harness.evaluate_teacher_forced_parity(z_pos, z_neg)
    assert r_zero.strict_pass is False
    assert r_zero.bit_mismatch_count == 1

    # Non-contiguous strided 1D slices must not fail reinterpret view(torch.int32)
    r_strided = harness.evaluate_teacher_forced_parity(a[::2], b[::2])
    assert r_strided.strict_pass is False
    assert r_strided.bit_mismatch_count == 1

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

    # Unclamped float64 k3 KL preserves drift magnitude up to float64 overflow (~709.78)
    r_large = harness.evaluate_teacher_forced_parity(
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([-25.0], dtype=torch.float32),
    )
    assert math.isfinite(r_large.k3_kl)
    assert r_large.k3_kl == pytest.approx(math.exp(25.0) - 1.0 - 25.0, rel=1e-6)
    r_701 = harness.evaluate_teacher_forced_parity(
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([-701.0], dtype=torch.float32),
    )
    assert math.isfinite(r_701.k3_kl)
    assert r_701.k3_kl == pytest.approx(math.exp(701.0) - 1.0 - 701.0, rel=1e-6)
    r_huge = harness.evaluate_teacher_forced_parity(
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([-800.0], dtype=torch.float32),
    )
    assert r_huge.strict_pass is False
    assert math.isinf(r_huge.k3_kl) and r_huge.k3_kl > 0

    # Chosen prompt logprob extraction returns aligned token IDs and fails if token is missing
    good_out = SimpleNamespace(
        prompt_token_ids=[10, 20, 30],
        prompt_logprobs=[
            None,
            {20: SimpleNamespace(logprob=-0.5)},
            {30: SimpleNamespace(logprob=-1.25)},
        ],
    )
    ids, vals = harness._extract_prompt_logprobs(good_out)
    assert ids == [20, 30]
    assert vals == [-0.5, -1.25]

    missing_out = SimpleNamespace(
        prompt_token_ids=[10, 20],
        prompt_logprobs=[None, {99: SimpleNamespace(logprob=-0.1)}],
    )
    with pytest.raises(ValueError, match="missing chosen token 20"):
        harness._extract_prompt_logprobs(missing_out)

    # Missing/None entries after position 0 must fail so repeated IDs cannot hide misalignment
    none_out = SimpleNamespace(
        prompt_token_ids=[10, 20, 20],
        prompt_logprobs=[None, None, {20: SimpleNamespace(logprob=-0.3)}],
    )
    with pytest.raises(ValueError, match="missing prompt_logprobs entry at position 1"):
        harness._extract_prompt_logprobs(none_out)

    short_out = SimpleNamespace(
        prompt_token_ids=[10, 20, 20],
        prompt_logprobs=[None, {20: SimpleNamespace(logprob=-0.3)}],
    )
    with pytest.raises(ValueError, match="missing prompt_logprobs entry at position 2"):
        harness._extract_prompt_logprobs(short_out)


def test_summarize_ab_perf_threshold():
    a = [harness.StepPerfMetrics(1, 10.0, 6.0, 1.0, 2.5, 0.5, 1000, 60.0)]
    b_fast = [harness.StepPerfMetrics(1, 10.5, 6.2, 1.1, 2.7, 0.5, 1000, 62.0)]
    res_ok = harness.summarize_ab_perf(a, b_fast)
    assert res_ok["meets_90pct_planning_threshold"] is True
    assert res_ok["path_b_vs_a_throughput_ratio"] == pytest.approx(10.0 / 10.5)

    b_slow = [harness.StepPerfMetrics(1, 12.5, 7.5, 1.5, 3.0, 0.5, 1000, 65.0)]
    res_low = harness.summarize_ab_perf(a, b_slow)
    assert res_low["meets_90pct_planning_threshold"] is False

    # Multi-step total-token / total-time aggregation (not unweighted per-step ratio mean)
    a_multi = [
        harness.StepPerfMetrics(1, 10.0, 6.0, 1.0, 2.5, 0.5, 1000, 60.0),
        harness.StepPerfMetrics(2, 10.0, 6.0, 1.0, 2.5, 0.5, 3000, 62.0),
    ]
    b_multi = [
        harness.StepPerfMetrics(1, 20.0, 12.0, 2.0, 5.0, 1.0, 1000, 61.0),
        harness.StepPerfMetrics(2, 10.0, 6.0, 1.0, 2.5, 0.5, 3000, 63.0),
    ]
    res_multi = harness.summarize_ab_perf(a_multi, b_multi)
    assert res_multi["path_a"]["throughput_tok_per_s"] == pytest.approx(4000.0 / 20.0)
    assert res_multi["path_b"]["throughput_tok_per_s"] == pytest.approx(4000.0 / 30.0)
    assert res_multi["path_b_vs_a_throughput_ratio"] == pytest.approx(20.0 / 30.0)
    assert res_multi["meets_90pct_planning_threshold"] is False

    # Unequal step counts rejected
    with pytest.raises(ValueError, match="equal step counts"):
        harness.summarize_ab_perf(a, b_fast + b_slow)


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
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    path_a_lines = [line for line in lines if "[path_a]" in line]
    path_b_lines = [line for line in lines if "[path_b]" in line]
    assert len(path_a_lines) == 1
    assert len(path_b_lines) == 1
    path_a_line, path_b_line = path_a_lines[0], path_b_lines[0]

    assert "trainer.seed=" not in proc.stdout
    assert "actor_rollout_ref.rollout.kv_cache_dtype=" not in proc.stdout
    assert "actor_rollout_ref.actor.use_remove_padding=" not in proc.stdout
    assert "actor_rollout_ref.model.use_remove_padding=True" in path_a_line
    assert "actor_rollout_ref.model.use_remove_padding=True" in path_b_line
    assert "model_engine=veomni" in path_a_line
    assert "model_engine=rlkernel" in path_b_line
    assert "RL_KERNEL_QWEN4_ROLLOUT=0" in path_a_line
    assert "RL_KERNEL_QWEN4_ROLLOUT=strict" not in path_a_line
    assert "RL_KERNEL_QWEN4_ROLLOUT=strict" in path_b_line
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.55" in path_a_line
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.55" in path_b_line
    for engine, line in (("veomni", path_a_line), ("rlkernel", path_b_line)):
        assert f"actor_rollout_ref.actor.{engine}.seed=42" in line
        assert f"actor_rollout_ref.actor.{engine}.fsdp_size=8" in line
        assert f"actor_rollout_ref.actor.{engine}.param_offload=true" in line
        assert f"actor_rollout_ref.actor.{engine}.optimizer_offload=true" in line
        assert f"actor_rollout_ref.actor.{engine}.ulysses_parallel_size=2" in line
        assert f"actor_rollout_ref.actor.{engine}.expert_parallel_size=8" in line
        assert f"actor_rollout_ref.actor.{engine}.ple_parallel_size=8" in line
        assert f"actor_rollout_ref.actor.{engine}.freeze_ple_embeddings=true" in line
        assert f"actor_rollout_ref.actor.{engine}.router_replay.mode=R3" in line
    assert "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=nvfp4" in path_a_line
    assert "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=nvfp4" in path_b_line
    assert "actor_rollout_ref.rollout.disable_log_stats=false" in path_a_line
    assert "actor_rollout_ref.rollout.disable_log_stats=false" in path_b_line
    assert proc.stdout.count("data.train_batch_size=64") == 2
    assert proc.stdout.count("actor_rollout_ref.actor.ppo_mini_batch_size=64") == 2
    assert proc.stdout.count("actor_rollout_ref.rollout.n=8") == 2

    # Preflight forwards FSDP/EP/SP/PLE/TP topology flags
    pre_env = dict(os.environ)
    pre_env.update(
        {
            "DRY_RUN": "1",
            "STAGE": "preflight",
            "EP_SIZE": "8",
            "SP_SIZE": "2",
            "PLE_PARALLEL_SIZE": "8",
            "ROLLOUT_TP_SIZE": "4",
        }
    )
    pre_proc = subprocess.run(
        ["bash", str(script)], env=pre_env, capture_output=True, text=True, check=True
    )
    for flag in (
        "--fsdp-size 8",
        "--ep-size 8",
        "--sp-size 2",
        "--ple-parallel-size 8",
        "--tp-size 4",
    ):
        assert flag in pre_proc.stdout


def test_qw4_07_recipe_and_qw4_53_strict_gate_integration():
    assert harness.DEFAULT_KV_RECIPE_ID == "e4m3-per16/vllm-90d317c0"

    wv = {
        "trainer_mode": "sync_colocate",
        "actor_weight_version": 1,
        "rollout_weight_version": 1,
        "refit_acked": True,
        "actor_weight_sha256": _SHA,
        "rollout_weight_sha256": _SHA,
    }
    a = torch.tensor([-1.5, -0.25, -3.0, -0.5], dtype=torch.float32)

    # Default require_traces=True rejects empty layer traces and passes valid traces
    r_no_traces = harness.evaluate_strict_gate_with_qw4_53(
        rollout_logprobs=a,
        actor_logprobs=a.clone(),
        weight_version=wv,
        precision_pair=_pair(),
    )
    assert r_no_traces["passed"] is False

    trace = harness.LayerTraceRecord(
        layer_id=3,
        layer_type="qsa",
        sublayer="attn",
        hc_stream=0,
        tensor_role="attn_out",
        requested_backend="cuda",
        actual_backend="cuda",
        kernel_id="qsa_nvfp4_v1",
        fallback_used=False,
        tensor_hash="d" * 64,
        qsa_selected_block_hash="e" * 64,
        kv_fp4_scale_hash="f" * 64,
    )
    r_traced = harness.evaluate_strict_gate_with_qw4_53(
        rollout_logprobs=a,
        actor_logprobs=a.clone(),
        weight_version=wv,
        rollout_traces=[trace],
        actor_traces=[trace],
        precision_pair=_pair(),
    )
    assert r_traced["passed"] is True
    assert len(r_traced["layers"]) == 1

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

    # Exercise QW4-65 compare() integration on a valid paired payload
    vllm_cfg = {k: "placeholder" for k in _VLLM_FIELDS}
    vllm_cfg["kv_cache_dtype"] = "nvfp4"
    vllm_cfg["kv_cache_dtype_skip_layers"] = []
    config = {
        "gpus": ["H20-0", "H20-1"],
        "revisions": {"verl": "73b8661"},
        "layout": {"ep": 2, "sp": 1, "ple": 2, "tp": 2},
        "sampling": {"temperature": 1.0},
        "grpo": {"train_batch_size": 8},
        "environment": {"cuda": "13.0"},
        "vllm": [vllm_cfg],
        "nvml_poll_ms": 100,
        "precision": _pair().to_dict(),
        "r3": True,
        "mtp": False,
    }
    actor_settings = {k: False for k in _ACTOR_FIELDS}
    actor_settings.update(
        {
            "router_replay": "R3",
            "fsdp_size": 2,
            "ulysses_parallel_size": 1,
            "expert_parallel_size": 2,
            "ple_parallel_size": 2,
            "freeze_ple_embeddings": True,
            "frozen_ple_dtype": "bfloat16",
        }
    )
    req = {
        "prompt_sha256": "c" * 64,
        "prompt_tokens": 4,
        "output_tokens": 6,
        "prefill_s": 0.1,
        "decode_s": 0.5,
    }
    native = {
        "engine": "veomni",
        "config": config,
        "actor_settings": actor_settings,
        "steps": [
            {
                "step": 1,
                "tokens": 10,
                "seconds": 2.0,
                "peak_bytes": [10 * 2**30, 10 * 2**30],
                "device_bytes": [12 * 2**30, 12 * 2**30],
                "concurrency": [1],
                "requests": [req],
            }
        ],
    }
    rlk = {
        "engine": "rlkernel",
        "config": copy.deepcopy(config),
        "actor_settings": copy.deepcopy(actor_settings),
        "steps": [
            {
                "step": 1,
                "tokens": 10,
                "seconds": 2.5,
                "peak_bytes": [11 * 2**30, 11 * 2**30],
                "device_bytes": [13 * 2**30, 13 * 2**30],
                "concurrency": [1],
                "requests": [copy.deepcopy(req)],
            }
        ],
    }
    cmp = harness.compare_with_qw4_65(native, rlk)
    assert cmp["throughput_ratio"] == pytest.approx(2.0 / 2.5)
    assert cmp["actor_peak_delta_gib"] == pytest.approx(1.0)
