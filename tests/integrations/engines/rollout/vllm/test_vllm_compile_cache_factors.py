# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unit tests for vLLM AOT/torch.compile cache factor isolation."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import threading
from contextlib import contextmanager
from types import MappingProxyType, ModuleType, SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.runtime.plan import IntegrationPlan


def _hash_factors(factors: object) -> str:
    payload = json.dumps(factors, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _install_fake_vllm_envs(monkeypatch, compile_factors_fn):
    vllm_pkg = ModuleType("vllm")
    vllm_envs = ModuleType("vllm.envs")
    if compile_factors_fn is not None:
        vllm_envs.compile_factors = compile_factors_fn
    vllm_pkg.envs = vllm_envs
    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.envs", vllm_envs)
    return vllm_envs


def _stub_common_install_hooks(monkeypatch, *, platform: str) -> None:
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: platform == "npu")
    monkeypatch.setattr(
        torch.version,
        "hip",
        "6.4.0" if platform == "rocm" else None,
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_attention.install_ascend_attention",
        lambda _integration: lambda: None,
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_qk.install_ascend_qk",
        lambda _integration: lambda: None,
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_block_norm.install_ascend_block_norm",
        lambda _integration: lambda: None,
    )
    monkeypatch.setattr("rl_engine.backends.ascend.gemm.det_gemm.DetGemmAscendOp", object)
    monkeypatch.setattr(vllm_runtime, "_install_flash_attn_ops_compatibility", lambda: None)
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.memory.patch_weight_pool",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.sampling_support.install_capture",
        lambda: None,
    )
    monkeypatch.setattr(vllm_runtime, "_patch_qwen3_strict_model", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_rocm_weight_cache_refresh", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen3_layer_alignment_diagnostics", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_rocm_top_p_scan", lambda _integration: None)
    monkeypatch.setattr(vllm_runtime, "_patch_tokens_api_top_logprobs", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_register_attention_backend", lambda _integration: None)
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_worker_sampler",
        lambda _integration, *, strict_linear_logp: None,
    )
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_lm_head_padding", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_strict_lm_head_linear", lambda **_kwargs: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_compute_logits", lambda _integration: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda _integration: None)
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_sampler",
        lambda _integration, *, strict_linear_logp: None,
    )


@pytest.fixture(autouse=True)
def _clean_vllm_integration_state():
    clear_active_integration("vllm")
    try:
        yield
    finally:
        active = get_active_integration("vllm")
        if isinstance(active, VllmIntegration):
            active.uninstall()
        clear_active_integration("vllm")


@pytest.mark.parametrize("platform", ["cuda", "rocm", "npu"])
def test_native_vs_installed_compile_factors_produce_distinct_keys(monkeypatch, platform):
    base_factors = {"VLLM_USE_V1": "1", "VLLM_ATTENTION_BACKEND": "FLASH_ATTN"}

    def original():
        return dict(base_factors)

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform=platform)

    native_factors = vllm_envs.compile_factors()
    native_hash = _hash_factors(native_factors)

    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    )
    try:
        installed_factors = vllm_envs.compile_factors()
        installed_hash = _hash_factors(installed_factors)
        assert installed_factors != native_factors
        assert installed_hash != native_hash
        assert installed_factors["VLLM_USE_V1"] == "1"
        raw_profile = installed_factors[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY]
        assert isinstance(raw_profile, str)
        profile = json.loads(raw_profile)
        assert profile["platform"] == platform
        assert profile["plan"] == {
            "attention": {"case_id": "R/R", "rollout": "rl_kernel"},
            "ffn": {"case_id": "R/R", "rollout": "rl_kernel"},
            "logp": {"case_id": "R/R", "rollout": "rl_kernel"},
        }
    finally:
        integration.uninstall()

    assert vllm_envs.compile_factors is original
    assert _hash_factors(vllm_envs.compile_factors()) == native_hash


def test_different_rollout_plans_produce_distinct_keys(monkeypatch):
    def original():
        return {"VLLM_USE_V1": "1"}

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    plans = [
        IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R"),
        IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R"),
        IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P"),
        IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="P/P"),
        IntegrationPlan.from_case_ids(attention="P/P", ffn="R/R", logp="P/P"),
        IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="R/R"),
    ]
    hashes = []
    for plan in plans:
        integration = vllm_runtime.install_vllm_integration(plan)
        try:
            hashes.append(_hash_factors(vllm_envs.compile_factors()))
        finally:
            integration.uninstall()

    assert len(set(hashes)) == len(plans)
    assert vllm_envs.compile_factors is original


@pytest.mark.parametrize(
    ("env_name", "value_a", "value_b"),
    [
        ("RL_KERNEL_DET_GEMM_BACKEND", "sm90", "cublaslt_nosplitk"),
        ("RL_KERNEL_STRICT_CANONICAL_TP", "4", "8"),
        ("RL_KERNEL_ROCM_FIXED_PAGED_TILE", "0", "1"),
        ("RL_KERNEL_ROCM_ATTENTION_BACKEND", "ck", "aiter"),
        ("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", "152064", "152576"),
        ("RL_KERNEL_LOGPROB_NUM_VOCAB_TILES", "4", "8"),
        ("RL_KERNEL_LINEAR_LOGP_FUSED_BWD_PRECISION", "fp32", "bf16"),
        ("RL_KERNEL_LINEAR_LOGP_STREAMING_BWD_VOCAB_TILE", "2048", "4096"),
        ("RL_KERNEL_FUTURE_CUSTOM_KERNEL_FLAG", "v1", "v2"),
        ("RL_KERNEL_MODE", "strict", "relaxed"),
        ("CUBLAS_WORKSPACE_CONFIG", ":16:8", ":4096:8"),
    ],
)
def test_toggling_backend_kernel_env_vars_produces_distinct_keys(
    monkeypatch, env_name, value_a, value_b
):
    def original():
        return {"VLLM_USE_V1": "1"}

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    monkeypatch.delenv(env_name, raising=False)
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    )
    try:
        unset_hash = _hash_factors(vllm_envs.compile_factors())
        monkeypatch.setenv(env_name, value_a)
        hash_a = _hash_factors(vllm_envs.compile_factors())
        monkeypatch.setenv(env_name, value_b)
        hash_b = _hash_factors(vllm_envs.compile_factors())
        assert len({unset_hash, hash_a, hash_b}) == 3
    finally:
        integration.uninstall()


def test_deterministic_cache_hit_and_non_mutation_of_original_dict(monkeypatch):
    shared_original_dict = {"VLLM_USE_V1": "1", "VLLM_ENABLE_INDUCTOR": "1"}

    def original():
        return shared_original_dict

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    )
    try:
        first = vllm_envs.compile_factors()
        second = vllm_envs.compile_factors()

        # Volatile paths / logging / telemetry / seed / network flags must not break cache hits.
        monkeypatch.setenv("RL_KERNEL_READBACK_DIR", "/tmp/run-1")
        monkeypatch.setenv("RL_KERNEL_ALIGNMENT_DIAGNOSTICS_DIR", "/tmp/diag-1")
        monkeypatch.setenv("RL_KERNEL_LOG_STREAM", "stderr")
        monkeypatch.setenv("RL_KERNEL_ROUTE_REPORT", "0")
        monkeypatch.setenv("RL_KERNEL_ROUTE_REPORT_ALL_RANKS", "1")
        monkeypatch.setenv("RL_KERNEL_RUN_ID", "run-abc-123")
        monkeypatch.setenv("RL_KERNEL_SEED", "42")
        monkeypatch.setenv("RL_KERNEL_ROLLOUT_SEED", "99")
        monkeypatch.setenv("RL_KERNEL_ROOT", "/workspace/a")
        monkeypatch.setenv("RL_KERNEL_DSV4_DUMP", "/tmp/dump-a")
        monkeypatch.setenv("RL_KERNEL_CUSTOM_DEBUG", "1")
        monkeypatch.setenv("RL_KERNEL_CUSTOM_TRACE", "1")
        monkeypatch.setenv("RL_KERNEL_CUSTOM_PORT", "29500")
        monkeypatch.setenv("RL_KERNEL_CUSTOM_HOST", "node-01")
        monkeypatch.setenv("RL_KERNEL_CUSTOM_TIMEOUT", "60")
        monkeypatch.setenv("RL_KERNEL_VLLM_TEMPERATURE", "0.7")
        monkeypatch.setenv("RANK", "3")
        monkeypatch.setenv("LOCAL_RANK", "3")
        third = vllm_envs.compile_factors()
        monkeypatch.setenv("RL_KERNEL_VLLM_TEMPERATURE", "1.0")
        third_temp_changed = vllm_envs.compile_factors()

        assert first == second == third == third_temp_changed
        assert _hash_factors(first) == _hash_factors(second) == _hash_factors(third)
        assert _hash_factors(third) == _hash_factors(third_temp_changed)

        # Shared dict returned by original() must never be mutated.
        assert shared_original_dict == {"VLLM_USE_V1": "1", "VLLM_ENABLE_INDUCTOR": "1"}
        assert vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY not in shared_original_dict

        # Mutating caller-owned result must not corrupt subsequent calls.
        second_snapshot = copy.deepcopy(second)
        first["VLLM_USE_V1"] = "mutated"
        first[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY] = "corrupted"
        fourth = vllm_envs.compile_factors()
        assert fourth == second_snapshot
    finally:
        integration.uninstall()


def test_guarded_uninstall_preserves_external_wrapper(monkeypatch):
    def original():
        return {"VLLM_USE_V1": "1"}

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    )
    rlk_wrapper = vllm_envs.compile_factors
    assert rlk_wrapper is not original

    def external_wrapper():
        factors = dict(rlk_wrapper())
        factors["EXTERNAL"] = "keep-me"
        return factors

    vllm_envs.compile_factors = external_wrapper
    before_uninstall = vllm_envs.compile_factors()
    assert vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY in before_uninstall
    assert before_uninstall["EXTERNAL"] == "keep-me"

    integration.uninstall()

    assert vllm_envs.compile_factors is external_wrapper
    assert get_active_integration("vllm") is None
    # Retained RL-Kernel closure must be deactivated and pass straight through to original().
    after_uninstall = vllm_envs.compile_factors()
    assert after_uninstall == {"VLLM_USE_V1": "1", "EXTERNAL": "keep-me"}
    assert vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY not in after_uninstall
    assert rlk_wrapper() == {"VLLM_USE_V1": "1"}
    # Idempotent second uninstall must still preserve external wrapper and deactivated state.
    integration.uninstall()
    assert vllm_envs.compile_factors is external_wrapper
    assert vllm_envs.compile_factors() == {"VLLM_USE_V1": "1", "EXTERNAL": "keep-me"}


@pytest.mark.parametrize("platform", ["cuda", "rocm", "npu"])
def test_mid_install_exception_rolls_back_compile_factors(monkeypatch, platform):
    def original():
        return {"VLLM_USE_V1": "1"}

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform=platform)

    def fail_ffn(_integration):
        assert vllm_envs.compile_factors is not original
        raise RuntimeError("injected FFN patch failure")

    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", fail_ffn)

    with pytest.raises(RuntimeError, match="injected FFN patch failure"):
        vllm_runtime.install_vllm_integration(
            IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/P")
        )

    assert vllm_envs.compile_factors is original
    assert get_active_integration("vllm") is None


def test_repeated_and_nested_install_uninstall_cycles_leave_no_stale_wrappers(monkeypatch):
    call_count = 0

    def original():
        nonlocal call_count
        call_count += 1
        return {"VLLM_USE_V1": "1"}

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    for case in ("P/P", "P/R", "R/R"):
        integration = vllm_runtime.install_vllm_integration(
            IntegrationPlan.from_case_ids(attention=case, ffn=case, logp=case)
        )
        wrapper = vllm_envs.compile_factors
        assert wrapper is not original
        assert getattr(wrapper, "__wrapped__", None) is original
        call_count = 0
        factors = vllm_envs.compile_factors()
        assert call_count == 1
        assert (
            json.loads(factors[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY])["plan"]["attention"][
                "case_id"
            ]
            == case
        )
        integration.uninstall()
        assert vllm_envs.compile_factors is original
        assert get_active_integration("vllm") is None

    # Direct nested patching follows LIFO restore and keeps guarded restore intact.
    integ_outer = VllmIntegration(
        IntegrationPlan.from_case_ids(attention="P/P"), rl_kernel_operators={}
    )
    integ_inner = VllmIntegration(
        IntegrationPlan.from_case_ids(attention="R/R"), rl_kernel_operators={}
    )
    restore_outer = vllm_runtime._patch_vllm_compile_cache_factors(integ_outer)
    wrapper_outer = vllm_envs.compile_factors
    restore_inner = vllm_runtime._patch_vllm_compile_cache_factors(integ_inner)
    wrapper_inner = vllm_envs.compile_factors

    assert (
        json.loads(vllm_envs.compile_factors()[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY])[
            "plan"
        ]["attention"]["case_id"]
        == "R/R"
    )
    # Out-of-order outer restore must not clobber inner wrapper.
    restore_outer()
    assert vllm_envs.compile_factors is wrapper_inner
    # LIFO restore unwinds cleanly back to original.
    restore_inner()
    assert vllm_envs.compile_factors is wrapper_outer
    restore_outer()
    assert vllm_envs.compile_factors is original


def test_missing_or_non_callable_compile_factors_is_noop(monkeypatch):
    _stub_common_install_hooks(monkeypatch, platform="cuda")
    warnings: list[str] = []
    monkeypatch.setattr(
        vllm_runtime.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args if args else str(msg)),
    )

    # Case 1: vllm.envs not importable (silent no-op).
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "vllm.envs", raising=False)
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P")
    )
    integration.uninstall()
    assert warnings == []

    # Case 2: vllm.envs exists without compile_factors attribute (logs warning).
    vllm_envs = _install_fake_vllm_envs(monkeypatch, None)
    assert not hasattr(vllm_envs, "compile_factors")
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P")
    )
    assert not hasattr(vllm_envs, "compile_factors")
    assert len(warnings) == 1
    assert "compile_factors" in warnings[0]
    integration.uninstall()

    # Case 3: vllm.envs.compile_factors is non-callable (logs warning).
    vllm_envs.compile_factors = "not-callable"
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P")
    )
    assert vllm_envs.compile_factors == "not-callable"
    assert len(warnings) == 2
    assert "compile_factors" in warnings[1]
    integration.uninstall()
    assert vllm_envs.compile_factors == "not-callable"


def test_list_tuple_and_readonly_mapping_return_values_handled_safely(monkeypatch):
    shared_list = ["VLLM_USE_V1=1", "VLLM_ATTENTION_BACKEND=FLASH_ATTN"]
    vllm_envs = _install_fake_vllm_envs(monkeypatch, lambda: shared_list)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    integ_rr = VllmIntegration(
        IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R"),
        rl_kernel_operators={},
    )
    integ_pp = VllmIntegration(
        IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P"),
        rl_kernel_operators={},
    )

    restore_rr = vllm_runtime._patch_vllm_compile_cache_factors(integ_rr)
    try:
        factors_rr = vllm_envs.compile_factors()
        assert isinstance(factors_rr, list)
        assert shared_list == ["VLLM_USE_V1=1", "VLLM_ATTENTION_BACKEND=FLASH_ATTN"]
        assert len(factors_rr) == len(shared_list) + 1
        assert factors_rr[-1].startswith(f"{vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY}=")

        # Nested list wrapper replaces prior profile entry rather than duplicating it.
        restore_pp = vllm_runtime._patch_vllm_compile_cache_factors(integ_pp)
        try:
            factors_pp = vllm_envs.compile_factors()
            assert len(factors_pp) == len(shared_list) + 1
            assert factors_pp != factors_rr
        finally:
            restore_pp()
    finally:
        restore_rr()

    # Tuple return value preserves tuple type and produces distinct entries.
    shared_tuple = ("VLLM_USE_V1=1",)
    vllm_envs.compile_factors = lambda: shared_tuple
    restore_tuple = vllm_runtime._patch_vllm_compile_cache_factors(integ_rr)
    try:
        tuple_factors = vllm_envs.compile_factors()
        assert isinstance(tuple_factors, tuple)
        assert len(tuple_factors) == 2
        assert tuple_factors[0] == "VLLM_USE_V1=1"
        assert tuple_factors[1].startswith(f"{vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY}=")
    finally:
        restore_tuple()

    # Read-only MappingProxyType is copied without raising TypeError.
    readonly_mapping = MappingProxyType({"VLLM_USE_V1": "1"})
    vllm_envs.compile_factors = lambda: readonly_mapping
    restore_mapping = vllm_runtime._patch_vllm_compile_cache_factors(integ_rr)
    try:
        mapping_factors = vllm_envs.compile_factors()
        assert isinstance(mapping_factors, dict)
        assert mapping_factors["VLLM_USE_V1"] == "1"
        assert vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY in mapping_factors
        assert vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY not in readonly_mapping
    finally:
        restore_mapping()


def _assert_vllm_json_hashable(value: object) -> None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str)
            _assert_vllm_json_hashable(item)
        return
    if isinstance(value, list):
        for item in value:
            _assert_vllm_json_hashable(item)
        return
    raise AssertionError(f"unsupported vLLM compile factor value type: {type(value)!r}")


def test_vllm_compile_factors_key_derivation_contract(monkeypatch):
    """Verify the serialization and module-lookup contract consumed by vLLM."""

    def original():
        return {"VLLM_USE_V1": "1", "VLLM_ENABLE_INDUCTOR": True}

    _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    from vllm import envs as imported_envs

    def derive_vllm_keys():
        factors = imported_envs.compile_factors()
        assert isinstance(factors, dict)
        _assert_vllm_json_hashable(factors)
        serialized = json.dumps(factors, sort_keys=True)
        assert json.loads(serialized) == factors
        sha256_key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        repr_key = hashlib.sha256(str(factors).encode("utf-8")).hexdigest()
        return sha256_key, repr_key

    native_keys = derive_vllm_keys()

    integ_rr = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    )
    try:
        rr_keys_first = derive_vllm_keys()
        rr_keys_second = derive_vllm_keys()
    finally:
        integ_rr.uninstall()

    integ_pr = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R", logp="P/R")
    )
    try:
        pr_keys = derive_vllm_keys()
    finally:
        integ_pr.uninstall()

    restored_keys = derive_vllm_keys()

    assert rr_keys_first == rr_keys_second
    assert native_keys[0] != rr_keys_first[0]
    assert native_keys[1] != rr_keys_first[1]
    assert rr_keys_first[0] != pr_keys[0]
    assert rr_keys_first[1] != pr_keys[1]
    assert restored_keys == native_keys


def test_real_vllm_cache_key_derivation_end_to_end(monkeypatch):
    """Exercise vLLM's real compile-factor key builder when vLLM is installed."""

    caching = pytest.importorskip("vllm.compilation.caching")
    vllm_envs = pytest.importorskip("vllm.envs")
    config_utils = pytest.importorskip("vllm.config.utils")

    if not callable(getattr(vllm_envs, "compile_factors", None)):
        pytest.skip("installed vLLM does not expose vllm.envs.compile_factors")
    hash_factors = getattr(config_utils, "hash_factors", None)
    if not callable(hash_factors):
        pytest.skip("installed vLLM does not expose vllm.config.utils.hash_factors")

    _stub_common_install_hooks(monkeypatch, platform="cuda")
    caching_envs = getattr(caching, "envs", vllm_envs)
    compute_env_and_config_hashes = getattr(caching, "compute_env_and_config_hashes", None)
    aot_compile_hash_factors = getattr(caching, "aot_compile_hash_factors", None)

    def build_keys():
        factors = caching_envs.compile_factors()
        keys = [hash_factors(factors)]
        if callable(compute_env_and_config_hashes):
            keys.append(compute_env_and_config_hashes())
        if callable(aot_compile_hash_factors):
            keys.append(hash_factors(aot_compile_hash_factors()))
        return tuple(keys)

    native_keys = build_keys()
    integ_rr = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    )
    try:
        rr_keys = build_keys()
    finally:
        integ_rr.uninstall()

    integ_pp = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    )
    try:
        pp_keys = build_keys()
    finally:
        integ_pp.uninstall()

    assert native_keys != rr_keys
    assert rr_keys != pp_keys
    assert build_keys() == native_keys


def _install_fake_non_npu_vllm_tree(
    monkeypatch,
    *,
    prior_attn_override: object = vllm_runtime._MISSING,
):
    """Build a realistic fake vLLM module tree for non-stubbed CUDA install/uninstall tests."""

    vllm_envs = _install_fake_vllm_envs(monkeypatch, lambda: {"VLLM_USE_V1": "1"})

    # Attention backend registry
    class AttentionBackendEnum:
        FLASH_ATTN = "FLASH_ATTN"
        ROCM_AITER_FA = "ROCM_AITER_FA"

    attn_overrides: dict[object, object] = {}
    if prior_attn_override is not vllm_runtime._MISSING:
        attn_overrides[AttentionBackendEnum.FLASH_ATTN] = prior_attn_override

    def register_backend(backend, class_path):
        attn_overrides[backend] = class_path

    registry_mod = ModuleType("vllm.v1.attention.backends.registry")
    registry_mod.AttentionBackendEnum = AttentionBackendEnum
    registry_mod._ATTN_OVERRIDES = attn_overrides
    registry_mod.register_backend = register_backend

    class FlashAttentionBackend:
        @staticmethod
        def get_kv_cache_shape(*args, **kwargs):
            return args

    class FlashAttentionImpl:
        def forward(self, *args, **kwargs):
            return "native-attn"

    class FlashAttentionMetadataBuilder:
        def build(self, *args, **kwargs):
            return SimpleNamespace()

    flash_attn_mod = ModuleType("vllm.v1.attention.backends.flash_attn")
    flash_attn_mod.FlashAttentionBackend = FlashAttentionBackend
    flash_attn_mod.FlashAttentionImpl = FlashAttentionImpl
    flash_attn_mod.FlashAttentionMetadataBuilder = FlashAttentionMetadataBuilder

    # Qwen3 strict model classes
    class RMSNorm:
        def __init__(self):
            self._forward_method = self.forward_native

        def forward_native(self, x, residual=None):
            return x

        def forward_cuda(self, x, residual=None):
            return x

    class RotaryEmbedding:
        def __init__(self):
            self._forward_method = self.forward_cuda

        def forward_cuda(self, positions, query, key=None):
            return query, key

    class UnquantizedLinearMethod:
        def apply(self, layer, x, bias=None):
            return x

    class RowParallelLinear:
        def forward(self, input_):
            return input_

    class Qwen3Attention:
        def __init__(self):
            self.qkv_proj = SimpleNamespace()
            self.o_proj = SimpleNamespace(tp_size=1)

        def forward(self, positions, hidden_states):
            return hidden_states

    class Qwen3DecoderLayer:
        def __init__(self, *args, **kwargs):
            pass

        def forward(self, positions, hidden_states, residual=None):
            return hidden_states, residual

    class Qwen2MLP:
        def __init__(self):
            pass

        def forward(self, hidden_states):
            return hidden_states

    class Sampler:
        def forward(self, *args, **kwargs):
            return "native-sample"

    class Worker:
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))

        @contextmanager
        def _maybe_get_memory_pool_context(self, tag):
            yield

        @contextmanager
        def config_ctx(self):
            yield

        def load_model(self):
            with self._maybe_get_memory_pool_context(tag="weights") and self.config_ctx():
                return "loaded"

        def finish_weight_update(self):
            return None

    def apply_top_k_top_p(logits, k, p):
        return logits

    def apply_top_k_top_p_pytorch(logits, k, p, allow_cpu_sync=False):
        return logits

    topk_mod = ModuleType("vllm.v1.sample.ops.topk_topp_sampler")
    topk_mod.apply_top_k_top_p = apply_top_k_top_p
    topk_mod.apply_top_k_top_p_pytorch = apply_top_k_top_p_pytorch

    class ChatCompletionLogProb:
        def __init__(self, token, logprob):
            self.token = token
            self.logprob = logprob

    class ServingTokens:
        def _create_tokens_logprobs(self, token_ids, top_logprobs, num_output_top_logprobs=None):
            return SimpleNamespace(content=[])

    layernorm_mod = ModuleType("vllm.model_executor.layers.layernorm")
    layernorm_mod.RMSNorm = RMSNorm
    linear_mod = ModuleType("vllm.model_executor.layers.linear")
    linear_mod.RowParallelLinear = RowParallelLinear
    linear_mod.UnquantizedLinearMethod = UnquantizedLinearMethod
    rotary_mod = ModuleType("vllm.model_executor.layers.rotary_embedding")
    rotary_mod.RotaryEmbedding = RotaryEmbedding
    qwen3_mod = ModuleType("vllm.model_executor.models.qwen3")
    qwen3_mod.Qwen3Attention = Qwen3Attention
    qwen3_mod.Qwen3DecoderLayer = Qwen3DecoderLayer
    qwen2_mod = ModuleType("vllm.model_executor.models.qwen2")
    qwen2_mod.Qwen2MLP = Qwen2MLP
    sampler_mod = ModuleType("vllm.v1.sample.sampler")
    sampler_mod.Sampler = Sampler
    gpu_worker_mod = ModuleType("vllm.v1.worker.gpu_worker")
    gpu_worker_mod.Worker = Worker
    protocol_mod = ModuleType("vllm.entrypoints.openai.chat_completion.protocol")
    protocol_mod.ChatCompletionLogProb = ChatCompletionLogProb
    serving_mod = ModuleType("vllm.entrypoints.serve.disagg.serving")
    serving_mod.ServingTokens = ServingTokens
    backends_pkg = ModuleType("vllm.v1.attention.backends")
    backends_pkg.registry = registry_mod
    ops_pkg = ModuleType("vllm.v1.sample.ops")
    ops_pkg.topk_topp_sampler = topk_mod

    for name, mod in {
        "vllm.v1": ModuleType("vllm.v1"),
        "vllm.v1.attention": ModuleType("vllm.v1.attention"),
        "vllm.v1.attention.backends": backends_pkg,
        "vllm.v1.attention.backends.registry": registry_mod,
        "vllm.v1.attention.backends.flash_attn": flash_attn_mod,
        "vllm.v1.sample": ModuleType("vllm.v1.sample"),
        "vllm.v1.sample.sampler": sampler_mod,
        "vllm.v1.sample.ops": ops_pkg,
        "vllm.v1.sample.ops.topk_topp_sampler": topk_mod,
        "vllm.v1.worker": ModuleType("vllm.v1.worker"),
        "vllm.v1.worker.gpu_worker": gpu_worker_mod,
        "vllm.model_executor": ModuleType("vllm.model_executor"),
        "vllm.model_executor.layers": ModuleType("vllm.model_executor.layers"),
        "vllm.model_executor.layers.layernorm": layernorm_mod,
        "vllm.model_executor.layers.linear": linear_mod,
        "vllm.model_executor.layers.rotary_embedding": rotary_mod,
        "vllm.model_executor.models": ModuleType("vllm.model_executor.models"),
        "vllm.model_executor.models.qwen3": qwen3_mod,
        "vllm.model_executor.models.qwen2": qwen2_mod,
        "vllm.entrypoints": ModuleType("vllm.entrypoints"),
        "vllm.entrypoints.openai": ModuleType("vllm.entrypoints.openai"),
        "vllm.entrypoints.openai.chat_completion": ModuleType(
            "vllm.entrypoints.openai.chat_completion"
        ),
        "vllm.entrypoints.openai.chat_completion.protocol": protocol_mod,
        "vllm.entrypoints.serve": ModuleType("vllm.entrypoints.serve"),
        "vllm.entrypoints.serve.disagg": ModuleType("vllm.entrypoints.serve.disagg"),
        "vllm.entrypoints.serve.disagg.serving": serving_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(vllm_runtime, "_install_flash_attn_ops_compatibility", lambda: None)
    monkeypatch.setattr(
        vllm_runtime,
        "_strict_attention_projection_op",
        lambda: SimpleNamespace(linear=lambda x, w, out=None: x),
    )

    return SimpleNamespace(
        vllm_envs=vllm_envs,
        attn_overrides=attn_overrides,
        AttentionBackendEnum=AttentionBackendEnum,
        RMSNorm=RMSNorm,
        RotaryEmbedding=RotaryEmbedding,
        UnquantizedLinearMethod=UnquantizedLinearMethod,
        RowParallelLinear=RowParallelLinear,
        Qwen3Attention=Qwen3Attention,
        Qwen3DecoderLayer=Qwen3DecoderLayer,
        Qwen2MLP=Qwen2MLP,
        Sampler=Sampler,
        Worker=Worker,
        topk_mod=topk_mod,
        ServingTokens=ServingTokens,
    )


@pytest.mark.parametrize(
    "prior_override",
    [vllm_runtime._MISSING, "external.pkg.PriorAttentionBackend"],
)
def test_non_stubbed_cuda_strict_uninstall_and_production_reinstall(monkeypatch, prior_override):
    """Strict Attention install -> uninstall -> P/P reinstall restores all hooks and overrides."""

    fake = _install_fake_non_npu_vllm_tree(monkeypatch, prior_attn_override=prior_override)
    orig_attn_init = fake.Qwen3Attention.__init__
    orig_linear_apply = fake.UnquantizedLinearMethod.apply
    orig_rms_init = fake.RMSNorm.__init__
    orig_rms_cuda = fake.RMSNorm.forward_cuda
    orig_rotary_init = fake.RotaryEmbedding.__init__
    orig_row_forward = fake.RowParallelLinear.forward
    orig_mlp_forward = fake.Qwen2MLP.forward
    orig_sampler_forward = fake.Sampler.forward
    orig_worker_load = fake.Worker.load_model
    orig_compile_factors = fake.vllm_envs.compile_factors

    strict_plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="P/P")
    strict_integration = vllm_runtime.install_vllm_integration(strict_plan)

    assert fake.Qwen3Attention.__init__ is not orig_attn_init
    assert hasattr(fake.Qwen3Attention, vllm_runtime._STRICT_MODEL_PATCH_MARKER)
    assert fake.UnquantizedLinearMethod.apply is not orig_linear_apply
    assert fake.RMSNorm.__init__ is not orig_rms_init
    assert fake.RMSNorm.forward_cuda is not orig_rms_cuda
    assert fake.RotaryEmbedding.__init__ is not orig_rotary_init
    assert fake.RowParallelLinear.forward is not orig_row_forward
    assert fake.Qwen2MLP.forward is not orig_mlp_forward
    assert fake.Sampler.forward is not orig_sampler_forward
    assert fake.Worker.load_model is not orig_worker_load
    assert (
        fake.attn_overrides[fake.AttentionBackendEnum.FLASH_ATTN]
        == f"{vllm_runtime.__name__}.RlKernelAttentionBackend"
    )
    strict_profile = json.loads(
        fake.vllm_envs.compile_factors()[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY]
    )
    assert strict_profile["plan"]["attention"] == {"case_id": "R/R", "rollout": "rl_kernel"}

    strict_integration.uninstall()

    assert get_active_integration("vllm") is None
    assert fake.Qwen3Attention.__init__ is orig_attn_init
    assert not hasattr(fake.Qwen3Attention, vllm_runtime._STRICT_MODEL_PATCH_MARKER)
    assert fake.UnquantizedLinearMethod.apply is orig_linear_apply
    assert fake.RMSNorm.__init__ is orig_rms_init
    assert fake.RMSNorm.forward_cuda is orig_rms_cuda
    assert not hasattr(fake.RMSNorm, vllm_runtime._STRICT_RMS_NORM_INIT_MARKER)
    assert fake.RotaryEmbedding.__init__ is orig_rotary_init
    assert not hasattr(fake.RotaryEmbedding, vllm_runtime._STRICT_ROTARY_INIT_MARKER)
    assert fake.RowParallelLinear.forward is orig_row_forward
    assert not hasattr(fake.RowParallelLinear, vllm_runtime._STRICT_ROW_PARALLEL_PATCH_MARKER)
    assert fake.Qwen2MLP.forward is orig_mlp_forward
    assert not hasattr(fake.Qwen2MLP, vllm_runtime._PATCH_MARKER)
    assert fake.Sampler.forward is orig_sampler_forward
    assert not hasattr(fake.Sampler, vllm_runtime._PATCH_MARKER)
    assert fake.Worker.load_model is orig_worker_load
    assert fake.vllm_envs.compile_factors is orig_compile_factors
    if prior_override is vllm_runtime._MISSING:
        assert fake.AttentionBackendEnum.FLASH_ATTN not in fake.attn_overrides
    else:
        assert fake.attn_overrides[fake.AttentionBackendEnum.FLASH_ATTN] == prior_override

    # Reinstalling a P/P plan must keep strict attention patches unapplied and update profile.
    prod_plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    prod_integration = vllm_runtime.install_vllm_integration(prod_plan)
    try:
        assert fake.Qwen3Attention.__init__ is orig_attn_init
        assert fake.UnquantizedLinearMethod.apply is orig_linear_apply
        assert fake.RMSNorm.__init__ is orig_rms_init
        assert fake.RowParallelLinear.forward is orig_row_forward
        prod_profile = json.loads(
            fake.vllm_envs.compile_factors()[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY]
        )
        assert prod_profile["plan"]["attention"] == {"case_id": "P/P", "rollout": "production"}
    finally:
        prod_integration.uninstall()

    assert fake.vllm_envs.compile_factors is orig_compile_factors
    if prior_override is vllm_runtime._MISSING:
        assert fake.AttentionBackendEnum.FLASH_ATTN not in fake.attn_overrides
    else:
        assert fake.attn_overrides[fake.AttentionBackendEnum.FLASH_ATTN] == prior_override


def test_non_stubbed_attention_override_preserves_later_external_override(monkeypatch):
    fake = _install_fake_non_npu_vllm_tree(monkeypatch)
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    )
    fake.attn_overrides[fake.AttentionBackendEnum.FLASH_ATTN] = "external.LaterBackend"
    integration.uninstall()
    assert fake.attn_overrides[fake.AttentionBackendEnum.FLASH_ATTN] == "external.LaterBackend"


def test_non_stubbed_cuda_mid_install_failure_rolls_back_all_patches(monkeypatch):
    fake = _install_fake_non_npu_vllm_tree(monkeypatch)
    orig_attn_init = fake.Qwen3Attention.__init__
    orig_linear_apply = fake.UnquantizedLinearMethod.apply
    orig_worker_load = fake.Worker.load_model
    orig_compile_factors = fake.vllm_envs.compile_factors
    orig_topk = fake.topk_mod.apply_top_k_top_p
    orig_serving = fake.ServingTokens._create_tokens_logprobs

    monkeypatch.setattr(vllm_runtime, "_patch_qwen_lm_head_padding", lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_strict_lm_head_linear", lambda **_kw: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_compute_logits", lambda _integ: None)

    def fail_sampler(_integration, *, strict_linear_logp):
        assert fake.Qwen3Attention.__init__ is not orig_attn_init
        assert fake.AttentionBackendEnum.FLASH_ATTN in fake.attn_overrides
        assert fake.topk_mod.apply_top_k_top_p is not orig_topk
        assert fake.ServingTokens._create_tokens_logprobs is not orig_serving
        raise RuntimeError("injected sampler install error")

    monkeypatch.setattr(vllm_runtime, "_patch_sampler", fail_sampler)

    with pytest.raises(RuntimeError, match="injected sampler install error"):
        vllm_runtime.install_vllm_integration(
            IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="R/R")
        )

    assert get_active_integration("vllm") is None
    assert fake.vllm_envs.compile_factors is orig_compile_factors
    assert fake.AttentionBackendEnum.FLASH_ATTN not in fake.attn_overrides
    assert fake.Qwen3Attention.__init__ is orig_attn_init
    assert fake.UnquantizedLinearMethod.apply is orig_linear_apply
    assert fake.Worker.load_model is orig_worker_load
    assert fake.topk_mod.apply_top_k_top_p is orig_topk
    assert fake.ServingTokens._create_tokens_logprobs is orig_serving
    assert not hasattr(fake.ServingTokens, vllm_runtime._STRICT_TOKENS_LOGPROBS_PATCH_MARKER)


def test_rocm_and_diagnostic_direct_patches_restore_on_uninstall(monkeypatch):
    fake = _install_fake_non_npu_vllm_tree(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "6.4.0")
    monkeypatch.setattr(torch, "__version__", "2.12.0+rocm6.4")
    monkeypatch.setenv("RL_KERNEL_ALIGNMENT_DIAGNOSTICS", "1")

    orig_rotary_cuda = fake.RotaryEmbedding.forward_cuda
    orig_worker_finish = fake.Worker.finish_weight_update
    orig_topk_pytorch = fake.topk_mod.apply_top_k_top_p_pytorch
    orig_decoder_init = fake.Qwen3DecoderLayer.__init__
    orig_decoder_forward = fake.Qwen3DecoderLayer.forward
    orig_attn_forward = fake.Qwen3Attention.forward

    class FakeStrictRocmAttentionRuntime:
        @staticmethod
        def _gather_paged_row(*args, **kwargs):
            return args

    orig_gather = vars(FakeStrictRocmAttentionRuntime)["_gather_paged_row"]

    strict_runtime_mod = ModuleType("rl_engine.backends.rocm.attention.strict_runtime")
    strict_runtime_mod.StrictRocmAttentionRuntime = FakeStrictRocmAttentionRuntime
    rocm_rope_mod = ModuleType("rl_engine.backends.rocm.rope.rope")
    rocm_rope_mod.RocmDeterministicRoPEOp = lambda: SimpleNamespace()
    rocm_gemm_mod = ModuleType("rl_engine.backends.rocm.gemm.det_gemm")
    rocm_gemm_mod.refresh_cached_weight_transposes = lambda _params: 0
    rocm_top_p_mod = ModuleType("rl_engine.backends.rocm.sampling.top_p_scan")
    rocm_top_p_mod.apply_top_k_top_p = lambda logits, k, p: logits

    for name, mod in {
        "rl_engine.backends.rocm.attention.strict_runtime": strict_runtime_mod,
        "rl_engine.backends.rocm.rope.rope": rocm_rope_mod,
        "rl_engine.backends.rocm.gemm.det_gemm": rocm_gemm_mod,
        "rl_engine.backends.rocm.sampling.top_p_scan": rocm_top_p_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    integration = VllmIntegration(
        IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="R/R"),
        rl_kernel_operators={},
    )
    with vllm_runtime._InstallUndo() as undo:
        token = vllm_runtime._install_undo.set(undo)
        try:
            vllm_runtime._patch_strict_rocm_rotary_embedding(fake.RotaryEmbedding)
            vllm_runtime._patch_rocm_weight_cache_refresh()
            vllm_runtime._patch_rocm_top_p_scan(integration)
            vllm_runtime._patch_qwen3_layer_alignment_diagnostics()
            for cb in undo.pop_callbacks():
                integration.register_restore(cb)
        finally:
            vllm_runtime._install_undo.reset(token)

    assert fake.RotaryEmbedding.forward_cuda is not orig_rotary_cuda
    assert fake.Worker.finish_weight_update is not orig_worker_finish
    assert fake.topk_mod.apply_top_k_top_p_pytorch is not orig_topk_pytorch
    assert fake.Qwen3DecoderLayer.__init__ is not orig_decoder_init
    assert fake.Qwen3DecoderLayer.forward is not orig_decoder_forward
    assert fake.Qwen3Attention.forward is not orig_attn_forward
    assert vars(FakeStrictRocmAttentionRuntime)["_gather_paged_row"] is not orig_gather

    integration.uninstall()

    assert fake.RotaryEmbedding.forward_cuda is orig_rotary_cuda
    assert not hasattr(fake.RotaryEmbedding, vllm_runtime._STRICT_ROCM_ROPE_PATCH_MARKER)
    assert not hasattr(fake.RotaryEmbedding, "_rl_kernel_prepare_strict_rocm_tables")
    assert fake.Worker.finish_weight_update is orig_worker_finish
    assert not hasattr(fake.Worker, vllm_runtime._STRICT_WEIGHT_CACHE_REFRESH_MARKER)
    assert fake.topk_mod.apply_top_k_top_p_pytorch is orig_topk_pytorch
    assert fake.Qwen3DecoderLayer.__init__ is orig_decoder_init
    assert fake.Qwen3DecoderLayer.forward is orig_decoder_forward
    assert not hasattr(fake.Qwen3DecoderLayer, vllm_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER)
    assert fake.Qwen3Attention.forward is orig_attn_forward
    assert not hasattr(fake.Qwen3Attention, vllm_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER)
    assert vars(FakeStrictRocmAttentionRuntime)["_gather_paged_row"] is orig_gather


def test_uninstall_lifo_clears_active_last_and_rejects_late_register(monkeypatch):
    def original():
        return {"VLLM_USE_V1": "1"}

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P")
    )
    events: list[tuple[str, bool]] = []

    def hook_restore():
        # Active integration must still be set while hooks are being torn down.
        events.append(("hook_restore", get_active_integration("vllm") is integration))
        with pytest.raises(RuntimeError, match="during or after uninstall"):
            integration.register_restore(lambda: None)

    integration.register_restore(hook_restore)
    integration.uninstall()

    assert events == [("hook_restore", True)]
    assert get_active_integration("vllm") is None
    assert vllm_envs.compile_factors is original
    with pytest.raises(RuntimeError, match="during or after uninstall"):
        integration.register_restore(lambda: None)


def test_uninstall_retry_after_failing_callback_preserves_remaining_and_active(monkeypatch):
    def original():
        return {"VLLM_USE_V1": "1"}

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P")
    )
    calls: list[str] = []
    should_fail = True

    def flaky_restore():
        calls.append("flaky")
        if should_fail:
            raise RuntimeError("transient restore failure")

    def outer_restore():
        calls.append("outer")

    integration.register_restore(flaky_restore)
    integration.register_restore(outer_restore)

    with pytest.raises(RuntimeError, match="transient restore failure"):
        integration.uninstall()

    # outer_restore succeeded and was popped; flaky_restore + compile_factors + clear_active remain.
    assert calls == ["outer", "flaky"]
    assert get_active_integration("vllm") is integration
    assert vllm_envs.compile_factors is not original

    # Retry resumes at flaky_restore without re-running outer_restore and completes cleanly.
    should_fail = False
    integration.uninstall()

    assert calls == ["outer", "flaky", "flaky"]
    assert get_active_integration("vllm") is None
    assert vllm_envs.compile_factors is original
    # Subsequent uninstall is a clean no-op.
    integration.uninstall()
    assert calls == ["outer", "flaky", "flaky"]


def test_concurrent_install_waits_for_uninstall_to_finish(monkeypatch):
    def original():
        return {"VLLM_USE_V1": "1"}

    vllm_envs = _install_fake_vllm_envs(monkeypatch, original)
    _stub_common_install_hooks(monkeypatch, platform="cuda")

    plan_a = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    plan_b = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    integration_a = vllm_runtime.install_vllm_integration(plan_a)

    uninstall_started = threading.Event()
    allow_uninstall_finish = threading.Event()
    timeline: list[str] = []

    def slow_hook_restore():
        timeline.append("uninstall_hook_start")
        uninstall_started.set()
        assert allow_uninstall_finish.wait(timeout=5.0)
        timeline.append("uninstall_hook_end")

    integration_a.register_restore(slow_hook_restore)

    install_result: list[VllmIntegration] = []
    install_errors: list[BaseException] = []

    def run_uninstall():
        integration_a.uninstall()
        timeline.append("uninstall_done")

    def run_install_b():
        try:
            assert uninstall_started.wait(timeout=5.0)
            timeline.append("install_b_attempt")
            integ = vllm_runtime.install_vllm_integration(plan_b)
            timeline.append("install_b_done")
            install_result.append(integ)
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            install_errors.append(exc)

    t_uninstall = threading.Thread(target=run_uninstall)
    t_install = threading.Thread(target=run_install_b)
    t_uninstall.start()
    t_install.start()

    assert uninstall_started.wait(timeout=5.0)
    # Give Thread B a moment to block on _VLLM_INTEGRATION_LOCK before releasing Thread A.
    threading.Event().wait(0.05)
    assert install_result == []
    allow_uninstall_finish.set()

    t_uninstall.join(timeout=5.0)
    t_install.join(timeout=5.0)

    assert not install_errors
    assert len(install_result) == 1
    assert timeline.index("uninstall_hook_end") < timeline.index("install_b_done")
    assert get_active_integration("vllm") is install_result[0]
    profile = json.loads(vllm_envs.compile_factors()[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY])
    assert profile["plan"]["attention"] == {"case_id": "P/P", "rollout": "production"}
    install_result[0].uninstall()
    assert vllm_envs.compile_factors is original
