# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unit tests for vLLM AOT/torch.compile cache factor isolation."""

from __future__ import annotations

import hashlib
import json
import sys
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
        profile = installed_factors[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY]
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
        ("RL_KERNEL_VLLM_TEMPERATURE", "0.7", "1.0"),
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
        monkeypatch.setenv("RANK", "3")
        monkeypatch.setenv("LOCAL_RANK", "3")
        third = vllm_envs.compile_factors()

        assert first == second == third
        assert _hash_factors(first) == _hash_factors(second) == _hash_factors(third)

        # Shared dict returned by original() must never be mutated.
        assert shared_original_dict == {"VLLM_USE_V1": "1", "VLLM_ENABLE_INDUCTOR": "1"}
        assert vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY not in shared_original_dict

        # Mutating caller-owned result must not corrupt subsequent calls.
        first["VLLM_USE_V1"] = "mutated"
        first[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY]["plan"]["attention"] = "corrupted"
        fourth = vllm_envs.compile_factors()
        assert fourth == second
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
            factors[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY]["plan"]["attention"]["case_id"]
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
        vllm_envs.compile_factors()[vllm_runtime._VLLM_COMPILE_CACHE_PROFILE_KEY]["plan"][
            "attention"
        ]["case_id"]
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

    # Case 1: vllm.envs not importable.
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "vllm.envs", raising=False)
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P")
    )
    integration.uninstall()

    # Case 2: vllm.envs exists without compile_factors attribute.
    vllm_envs = _install_fake_vllm_envs(monkeypatch, None)
    assert not hasattr(vllm_envs, "compile_factors")
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P")
    )
    assert not hasattr(vllm_envs, "compile_factors")
    integration.uninstall()

    # Case 3: vllm.envs.compile_factors is non-callable.
    vllm_envs.compile_factors = "not-callable"
    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P")
    )
    assert vllm_envs.compile_factors == "not-callable"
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

    _stub_common_install_hooks(monkeypatch, platform="cuda")
    caching_envs = getattr(caching, "envs", vllm_envs)
    hash_factors = getattr(config_utils, "hash_factors", None)

    def build_key():
        factors = caching_envs.compile_factors()
        if callable(hash_factors):
            return hash_factors(factors)
        return _hash_factors(factors)

    native_key = build_key()
    integ_rr = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    )
    try:
        rr_key = build_key()
    finally:
        integ_rr.uninstall()

    integ_pp = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    )
    try:
        pp_key = build_key()
    finally:
        integ_pp.uninstall()

    assert native_key != rr_key
    assert rr_key != pp_key
    assert build_key() == native_key
