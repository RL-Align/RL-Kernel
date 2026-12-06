# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import replace
from pathlib import Path

import pytest
from setuptools import find_packages

from rl_engine.contracts.profiles.precision.qwen4 import (
    ContractResolveError,
    Endpoint,
    PrecisionPair,
    Profile,
)

BASE = Endpoint(
    True, "e4m3-per16/rounding-v1", "float32", "bfloat16", "bfloat16", True, "bf16", "a" * 64
)


def test_setuptools_discovers_precision_package():
    root = Path(__file__).resolve().parents[2]
    assert "rl_engine.contracts.profiles.precision" in find_packages(
        where=str(root), include=["rl_engine*"]
    )


def pair(train=BASE, rollout=BASE, expert="bfloat16", backend="rocm", monokernel="disabled"):
    return PrecisionPair(train, rollout, expert, backend, monokernel)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("state", ["float32", "bfloat16"])
@pytest.mark.parametrize(
    ("enabled", "profile"),
    [
        (True, Profile.BF16_KV_FP4),
        (False, Profile.BF16_KV_FP4_OFF),
    ],
)
def test_strict_profiles(backend, state, enabled, profile):
    endpoint = replace(
        BASE,
        kv_fp4=enabled,
        kv_recipe_id=BASE.kv_recipe_id if enabled else None,
        gdn_state_dtype=state,
    )
    p = pair(endpoint, endpoint, backend=backend)
    assert p.profile == profile
    report = p.to_dict()
    assert report["profile_id"] == f"{profile.value}_GDN_{state.upper()}"
    other = "BFLOAT16" if state == "float32" else "FLOAT32"
    with pytest.raises(ContractResolveError, match="profile_id"):
        PrecisionPair.from_dict({**report, "profile_id": f"{profile.value}_GDN_{other}"})
    assert p.policy.strict_zero_mismatch
    assert p.policy.release_gate == enabled
    assert p.policy.diagnostic_only != enabled
    p.check_gate(strict=True, release=enabled)
    assert p.from_dict(json.loads(json.dumps(p.to_dict()))) == p
    if not enabled:
        with pytest.raises(ContractResolveError, match="diagnostic_only"):
            p.check_gate(release=True)


@pytest.mark.parametrize(
    ("axis", "value", "profile"),
    [
        ("rollout_expert_dtype", "mxfp4", Profile.LOWBIT_ROLLOUT),
        ("rollout_expert_dtype", "mxfp8", Profile.LOWBIT_ROLLOUT),
        ("checkpoint_format", "fp8", Profile.FP8_CHECKPOINT),
        ("ple_storage_dtype", "fp8", Profile.FP8_PLE),
        ("qsa_indexer_dtype", "fp8", Profile.FP8_INDEXER),
    ],
)
@pytest.mark.parametrize("kv_enabled", [True, False])
def test_optional_profiles(axis, value, profile, kv_enabled):
    base = replace(BASE, kv_fp4=kv_enabled, kv_recipe_id=BASE.kv_recipe_id if kv_enabled else None)
    if axis == "rollout_expert_dtype":
        p = pair(base, base, expert=value)
    else:
        endpoint = replace(base, **{axis: value})
        p = pair(endpoint, endpoint)
    assert p.profile == profile
    kv = "ON" if kv_enabled else "OFF"
    assert p.profile_id == f"{profile.value}_KV_FP4_{kv}_GDN_FLOAT32"
    assert p.policy.comparison_only
    assert p.from_dict(json.loads(json.dumps(p.to_dict()))) == p
    with pytest.raises(ContractResolveError, match=axis):
        p.check_gate(release=True)
    with pytest.raises(ContractResolveError, match=axis):
        p.from_dict({**p.to_dict(), "strict_zero_mismatch": True})


@pytest.mark.parametrize(
    ("change", "axis"),
    [
        ({"kv_fp4": False, "kv_recipe_id": None}, "kv_fp4"),
        ({"kv_recipe_id": "e4m3-per16/other"}, "kv_recipe_id"),
        ({"gdn_state_dtype": "bfloat16"}, "gdn_state_dtype"),
        ({"checkpoint_format": "fp8"}, "checkpoint_format"),
        ({"weight_sha256": "b" * 64}, "weight_sha256"),
        ({"ple_storage_dtype": "fp8"}, "ple_storage_dtype"),
        ({"qsa_indexer_dtype": "fp8"}, "qsa_indexer_dtype"),
    ],
)
def test_mixed_axes(change, axis):
    p = pair(rollout=replace(BASE, **change))
    assert p.profile == Profile.MIXED_APPROX
    assert p.from_dict(p.to_dict()) == p
    with pytest.raises(ContractResolveError, match=axis):
        p.from_dict({**p.to_dict(), "strict_zero_mismatch": True})


def test_rocm_monokernel():
    pair(monokernel="verified").check_gate(release=True)
    with pytest.raises(ContractResolveError, match="monokernel"):
        pair(monokernel="unverified").check_gate(strict=True)


def test_combined_low_precision():
    endpoint = replace(BASE, ple_storage_dtype="fp8")
    p = pair(endpoint, endpoint, expert="mxfp4")
    assert p.profile == Profile.MIXED_APPROX
    with pytest.raises(ContractResolveError, match="ple_storage_dtype.*rollout_expert_dtype"):
        p.check_gate(strict=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("profile", "unknown"),
        ("comparison_only", 0),
        ("diagnostic_only", True),
        ("backend", "cpu"),
        ("monokernel", None),
        ("rollout_expert_dtype", "auto"),
    ],
)
def test_reject_incorrect_report(field, value):
    with pytest.raises(ContractResolveError, match=field):
        PrecisionPair.from_dict({**pair().to_dict(), field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("weight_sha256", ""),
        ("kv_fp4", 1),
        ("kv_recipe_id", "unknown"),
        ("gdn_state_dtype", "auto"),
        ("ple_frozen", False),
    ],
)
def test_invalid_endpoint(field, value):
    with pytest.raises(ContractResolveError, match=field):
        replace(BASE, **{field: value})


def test_missing_effective_axis():
    data = pair().to_dict()
    del data["rollout"]["gdn_state_dtype"]
    with pytest.raises(ContractResolveError, match="gdn_state_dtype"):
        PrecisionPair.from_dict(data)
