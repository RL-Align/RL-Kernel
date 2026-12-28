# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-33 Ulysses SP SP1-equivalence harness tests."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch

import rl_engine.models.qwen4.ulysses_sp as qwen4_ulysses
import rl_engine.validation.distributed.ulysses_sp as v
from rl_engine.models.qwen4.ulysses_sp import GDNHeadSlicing, Qwen4QSASPLayout

pytestmark = pytest.mark.ws2

# Explicit CPU environment allowlist mirrored in reports/experiments/qw4-33-ulysses-sp.md.
MEASURED_CPU_FINGERPRINTS = (
    {
        "torch_version": "2.15.0+cpu",
        "platform": "linux",
        "cpu_capability": "AVX512",
        "byteorder": "little",
    },
    {
        "torch_version": "2.15.0+cpu",
        "platform": "linux",
        "cpu_capability": "AVX2",
        "byteorder": "little",
    },
)


PINNED_FIXTURE_SHA256 = {
    "qsa_default": "caf0cd15b01b335f925c3577a1cc978e772ea2dbbc6bc5dd816c04035f33cf85",
    "gdn_default_step1": "dae166517ce46803660d47a88fdd01859cf4dc3b59dc1b917f08c133cbd2b08a",
}


def _fingerprint_allowed(report: dict) -> bool:
    env = report["environment"]
    key = {
        "torch_version": env["torch_version"],
        "platform": env["platform"],
        "cpu_capability": env["cpu_capability"],
        "byteorder": env["byteorder"],
    }
    return key in MEASURED_CPU_FINGERPRINTS


def _assert_schema(report: dict) -> None:
    assert report["schema_version"] == "qw4_33_ulysses_sp_equivalence/v1"
    assert report["exchange_execution"] == "in_process_simulation"
    assert "exchange_simulated_in_process_no_collective_ran" in report["notes"]
    assert set(report) == {
        "schema_version",
        "op",
        "claim_scope",
        "exchange_execution",
        "topology",
        "run_params",
        "environment",
        "fixture",
        "self_checks",
        "checks",
        "diagnostic",
        "indexer_sp_policy",
        "status",
        "notes",
    }
    env = report["environment"]
    for key in (
        "torch_version",
        "python_version",
        "platform",
        "cpu_capability",
        "byteorder",
        "env_aten_cpu_capability",
        "ambient_torch_num_threads",
        "execution_torch_num_threads",
    ):
        assert key in env
    assert env["execution_torch_num_threads"] == 1
    assert report["status"] in ("passed", "failed")
    assert report["self_checks"]
    for name, check in report["checks"].items():
        assert name
        assert check["status"] in ("passed", "failed", "empty")
        assert isinstance(check["expected_shape"], list) and isinstance(
            check["observed_shape"], list
        )
        assert isinstance(check["expected_dtype"], str) and isinstance(check["observed_dtype"], str)
    json.dumps(report)
    json.loads(json.dumps(report))


# ---------------------------------------------------------------------------
# QSA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sp_size", [1, 2])
def test_qsa_harness_reports_and_schema(sp_size: int):
    report = v.run_qwen4_qsa_sp_equivalence(
        sp_size=sp_size, document_lengths=(4, 4), activation_dtype=torch.float32, seed=34
    )
    _assert_schema(report)
    assert report["op"] == "qsa"
    assert report["claim_scope"] == (
        "qsa_dense_causal_reference" if sp_size == 1 else "qsa_dense_causal_exchange_proxy"
    )
    assert report["indexer_sp_policy"] == (
        "not_applicable" if sp_size == 1 else "unsupported_pending_qw4_22_23"
    )
    assert report["self_checks"]["qsa_oracle"]["status"] == "passed"
    assert len(report["fixture"]["sha256"]) == 64
    assert "r0.step1.control.ownership.input.q" in report["checks"]
    assert "r0.step1.output.head_sharded" in report["checks"]
    assert "r0.step1.output.sequence_shard" in report["checks"]
    if _fingerprint_allowed(report):
        assert report["status"] == "passed" and report["diagnostic"] is None
    else:
        assert report["self_checks"]["qsa_oracle"]["status"] == "passed"
        for check_name, check in report["checks"].items():
            if ".control." in check_name:
                assert check["status"] in ("passed", "empty"), (check_name, check)
        if report["status"] == "failed":
            assert report["diagnostic"] and report["diagnostic"]["status"] == "unexpected_drift"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qsa_activation_dtypes_uneven_and_zero_shards(dtype: torch.dtype):
    uneven = v.run_qwen4_qsa_sp_equivalence(
        sp_size=2,
        shard_lengths=(5, 3),
        document_lengths=(4, 4),
        activation_dtype=dtype,
        seed=34,
    )
    _assert_schema(uneven)
    assert uneven["run_params"]["shard_lengths"] == [5, 3]
    assert uneven["self_checks"]["qsa_oracle"]["status"] == "passed"
    for check_name, check in uneven["checks"].items():
        if ".control." in check_name:
            assert check["status"] in ("passed", "empty"), (check_name, check)
    if _fingerprint_allowed(uneven):
        assert uneven["status"] == "passed"
    else:
        for check_name, check in uneven["checks"].items():
            if check_name.endswith(".output.sequence_shard") and check["status"] == "failed":
                assert uneven["diagnostic"]["status"] == "unexpected_drift"
    zero = v.run_qwen4_qsa_sp_equivalence(
        sp_size=2,
        shard_lengths=(0, 8),
        document_lengths=(4, 4),
        activation_dtype=torch.float32,
        seed=34,
    )
    _assert_schema(zero)
    assert zero["checks"]["r0.step1.control.ownership.input.q"]["status"] == "empty"
    assert zero["checks"]["r0.step1.output.sequence_shard"]["status"] == "empty"
    assert zero["self_checks"]["qsa_oracle"]["status"] == "passed"
    for check_name, check in zero["checks"].items():
        if ".control." in check_name:
            assert check["status"] in ("passed", "empty")
    if _fingerprint_allowed(zero):
        assert zero["status"] == "passed"


def test_qsa_fail_closed_unexpected_drift_and_control_failure(monkeypatch):
    original_ref = v.qsa_geometry_reference_attention

    def drifting_ref(q, k, vv, *, document_lengths, causal=True, scale=None, output_dtype=None):
        out, lse = original_ref(
            q,
            k,
            vv,
            document_lengths=document_lengths,
            causal=causal,
            scale=scale,
            output_dtype=output_dtype,
        )
        if q.shape[1] == 8:  # SP2 local geometry only; SP1 canonical is unperturbed.
            out = out + 0.05
        return out, lse

    monkeypatch.setattr(v, "qsa_geometry_reference_attention", drifting_ref)
    drifted = v.run_qwen4_qsa_sp_equivalence(
        sp_size=2, document_lengths=(4, 4), activation_dtype=torch.float32, seed=34
    )
    assert drifted["status"] == "failed"
    assert drifted["diagnostic"]["status"] == "unexpected_drift"
    assert "qsa_head_slice_invariance_not_established_on_dispatch" in drifted["notes"]
    assert set(drifted["diagnostic"]["ranks"]) == {"r0", "r1"}
    assert all(k.startswith("r") for k in drifted["diagnostic"]["ranks"])
    monkeypatch.undo()

    # Restore bug fails the exchange round-trip control and is a control failure.
    original_restore = Qwen4QSASPLayout.simulate_to_sequence_sharded

    def broken_restore(self, per_rank_outputs):
        outputs = original_restore(self, per_rank_outputs)
        return [t + 1.0 for t in outputs]

    monkeypatch.setattr(Qwen4QSASPLayout, "simulate_to_sequence_sharded", broken_restore)
    restored = v.run_qwen4_qsa_sp_equivalence(
        sp_size=2, document_lengths=(4, 4), activation_dtype=torch.float32, seed=34
    )
    assert restored["status"] == "failed"
    assert restored["diagnostic"]["status"] == "control_failure"
    assert restored["checks"]["r0.step1.control.exchange_roundtrip.output"]["status"] == "failed"


def test_default_fixture_sha256_pinned_on_allowlisted_hosts():
    qsa = v.run_qwen4_qsa_sp_equivalence(sp_size=1)
    gdn = v.run_qwen4_gdn_sp_equivalence(sp_size=1)
    # Repeat-run determinism is asserted on every host; pinned constants only on
    # the recorded allowlisted CPU fingerprints.
    assert (
        qsa["fixture"]["sha256"] == v.run_qwen4_qsa_sp_equivalence(sp_size=1)["fixture"]["sha256"]
    )
    assert (
        gdn["fixture"]["step_hashes"][0]["sha256"]
        == v.run_qwen4_gdn_sp_equivalence(sp_size=1)["fixture"]["step_hashes"][0]["sha256"]
    )
    if not (_fingerprint_allowed(qsa) and _fingerprint_allowed(gdn)):
        pytest.skip("unallowlisted CPU fingerprint; pinned sha256 constants not checked")
    assert qsa["fixture"]["sha256"] == PINNED_FIXTURE_SHA256["qsa_default"]
    assert gdn["fixture"]["step_hashes"][0]["sha256"] == PINNED_FIXTURE_SHA256["gdn_default_step1"]


def test_qsa_validation_and_reference_helper_errors():
    for kwargs in (
        {"sp_size": 3},
        {"sp_size": True},
        {"document_lengths": ()},
        {"document_lengths": (0, 4)},
        {"document_lengths": (2049, 1)},
        {"document_lengths": (2048, 2048)},
        {"shard_lengths": (3, 3), "document_lengths": (4, 4)},
        {"shard_lengths": (8,), "document_lengths": (4, 4)},
        {"activation_dtype": torch.float64},
        {"seed": -1},
        {"seed": 2**63},
        {"document_lengths": "44"},
    ):
        args = {"sp_size": 2, "document_lengths": (4, 4)}
        args.update(kwargs)
        with pytest.raises(v.UlyssesSPError):
            v.run_qwen4_qsa_sp_equivalence(**args)
    q = torch.randn(4, 4, 8)
    k = torch.randn(4, 2, 8)
    vv = torch.randn(4, 2, 8)
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(q, k, vv, document_lengths=(2, 2), causal=1)
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(q, k, vv, document_lengths=(2, 2), scale=0)
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(
            q, k, vv, document_lengths=(2, 2), output_dtype=torch.float64
        )
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(q, k, vv, document_lengths=())
    # mixed dtype
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(q, k.bfloat16(), vv, document_lengths=(2, 2))
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(
            q.to("meta"), k.to("meta"), vv.to("meta"), document_lengths=(2, 2)
        )
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(
            torch.randn(4, 4, 8),
            torch.randn(4, 3, 8),
            torch.randn(4, 3, 8),
            document_lengths=(2, 2),
        )
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(
            torch.randn(4, 4, 8),
            torch.randn(4, 2, 8).to("meta"),
            torch.randn(4, 2, 8),
            document_lengths=(2, 2),
        )
    # Deterministic fixture hash across identical runs.
    a = v.run_qwen4_qsa_sp_equivalence(sp_size=1, document_lengths=(2, 2), seed=34)
    b = v.run_qwen4_qsa_sp_equivalence(sp_size=1, document_lengths=(2, 2), seed=34)
    assert a["fixture"]["sha256"] == b["fixture"]["sha256"]
    c = v.run_qwen4_qsa_sp_equivalence(sp_size=1, document_lengths=(2, 2), seed=35)
    assert a["fixture"]["sha256"] != c["fixture"]["sha256"]


# ---------------------------------------------------------------------------
# GDN
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gdn_sp1_baseline():
    return v.run_qwen4_gdn_sp_equivalence(
        sp_size=1,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )


@pytest.fixture(scope="module")
def gdn_sp2_baseline():
    return v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )


@pytest.fixture(scope="module")
def gdn_sp4_zero_bf16_channel_order():
    return v.run_qwen4_gdn_sp_equivalence(
        sp_size=4,
        shard_lengths=(0, 2, 0, 2),
        sequence_lengths=(2, 2),
        activation_dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        seed=33,
        norm_weight_per_head=True,
        channel_order=("v", "q", "k"),
    )


@pytest.fixture(scope="module")
def gdn_sp2_steps2():
    return v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
        steps=2,
    )


def test_gdn_oracle_self_check_and_fixtures():
    oracle = v._gdn_oracle_self_check()
    assert oracle["status"] == "passed"
    expected_cases = {
        "one_token_ratio2",
        "one_token_ratio3",
        "two_token_fp32_state",
        "two_token_bf16_state",
        "packed_multislot_k40_fp32",
        "qk_l2norm_kv_fp32",
        "softplus_threshold_fp32",
        "actual_geometry_one_token_fp32",
        "actual_geometry_two_token_fp32",
        "batched_one_token_ratio2",
        "batched_two_token_fp32_state",
    }
    assert set(oracle["cases"]) == expected_cases
    for name, case in oracle["cases"].items():
        assert case["status"] == "passed"
        assert set(case["tensors"]) == {"output", "state"}
        assert "fixture" in case and "seed" in case["fixture"]
        for entry in case["tensors"].values():
            assert entry["passed"] is True
            assert entry["comparison"] in {"raw_bit", "within_tolerance"}
    disc = oracle["discriminators"]["rounding_discriminator"]
    assert disc["status"] == "passed" and disc["observed"] is True
    bf_state = oracle["cases"]["two_token_bf16_state"]["tensors"]["state"]
    assert bf_state["comparison"] == "raw_bit"
    json.dumps(oracle)


def _ownership_failed(report: dict) -> list[str]:
    return [
        name
        for name, check in report["checks"].items()
        if ".ownership." in name and check["status"] == "failed"
    ]


def test_gdn_ownership_oracle_independent_geometry():
    geom = v._independent_gdn_rank_geometry(
        num_k_heads=16,
        num_v_heads=32,
        key_dim=128,
        value_dim=128,
        sp_size=4,
        rank=2,
        channel_order=("v", "q", "k"),
    )
    assert geom["k_head_range"] == (8, 4)
    assert geom["v_head_range"] == (16, 8)
    assert geom["v_channel_range"] == (2048, 1024)
    assert geom["q_channel_range"] == (5120, 512)
    assert geom["k_channel_range"] == (7168, 512)
    assert geom["local_channel_ranges"] == {"v": (0, 1024), "q": (1024, 512), "k": (1536, 512)}
    # Matches layout geometry in the normal case but uses no slicing helpers.
    slicing = qwen4_ulysses.gdn_head_slicing(16, 32, 128, 128, 4, 2, channel_order=("v", "q", "k"))
    assert geom["k_head_range"] == slicing.k_head_range
    assert geom["v_head_range"] == slicing.v_head_range
    assert geom["q_channel_range"] == slicing.q_channel_range
    assert geom["k_channel_range"] == slicing.k_channel_range
    assert geom["v_channel_range"] == slicing.v_channel_range
    full = torch.arange(8192 * 2, dtype=torch.float32).reshape(8192, 2)
    sliced = v._gdn_explicit_expected_channel_slices(full, channel_axis=0, geometry=geom)
    expected = torch.cat(
        [full[2048:3072], full[5120:5632], full[7168:7680]],
        dim=0,
    )
    assert torch.equal(sliced, expected)


def test_gdn_ownership_oracle_rejects_qk_channel_swap(monkeypatch):
    original = GDNHeadSlicing.global_channel_range

    def swapped(self, group):
        if group == "q":
            return original(self, "k")
        if group == "k":
            return original(self, "q")
        return original(self, group)

    monkeypatch.setattr(GDNHeadSlicing, "global_channel_range", swapped)
    report = v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )
    assert report["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_weight"]["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_bias"]["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_state.dim_first"]["status"] == "failed"
    assert "r0.step1.control.ownership.conv_weight" in _ownership_failed(report)


def test_gdn_ownership_oracle_rejects_wrong_rank_slicing(monkeypatch):
    original = qwen4_ulysses.gdn_head_slicing

    def wrong_rank(
        num_k_heads,
        num_v_heads,
        key_dim,
        value_dim,
        sp_size,
        sp_rank,
        channel_order=("q", "k", "v"),
    ):
        return original(
            num_k_heads,
            num_v_heads,
            key_dim,
            value_dim,
            sp_size,
            (sp_rank + 1) % sp_size,
            channel_order=channel_order,
        )

    monkeypatch.setattr(qwen4_ulysses, "gdn_head_slicing", wrong_rank)
    report = v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
        norm_weight_per_head=True,
    )
    assert report["status"] == "failed"
    for name in (
        "A_log",
        "dt_bias",
        "state_initial",
        "conv_weight",
        "conv_state.dim_first",
        "norm_weight",
    ):
        assert report["checks"][f"r0.step1.control.ownership.{name}"]["status"] == "failed", name


def test_gdn_ownership_oracle_rejects_channel_offset(monkeypatch):
    original = GDNHeadSlicing.global_channel_range

    def shifted(self, group):
        start, count = original(self, group)
        if self.sp_rank == 0:
            return start + 1, count
        return start, count

    monkeypatch.setattr(GDNHeadSlicing, "global_channel_range", shifted)
    report = v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )
    assert report["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_weight"]["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_state.dim_first"]["status"] == "failed"
    assert "r0.step1.control.ownership.conv_weight" in _ownership_failed(report)


def test_gdn_ownership_oracle_rejects_ignored_channel_order(monkeypatch):
    original = qwen4_ulysses.gdn_head_slicing

    def canonical_only(
        num_k_heads,
        num_v_heads,
        key_dim,
        value_dim,
        sp_size,
        sp_rank,
        channel_order=("q", "k", "v"),
    ):
        return original(
            num_k_heads,
            num_v_heads,
            key_dim,
            value_dim,
            sp_size,
            sp_rank,
            channel_order=("q", "k", "v"),
        )

    monkeypatch.setattr(qwen4_ulysses, "gdn_head_slicing", canonical_only)
    report = v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
        channel_order=("v", "q", "k"),
    )
    assert report["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_weight"]["status"] == "failed"
    assert "r0.step1.control.ownership.conv_weight" in _ownership_failed(report)


def test_gdn_ownership_oracle_rejects_equal_width_qk_order_swap(monkeypatch):
    """channel_order=("k","q","v") with ignored order is byte-equal on Q/K slices.

    The raw concatenated conv slice is identical because Q/K have equal width, but
    the per-role geometry metadata and canonical local channel restoration differ.
    """
    original = qwen4_ulysses.gdn_head_slicing

    def canonical_only(
        num_k_heads,
        num_v_heads,
        key_dim,
        value_dim,
        sp_size,
        sp_rank,
        channel_order=("q", "k", "v"),
    ):
        return original(
            num_k_heads,
            num_v_heads,
            key_dim,
            value_dim,
            sp_size,
            sp_rank,
            channel_order=("q", "k", "v"),
        )

    monkeypatch.setattr(qwen4_ulysses, "gdn_head_slicing", canonical_only)
    report = v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
        channel_order=("k", "q", "v"),
    )
    assert report["status"] == "failed"
    for name in (
        "r0.step1.control.ownership.channel_order",
        "r0.step1.control.ownership.global_channel_range.q",
        "r0.step1.control.ownership.global_channel_range.k",
        "r0.step1.control.ownership.local_channel_range.q",
        "r0.step1.control.ownership.local_channel_range.k",
        "r0.step1.control.ownership.reorder_local_conv_state",
        "r0.step1.control.ownership.reorder_local_conv_weight",
    ):
        assert report["checks"][name]["status"] == "failed", name
    # Equal-width concatenation is the blind spot; per-role/restore checks catch it.
    assert report["checks"]["r0.step1.control.ownership.conv_weight"]["status"] == "passed"


def test_gdn_ownership_oracle_rejects_broken_local_channel_restore(monkeypatch):
    def identity_reorder(self, tensor, *, channel_axis=1):
        return tensor.contiguous()

    monkeypatch.setattr(
        qwen4_ulysses.Qwen4GDNSPLayout, "reorder_local_conv_channels", identity_reorder
    )
    report = v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
        channel_order=("k", "q", "v"),
    )
    assert report["status"] == "failed"
    assert (
        report["checks"]["r0.step1.control.ownership.reorder_local_conv_state"]["status"]
        == "failed"
    )
    assert (
        report["checks"]["r0.step1.control.ownership.reorder_local_conv_weight"]["status"]
        == "failed"
    )
    assert report["checks"]["r0.step1.control.ownership.conv_weight"]["status"] == "passed"


def test_gdn_ownership_oracle_rejects_inflated_channel_total(monkeypatch, gdn_sp2_baseline):
    original = qwen4_ulysses.gdn_head_slicing

    def inflated(*args, **kwargs):
        slicing = original(*args, **kwargs)
        return dataclasses.replace(slicing, channel_total=slicing.channel_total + 128)

    monkeypatch.setattr(qwen4_ulysses, "gdn_head_slicing", inflated)
    report = v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )
    assert report["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.channel_total"]["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_weight"]["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_bias"]["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_state.dim_first"]["status"] == "failed"
    assert report["checks"]["r0.step1.control.ownership.conv_state.sd"]["status"] == "failed"
    assert "r0.step1.control.ownership.conv_weight" in _ownership_failed(report)
    # Fixture sizing is independent of the tested slicing.channel_total.
    assert (
        report["fixture"]["step_hashes"][0]["sha256"]
        == gdn_sp2_baseline["fixture"]["step_hashes"][0]["sha256"]
    )


def test_fixture_generation_isolated_from_global_default_dtype():
    previous = torch.get_default_dtype()
    v._gdn_oracle_self_check_cached.cache_clear()
    v._qsa_oracle_self_check_cached.cache_clear()
    try:
        torch.set_default_dtype(torch.float64)
        qsa64 = v.run_qwen4_qsa_sp_equivalence(
            sp_size=1, document_lengths=(2, 2), activation_dtype=torch.float32, seed=34
        )
        gdn64 = v.run_qwen4_gdn_sp_equivalence(
            sp_size=1,
            sequence_lengths=(1, 1),
            activation_dtype=torch.float32,
            state_dtype=torch.float32,
            seed=33,
        )
        assert v._gdn_oracle_self_check()["status"] == "passed"
        assert v._qsa_oracle_self_check()["status"] == "passed"
    finally:
        torch.set_default_dtype(previous)
        v._gdn_oracle_self_check_cached.cache_clear()
        v._qsa_oracle_self_check_cached.cache_clear()
    qsa32 = v.run_qwen4_qsa_sp_equivalence(
        sp_size=1, document_lengths=(2, 2), activation_dtype=torch.float32, seed=34
    )
    gdn32 = v.run_qwen4_gdn_sp_equivalence(
        sp_size=1,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )
    assert qsa64["fixture"]["sha256"] == qsa32["fixture"]["sha256"]
    assert len(qsa64["fixture"]["sha256"]) == 64
    assert (
        gdn64["fixture"]["step_hashes"][0]["sha256"] == gdn32["fixture"]["step_hashes"][0]["sha256"]
    )
    for report in (qsa64, qsa32, gdn64, gdn32):
        oracle_key = "qsa_oracle" if report["op"] == "qsa" else "gdn_oracle"
        assert report["self_checks"][oracle_key]["status"] == "passed"
        if _fingerprint_allowed(report):
            assert report["status"] == "passed"


def test_gdn_harness_reports_schema_and_checks(gdn_sp1_baseline, gdn_sp2_baseline):
    for report, sp in ((gdn_sp1_baseline, 1), (gdn_sp2_baseline, 2)):
        _assert_schema(report)
        assert report["op"] == "gdn"
        assert report["claim_scope"] == (
            "gdn_recurrence_reference" if sp == 1 else "gdn_recurrence_exchange_proxy"
        )
        assert report["indexer_sp_policy"] is None
        assert report["self_checks"]["gdn_oracle"]["status"] == "passed"
        assert len(report["fixture"]["step_hashes"]) == 1
        assert len(report["fixture"]["step_hashes"][0]["sha256"]) == 64
        assert report["diagnostic"]["oracle"]["status"] == "passed"
        assert "step1" in report["diagnostic"]
        assert "r0.step1.control.ownership.A_log" in report["checks"]
        assert "r0.step1.control.ownership.conv_state.dim_first" in report["checks"]
        assert "r0.step1.control.ownership.conv_state_bf16.dim_first" in report["checks"]
        assert "r0.step1.control.ownership.norm_weight" in report["checks"]
        assert "r0.step1.control.exchange_roundtrip.output" in report["checks"]
        assert "r0.step1.output.sequence_shard" in report["checks"]
        assert "r0.step1.control.no_exchange_output" in report["checks"]
        if _fingerprint_allowed(report):
            assert report["status"] == "passed", [
                k for k, c in report["checks"].items() if c["status"] == "failed"
            ]
        # GDN report status comes only from checks/self_checks; diagnostic is non-gating.
        assert report["status"] == (
            "passed"
            if all(c["status"] in ("passed", "empty") for c in report["checks"].values())
            and report["self_checks"]["gdn_oracle"]["status"] == "passed"
            else "failed"
        )


def test_gdn_sp4_zero_bf16_and_channel_order(gdn_sp4_zero_bf16_channel_order):
    report = gdn_sp4_zero_bf16_channel_order
    _assert_schema(report)
    assert report["run_params"]["shard_lengths"] == [0, 2, 0, 2]
    assert report["run_params"]["channel_order"] == ["v", "q", "k"]
    assert report["run_params"]["norm_weight_per_head"] is True
    assert report["fixture"]["channel_order"] == ["v", "q", "k"]
    assert report["checks"]["r0.step1.control.ownership.input.q"]["status"] == "empty"
    assert report["checks"]["r2.step1.control.ownership.input.q"]["status"] == "empty"
    assert report["checks"]["r1.step1.output.sequence_shard"]["status"] != "failed"
    failed = [k for k, c in report["checks"].items() if c["status"] == "failed"]
    assert not failed
    if _fingerprint_allowed(report):
        assert report["status"] == "passed"


def test_gdn_multistep_state_mapping(gdn_sp2_steps2):
    report = gdn_sp2_steps2
    _assert_schema(report)
    assert "step1" in report["diagnostic"] and "step2" in report["diagnostic"]
    assert len(report["fixture"]["step_hashes"]) == 2
    assert report["fixture"]["step_hashes"][1]["input_seed"] == 33 + 1000 + 1
    assert "r0.step2.state.head_sharded" in report["checks"]
    assert "r1.step2.control.no_exchange_state" in report["checks"]
    assert "r0.step1.control.ownership.A_log" in report["checks"]
    assert "r0.step2.control.ownership.A_log" not in report["checks"]
    failed = [k for k, c in report["checks"].items() if c["status"] == "failed"]
    assert not failed
    if _fingerprint_allowed(report):
        assert report["status"] == "passed"


def test_gdn_proxy_fidelity_sp1_aggregates_control_failure_across_ranks(monkeypatch):
    # Prewarm the cached oracle so the wrapped reference only runs in the harness body.
    v._gdn_oracle_self_check_cached.cache_clear()
    v._gdn_oracle_self_check()
    original = v.gdn_batched_reference
    calls = {"count": 0}

    def corrupt_rank0_no_exchange_output(*args, **kwargs):
        out, state = original(*args, **kwargs)
        calls["count"] += 1
        # Call order per step: SP1 batched, r0 direct, r0 post-exchange, r1 direct,
        # r1 post-exchange. Perturb only r0's post-exchange output.
        if calls["count"] == 3:
            out = out + 1.0
        return out, state

    monkeypatch.setattr(v, "gdn_batched_reference", corrupt_rank0_no_exchange_output)
    report = v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )
    assert calls["count"] == 5
    assert report["checks"]["r0.step1.control.no_exchange_output"]["status"] == "failed"
    assert report["checks"]["r1.step1.control.no_exchange_output"]["status"] == "passed"
    step_diag = report["diagnostic"]["step1"]
    assert step_diag["ranks"]["r0"]["status"] == "control_failure"
    assert step_diag["ranks"]["r1"]["status"] != "control_failure"
    # Step-level SP1 proxy fidelity must reflect any rank's control failure, not only
    # the last rank's iteration that previously overwrote it.
    assert step_diag["proxy_fidelity_sp1"]["output"]["status"] == "control_failure"
    assert step_diag["proxy_fidelity_sp1"]["state"]["status"] == "control_failure"


def test_gdn_validation_caps_and_errors():
    for kwargs in (
        {"sp_size": 3},
        {"sp_size": True},
        {"sequence_lengths": ()},
        {"sequence_lengths": (0, 2)},
        {"sequence_lengths": (1025,)},
        {"sequence_lengths": (1,) * 33},
        {"steps": 17},
        {"steps": 0},
        {"steps": True},
        {"seed": -1},
        {"seed": 2**63},
        {"norm_weight_per_head": 1},
        {"channel_order": ("q", "k")},
        {"channel_order": "qkv"},
        {"channel_order": b"qkv"},
        {"activation_dtype": torch.float64},
        {"state_dtype": torch.float16},
        {"sequence_lengths": (3,), "sp_size": 2},
    ):
        args = {"sp_size": 1, "sequence_lengths": (1, 1), "steps": 1}
        args.update(kwargs)
        with pytest.raises(v.UlyssesSPError):
            v.run_qwen4_gdn_sp_equivalence(**args)
    # Reference validation errors, including meta tensors.
    fx = v._seed37_fixture()
    with pytest.raises(v.UlyssesSPError):
        v.gdn_per_head_reference(
            fx["mixed_qkv"].to("meta"),
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=2,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=False,
        )
    with pytest.raises(v.UlyssesSPError):
        v.gdn_batched_reference(
            fx["mixed_qkv"],
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=2,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=0.0,
            use_qk_l2norm=False,
        )
    with pytest.raises(v.UlyssesSPError):
        v.gdn_per_head_reference(
            fx["mixed_qkv"],
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=3,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=False,
        )
    with pytest.raises(v.UlyssesSPError):
        v.gdn_per_head_reference(
            fx["mixed_qkv"],
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=2,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=1,  # type: ignore[arg-type]
        )
    with pytest.raises(v.UlyssesSPError):
        v.gdn_per_head_reference(
            fx["mixed_qkv"][:0],
            fx["a"][:0],
            fx["b"][:0],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            torch.tensor([0], dtype=torch.int32),
            num_k_heads=2,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=False,
        )


# ---------------------------------------------------------------------------
# Suite manifest
# ---------------------------------------------------------------------------


def test_suite_manifest_loader_consumer_and_invalid_manifests(tmp_path):
    manifest_path = Path("configs/suites/ws2/qw4-33-ulysses-sp.json")
    manifest = v.load_qwen4_ws2_suite(str(manifest_path))
    assert manifest["schema_version"] == "ws2_suite/v1"
    for target in manifest["pytest_targets"]:
        assert Path(target).exists(), target
    assert {case["name"] for case in manifest["cases"]} == {
        "qsa_sp1",
        "qsa_sp2",
        "gdn_sp1",
        "gdn_sp2",
    }
    reports = v.run_qwen4_ws2_suite(manifest)
    assert set(reports) == {"qsa_sp1", "qsa_sp2", "gdn_sp1", "gdn_sp2"}
    for name, report in reports.items():
        _assert_schema(report)
        if _fingerprint_allowed(report):
            assert report["status"] == "passed", (
                name,
                [k for k, c in report["checks"].items() if c["status"] == "failed"],
            )
        else:
            # Unvalidated dispatch: capability-independent checks/self-checks must pass.
            assert (
                report["self_checks"]["qsa_oracle" if report["op"] == "qsa" else "gdn_oracle"][
                    "status"
                ]
                == "passed"
            )
            for check_name, check in report["checks"].items():
                if ".control." in check_name:
                    assert check["status"] in ("passed", "empty"), (name, check_name)
            if report["op"] == "gdn":
                assert report["status"] == "passed", (
                    name,
                    [k for k, c in report["checks"].items() if c["status"] == "failed"],
                )
            elif report["status"] == "failed":
                assert report["diagnostic"]["status"] == "unexpected_drift"
                assert "qsa_head_slice_invariance_not_established_on_dispatch" in report["notes"]
                for check_name, check in report["checks"].items():
                    if check["status"] == "failed":
                        assert check_name.endswith(
                            (".output.head_sharded", ".lse.head_sharded", ".output.sequence_shard")
                        ), (name, check_name)
                assert any(
                    report["checks"].get(f"r{r}.step1.output.head_sharded", {}).get("status")
                    == "failed"
                    or report["checks"].get(f"r{r}.step1.lse.head_sharded", {}).get("status")
                    == "failed"
                    for r in range(report["topology"]["sp_size"])
                )
    # Negative manifest loading cases.
    base = json.loads(manifest_path.read_text())
    bad_cases = []
    for mutate in (
        lambda d: d.update(schema_version="bad"),
        lambda d: d.update(extra=1),
        lambda d: d["cases"][0].update(runner="unknown"),
        lambda d: d["cases"][0]["kwargs"].pop("sp_size"),
        lambda d: d["cases"][0]["kwargs"].update(unknown_kw=1),
        lambda d: d["cases"][2]["kwargs"].update(extra=1),
        lambda d: d["cases"].append(dict(d["cases"][0])),
        lambda d: d["cases"][0]["kwargs"].update(document_lengths="22"),
        lambda d: d["cases"][0]["kwargs"].update(activation_dtype="float64"),
    ):
        data = json.loads(json.dumps(base))
        mutate(data)
        path = tmp_path / f"bad_{len(bad_cases)}.json"
        path.write_text(json.dumps(data))
        bad_cases.append(path)
    for path in bad_cases:
        with pytest.raises(v.UlyssesSPError):
            v.load_qwen4_ws2_suite(str(path))
    with pytest.raises(TypeError):
        v.run_qwen4_ws2_suite(
            {
                "cases": [
                    {
                        "name": "gdn_extra",
                        "runner": "run_qwen4_gdn_sp_equivalence",
                        "kwargs": {"sp_size": 1, "sequence_lengths": [1, 1], "extra": 1},
                    }
                ]
            }
        )
    with pytest.raises(v.UlyssesSPError):
        v.load_qwen4_ws2_suite(str(tmp_path / "missing.json"))
