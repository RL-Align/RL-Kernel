# SPDX-License-Identifier: Apache-2.0
"""Tests for QW4-38 WS2 trainer mode and per-token policy version contract."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.contracts.qwen4_trainer_mode import (
    SamplePolicyVersions,
    TrainerMode,
    TrainerModeBatchContract,
    validate_strict_trainer_mode,
)

SHA = "a" * 64


def _sync_batch(version: int = 7, backend: str = "cuda") -> TrainerModeBatchContract:
    return TrainerModeBatchContract(
        mode=TrainerMode.SYNC_COLOCATE,
        actor_weight_version=version,
        rollout_weight_version=version,
        refit_acked=True,
        samples=(
            SamplePolicyVersions.uniform("s0", 4, version, active_mask=(True, True, True, False)),
            SamplePolicyVersions.uniform("s1", 3, version),
        ),
        backend=backend,
        weight_sha256=SHA,
    )


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_sync_colocate_passes_strict_gate_and_roundtrips(backend: str) -> None:
    batch = _sync_batch(version=5, backend=backend)
    assert batch.policy.strict_gate_eligible is True
    assert batch.policy.requires_single_version_per_sample is True
    assert batch.policy.requires_per_token_policy_version is False
    assert batch.unique_batch_versions == (5,)
    assert batch.max_token_staleness == 0

    batch.check_gate(strict=True)
    raw = json.loads(json.dumps(batch.to_dict()))
    restored = validate_strict_trainer_mode(raw)
    assert restored == batch


def test_sync_colocate_rejects_unacked_or_mismatched_versions() -> None:
    sample = SamplePolicyVersions.uniform("s0", 3, 5)
    with pytest.raises(ContractResolveError, match="refit_acked"):
        TrainerModeBatchContract(
            mode=TrainerMode.SYNC_COLOCATE,
            actor_weight_version=5,
            rollout_weight_version=5,
            refit_acked=False,
            samples=(sample,),
            weight_sha256=SHA,
        )
    with pytest.raises(ContractResolveError, match="requires weight_sha256"):
        TrainerModeBatchContract(
            mode=TrainerMode.SYNC_COLOCATE,
            actor_weight_version=5,
            rollout_weight_version=5,
            refit_acked=True,
            samples=(sample,),
        )
    with pytest.raises(ContractResolveError, match="requires actor_weight_version"):
        TrainerModeBatchContract(
            mode=TrainerMode.SYNC_COLOCATE,
            actor_weight_version=6,
            rollout_weight_version=5,
            refit_acked=True,
            samples=(SamplePolicyVersions.uniform("s0", 3, 6),),
            weight_sha256=SHA,
        )
    with pytest.raises(ContractResolveError, match="multiple active policy versions"):
        TrainerModeBatchContract(
            mode=TrainerMode.SYNC_COLOCATE,
            actor_weight_version=5,
            rollout_weight_version=5,
            refit_acked=True,
            samples=(
                SamplePolicyVersions(
                    sample_id="s0",
                    token_policy_versions=(4, 5, None),
                    active_mask=(True, True, False),
                ),
            ),
            weight_sha256=SHA,
        )
    with pytest.raises(ContractResolveError, match="version 4 != actor_weight_version 5"):
        TrainerModeBatchContract(
            mode=TrainerMode.SYNC_COLOCATE,
            actor_weight_version=5,
            rollout_weight_version=5,
            refit_acked=True,
            samples=(SamplePolicyVersions.uniform("s0", 3, 4),),
            weight_sha256=SHA,
        )


@pytest.mark.parametrize("mode", [TrainerMode.COLOCATE_ASYNC, TrainerMode.OFF_POLICY])
def test_async_modes_record_per_token_versions_and_fail_strict_gate(mode: TrainerMode) -> None:
    # Inactive token carries a distinct valid version (9) to prove active_mask excludes it
    s0 = SamplePolicyVersions(
        sample_id="s0",
        token_policy_versions=(3, 3, 5, 9),
        active_mask=(True, True, True, False),
    )
    s1 = SamplePolicyVersions(
        sample_id="s1",
        token_policy_versions=(4, 5, None),
        active_mask=(True, True, False),
    )
    batch = TrainerModeBatchContract(
        mode=mode,
        actor_weight_version=6,
        rollout_weight_version=5,
        refit_acked=False,
        samples=(s0, s1),
    )
    assert batch.policy.strict_gate_eligible is False
    assert batch.policy.requires_single_version_per_sample is False
    assert batch.policy.requires_per_token_policy_version is True
    assert batch.unique_batch_versions == (3, 4, 5)
    assert batch.max_token_staleness == 3

    batch.check_gate(strict=False)
    restored = TrainerModeBatchContract.from_dict(json.loads(json.dumps(batch.to_dict())))
    assert restored == batch

    with pytest.raises(ContractResolveError, match="ineligible for strict"):
        batch.check_gate(strict=True)
    with pytest.raises(ContractResolveError, match="ineligible for strict"):
        validate_strict_trainer_mode(batch.to_dict())


def test_async_rejects_future_token_or_rollout_version() -> None:
    with pytest.raises(ContractResolveError, match="newer than rollout_weight_version"):
        TrainerModeBatchContract(
            mode=TrainerMode.COLOCATE_ASYNC,
            actor_weight_version=6,
            rollout_weight_version=4,
            refit_acked=True,
            samples=(
                SamplePolicyVersions(
                    sample_id="s0",
                    token_policy_versions=(4, 5),
                    active_mask=(True, True),
                ),
            ),
        )
    with pytest.raises(
        ContractResolveError, match="rollout_weight_version .* <= actor_weight_version"
    ):
        TrainerModeBatchContract(
            mode=TrainerMode.COLOCATE_ASYNC,
            actor_weight_version=5,
            rollout_weight_version=6,
            refit_acked=True,
            samples=(SamplePolicyVersions.uniform("s0", 2, 5),),
        )
    sample = SamplePolicyVersions.uniform("s0", 2, 5)
    with pytest.raises(ContractResolveError, match="newer than actor_weight_version"):
        sample.max_staleness(actor_weight_version=4)


def test_sample_policy_version_input_validation() -> None:
    with pytest.raises(ContractResolveError, match="at least one active token"):
        SamplePolicyVersions("s0", (None, None), (False, False))
    with pytest.raises(ContractResolveError, match="non-negative integer"):
        SamplePolicyVersions("s0", (None, 1), (True, True))
    with pytest.raises(ContractResolveError, match="non-negative integer"):
        SamplePolicyVersions("s0", (True, 1), (True, True))  # type: ignore[arg-type]
    with pytest.raises(ContractResolveError, match="equal length"):
        SamplePolicyVersions("s0", (1, 2), (True,))
    with pytest.raises(ContractResolveError, match="must match num_tokens"):
        SamplePolicyVersions.uniform("s0", num_tokens=4, weight_version=1, active_mask=(True, True))
    with pytest.raises(ContractResolveError, match="must be a sequence"):
        SamplePolicyVersions.from_dict(
            {"sample_id": "s0", "token_policy_versions": "12", "active_mask": [True, True]}
        )


def test_tampered_derived_labels_and_invalid_fields_fail_closed() -> None:
    raw = _sync_batch().to_dict()
    with pytest.raises(ContractResolveError, match="strict_gate_eligible"):
        TrainerModeBatchContract.from_dict({**raw, "strict_gate_eligible": False})
    with pytest.raises(ContractResolveError, match="unique_batch_versions"):
        TrainerModeBatchContract.from_dict({**raw, "unique_batch_versions": [6]})
    raw_v1 = _sync_batch(version=1).to_dict()
    with pytest.raises(ContractResolveError, match="unique_batch_versions"):
        TrainerModeBatchContract.from_dict({**raw_v1, "unique_batch_versions": [True]})
    with pytest.raises(ContractResolveError, match="unknown trainer mode"):
        TrainerModeBatchContract.from_dict({**raw, "mode": "bogus"})
    with pytest.raises(ContractResolveError, match="unknown trainer mode"):
        TrainerModeBatchContract.from_dict({**raw, "mode": []})
    with pytest.raises(ContractResolveError, match="weight_sha256"):
        TrainerModeBatchContract.from_dict({**raw, "weight_sha256": "not-a-sha"})
    with pytest.raises(ContractResolveError, match="duplicate sample_id"):
        TrainerModeBatchContract(
            mode=TrainerMode.SYNC_COLOCATE,
            actor_weight_version=1,
            rollout_weight_version=1,
            refit_acked=True,
            samples=(
                SamplePolicyVersions.uniform("dup", 2, 1),
                SamplePolicyVersions.uniform("dup", 2, 1),
            ),
            weight_sha256=SHA,
        )


def test_serialized_batch_requires_explicit_backend() -> None:
    data = _sync_batch(backend="rocm").to_dict()
    del data["backend"]
    with pytest.raises(ContractResolveError, match="missing required key 'backend'"):
        TrainerModeBatchContract.from_dict(data)


@pytest.mark.parametrize("invalid", [None, 5, "1", b"1"])
def test_direct_construction_rejects_non_sequences(invalid) -> None:
    batch = _sync_batch()
    sample = batch.samples[0]
    with pytest.raises(ContractResolveError, match="token_policy_versions must be a sequence"):
        replace(sample, token_policy_versions=invalid)
    with pytest.raises(ContractResolveError, match="active_mask must be a sequence"):
        replace(sample, active_mask=invalid)
    with pytest.raises(ContractResolveError, match="samples must be a sequence"):
        replace(batch, samples=invalid)


def test_mode_alias_cannot_contradict_strict_trainer_mode() -> None:
    data = _sync_batch().to_dict()
    assert validate_strict_trainer_mode({**data, "trainer_mode": data["mode"]}) == _sync_batch()
    with pytest.raises(ContractResolveError, match="trainer_mode and mode disagree"):
        validate_strict_trainer_mode({**data, "trainer_mode": "off_policy"})


@pytest.mark.parametrize("versions", [bytearray([1]), memoryview(b"\x01")])
def test_binary_buffers_are_not_version_lists(versions) -> None:
    with pytest.raises(ContractResolveError, match="token_policy_versions must be a sequence"):
        SamplePolicyVersions("s0", versions, (True,))


def test_uniform_rejects_invalid_mask_before_truth_testing() -> None:
    class Ambiguous:
        def __bool__(self):
            raise RuntimeError("truth value is ambiguous")

    with pytest.raises(ContractResolveError, match=r"active_mask\[0\] must be a boolean"):
        SamplePolicyVersions.uniform("s0", 1, 1, [Ambiguous()])  # type: ignore[list-item]


def test_sample_rejects_bool_as_derived_version() -> None:
    data = SamplePolicyVersions.uniform("s0", 1, 1).to_dict()
    with pytest.raises(ContractResolveError, match="unique_active_versions"):
        SamplePolicyVersions.from_dict({**data, "unique_active_versions": [True]})
