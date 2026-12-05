# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for the fixed-input ablation identity (roadmap #872, task 11)."""

from __future__ import annotations

import json

import pytest
import torch

from rl_engine.validation.ablation.fixed_input import (
    FIXED_INPUT_REQUIRED_ARTIFACTS,
    FixedInputError,
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    FixedInputProbability,
    dump_fixed_input,
    fixed_input_fingerprint,
    fixed_input_manifest_from_dict,
    load_fixed_input,
)
from rl_engine.validation.cross_config.artifacts import ArtifactError, ArtifactStore
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    SemanticIdentitySpec,
)


def _identity(token_offset: int = 0, *, position_ids: bool = False) -> SemanticIdentitySpec:
    token_rows = (
        (1 + token_offset, 2 + token_offset, 3 + token_offset, 4 + token_offset),
        (5 + token_offset, 6 + token_offset, 7 + token_offset, 8 + token_offset),
    )
    selected_rows = (
        (0 + token_offset, 2 + token_offset, 3 + token_offset, 0 + token_offset),
        (0 + token_offset, 0 + token_offset, 7 + token_offset, 8 + token_offset),
    )
    active_rows = (
        (False, True, True, False),
        (False, False, True, True),
    )
    attention_rows = (
        (True, True, True, True),
        (True, True, True, True),
    )
    position_rows = (
        (0, 1, 2, 3),
        (10, 11, 12, 13),
    ) if position_ids else ()
    return SemanticIdentitySpec(
        checkpoint_id="qwen25-05b-fixed",
        model_version="v0",
        tokenizer_policy="qwen25-bpe-v1",
        token_ids=token_rows,
        selected_token_ids=selected_rows,
        active_mask=active_rows,
        attention_mask=attention_rows,
        position_ids=position_rows,
        pre_update_state="step-100",
    )


def _batch(identity: SemanticIdentitySpec) -> CanonicalScoringBatch:
    position = (
        torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13]], dtype=torch.long)
        if identity.position_ids
        else None
    )
    return CanonicalScoringBatch(
        identity=identity,
        input_ids=torch.tensor(list(identity.token_ids), dtype=torch.long),
        selected_token_ids=torch.tensor(list(identity.selected_token_ids), dtype=torch.long),
        active_mask=torch.tensor(list(identity.active_mask), dtype=torch.bool),
        attention_mask=torch.tensor(list(identity.attention_mask), dtype=torch.bool),
        position_ids=position,
    )


def _manifest(
    identity: SemanticIdentitySpec,
    *,
    experiment_id: str = "fixed-input-test",
) -> FixedInputManifest:
    return FixedInputManifest(
        identity=identity,
        experiment_id=experiment_id,
        model=FixedInputModel(model_id="qwen2.5-0.5b", checkpoint_digest="a" * 64),
        scenario_id="cpu-unit",
        probability=FixedInputProbability(temperature=1.0, score_dtype="float32"),
        parallel=FixedInputParallelLayout(tp=1, cp=1),
    )


def test_dump_and_load_round_trip(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = _manifest(_identity())
    attempt_dir = dump_fixed_input(store, manifest, _batch(manifest.identity))

    assert (attempt_dir / "COMPLETE").is_file()
    record = load_fixed_input(store, manifest.experiment_id)

    assert record.attempt_dir == attempt_dir
    assert fixed_input_fingerprint(record.manifest) == fixed_input_fingerprint(manifest)
    assert record.manifest.to_dict() == manifest.to_dict()
    assert torch.equal(record.batch.input_ids, torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]))
    assert torch.equal(
        record.batch.selected_token_ids,
        torch.tensor([[0, 2, 3, 0], [0, 0, 7, 8]], dtype=torch.long),
    )
    assert torch.equal(
        record.batch.active_mask,
        torch.tensor([[False, True, True, False], [False, False, True, True]]),
    )


def test_round_trip_with_position_ids(tmp_path):
    store = ArtifactStore(tmp_path)
    identity = _identity(position_ids=True)
    manifest = _manifest(identity)

    dump_fixed_input(store, manifest, _batch(identity))
    record = load_fixed_input(store, manifest.experiment_id)

    assert torch.equal(
        record.batch.position_ids, torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13]])
    )


def test_fingerprint_is_content_addressed(tmp_path):
    identity = _identity()
    other = _identity(token_offset=1)

    assert fixed_input_fingerprint(_manifest(identity)) == fixed_input_fingerprint(
        _manifest(identity)
    )
    assert fixed_input_fingerprint(_manifest(identity)) != fixed_input_fingerprint(
        _manifest(other)
    )


def test_dump_rejects_batch_identity_mismatch(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = _manifest(_identity())
    other_batch = _batch(_identity(token_offset=1))

    with pytest.raises(FixedInputError, match="does not match the manifest identity"):
        dump_fixed_input(store, manifest, other_batch)


def test_redump_of_identical_input_is_accepted(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = _manifest(_identity())
    first = dump_fixed_input(store, manifest, _batch(manifest.identity))
    second = dump_fixed_input(store, manifest, _batch(manifest.identity))

    assert first != second
    record = load_fixed_input(store, manifest.experiment_id)
    assert record.attempt_dir == second
    assert fixed_input_fingerprint(record.manifest) == fixed_input_fingerprint(manifest)


def test_redump_of_different_input_is_rejected(tmp_path):
    store = ArtifactStore(tmp_path)
    dump_fixed_input(store, _manifest(_identity()), _batch(_identity()))

    other_manifest = _manifest(_identity(token_offset=1))
    with pytest.raises(ArtifactError, match="resume metadata differs"):
        dump_fixed_input(store, other_manifest, _batch(other_manifest.identity))


def test_tampered_batch_fails_load(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = _manifest(_identity())
    attempt_dir = dump_fixed_input(store, manifest, _batch(manifest.identity))

    batch_path = attempt_dir / "batch.pt"
    batch_path.write_bytes(batch_path.read_bytes() + b"\x00tamper")

    with pytest.raises(FixedInputError, match="failed validation"):
        load_fixed_input(store, manifest.experiment_id)


def test_tampered_manifest_fails_load(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = _manifest(_identity())
    attempt_dir = dump_fixed_input(store, manifest, _batch(manifest.identity))

    payload = json.loads((attempt_dir / "manifest.json").read_text(encoding="utf-8"))
    payload["scenario_id"] = "rewritten"
    (attempt_dir / "manifest.json").write_text(
        json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(FixedInputError, match="failed validation"):
        load_fixed_input(store, manifest.experiment_id)


def test_sealed_but_inconsistent_batch_is_refused(tmp_path):
    """A self-completed attempt whose batch disagrees with the identity fails."""

    store = ArtifactStore(tmp_path)
    manifest = _manifest(_identity())
    fingerprint = fixed_input_fingerprint(manifest)
    store.initialize_experiment(
        manifest.experiment_id,
        experiment=manifest.to_dict(),
        plan=(
            {
                "schema_version": "ablation.fixed_input_plan.v1",
                "fixed_input_fingerprint": fingerprint,
            },
        ),
    )
    attempt_dir = store.create_attempt(manifest.experiment_id, "input")
    store.write_json(attempt_dir, "manifest", manifest.to_dict())
    store.write_tensor_bundle(
        attempt_dir,
        "batch",
        {
            "input_ids": torch.tensor([[9, 9, 9, 9], [9, 9, 9, 9]], dtype=torch.long),
            "selected_token_ids": torch.tensor([[9, 9, 9, 9], [9, 9, 9, 9]], dtype=torch.long),
            "active_mask": torch.zeros((2, 4), dtype=torch.bool),
            "attention_mask": torch.ones((2, 4), dtype=torch.bool),
        },
        metadata={
            "case_id": "input",
            "attempt_id": attempt_dir.name,
            "fixed_input_fingerprint": fingerprint,
        },
    )
    store.complete_attempt(
        attempt_dir,
        summary={
            "schema_version": "cross_config.complete.v1",
            "case_id": "input",
            "attempt_id": attempt_dir.name,
            "status": "FIXED_INPUT",
            "fixed_input_fingerprint": fingerprint,
        },
        required=FIXED_INPUT_REQUIRED_ARTIFACTS,
    )

    with pytest.raises(FixedInputError, match="does not match the manifest identity"):
        load_fixed_input(store, manifest.experiment_id)


def test_load_missing_experiment(tmp_path):
    store = ArtifactStore(tmp_path)
    with pytest.raises(FixedInputError, match="no fixed input recorded"):
        load_fixed_input(store, "never-dumped")


def test_manifest_from_dict_rejects_unknown_schema(tmp_path):
    with pytest.raises(FixedInputError, match="unsupported schema_version"):
        fixed_input_manifest_from_dict({"schema_version": "ablation.fixed_input.v0"})


def test_manifest_field_validation():
    identity = _identity()
    with pytest.raises(ValueError, match="model_id"):
        FixedInputModel(model_id="", checkpoint_digest="a" * 64)
    with pytest.raises(ValueError, match="temperature"):
        FixedInputProbability(temperature=0.0)
    with pytest.raises(ValueError, match="score_dtype"):
        FixedInputProbability(score_dtype="int8")
    with pytest.raises(ValueError, match="tp"):
        FixedInputParallelLayout(tp=0)
    with pytest.raises(ValueError, match="experiment_id"):
        FixedInputManifest(
            identity=identity,
            experiment_id="nested/path",
            model=FixedInputModel(model_id="m", checkpoint_digest="d"),
        )
