# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for the fixed-input ablation identity."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch

from rl_engine.validation.ablation._common import (
    BATCH_TENSOR_KEYS,
    SUPPORTED_SCORE_DTYPES,
    canonical_model_sha256,
    complete_summary,
    freeze_json_value,
    freeze_str_mapping,
    parse_score_dtype,
    read_json_object,
    score_dtype_name,
    thaw_json_value,
)
from rl_engine.validation.ablation.fixed_input import (
    FIXED_INPUT_REQUIRED_ARTIFACTS,
    FixedInputError,
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    FixedInputProbability,
    VocabContract,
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
        (
            (0, 1, 2, 3),
            (10, 11, 12, 13),
        )
        if position_ids
        else ()
    )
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

    assert torch.equal(record.batch.position_ids, torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13]]))


def test_canonical_scoring_batch_tensor_dict_round_trip():
    identity = _identity(position_ids=True)
    batch = _batch(identity)
    tensors = batch.to_tensor_dict()
    assert tuple(tensors.keys()) == BATCH_TENSOR_KEYS
    rebuilt = CanonicalScoringBatch.from_tensor_dict(identity, tensors)
    assert torch.equal(rebuilt.input_ids, batch.input_ids)
    assert torch.equal(rebuilt.position_ids, batch.position_ids)

    identity_no_pos = _identity(position_ids=False)
    batch_no_pos = _batch(identity_no_pos)
    tensors_no_pos = batch_no_pos.to_tensor_dict()
    assert "position_ids" not in tensors_no_pos
    rebuilt_no_pos = CanonicalScoringBatch.from_tensor_dict(identity_no_pos, tensors_no_pos)
    assert rebuilt_no_pos.position_ids is None


def test_fingerprint_is_content_addressed(tmp_path):
    identity = _identity()
    other = _identity(token_offset=1)

    assert fixed_input_fingerprint(_manifest(identity)) == fixed_input_fingerprint(
        _manifest(identity)
    )
    assert fixed_input_fingerprint(_manifest(identity)) != fixed_input_fingerprint(_manifest(other))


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
    assert issubclass(FixedInputError, ValueError)
    identity = _identity()
    with pytest.raises(FixedInputError, match="model_id"):
        FixedInputModel(model_id="", checkpoint_digest="a" * 64)
    with pytest.raises(FixedInputError, match="temperature"):
        FixedInputProbability(temperature=0.0)
    with pytest.raises(FixedInputError, match="temperature"):
        FixedInputProbability(temperature=float("nan"))
    with pytest.raises(FixedInputError, match="temperature"):
        FixedInputProbability(temperature=True)  # type: ignore[arg-type]
    with pytest.raises(FixedInputError, match="score_dtype"):
        FixedInputProbability(score_dtype="int8")
    with pytest.raises(FixedInputError, match="score_dtype"):
        FixedInputProbability(score_dtype="float64")
    with pytest.raises(FixedInputError, match="definition"):
        FixedInputProbability(definition="log_softmax_full_vocab")
    with pytest.raises(FixedInputError, match="tp"):
        FixedInputParallelLayout(tp=0)
    for bad_id in (".", "..", "nested/path", "nested\\path"):
        with pytest.raises(FixedInputError, match="experiment_id"):
            FixedInputManifest(
                identity=identity,
                experiment_id=bad_id,
                model=FixedInputModel(model_id="m", checkpoint_digest="d"),
            )


def test_vocab_contract_resolve_and_compatibility() -> None:
    for tp in (1, 2, 4):
        contract = VocabContract.resolve(151936, tp_size=tp, divisible_by=128)
        assert contract.real_vocab_size == 151936
        assert contract.padded_vocab_size == 152064
        assert contract.is_strict_rollout_compatible(tp)

    non_strict = VocabContract.resolve(
        151936, tp_size=1, divisible_by=128, require_strict_padding=False
    )
    assert non_strict.padded_vocab_size == 151936
    assert not non_strict.is_strict_rollout_compatible(1)

    odd_div = VocabContract.resolve(100, tp_size=1, divisible_by=63, require_strict_padding=True)
    assert odd_div.padded_vocab_size == 126
    assert odd_div.is_strict_rollout_compatible(1)

    with pytest.raises(FixedInputError, match="padded_vocab_size must be >= real_vocab_size"):
        VocabContract(real_vocab_size=256, padded_vocab_size=128)


def test_model_vocab_contract_validation() -> None:
    model = FixedInputModel(
        model_id="qwen3-8b",
        checkpoint_digest="b" * 64,
        real_vocab_size=151936,
        padded_vocab_size=152064,
    )
    assert model.real_vocab_size == 151936
    assert model.padded_vocab_size == 152064
    assert model.vocab_contract == VocabContract(real_vocab_size=151936, padded_vocab_size=152064)

    unset_model = FixedInputModel(model_id="m", checkpoint_digest="d")
    assert unset_model.vocab_contract is None

    # Half-set vocab fields are rejected at construction time, aligned with the
    # vocab_contract property contract enforced below.
    with pytest.raises(FixedInputError, match="must both be set"):
        FixedInputModel(model_id="m", checkpoint_digest="d", real_vocab_size=128)
    with pytest.raises(FixedInputError, match="must both be set"):
        FixedInputModel(model_id="m", checkpoint_digest="d", padded_vocab_size=128)

    for bad_value in (True, False, 0, -1, "151936"):
        with pytest.raises(FixedInputError, match="real_vocab_size"):
            FixedInputModel(
                model_id="m",
                checkpoint_digest="d",
                real_vocab_size=bad_value,  # type: ignore[arg-type]
            )
        with pytest.raises(FixedInputError, match="padded_vocab_size"):
            FixedInputModel(
                model_id="m",
                checkpoint_digest="d",
                padded_vocab_size=bad_value,  # type: ignore[arg-type]
            )

    with pytest.raises(FixedInputError, match="padded_vocab_size must be >= real_vocab_size"):
        FixedInputModel(
            model_id="m",
            checkpoint_digest="d",
            real_vocab_size=151936,
            padded_vocab_size=151000,
        )


def test_legacy_sealed_directory_round_trip_preserves_fingerprint(tmp_path) -> None:
    """Legacy sealed bundle without vocab/extra fields loads with identical fingerprint."""

    identity = _identity()
    legacy_manifest_dict = {
        "experiment_id": "legacy-sealed",
        "identity": identity.to_dict(),
        "model": {
            "checkpoint_digest": "a" * 64,
            "checkpoint_path": "",
            "model_id": "qwen2.5-0.5b",
            "revision": "",
            "schema_version": "ablation.fixed_input_model.v1",
        },
        "notes": {},
        "parallel": {
            "cp": 1,
            "schema_version": "ablation.fixed_input_parallel.v1",
            "sequence_parallel": False,
            "tp": 1,
        },
        "probability": {
            "definition": "log_softmax_selected_token",
            "schema_version": "ablation.fixed_input_probability.v1",
            "score_dtype": "float32",
            "temperature": 1.0,
        },
        "scenario_id": "legacy-unit",
        "schema_version": "ablation.fixed_input.v1",
    }
    legacy_fingerprint = hashlib.sha256(
        json.dumps(legacy_manifest_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    store = ArtifactStore(tmp_path)
    store.initialize_experiment(
        "legacy-sealed",
        experiment=legacy_manifest_dict,
        plan=(
            {
                "schema_version": "ablation.fixed_input_plan.v1",
                "fixed_input_fingerprint": legacy_fingerprint,
                "input_case_id": "input",
            },
        ),
    )
    attempt_dir = store.create_attempt("legacy-sealed", "input")
    store.write_json(attempt_dir, "manifest", legacy_manifest_dict)
    batch = _batch(identity)
    store.write_tensor_bundle(
        attempt_dir,
        "batch",
        batch.to_tensor_dict(),
        metadata={
            "case_id": "input",
            "attempt_id": attempt_dir.name,
            "fixed_input_fingerprint": legacy_fingerprint,
        },
    )
    store.complete_attempt(
        attempt_dir,
        summary={
            "schema_version": "cross_config.complete.v1",
            "case_id": "input",
            "attempt_id": attempt_dir.name,
            "status": "FIXED_INPUT",
            "experiment_id": "legacy-sealed",
            "fixed_input_fingerprint": legacy_fingerprint,
        },
        required=FIXED_INPUT_REQUIRED_ARTIFACTS,
    )

    record = load_fixed_input(store, "legacy-sealed")
    assert record.manifest.model.vocab_contract is None
    assert "real_vocab_size" not in record.manifest.model.to_dict()
    assert "padded_vocab_size" not in record.manifest.model.to_dict()
    assert "extra" not in record.manifest.to_dict()
    assert fixed_input_fingerprint(record.manifest) == legacy_fingerprint


def test_common_helpers_and_dtype_policy(tmp_path) -> None:
    assert SUPPORTED_SCORE_DTYPES == ("float32", "bfloat16", "float16")
    assert parse_score_dtype("float32") is torch.float32
    assert parse_score_dtype("fp32") is torch.float32
    assert parse_score_dtype("bfloat16") is torch.bfloat16
    assert parse_score_dtype("bf16") is torch.bfloat16
    assert parse_score_dtype("float16") is torch.float16
    assert parse_score_dtype("fp16") is torch.float16

    assert score_dtype_name(torch.float32) == "float32"
    assert score_dtype_name(torch.bfloat16) == "bfloat16"
    assert score_dtype_name(torch.float16) == "float16"

    for bad_name in ("float64", "fp64", "float8", "int8"):
        with pytest.raises(FixedInputError, match="unsupported score_dtype"):
            parse_score_dtype(bad_name, error_cls=FixedInputError)

    with pytest.raises(FixedInputError, match="unsupported score_dtype"):
        score_dtype_name(torch.float64, error_cls=FixedInputError)

    frozen = freeze_json_value({"nested": [1, {"k": "v"}]})
    assert isinstance(frozen["nested"], tuple)
    with pytest.raises(TypeError):
        frozen["nested"][1]["k"] = "mutated"
    assert thaw_json_value(frozen) == {"nested": [1, {"k": "v"}]}

    frozen_str = freeze_str_mapping({"a": 1, "b": "x"})
    assert dict(frozen_str) == {"a": "1", "b": "x"}

    json_file = tmp_path / "obj.json"
    json_file.write_text('{"x": 1}', encoding="utf-8")
    assert read_json_object(json_file) == {"x": 1}

    arr_file = tmp_path / "arr.json"
    arr_file.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(FixedInputError, match="object"):
        read_json_object(arr_file, error_cls=FixedInputError)

    model = FixedInputModel(model_id="m", checkpoint_digest="c" * 64)
    assert len(canonical_model_sha256(model)) == 64

    summary = complete_summary("input", "attempt-0001", "FIXED_INPUT", extra_key=42)
    assert summary == {
        "schema_version": "cross_config.complete.v1",
        "case_id": "input",
        "attempt_id": "attempt-0001",
        "status": "FIXED_INPUT",
        "extra_key": 42,
    }
