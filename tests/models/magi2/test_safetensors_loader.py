# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview safetensors loading and logical weight mapping (RFC #1114 row 17)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.magi2.checkpoint_identity import (
    CheckpointIdentitySpec,
    expected_preview_weight_keys,
)
from rl_engine.models.magi2.evidence import tensor_digest
from rl_engine.models.magi2.safetensors_loader import (
    ROUTER_BIAS_EMA_DERIVATION,
    LoadedWeights,
    PreviewWeightMapping,
    ShardedSafetensorsReader,
    WeightLoadError,
    load_preview_weights,
    validate_preview_checkpoint,
)

_ROPE = "pre_adapter.rope.bands"
_ALPHA = "block.layers.0.mhc_alpha_pre_attn"
_SINKS = "block.layers.0.attention.sinks"
_ROUTER = "block.layers.2.mlp.moe_mlp.router.expert_bias"
_ROUTER_EMA = _ROUTER + "_ema"
_LINEAR_G = "block.layers.0.attention.linear_g.weight"


class _SmallSpecSpec(CheckpointIdentitySpec):
    """Configurable subset of the row 01 Preview manifest for small fixtures."""

    def __init__(self, keys: tuple[str, ...], *, num_shards: int = 2) -> None:
        super().__init__(
            expected_num_shards=num_shards,
            expected_total_size_bytes=None,
        )
        object.__setattr__(self, "_small_keys", frozenset(keys))

    def expected_preview_keys(self) -> frozenset[str]:
        return self._small_keys


def _small_spec(keys: list[str], *, num_shards: int = 2) -> CheckpointIdentitySpec:
    return _SmallSpecSpec(tuple(sorted(keys)), num_shards=num_shards)


def _small_tensors() -> dict[str, torch.Tensor]:
    return {
        _ROPE: torch.arange(16, dtype=torch.float32),
        _ALPHA: torch.tensor([0.25], dtype=torch.float32),
        _SINKS: torch.arange(24, dtype=torch.float32).reshape(1, 24),
        _ROUTER: torch.arange(3072, dtype=torch.float32),
        _ROUTER_EMA: torch.arange(3072, dtype=torch.float32) + 0.5,
        _LINEAR_G: torch.arange(72 * 3072, dtype=torch.int16).to(torch.bfloat16).reshape(72, 3072),
    }


def _write_sharded(
    root: Path,
    shards: dict[str, dict[str, torch.Tensor]],
    *,
    extra_index_entries: dict[str, str] | None = None,
    index_metadata: dict[str, Any] | None = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        save_file(tensors, str(root / shard_name))
        for key in tensors:
            weight_map[key] = shard_name
    if extra_index_entries:
        weight_map.update(extra_index_entries)
    index = {
        "metadata": index_metadata if index_metadata is not None else {"total_size": 0},
        "weight_map": weight_map,
    }
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")


def _two_shard_fixture(
    root: Path,
    tensors: dict[str, torch.Tensor],
    *,
    extra_index_entries: dict[str, str] | None = None,
) -> _SmallSpecSpec:
    keys = sorted(tensors)
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    shards = {
        shard1: {key: tensors[key] for key in keys[::2]},
        shard2: {key: tensors[key] for key in keys[1::2]},
    }
    _write_sharded(root, shards, extra_index_entries=extra_index_entries)
    return _small_spec(keys)


def test_mapping_uses_row01_manifest_and_explicit_router_bias_mapping() -> None:
    spec = CheckpointIdentitySpec()
    mapping = PreviewWeightMapping.from_checkpoint_spec(spec)
    assert mapping.logical_keys == spec.expected_preview_keys()
    assert len(mapping.logical_keys) == 1371
    # Layers 2..37 are the 36 MoE layers, each with an EMA router bias override.
    assert len(mapping.derived_keys) == 36
    raw = mapping.resolve(_ROUTER)
    ema = mapping.resolve(_ROUTER_EMA)
    assert raw.stored_key == _ROUTER_EMA
    assert raw.derivation == ROUTER_BIAS_EMA_DERIVATION
    assert raw.shape == (3072,) and raw.dtype == torch.float32
    assert ema.stored_key == _ROUTER_EMA
    assert ema.derivation is None
    assert mapping.resolve(_ROPE).stored_key == _ROPE

    main_mapping = PreviewWeightMapping.from_checkpoint_spec(spec, router_bias_source="main")
    assert main_mapping.resolve(_ROUTER).stored_key == _ROUTER
    assert not main_mapping.derived_keys

    with pytest.raises(ValueError, match="router_bias_source"):
        PreviewWeightMapping.from_checkpoint_spec(spec, router_bias_source="latest")


def test_load_sharded_preview_fixture_ema_mapping_and_hash_separation(tmp_path: Path) -> None:
    tensors = _small_tensors()
    spec = _two_shard_fixture(tmp_path, tensors)
    result = load_preview_weights(
        tmp_path, spec=spec, logical_keys=list(tensors), compute_hashes=True
    )
    assert isinstance(result, LoadedWeights)
    assert result.valid
    assert result.skipped_keys == ()
    assert result.derived_keys == (_ROUTER,)
    assert result.issues == ()

    for key, expected in tensors.items():
        loaded = result.tensors[key]
        assert loaded.dtype == expected.dtype
        assert loaded.shape == expected.shape
        if key == _ROUTER:
            assert torch.equal(loaded, tensors[_ROUTER_EMA])
        else:
            assert torch.equal(loaded, expected)

    # Default EMA mapping: logical expert_bias receives the stored EMA value.
    assert torch.equal(result.tensors[_ROUTER], tensors[_ROUTER_EMA])
    assert torch.equal(result.tensors[_ROUTER_EMA], tensors[_ROUTER_EMA])
    assert result.tensors[_ROUTER].data_ptr() != result.tensors[_ROUTER_EMA].data_ptr()

    expected_raw_hash = tensor_digest(tensors[_ROUTER], layout="contiguous")
    expected_ema_hash = tensor_digest(tensors[_ROUTER_EMA], layout="contiguous")
    # Stored hashes preserve both stored router biases; derived logical hash is separate.
    assert result.stored_hashes[_ROUTER] == expected_raw_hash
    assert result.stored_hashes[_ROUTER_EMA] == expected_ema_hash
    assert result.logical_hashes[_ROUTER] == expected_ema_hash
    assert result.logical_hashes[_ROUTER_EMA] == expected_ema_hash
    assert result.logical_hashes[_ROUTER] != result.stored_hashes[_ROUTER]
    assert result.logical_hashes[_LINEAR_G] == tensor_digest(
        tensors[_LINEAR_G], layout="contiguous"
    )

    main_result = load_preview_weights(
        tmp_path,
        spec=spec,
        router_bias_source="main",
        logical_keys=[_ROUTER, _ROUTER_EMA],
        compute_hashes=True,
    )
    assert main_result.derived_keys == ()
    assert torch.equal(main_result.tensors[_ROUTER], tensors[_ROUTER])
    assert main_result.logical_hashes[_ROUTER] == main_result.stored_hashes[_ROUTER]
    assert main_result.logical_hashes[_ROUTER] == expected_raw_hash


def test_shard_layout_invariance_preserves_canonical_tensor_hashes(tmp_path: Path) -> None:
    tensors = _small_tensors()
    keys = sorted(tensors)
    spec_a = _two_shard_fixture(tmp_path / "a", tensors)
    # Move all keys except the last into shard 1 instead of alternating.
    _write_sharded(
        tmp_path / "b",
        {
            "model-00001-of-00002.safetensors": {key: tensors[key] for key in keys[:-1]},
            "model-00002-of-00002.safetensors": {keys[-1]: tensors[keys[-1]]},
        },
    )
    result_a = load_preview_weights(
        tmp_path / "a", spec=spec_a, logical_keys=keys, compute_hashes=True
    )
    result_b = load_preview_weights(
        tmp_path / "b", spec=spec_a, logical_keys=keys, compute_hashes=True
    )
    assert result_a.logical_hashes == result_b.logical_hashes
    assert result_a.stored_hashes == result_b.stored_hashes
    for key in keys:
        assert torch.equal(result_a.tensors[key], result_b.tensors[key])


def test_skipped_keys_are_reported_and_can_be_rejected(tmp_path: Path) -> None:
    tensors = _small_tensors()
    extra_key = "pre_adapter.legacy.weight"
    extra_tensor = torch.ones(2, 3, dtype=torch.float32)
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    keys = sorted(tensors)
    shards = {
        shard1: {**{key: tensors[key] for key in keys[::2]}, extra_key: extra_tensor},
        shard2: {key: tensors[key] for key in keys[1::2]},
    }
    _write_sharded(tmp_path, shards)
    spec = _small_spec(keys)

    result = load_preview_weights(tmp_path, spec=spec, logical_keys=keys)
    assert result.valid
    assert result.skipped_keys == (extra_key,)
    assert result.validation.unexpected_keys == (extra_key,)
    assert extra_key not in result.tensors

    model_result = load_preview_weights(tmp_path, spec=spec, model_keys=keys)
    assert model_result.valid
    assert model_result.skipped_keys == (extra_key,)
    assert set(model_result.tensors) == set(keys)

    report = validate_preview_checkpoint(
        tmp_path, spec=spec, inspect_shard_headers=True, reject_unexpected=True
    )
    assert not report.valid
    assert extra_key in report.unexpected_keys
    assert any(issue.code == "unexpected_weight_key" for issue in report.issues)

    with pytest.raises(WeightLoadError) as exc:
        load_preview_weights(
            tmp_path,
            spec=spec,
            logical_keys=keys,
            reject_unexpected=True,
            strict=True,
        )
    assert any(issue.code == "unexpected_weight_key" for issue in exc.value.issues)


def test_read_many_groups_shards_and_matches_single_reads(tmp_path: Path) -> None:
    tensors = _small_tensors()
    spec = _two_shard_fixture(tmp_path, tensors)
    with ShardedSafetensorsReader(tmp_path) as reader:
        batch = reader.read_many(sorted(tensors))
        assert set(batch) == set(tensors)
        for key, expected in tensors.items():
            assert batch[key].dtype == expected.dtype
            assert torch.equal(batch[key], expected)
        serial_batch = reader.read_many(sorted(tensors), max_workers=1)
        for key in tensors:
            assert torch.equal(serial_batch[key], batch[key])
        sliced = reader.read_many(
            [_ROUTER, _ROPE],
            rows={_ROUTER: slice(0, 256)},
        )
        assert torch.equal(sliced[_ROUTER], tensors[_ROUTER][:256])
        assert torch.equal(sliced[_ROPE], tensors[_ROPE])
        callable_sliced = reader.read_many(
            [_ROUTER], rows=lambda key: slice(0, 4) if key == _ROUTER else None
        )
        assert torch.equal(callable_sliced[_ROUTER], tensors[_ROUTER][:4])
        nonzero_sliced = reader.read_many([_ROUTER], rows={_ROUTER: slice(256, 512)})
        assert torch.equal(nonzero_sliced[_ROUTER], tensors[_ROUTER][256:512])
        with pytest.raises(WeightLoadError) as exc:
            reader.read_many([_ROPE, "missing.key"])
        assert any(issue.code == "missing_weight_key" for issue in exc.value.issues)
    assert spec.expected_preview_keys()


def test_missing_weights_are_reported(tmp_path: Path) -> None:
    tensors = _small_tensors()
    spec = _two_shard_fixture(tmp_path, tensors)
    # Remove a key from both its shard and the index.
    missing_key = sorted(tensors)[0]
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shard_name = index["weight_map"].pop(missing_key)
    path = tmp_path / shard_name
    shard_tensors = {
        key: value
        for key, value in tensors.items()
        if key != missing_key and index["weight_map"].get(key) == shard_name
    }
    save_file(shard_tensors, str(path))
    index_path.write_text(json.dumps(index), encoding="utf-8")

    report = validate_preview_checkpoint(tmp_path, spec=spec, inspect_shard_headers=True)
    assert not report.valid
    assert report.missing_keys == (missing_key,)
    assert any(issue.code == "missing_weight_key" for issue in report.issues)

    with pytest.raises(WeightLoadError) as exc:
        load_preview_weights(tmp_path, spec=spec, logical_keys=sorted(tensors))
    assert any(issue.code == "missing_weight_key" for issue in exc.value.issues)


def test_key_missing_from_shard_header_is_reported(tmp_path: Path) -> None:
    tensors = _small_tensors()
    spec = _two_shard_fixture(tmp_path, tensors)
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    missing_key = sorted(tensors)[0]
    shard_name = index["weight_map"][missing_key]
    shard_keys = [
        key
        for key, owner in index["weight_map"].items()
        if owner == shard_name and key != missing_key
    ]
    save_file({key: tensors[key] for key in shard_keys}, str(tmp_path / shard_name))

    report = validate_preview_checkpoint(tmp_path, spec=spec, inspect_shard_headers=True)
    assert not report.valid
    assert missing_key in report.missing_keys
    assert any(
        issue.code == "missing_weight_key" and issue.field == shard_name for issue in report.issues
    )
    with pytest.raises(WeightLoadError) as exc:
        load_preview_weights(tmp_path, spec=spec, logical_keys=sorted(tensors))
    assert any(
        issue.code == "missing_weight_key" and issue.field == shard_name
        for issue in exc.value.issues
    )


def test_shard_count_and_filename_are_validated(tmp_path: Path) -> None:
    tensors = _small_tensors()
    keys = sorted(tensors)
    count_dir = tmp_path / "count"
    _two_shard_fixture(count_dir, tensors)
    count_report = validate_preview_checkpoint(count_dir, spec=_small_spec(keys, num_shards=3))
    assert not count_report.valid
    assert any(issue.code == "incompatible_shard_count" for issue in count_report.issues)

    name_dir = tmp_path / "name"
    _write_sharded(
        name_dir,
        {
            "model-00001-of-00002.safetensors": {key: tensors[key] for key in keys[::2]},
            "bad-00002-of-00002.safetensors": {key: tensors[key] for key in keys[1::2]},
        },
    )
    name_report = validate_preview_checkpoint(name_dir, spec=_small_spec(keys))
    assert not name_report.valid
    assert any(issue.code == "invalid_shard_name" for issue in name_report.issues)


def test_duplicate_json_key_and_duplicate_cross_shard_key_are_reported(tmp_path: Path) -> None:
    tensors = _small_tensors()
    keys = sorted(tensors)
    spec = _small_spec(keys)

    # Duplicate key in the index JSON itself (json.loads normally hides this).
    dup_dir = tmp_path / "dup_json"
    dup_dir.mkdir()
    (dup_dir / "model.safetensors.index.json").write_text(
        '{"metadata": {"total_size": 0}, "weight_map": {'
        f'{json.dumps(keys[0])}: "model-00001-of-00002.safetensors", '
        f'{json.dumps(keys[0])}: "model-00002-of-00002.safetensors"'
        "}}",
        encoding="utf-8",
    )
    with ShardedSafetensorsReader(dup_dir) as reader:
        report = reader.validate(expected_keys=keys, expected_specs=None, inspect_headers=False)
    assert not report.valid
    assert keys[0] in report.duplicate_keys
    assert any(issue.code == "duplicate_weight_key" for issue in report.issues)

    # Same tensor key physically present in two shard headers.
    dup_shards = tmp_path / "dup_shards"
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    _write_sharded(
        dup_shards,
        {
            shard1: {key: tensors[key] for key in keys},
            shard2: {keys[0]: tensors[keys[0]]},
        },
    )
    report = validate_preview_checkpoint(dup_shards, spec=spec, inspect_shard_headers=True)
    assert not report.valid
    assert keys[0] in report.duplicate_keys
    assert any(issue.code == "duplicate_weight_key" for issue in report.issues)


def test_incompatible_dtype_shape_and_truncated_shard_are_reported(tmp_path: Path) -> None:
    tensors = _small_tensors()
    keys = sorted(tensors)
    spec = _small_spec(keys)

    # Wrong dtype for a F32 key and wrong shape for another F32 key.
    bad_dir = tmp_path / "bad"
    bad = dict(tensors)
    bad[_ROPE] = bad[_ROPE].to(torch.float16)
    bad[_SINKS] = torch.zeros(1, 23, dtype=torch.float32)
    _two_shard_fixture(bad_dir, bad)
    report = validate_preview_checkpoint(bad_dir, spec=spec, inspect_shard_headers=True)
    assert not report.valid
    assert set(report.incompatible_keys) == {_ROPE, _SINKS}
    assert any(issue.code == "incompatible_tensor" for issue in report.issues)
    with pytest.raises(WeightLoadError) as exc:
        load_preview_weights(bad_dir, spec=spec, logical_keys=keys)
    assert any(issue.code == "incompatible_tensor" for issue in exc.value.issues)

    # Skipping header inspection must not accept a mismatched loaded tensor.
    with pytest.raises(WeightLoadError) as no_header_exc:
        load_preview_weights(bad_dir, spec=spec, logical_keys=keys, validate_headers=False)
    assert any(issue.code == "incompatible_tensor" for issue in no_header_exc.value.issues)
    partial = load_preview_weights(
        bad_dir,
        spec=spec,
        logical_keys=keys,
        validate_headers=False,
        strict=False,
    )
    assert not partial.valid
    assert _ROPE not in partial.tensors and _SINKS not in partial.tensors
    assert set(partial.validation.incompatible_keys) == {_ROPE, _SINKS}

    # Truncated shard header/payload is reported instead of silently accepted.
    trunc_dir = tmp_path / "trunc"
    trunc_spec = _two_shard_fixture(trunc_dir, tensors)
    shard_path = trunc_dir / "model-00001-of-00002.safetensors"
    shard_path.write_bytes(shard_path.read_bytes()[:12])
    trunc_report = validate_preview_checkpoint(
        trunc_dir, spec=trunc_spec, inspect_shard_headers=True
    )
    assert not trunc_report.valid
    assert any(
        issue.code in ("invalid_shard_header", "invalid_shard_file")
        for issue in trunc_report.issues
    )


def test_synthetic_preview_index_is_validated_without_shards_or_device_residency(
    tmp_path: Path,
) -> None:
    # Builds a metadata-only index from the row 01 key manifest; no shard payloads.
    spec = CheckpointIdentitySpec()
    keys = sorted(expected_preview_weight_keys())
    shards = [f"model-{i:05d}-of-{spec.expected_num_shards:05d}.safetensors" for i in range(1, 57)]
    weight_map = {key: shards[idx % len(shards)] for idx, key in enumerate(keys)}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": spec.expected_total_size_bytes},
                "weight_map": weight_map,
            }
        ),
        encoding="utf-8",
    )
    report = validate_preview_checkpoint(tmp_path, spec=spec)
    assert report.valid
    assert report.indexed_keys == 1371
    assert report.indexed_shards == 56
    assert report.verified_shards == 0
    assert report.missing_keys == ()
    assert report.duplicate_keys == ()
    assert report.incompatible_keys == ()

    # Asking for headers without shards present reports the missing shards.
    missing_report = validate_preview_checkpoint(tmp_path, spec=spec, inspect_shard_headers=True)
    assert not missing_report.valid
    assert sum(issue.code == "missing_shard" for issue in missing_report.issues) == 56


def test_row_slice_read_matches_full_tensor_and_rejects_bad_ranges(tmp_path: Path) -> None:
    tensors = _small_tensors()
    spec = _two_shard_fixture(tmp_path, tensors)
    with ShardedSafetensorsReader(tmp_path) as reader:
        full = reader.read(_ROUTER)
        for rows in (slice(0, 256), slice(256, 768), (100, 356), slice(None, None)):
            sliced = reader.read(_ROUTER, rows=rows)
            expected = full[rows] if isinstance(rows, slice) else full[rows[0] : rows[1]]
            assert torch.equal(sliced, expected)
            assert reader.digest(_ROUTER, rows=rows) == tensor_digest(expected, layout="contiguous")
        with pytest.raises(ValueError):
            reader.read(_ROUTER, rows=slice(-1, 10))
        with pytest.raises(ValueError):
            reader.read(_ROUTER, rows=slice(0, 3073))
        with pytest.raises(ValueError):
            reader.read(_ROUTER, rows=slice(0, 10, 2))
        with pytest.raises(WeightLoadError):
            reader.read("does.not.exist")
    assert spec.expected_preview_keys()


def test_single_file_and_generic_refiner_style_loading(tmp_path: Path) -> None:
    root = tmp_path / "single"
    root.mkdir()
    saved = {
        "refiner.block.weight": torch.arange(8, dtype=torch.bfloat16).reshape(4, 2),
        "refiner.norm.weight": torch.arange(4, dtype=torch.float32),
    }
    save_file(saved, str(root / "model.safetensors"))
    expected_specs = {
        "refiner.block.weight": (torch.bfloat16, (4, 2)),
        "refiner.norm.weight": ("F32", (4,)),
    }
    with ShardedSafetensorsReader(root) as reader:
        report = reader.validate(
            expected_keys=tuple(saved),
            expected_specs=expected_specs,
            inspect_headers=True,
        )
        assert report.valid
        assert reader.indexed_shards == frozenset({"model.safetensors"})
        loaded = reader.read("refiner.block.weight")
        assert loaded.dtype == torch.bfloat16 and torch.equal(loaded, saved["refiner.block.weight"])
        assert torch.equal(reader.read("refiner.norm.weight"), saved["refiner.norm.weight"])
    assert report.indexed_keys == 2


def test_missing_or_malformed_checkpoint_and_unsafe_shard_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(WeightLoadError) as exc_dir:
        ShardedSafetensorsReader(tmp_path / "missing")
    assert exc_dir.value.issues[0].code == "missing_checkpoint_dir"

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(WeightLoadError) as exc_empty:
        ShardedSafetensorsReader(empty)
    assert exc_empty.value.issues[0].code == "missing_weight_index"

    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(WeightLoadError) as exc_json:
        ShardedSafetensorsReader(malformed)
    assert exc_json.value.issues[0].code == "invalid_weight_index_json"

    non_utf8 = tmp_path / "non_utf8"
    non_utf8.mkdir()
    (non_utf8 / "model.safetensors.index.json").write_bytes(b"\xff\xfe")
    with pytest.raises(WeightLoadError) as exc_utf8:
        ShardedSafetensorsReader(non_utf8)
    assert exc_utf8.value.issues[0].code == "invalid_weight_index_json"

    unsafe = tmp_path / "unsafe"
    unsafe.mkdir()
    (unsafe / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../evil.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(WeightLoadError) as exc_unsafe:
        ShardedSafetensorsReader(unsafe)
    assert exc_unsafe.value.issues[0].code == "invalid_shard_name"


def test_unknown_logical_key_is_rejected_in_strict_mode(tmp_path: Path) -> None:
    tensors = _small_tensors()
    spec = _two_shard_fixture(tmp_path, tensors)
    with pytest.raises(WeightLoadError) as exc:
        load_preview_weights(tmp_path, spec=spec, logical_keys=["not.a.weight"])
    assert any(issue.code == "unknown_logical_key" for issue in exc.value.issues)


def test_model_keys_report_skipped_and_missing_checkpoint_tensors(tmp_path: Path) -> None:
    tensors = _small_tensors()
    keys = sorted(tensors)
    spec = _two_shard_fixture(tmp_path, tensors)
    model_keys = [key for key in keys if key != _ROPE]

    result = load_preview_weights(tmp_path, spec=spec, model_keys=model_keys)
    assert result.valid
    assert result.skipped_keys == (_ROPE,)
    assert _ROPE not in result.tensors
    assert set(result.tensors) == set(model_keys)

    missing_model_key = "block.layers.0.not_in_checkpoint"
    with pytest.raises(WeightLoadError) as exc:
        load_preview_weights(tmp_path, spec=spec, model_keys=[*keys, missing_model_key])
    assert any(
        issue.code == "missing_weight_key" and issue.field == "model_keys"
        for issue in exc.value.issues
    )


def test_non_strict_load_reports_read_errors_without_raising(tmp_path: Path) -> None:
    tensors = _small_tensors()
    keys = sorted(tensors)
    spec = _two_shard_fixture(tmp_path, tensors)
    (tmp_path / "model-00002-of-00002.safetensors").unlink()

    result = load_preview_weights(
        tmp_path,
        spec=spec,
        logical_keys=keys,
        validate_headers=False,
        strict=False,
    )
    assert not result.valid
    assert any(issue.code == "invalid_shard_file" for issue in result.issues)
    # Shard 1 owns linear_g, alpha and expert_bias_ema; the dependent logical
    # expert_bias is still derivable, while shard-2-only keys are omitted.
    assert set(result.tensors) == {_LINEAR_G, _ALPHA, _ROUTER_EMA, _ROUTER}
    assert _SINKS not in result.tensors
    assert _ROPE not in result.tensors
    assert result.skipped_keys == ()
