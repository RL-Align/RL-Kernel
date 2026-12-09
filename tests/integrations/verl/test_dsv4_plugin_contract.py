# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the DSV4 ROCm Plugin IPC manifest contract."""

import pytest
import torch

from rl_engine.integrations.orchestrators.verl.dsv4_plugin_contract import (
    METADATA_KEY,
    build_weight_sync_metadata,
    decode_weight_sync_metadata,
    encode_weight_sync_metadata,
    validate_weight_against_manifest,
    validate_weight_sync_metadata,
)


def test_metadata_round_trip_and_tensor_manifest():
    weights = {
        "layers.0.mhc.weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        "norm.weight": torch.ones(8, dtype=torch.float32),
    }
    metadata = build_weight_sync_metadata(7, weights)
    encoded = encode_weight_sync_metadata(metadata, torch.device("cpu"))
    decoded = decode_weight_sync_metadata(encoded)
    assert decoded == metadata
    assert decoded["weight_version"] == 7
    assert set(decoded["manifest"]) == set(weights)
    for name, value in weights.items():
        validate_weight_against_manifest(name, value, decoded["manifest"][name])


def test_metadata_rejects_empty_and_reserved_tensor_names():
    with pytest.raises(ValueError, match="empty"):
        build_weight_sync_metadata(0, {})
    with pytest.raises(ValueError, match="invalid DSV4 weight name"):
        build_weight_sync_metadata(0, {METADATA_KEY: torch.ones(1)})


def test_metadata_rejects_non_finite_trainable_weights():
    with pytest.raises(ValueError, match="non-finite"):
        build_weight_sync_metadata(1, {"norm.weight": torch.tensor([float("nan")])})


def test_metadata_rejects_wrong_version_and_malformed_digest():
    with pytest.raises(ValueError, match="non-negative"):
        build_weight_sync_metadata(-1, {"norm.weight": torch.ones(1)})
    metadata = build_weight_sync_metadata(0, {"norm.weight": torch.ones(1)})
    metadata["manifest"]["norm.weight"]["sha256"] = "x" * 64
    with pytest.raises(ValueError, match="invalid SHA256"):
        validate_weight_sync_metadata(metadata)


def test_receiver_manifest_detects_modified_payload():
    weight = torch.arange(4, dtype=torch.float32)
    metadata = build_weight_sync_metadata(2, {"norm.weight": weight})
    changed = weight.clone()
    changed[0] += 1
    with pytest.raises(ValueError, match="bytes differ"):
        validate_weight_against_manifest("norm.weight", changed, metadata["manifest"]["norm.weight"])
