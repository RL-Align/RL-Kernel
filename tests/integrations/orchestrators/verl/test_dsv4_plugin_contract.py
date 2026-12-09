# SPDX-License-Identifier: Apache-2.0

import unittest

import torch

from rl_engine.integrations.orchestrators.verl.dsv4_plugin_contract import (
    METADATA_KEY,
    build_weight_sync_metadata,
    decode_weight_sync_metadata,
    encode_weight_sync_metadata,
    validate_weight_against_manifest,
)


class TestDsv4PluginWeightSyncContract(unittest.TestCase):
    def setUp(self):
        self.weights = {
            "model.layers.0.input_layernorm.weight": torch.arange(8, dtype=torch.float32),
            "model.layers.1.mhc_scale": torch.tensor([0.25, 0.5], dtype=torch.bfloat16),
        }

    def test_metadata_round_trip_and_tensor_validation(self):
        metadata = build_weight_sync_metadata(3, self.weights)
        encoded = encode_weight_sync_metadata(metadata, torch.device("cpu"))
        decoded = decode_weight_sync_metadata(encoded)

        self.assertEqual(decoded, metadata)
        self.assertEqual(decoded["weight_version"], 3)
        self.assertNotIn(METADATA_KEY, decoded["manifest"])

        for name, value in self.weights.items():
            validate_weight_against_manifest(name, value, decoded["manifest"][name])

    def test_changed_tensor_is_rejected(self):
        metadata = build_weight_sync_metadata(1, self.weights)
        changed = self.weights["model.layers.0.input_layernorm.weight"].clone()
        changed[0] += 1
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            validate_weight_against_manifest(
                "model.layers.0.input_layernorm.weight",
                changed,
                metadata["manifest"]["model.layers.0.input_layernorm.weight"],
            )

    def test_invalid_metadata_schema_is_rejected(self):
        metadata = build_weight_sync_metadata(0, self.weights)
        metadata["schema_version"] = 99
        with self.assertRaisesRegex(ValueError, "schema"):
            encode_weight_sync_metadata(metadata, torch.device("cpu"))

    def test_non_finite_trainable_weight_is_rejected(self):
        weights = {"model.layers.0.input_layernorm.weight": torch.tensor([float("nan")])}
        with self.assertRaisesRegex(ValueError, "non-finite"):
            build_weight_sync_metadata(1, weights)

    def test_empty_update_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            build_weight_sync_metadata(1, {})


if __name__ == "__main__":
    unittest.main()
