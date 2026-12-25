# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan video diffusion trajectory records; checkpoint identity and Phase A fixture contracts (RFC #1352 row 01)."""

from rl_engine.models.wan.checkpoint_identity import (
    CheckpointIdentityError,
    expected_transformer_schema,
    load_checkpoint_profile,
    read_safetensors_header,
    sha256_hex,
    tensor_layout_sha256,
    verify_config_and_weights,
    verify_header_pin,
    verify_snapshot,
)
from rl_engine.models.wan.fixtures import fixture_fingerprint, require_fixture

__all__ = [
    "CheckpointIdentityError",
    "expected_transformer_schema",
    "fixture_fingerprint",
    "load_checkpoint_profile",
    "read_safetensors_header",
    "require_fixture",
    "sha256_hex",
    "tensor_layout_sha256",
    "verify_config_and_weights",
    "verify_header_pin",
    "verify_snapshot",
]
