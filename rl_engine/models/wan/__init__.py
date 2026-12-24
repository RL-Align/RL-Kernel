# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan video diffusion trajectory records and checkpoint identity / Phase A fixture contracts (RFC #1352 row 01).

Only the standard-library metadata and fixture APIs are re-exported here;
torch-dependent BF16 digest helpers live in ``rl_engine.models.wan.bf16_digest``
and must be imported explicitly.
"""

from rl_engine.models.wan.checkpoint_identity import (
    CheckpointIdentityError,
    CheckpointProfile,
    CheckResult,
    HeaderInfo,
    PinnedFile,
    TensorSpec,
    VerificationReport,
    expected_transformer_schema,
    load_checkpoint_profile,
    preload_guard,
    read_safetensors_header,
    validate_safetensors_header,
    verify_config_and_weights,
    verify_config_binding,
    verify_index_and_headers,
    verify_snapshot,
)
from rl_engine.models.wan.fixtures import (
    PhaseAFixture,
    PhaseAFixtures,
    VaeGeometry,
    derive_vae_geometry,
    fixture_fingerprint,
    load_phase_a_fixtures,
    require_fixture,
    validate_fixture_geometry,
)

__all__ = [
    "CheckpointIdentityError",
    "CheckpointProfile",
    "CheckResult",
    "HeaderInfo",
    "PhaseAFixture",
    "PhaseAFixtures",
    "PinnedFile",
    "TensorSpec",
    "VaeGeometry",
    "VerificationReport",
    "derive_vae_geometry",
    "expected_transformer_schema",
    "fixture_fingerprint",
    "load_checkpoint_profile",
    "load_phase_a_fixtures",
    "preload_guard",
    "read_safetensors_header",
    "require_fixture",
    "validate_fixture_geometry",
    "validate_safetensors_header",
    "verify_config_and_weights",
    "verify_config_binding",
    "verify_index_and_headers",
    "verify_snapshot",
]
