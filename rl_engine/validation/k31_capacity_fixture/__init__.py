# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro 1.56 TB capacity planner and reduced fixtures (RFC #924 item 07)."""

from rl_engine.validation.k31_capacity_fixture.capacity import (
    KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED,
    KIMI_K31_OFFICIAL_KDA_LAYERS_1BASED,
    CapacityPlan,
    CheckpointFootprint,
    KimiK31Spec,
    LoRASyncBudget,
    TopologyConfig,
    compute_checkpoint_footprint,
    compute_lora_sync_budget,
    default_hardware_matrix,
    plan_k31_capacity,
)
from rl_engine.validation.k31_capacity_fixture.fixtures import (
    K31FixtureBundle,
    K31FixtureLayerSpec,
    K31FixtureTensor,
    build_4layer_kda_dsa_fixture,
    build_13layer_attnres_fixture,
    fixture_checksum_u64,
    golden_checksum_u64,
    golden_synth_bf16,
    golden_synth_mxfp4,
    synth_bf16,
    synth_mxfp4,
    verify_fixture_checksums,
)

__all__ = [
    "KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED",
    "KIMI_K31_OFFICIAL_KDA_LAYERS_1BASED",
    "CapacityPlan",
    "CheckpointFootprint",
    "KimiK31Spec",
    "LoRASyncBudget",
    "TopologyConfig",
    "compute_checkpoint_footprint",
    "compute_lora_sync_budget",
    "default_hardware_matrix",
    "plan_k31_capacity",
    "K31FixtureBundle",
    "K31FixtureLayerSpec",
    "K31FixtureTensor",
    "build_4layer_kda_dsa_fixture",
    "build_13layer_attnres_fixture",
    "fixture_checksum_u64",
    "golden_checksum_u64",
    "golden_synth_bf16",
    "golden_synth_mxfp4",
    "synth_bf16",
    "synth_mxfp4",
    "verify_fixture_checksums",
]
