# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-input AReaL ablation package."""

from rl_engine.validation.ablation.dumper import (
    CAUSAL_ALIGNMENT_CONVENTION,
    FIXED_INPUT_SAMPLE_SCHEMA_VERSION,
    SUPPORTED_DIGEST_MODES,
    CheckpointInputDumper,
    DumpSpec,
    FixedInputDumpResult,
    FixedInputSample,
    load_samples_jsonl,
    verify_checkpoint_weights,
)
from rl_engine.validation.ablation.fixed_input import (
    FIXED_INPUT_BATCH_ARTIFACT,
    FIXED_INPUT_CASE_ID,
    FIXED_INPUT_MANIFEST_ARTIFACT,
    FIXED_INPUT_REQUIRED_ARTIFACTS,
    FIXED_INPUT_SCHEMA_VERSION,
    SUPPORTED_PROBABILITY_DEFINITIONS,
    FixedInputError,
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    FixedInputProbability,
    FixedInputRecord,
    VocabContract,
    dump_fixed_input,
    fixed_input_fingerprint,
    fixed_input_manifest_from_dict,
    load_fixed_input,
)

__all__ = [
    "CAUSAL_ALIGNMENT_CONVENTION",
    "CheckpointInputDumper",
    "DumpSpec",
    "FIXED_INPUT_BATCH_ARTIFACT",
    "FIXED_INPUT_CASE_ID",
    "FIXED_INPUT_MANIFEST_ARTIFACT",
    "FIXED_INPUT_REQUIRED_ARTIFACTS",
    "FIXED_INPUT_SAMPLE_SCHEMA_VERSION",
    "FIXED_INPUT_SCHEMA_VERSION",
    "FixedInputDumpResult",
    "FixedInputError",
    "FixedInputManifest",
    "FixedInputModel",
    "FixedInputParallelLayout",
    "FixedInputProbability",
    "FixedInputRecord",
    "FixedInputSample",
    "SUPPORTED_DIGEST_MODES",
    "SUPPORTED_PROBABILITY_DEFINITIONS",
    "VocabContract",
    "dump_fixed_input",
    "fixed_input_fingerprint",
    "fixed_input_manifest_from_dict",
    "load_fixed_input",
    "load_samples_jsonl",
    "verify_checkpoint_weights",
]
