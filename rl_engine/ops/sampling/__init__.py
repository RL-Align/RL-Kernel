# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""rl_engine.ops.sampling package."""

from rl_engine.ops.sampling.api import (
    SamplerBackend,
    dispatch_sampling_op,
    sample_tokens,
)
from rl_engine.ops.sampling.policy import (
    GREEDY_TEMPERATURE_EPS,
    SUPPORTED_SAMPLING_DTYPES,
    TIE_BREAKING_RULE,
    TRANSFORM_RULES,
    SamplingBackendCapability,
    SamplingDispatchResult,
    SamplingOutput,
    SamplingPolicy,
    SamplingPolicyResult,
    apply_sampling_policy,
    coerce_sampling_policy,
    compute_policy_logprobs,
    compute_policy_probs,
    sample_from_policy_result,
    sampling_keep_mask,
    validate_sampling_logits,
    vocab_parallel_sampling_keep_mask,
)

__all__ = [
    "GREEDY_TEMPERATURE_EPS",
    "SUPPORTED_SAMPLING_DTYPES",
    "TIE_BREAKING_RULE",
    "TRANSFORM_RULES",
    "SamplerBackend",
    "SamplingBackendCapability",
    "SamplingDispatchResult",
    "SamplingOutput",
    "SamplingPolicy",
    "SamplingPolicyResult",
    "apply_sampling_policy",
    "coerce_sampling_policy",
    "compute_policy_logprobs",
    "compute_policy_probs",
    "dispatch_sampling_op",
    "sample_from_policy_result",
    "sample_tokens",
    "sampling_keep_mask",
    "validate_sampling_logits",
    "vocab_parallel_sampling_keep_mask",
]
