# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic PyTorch reference sampling backend shared across CPU/GPU platforms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from rl_engine.ops.sampling.policy import (
    _UNSET,
    SUPPORTED_SAMPLING_DTYPES,
    TIE_BREAKING_RULE,
    TRANSFORM_RULES,
    SamplingOutput,
    SamplingPolicy,
    SamplingPolicyResult,
    apply_sampling_policy,
    compute_policy_logprobs,
    compute_policy_probs,
    sample_from_policy_result,
)


class PyTorchDeterministicSamplingOp:
    """Device-agnostic deterministic PyTorch sampling op sharing the canonical FP32 policy."""

    op_class = "sampling"
    backend_id = "pytorch.sampling.deterministic.v1"
    platform = "cpu"
    implementation_kind = "reference"
    deterministic = True
    tie_breaking_rule = TIE_BREAKING_RULE
    transform_rules = TRANSFORM_RULES
    supported_dtypes = SUPPORTED_SAMPLING_DTYPES

    def _validate_device(self, logits: torch.Tensor) -> None:
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")

    def _validate_deterministic(self, deterministic: Any) -> None:
        if not isinstance(deterministic, bool):
            raise TypeError(
                f"deterministic must be a bool, got {type(deterministic).__name__}"
            )

    def provenance(self, *, device: torch.device | str | None = None) -> dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "platform": self.platform,
            "implementation_kind": self.implementation_kind,
            "execution_device": str(device) if device is not None else self.platform,
            "deterministic": self.deterministic,
            "internal_dtype": "float32",
            "tie_breaking_rule": self.tie_breaking_rule,
            "transform_rules": list(self.transform_rules),
            "rng_algorithm": "inverse_cdf_fp32_ascending_token_id",
        }

    def apply_policy(self, logits: torch.Tensor, *args: Any, **kwargs: Any) -> SamplingPolicyResult:
        self._validate_device(logits)
        return apply_sampling_policy(logits, *args, **kwargs)

    def compute_policy_logprobs(
        self, logits: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        self._validate_device(logits)
        return compute_policy_logprobs(logits, *args, **kwargs)

    def compute_policy_probs(
        self, logits: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        self._validate_device(logits)
        return compute_policy_probs(logits, *args, **kwargs)

    @torch.no_grad()
    def sample_with_logprobs(
        self,
        logits: torch.Tensor,
        policy: SamplingPolicy | None = None,
        *,
        temperature: Any = _UNSET,
        top_k: Any = _UNSET,
        top_p: Any = _UNSET,
        min_tokens_to_keep: Any = _UNSET,
        valid_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        seed: int | Sequence[int] | None = None,
        deterministic: bool = True,
    ) -> SamplingOutput:
        self._validate_deterministic(deterministic)
        result = self.apply_policy(
            logits,
            policy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_tokens_to_keep=min_tokens_to_keep,
            valid_mask=valid_mask,
        )
        token_ids, token_logprobs = sample_from_policy_result(
            result, generator=generator, seed=seed
        )
        return SamplingOutput(
            token_ids=token_ids,
            token_logprobs=token_logprobs,
            log_probs=result.log_probs,
            probs=result.probs,
            keep_mask=result.keep_mask,
            policy=result.policy,
            provenance=self.provenance(device=logits.device),
        )

    @torch.no_grad()
    def sample(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.sample_with_logprobs(*args, **kwargs).token_ids

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.sample(*args, **kwargs)


__all__ = ["PyTorchDeterministicSamplingOp"]
