# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unified sampling dispatcher routing across NPU (Ascend), CUDA, ROCm, and CPU."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from rl_engine.ops.sampling.policy import (
    _UNSET,
    SamplingBackendCapability,
    SamplingDispatchResult,
    SamplingOutput,
    SamplingPolicy,
    SamplingPolicyResult,
    apply_sampling_policy,
    coerce_sampling_policy,
    compute_policy_logprobs,
    compute_policy_probs,
    sampling_keep_mask,
    vocab_parallel_sampling_keep_mask,
)
from rl_engine.platforms.constants import constants
from rl_engine.runtime.policy import strict_contract_enabled
from rl_engine.utils.logger import logger

if TYPE_CHECKING:
    from rl_engine.runtime.registry import KernelRegistry


def _default_registry() -> KernelRegistry:
    from rl_engine.runtime.registry import kernel_registry

    return kernel_registry

_PLATFORM_TO_BACKEND_LIB = {
    "npu": constants.BackendLib.NATIVE.value,
    "rocm": constants.BackendLib.AITER.value,
    "cuda": constants.BackendLib.FLASHINFER.value,
    "musa": constants.BackendLib.MUSA.value,
    "cpu": constants.BackendLib.NATIVE.value,
}


def _backend_lib_for_dispatch(
    dispatch: SamplingDispatchResult,
    *,
    requested_backend: str = "auto",
    strict: bool = False,
) -> str:
    platform = dispatch.provenance.get("platform", "cpu")
    if platform == "cuda" and requested_backend.lower() == "auto" and not strict:
        return constants.BackendLib.FLASHINFER.value
    backend_id = dispatch.capability.backend_id
    if backend_id in ("ascend.sampling.deterministic.v1", "pytorch.sampling.deterministic.v1"):
        return constants.BackendLib.NATIVE.value
    return _PLATFORM_TO_BACKEND_LIB.get(platform, constants.BackendLib.NATIVE.value)


def _backend_lib_for_executed_op(dispatch: SamplingDispatchResult) -> str:
    backend_id = dispatch.capability.backend_id
    if backend_id in ("ascend.sampling.deterministic.v1", "pytorch.sampling.deterministic.v1"):
        return constants.BackendLib.NATIVE.value
    platform = dispatch.provenance.get("platform", "cpu")
    return _PLATFORM_TO_BACKEND_LIB.get(platform, constants.BackendLib.NATIVE.value)


def dispatch_sampling_op(
    *,
    device: torch.device | str | None = None,
    platform: str | None = None,
    requested_backend: str = "auto",
    deterministic: bool = True,
    strict: bool | None = None,
    registry: KernelRegistry | None = None,
) -> SamplingDispatchResult:
    """Resolve a traceable sampling backend through the shared KernelRegistry."""
    active_registry = registry if registry is not None else _default_registry()
    return active_registry.get_sampling_op(
        device=device,
        platform=platform,
        requested_backend=requested_backend,
        deterministic=deterministic,
        strict=strict,
    )


def _with_provenance(output: SamplingOutput, provenance: dict[str, Any]) -> SamplingOutput:
    return SamplingOutput(
        token_ids=output.token_ids,
        token_logprobs=output.token_logprobs,
        log_probs=output.log_probs,
        probs=output.probs,
        keep_mask=output.keep_mask,
        policy=output.policy,
        provenance=provenance,
    )


@torch.no_grad()
def sample_tokens(
    logits: torch.Tensor,
    policy: SamplingPolicy | None = None,
    *,
    deterministic: bool = True,
    requested_backend: str = "auto",
    strict: bool | None = None,
    registry: KernelRegistry | None = None,
    **kwargs: Any,
) -> SamplingOutput:
    """Dispatch and run deterministic sampling, returning tokens, logprobs, and provenance."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    dispatch = dispatch_sampling_op(
        device=logits.device,
        requested_backend=requested_backend,
        deterministic=deterministic,
        strict=strict,
        registry=registry,
    )
    output = dispatch.op.sample_with_logprobs(
        logits, policy, deterministic=deterministic, **kwargs
    )
    return _with_provenance(output, {**output.provenance, **dispatch.provenance})


class SamplerBackend(nn.Module):
    """Unified sampling entry point backed by KernelRegistry traceable dispatch."""

    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        requested_backend: str | None = "auto",
        strict: bool | None = None,
        registry: KernelRegistry | None = None,
    ):
        super().__init__()
        self._registry = registry if registry is not None else _default_registry()
        self._device = device
        self._requested_backend = "auto" if requested_backend is None else requested_backend
        self._strict = strict
        self.platform = self._registry._platform_for_device(device)
        self._dispatch_result = self._registry.get_sampling_op(
            platform=self.platform,
            requested_backend=self._requested_backend,
            strict=self._strict,
        )
        self.backend = self._detect_backend()
        self._init_backend_assets()

    def _detect_backend(self) -> str:
        backend_lib = _backend_lib_for_dispatch(
            self._dispatch_result,
            requested_backend=self._requested_backend,
            strict=self._effective_strict(),
        )
        if backend_lib == constants.BackendLib.FLASHINFER.value:
            logger.info_once("Detected NVIDIA GPU (CUDA) - Using FlashInfer backend")
        elif backend_lib == constants.BackendLib.AITER.value:
            logger.info_once("Detected AMD GPU (ROCm) - Using AITER / deterministic sampling")
        else:
            logger.info_once(
                f"Detected {self.platform.upper()} platform - "
                f"Using {self._dispatch_result.capability.backend_id}"
            )
        return backend_lib

    def _init_backend_assets(self) -> None:
        """Preload optional vendor libraries without mutating strict dispatch guarantees."""
        if self.backend == constants.BackendLib.FLASHINFER.value:
            try:
                import flashinfer

                self.flashinfer = flashinfer
                logger.info("FlashInfer kernels loaded successfully.")
            except ImportError:
                logger.warning("FlashInfer not found; deterministic registry dispatch available.")
        elif self.backend == constants.BackendLib.AITER.value:
            pass

    @property
    def dispatch_result(self) -> SamplingDispatchResult:
        return self._dispatch_result

    @property
    def provenance(self) -> dict[str, Any]:
        return {
            **self._dispatch_result.provenance,
            "backend_lib": self.backend,
        }

    def _effective_strict(self) -> bool:
        return strict_contract_enabled() if self._strict is None else self._strict

    def _resolve_dispatch_for_logits(
        self,
        logits: torch.Tensor,
        *,
        deterministic: bool = True,
    ) -> SamplingDispatchResult:
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
        logits_platform = self._registry._platform_for_device(logits.device)
        if self._dispatch_result.provenance["platform"] == logits_platform:
            return self._dispatch_result
        if (
            self._effective_strict()
            or self.platform != "cpu"
            or self._device is not None
            or self._requested_backend != "auto"
        ):
            if hasattr(self._dispatch_result.op, "_validate_device"):
                self._dispatch_result.op._validate_device(logits)
            raise RuntimeError(
                f"SamplerBackend resolved for platform {self.platform!r} "
                f"(backend={self._dispatch_result.capability.backend_id!r}) requires "
                f"{self.platform.upper()} tensors, got {logits.device} "
                f"(platform={logits_platform!r})"
            )
        return self._registry.get_sampling_op(
            platform=logits_platform,
            requested_backend=self._requested_backend,
            deterministic=deterministic,
            strict=self._strict,
        )

    def apply_policy(self, logits: torch.Tensor, *args: Any, **kwargs: Any) -> SamplingPolicyResult:
        return self._resolve_dispatch_for_logits(logits).op.apply_policy(logits, *args, **kwargs)

    def compute_policy_logprobs(
        self, logits: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        return self._resolve_dispatch_for_logits(logits).op.compute_policy_logprobs(
            logits, *args, **kwargs
        )

    def compute_policy_probs(
        self, logits: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        return self._resolve_dispatch_for_logits(logits).op.compute_policy_probs(
            logits, *args, **kwargs
        )

    @torch.inference_mode()
    def sample_with_logprobs(
        self,
        logits: torch.Tensor,
        top_k: Any = _UNSET,
        top_p: Any = _UNSET,
        temperature: Any = _UNSET,
        deterministic: bool = True,
        *,
        policy: SamplingPolicy | None = None,
        min_tokens_to_keep: Any = _UNSET,
        valid_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        seed: int | Sequence[int] | None = None,
    ) -> SamplingOutput:
        dispatch = self._resolve_dispatch_for_logits(logits, deterministic=deterministic)
        output = dispatch.op.sample_with_logprobs(
            logits,
            policy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_tokens_to_keep=min_tokens_to_keep,
            valid_mask=valid_mask,
            generator=generator,
            seed=seed,
            deterministic=deterministic,
        )
        return _with_provenance(
            output,
            {
                **output.provenance,
                **dispatch.provenance,
                "backend_lib": _backend_lib_for_executed_op(dispatch),
            },
        )

    @torch.inference_mode()
    def sample(
        self,
        logits: torch.Tensor,
        top_k: Any = _UNSET,
        top_p: Any = _UNSET,
        temperature: Any = _UNSET,
        deterministic: bool = True,
        *,
        policy: SamplingPolicy | None = None,
        min_tokens_to_keep: Any = _UNSET,
        valid_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        seed: int | Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Unified sampling interface preserving CUDA FlashInfer compatibility."""
        resolved_policy = coerce_sampling_policy(
            policy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_tokens_to_keep=min_tokens_to_keep,
        )

        # Preserve FlashInfer on the CUDA auto (non-strict) path and legacy
        # tests that set ``sampler.backend = constants.BackendLib.FLASHINFER.value``.
        # Bypass FlashInfer whenever an explicit non-FlashInfer backend or
        # strict mode is requested.
        explicit_non_flashinfer = (
            self._requested_backend.lower() != "auto"
            and self._requested_backend.lower() != constants.BackendLib.FLASHINFER.value
        )
        use_flashinfer = (
            self.backend == constants.BackendLib.FLASHINFER.value
            and not explicit_non_flashinfer
            and not self._effective_strict()
            and valid_mask is None
            and generator is None
            and seed is None
            and resolved_policy.min_tokens_to_keep == 1
            and not resolved_policy.is_greedy
        )
        if use_flashinfer:
            try:
                from flashinfer.sampling import top_k_renorm_probs, top_p_sampling_from_probs
            except ImportError:
                pass
            else:
                work = logits.contiguous()
                if resolved_policy.temperature != 1.0:
                    work = work / resolved_policy.temperature
                probs = torch.softmax(work.float().contiguous(), dim=-1)
                if resolved_policy.top_k is None and resolved_policy.top_p is None:
                    return torch.multinomial(probs, num_samples=1).view(-1)
                if resolved_policy.top_k is not None:
                    probs = top_k_renorm_probs(probs, resolved_policy.top_k)
                if resolved_policy.top_p is not None:
                    return top_p_sampling_from_probs(
                        probs, resolved_policy.top_p, deterministic=deterministic
                    )
                return torch.multinomial(probs, num_samples=1).view(-1)

        return self.sample_with_logprobs(
            logits,
            policy=resolved_policy,
            deterministic=deterministic,
            valid_mask=valid_mask,
            generator=generator,
            seed=seed,
        ).token_ids

    @torch.inference_mode()
    def compute_logp(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Pre-allocated block logic for computing log probabilities of selected tokens."""
        batch_size = logits.shape[0]
        out_logp = torch.empty(
            logits.shape[0], logits.shape[1], device=logits.device, dtype=logits.dtype
        )

        chunk_size = 4096

        for i in range(0, batch_size, chunk_size):
            c_logits = logits[i : i + chunk_size]
            c_token_ids = token_ids[i : i + chunk_size]

            out_logp[i : i + chunk_size] = (
                torch.log_softmax(c_logits, dim=-1)
                .gather(-1, c_token_ids.unsqueeze(-1))
                .squeeze(-1)
            )

        return out_logp.view(batch_size, -1)


__all__ = [
    "SamplerBackend",
    "SamplingBackendCapability",
    "SamplingDispatchResult",
    "SamplingOutput",
    "SamplingPolicy",
    "SamplingPolicyResult",
    "apply_sampling_policy",
    "compute_policy_logprobs",
    "compute_policy_probs",
    "dispatch_sampling_op",
    "sample_tokens",
    "sampling_keep_mask",
    "vocab_parallel_sampling_keep_mask",
]
