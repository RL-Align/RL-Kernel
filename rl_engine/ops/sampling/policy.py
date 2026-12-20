# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Complete top-k/top-p support, independent of API top-logprob limits.

The support follows vLLM's native ascending-sort contract on the real
vocabulary. Only the boolean selection is detached; scoring retains autograd.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

GREEDY_TEMPERATURE_EPS: float = 1e-5
TIE_BREAKING_RULE: str = "ascending_token_id"
SUPPORTED_SAMPLING_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)
TRANSFORM_RULES: tuple[str, ...] = (
    "validate_inputs_fail_closed",
    "apply_valid_mask",
    "temperature_scale_fp32",
    "stable_descending_sort_ascending_token_id_tiebreak",
    "top_k_rank_filter",
    "top_p_nucleus_filter",
    "fp32_log_softmax",
)
_UNSET: Any = object()


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number (not bool), got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _validate_plain_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class SamplingPolicy:
    """Canonical deterministic sampling policy shared by rollout and training recomputation."""

    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    min_tokens_to_keep: int = 1

    def __post_init__(self) -> None:
        temp = _validate_finite_float(self.temperature, "temperature")
        if temp < 0.0:
            raise ValueError(
                f"temperature must be >= 0.0 (0.0 selects greedy decoding), got {temp!r}"
            )
        object.__setattr__(self, "temperature", temp)

        if self.top_k is not None:
            k = _validate_plain_int(self.top_k, "top_k")
            if k < 0:
                raise ValueError(f"top_k must be >= 0 or None, got {k!r}")
            object.__setattr__(self, "top_k", None if k == 0 else k)

        if self.top_p is not None:
            p = _validate_finite_float(self.top_p, "top_p")
            if p <= 0.0 or p > 1.0:
                raise ValueError(f"top_p must be in (0.0, 1.0], got {p!r}")
            object.__setattr__(self, "top_p", p)

        min_keep = _validate_plain_int(self.min_tokens_to_keep, "min_tokens_to_keep")
        if min_keep < 1:
            raise ValueError(f"min_tokens_to_keep must be >= 1, got {min_keep!r}")
        object.__setattr__(self, "min_tokens_to_keep", min_keep)

    @property
    def is_greedy(self) -> bool:
        """Return True when policy collapses deterministically to a single argmax token."""
        return self.temperature < GREEDY_TEMPERATURE_EPS or (
            self.top_k == 1 and self.min_tokens_to_keep == 1
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "min_tokens_to_keep": self.min_tokens_to_keep,
            "is_greedy": self.is_greedy,
            "tie_breaking_rule": TIE_BREAKING_RULE,
        }


@dataclass(frozen=True)
class SamplingPolicyResult:
    """Transformed FP32 sampling distribution shared between rollout and training."""

    masked_logits: torch.Tensor
    keep_mask: torch.Tensor
    log_probs: torch.Tensor
    probs: torch.Tensor
    is_greedy: bool
    policy: SamplingPolicy


@dataclass(frozen=True)
class SamplingOutput:
    """Sampled tokens together with exact policy logprobs, probabilities, and provenance."""

    token_ids: torch.Tensor
    token_logprobs: torch.Tensor
    log_probs: torch.Tensor
    probs: torch.Tensor
    keep_mask: torch.Tensor
    policy: SamplingPolicy
    provenance: dict[str, Any]


@dataclass(frozen=True)
class SamplingBackendCapability:
    """Capabilities declared by a concrete sampling backend for registry dispatch."""

    backend_id: str
    platforms: frozenset[str]
    dtypes: frozenset[str] = frozenset({"float16", "bfloat16", "float32"})
    deterministic: bool = True
    tie_breaking_rule: str = TIE_BREAKING_RULE
    transform_rules: tuple[str, ...] = TRANSFORM_RULES
    supports_greedy: bool = True
    supports_top_k: bool = True
    supports_top_p: bool = True
    supports_generator: bool = True
    implementation_kind: str = "production"

    def __post_init__(self) -> None:
        if not isinstance(self.backend_id, str) or not self.backend_id.strip():
            raise ValueError("backend_id must be a non-empty string")
        object.__setattr__(self, "backend_id", self.backend_id.strip())
        if not self.platforms:
            raise ValueError("platforms must not be empty")
        object.__setattr__(self, "platforms", frozenset(p.strip().lower() for p in self.platforms))
        object.__setattr__(self, "dtypes", frozenset(d.strip().lower() for d in self.dtypes))
        if not isinstance(self.deterministic, bool):
            raise TypeError("deterministic must be a bool")
        if self.implementation_kind not in ("production", "reference"):
            raise ValueError(
                f"implementation_kind must be 'production' or 'reference', "
                f"got {self.implementation_kind!r}"
            )
        object.__setattr__(self, "transform_rules", tuple(self.transform_rules))

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "platforms": sorted(self.platforms),
            "dtypes": sorted(self.dtypes),
            "deterministic": self.deterministic,
            "tie_breaking_rule": self.tie_breaking_rule,
            "transform_rules": list(self.transform_rules),
            "supports_greedy": self.supports_greedy,
            "supports_top_k": self.supports_top_k,
            "supports_top_p": self.supports_top_p,
            "supports_generator": self.supports_generator,
            "implementation_kind": self.implementation_kind,
        }


@dataclass(frozen=True)
class SamplingDispatchResult:
    """Concrete sampling operator together with capability and traceable provenance."""

    op: Any
    capability: SamplingBackendCapability
    provenance: dict[str, Any]


def coerce_sampling_policy(
    policy: SamplingPolicy | None = None,
    *,
    temperature: Any = _UNSET,
    top_k: Any = _UNSET,
    top_p: Any = _UNSET,
    min_tokens_to_keep: Any = _UNSET,
) -> SamplingPolicy:
    """Build or validate a SamplingPolicy without allowing conflicting overrides."""
    explicit = (temperature, top_k, top_p, min_tokens_to_keep)
    if policy is not None:
        if not isinstance(policy, SamplingPolicy):
            raise TypeError(f"policy must be a SamplingPolicy, got {type(policy).__name__}")
        if any(value is not _UNSET for value in explicit):
            raise ValueError(
                "pass either policy or explicit temperature/top_k/top_p/min_tokens_to_keep, "
                "not both"
            )
        return policy
    return SamplingPolicy(
        temperature=1.0 if temperature is _UNSET else temperature,
        top_k=None if top_k is _UNSET else top_k,
        top_p=None if top_p is _UNSET else top_p,
        min_tokens_to_keep=1 if min_tokens_to_keep is _UNSET else min_tokens_to_keep,
    )


def _check_finite_unmasked(
    tensor: torch.Tensor, mask: torch.Tensor | None, message: str
) -> None:
    selected = tensor if mask is None else tensor.masked_select(mask)
    if not bool(torch.isfinite(selected).all().item()):
        raise ValueError(message)


def validate_sampling_logits(
    logits: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fail-closed validation for sampling logits and optional valid-token mask."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if logits.ndim != 2:
        raise ValueError(f"logits must have rank 2 [batch, vocab], got shape {tuple(logits.shape)}")
    if logits.dtype not in SUPPORTED_SAMPLING_DTYPES:
        raise TypeError(
            f"logits dtype must be one of {SUPPORTED_SAMPLING_DTYPES}, got {logits.dtype}"
        )
    batch_size, vocab_size = logits.shape
    if vocab_size <= 0:
        raise ValueError(f"vocab dimension must be >= 1, got {vocab_size}")

    resolved_mask: torch.Tensor | None = None
    if valid_mask is not None:
        if not isinstance(valid_mask, torch.Tensor):
            raise TypeError(f"valid_mask must be a torch.Tensor, got {type(valid_mask).__name__}")
        if valid_mask.dtype != torch.bool:
            raise TypeError(f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}")
        if valid_mask.device != logits.device:
            raise ValueError(
                f"valid_mask device {valid_mask.device} must match logits device {logits.device}"
            )
        if valid_mask.ndim == 1 and valid_mask.shape[0] == vocab_size:
            resolved_mask = valid_mask.unsqueeze(0).expand(batch_size, vocab_size)
        elif valid_mask.shape == logits.shape:
            resolved_mask = valid_mask
        else:
            raise ValueError(
                f"valid_mask shape {tuple(valid_mask.shape)} must match "
                f"{tuple(logits.shape)} or ({vocab_size},)"
            )
        if batch_size > 0 and not bool(resolved_mask.any(dim=-1).all().item()):
            raise ValueError("valid_mask must keep at least one valid token per row")

    logits_fp32 = logits.to(dtype=torch.float32)
    if batch_size > 0:
        _check_finite_unmasked(
            logits_fp32, resolved_mask, "unmasked logits contain non-finite (NaN or Inf) values"
        )
    return logits_fp32, resolved_mask


def apply_sampling_policy(
    logits: torch.Tensor,
    policy: SamplingPolicy | None = None,
    *,
    temperature: Any = _UNSET,
    top_k: Any = _UNSET,
    top_p: Any = _UNSET,
    min_tokens_to_keep: Any = _UNSET,
    valid_mask: torch.Tensor | None = None,
) -> SamplingPolicyResult:
    """Apply deterministic FP32 policy transforms with ascending-token-ID tie-breaking.

    Rollout sampling and training recomputation call this exact function so
    keep masks, masked logits, log-probabilities, and probabilities match
    bit-for-bit.
    """
    resolved_policy = coerce_sampling_policy(
        policy,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_tokens_to_keep=min_tokens_to_keep,
    )
    logits_fp32, resolved_mask = validate_sampling_logits(logits, valid_mask=valid_mask)
    batch_size, vocab_size = logits_fp32.shape
    device = logits_fp32.device

    if batch_size == 0:
        empty_f32 = torch.empty((0, vocab_size), dtype=torch.float32, device=device)
        empty_bool = torch.empty((0, vocab_size), dtype=torch.bool, device=device)
        return SamplingPolicyResult(
            masked_logits=empty_f32,
            keep_mask=empty_bool,
            log_probs=empty_f32.clone(),
            probs=empty_f32.clone(),
            is_greedy=resolved_policy.is_greedy,
            policy=resolved_policy,
        )

    # Zero out masked positions before scaling/canonicalizing so non-finite
    # masked padding entries cannot propagate into scaling or autograd.
    clean_logits = (
        logits_fp32
        if resolved_mask is None
        else torch.where(resolved_mask, logits_fp32, torch.zeros_like(logits_fp32))
    )
    # Canonicalize -0.0 to +0.0 for bit-exact tie comparisons.
    clean_logits = clean_logits + 0.0

    if resolved_policy.temperature < GREEDY_TEMPERATURE_EPS:
        scaled = clean_logits
        with torch.no_grad():
            work = (
                scaled.detach()
                if resolved_mask is None
                else scaled.detach().masked_fill(~resolved_mask, float("-inf"))
            )
            _, sorted_ids = torch.sort(work, dim=-1, descending=True, stable=True)
            keep_mask = torch.zeros(
                (batch_size, vocab_size), dtype=torch.bool, device=device
            ).scatter_(1, sorted_ids[:, :1], True)
    else:
        scaled = (
            clean_logits
            if resolved_policy.temperature == 1.0
            else clean_logits / resolved_policy.temperature
        )
        _check_finite_unmasked(
            scaled,
            resolved_mask,
            "temperature scaling produced non-finite logits; increase temperature",
        )
        with torch.no_grad():
            work = (
                scaled.detach()
                if resolved_mask is None
                else scaled.detach().masked_fill(~resolved_mask, float("-inf"))
            )
            sorted_vals, sorted_ids = torch.sort(work, dim=-1, descending=True, stable=True)
            keep_sorted = torch.isfinite(sorted_vals)
            min_keep = min(resolved_policy.min_tokens_to_keep, vocab_size)
            if resolved_policy.top_k is not None and resolved_policy.top_k < vocab_size:
                k_eff = max(resolved_policy.top_k, min_keep)
                keep_sorted = keep_sorted & (
                    torch.arange(vocab_size, device=device).unsqueeze(0) < k_eff
                )
                sorted_vals = sorted_vals.masked_fill(~keep_sorted, float("-inf"))
            if resolved_policy.top_p is not None and resolved_policy.top_p < 1.0:
                cumsum = torch.cumsum(torch.softmax(sorted_vals, dim=-1), dim=-1)
                shifted_cumsum = torch.zeros_like(cumsum)
                if vocab_size > 1:
                    shifted_cumsum[:, 1:] = cumsum[:, :-1]
                remove = shifted_cumsum >= resolved_policy.top_p
                remove[:, :min_keep] = False
                keep_sorted = keep_sorted & (~remove)
            keep_mask = torch.zeros(
                (batch_size, vocab_size), dtype=torch.bool, device=device
            ).scatter_(1, sorted_ids, keep_sorted)

    masked_logits = scaled.masked_fill(~keep_mask, float("-inf"))
    log_probs = torch.log_softmax(masked_logits, dim=-1)
    probs = torch.where(keep_mask, torch.exp(log_probs), torch.zeros_like(log_probs))
    return SamplingPolicyResult(
        masked_logits=masked_logits,
        keep_mask=keep_mask,
        log_probs=log_probs,
        probs=probs,
        is_greedy=resolved_policy.is_greedy,
        policy=resolved_policy,
    )


def compute_policy_logprobs(
    logits: torch.Tensor,
    policy: SamplingPolicy | None = None,
    *,
    token_ids: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Compute exact FP32 transformed policy log-probabilities for training recomputation."""
    result = apply_sampling_policy(logits, policy, **kwargs)
    if token_ids is None:
        return result.log_probs
    if not isinstance(token_ids, torch.Tensor):
        raise TypeError(f"token_ids must be a torch.Tensor, got {type(token_ids).__name__}")
    if token_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"token_ids must have an integer dtype, got {token_ids.dtype}")
    if token_ids.device != logits.device:
        raise ValueError(
            f"token_ids device {token_ids.device} must match logits device {logits.device}"
        )
    batch_size, vocab_size = logits.shape
    if token_ids.shape != (batch_size,):
        raise ValueError(f"token_ids shape {tuple(token_ids.shape)} must match ({batch_size},)")
    if batch_size == 0:
        return torch.empty((0,), dtype=torch.float32, device=logits.device)
    ids_long = token_ids.to(torch.long)
    if bool(((ids_long < 0) | (ids_long >= vocab_size)).any().item()):
        raise ValueError(f"token_ids must be in [0, {vocab_size})")
    return result.log_probs.gather(-1, ids_long.unsqueeze(-1)).squeeze(-1)


def compute_policy_probs(logits: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Compute exact FP32 transformed policy probabilities."""
    return apply_sampling_policy(logits, *args, **kwargs).probs


def _validate_rng_args(
    batch_size: int,
    *,
    generator: torch.Generator | None,
    seed: int | Sequence[int] | None,
) -> int | list[int] | None:
    if generator is not None and seed is not None:
        raise ValueError("pass at most one of generator or seed, not both")
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError(f"generator must be a torch.Generator, got {type(generator).__name__}")
    if seed is None:
        return None
    if isinstance(seed, bool):
        raise TypeError("seed must be an int or sequence of ints (not bool)")
    if isinstance(seed, int):
        return seed
    if isinstance(seed, Sequence) and not isinstance(seed, (str, bytes)):
        if len(seed) != batch_size:
            raise ValueError(
                f"per-row seed sequence length {len(seed)} must match batch size {batch_size}"
            )
        return [_validate_plain_int(s, "seed") for s in seed]
    raise TypeError(f"seed must be an int or sequence of ints, got {type(seed).__name__}")


def _draw_uniforms(
    batch_size: int,
    device: torch.device,
    *,
    generator: torch.Generator | None,
    validated_seed: int | list[int] | None,
) -> torch.Tensor:
    if generator is not None:
        return torch.rand(
            (batch_size, 1), generator=generator, device=generator.device, dtype=torch.float32
        ).to(device=device, dtype=torch.float32)
    if isinstance(validated_seed, int):
        local_gen = torch.Generator(device="cpu").manual_seed(validated_seed)
        return torch.rand((batch_size, 1), generator=local_gen, dtype=torch.float32).to(
            device=device, dtype=torch.float32
        )
    if isinstance(validated_seed, list):
        draws = [
            torch.rand(
                (1,),
                generator=torch.Generator(device="cpu").manual_seed(row_seed),
                dtype=torch.float32,
            )
            for row_seed in validated_seed
        ]
        return torch.stack(draws, dim=0).to(device=device, dtype=torch.float32)
    return torch.rand((batch_size, 1), device=device, dtype=torch.float32)


@torch.no_grad()
def sample_from_policy_result(
    policy_result: SamplingPolicyResult,
    *,
    generator: torch.Generator | None = None,
    seed: int | Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically sample token IDs and gather exact policy logprobs."""
    if not isinstance(policy_result, SamplingPolicyResult):
        raise TypeError("policy_result must be a SamplingPolicyResult")
    batch_size, vocab_size = policy_result.probs.shape
    device = policy_result.probs.device
    validated_seed = _validate_rng_args(batch_size, generator=generator, seed=seed)

    if batch_size == 0:
        return (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    if policy_result.is_greedy:
        token_ids = torch.argmax(policy_result.keep_mask.to(dtype=torch.int8), dim=-1).to(
            torch.long
        )
    else:
        u = _draw_uniforms(batch_size, device, generator=generator, validated_seed=validated_seed)
        cdf = torch.cumsum(policy_result.probs, dim=-1)
        sampled = torch.searchsorted(cdf, u * cdf[:, -1:], right=True).squeeze(-1)
        fallback_ids = torch.argmax(
            torch.where(
                policy_result.keep_mask,
                policy_result.probs,
                torch.full_like(policy_result.probs, -1.0),
            ),
            dim=-1,
        )
        safe_sampled = sampled.clamp(min=0, max=vocab_size - 1)
        valid_pick = (sampled < vocab_size) & policy_result.keep_mask.gather(
            1, safe_sampled.unsqueeze(1)
        ).squeeze(1)
        token_ids = torch.where(valid_pick, safe_sampled, fallback_ids).to(torch.long)

    token_logprobs = policy_result.log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    return token_ids, token_logprobs


@torch.no_grad()
def sampling_keep_mask(logits, *, temperature=1.0, top_p=None, top_k=None):
    """Return the full support for scalar or per-row sampling parameters."""
    if logits.ndim != 2:
        raise ValueError("sampling logits must be [rows, real_vocab]")
    # Conversion already owns new storage for BF16/FP16 inputs. A single
    # explicit copy also keeps FP32 callers safe from the in-place masking.
    values = logits.detach().to(dtype=torch.float32, copy=True)
    temp = torch.as_tensor(temperature, dtype=torch.float32, device=values.device)
    greedy = temp < 1e-5
    values.div_(torch.where(greedy, 1.0, temp).reshape(-1, 1))
    if top_p is None and top_k is None:
        return torch.isfinite(values)
    sorted_values, ids = values.sort(dim=-1, descending=False)
    if top_k is not None:
        k = torch.as_tensor(top_k, dtype=torch.long, device=values.device).reshape(-1)
        k = torch.where(k <= 0, values.size(1), k).clamp(max=values.size(1))
        k = k.expand(values.size(0))
        threshold = sorted_values.gather(1, (values.size(1) - k).unsqueeze(1))
        sorted_values.masked_fill_(sorted_values < threshold, float("-inf"))
    if top_p is not None:
        p = torch.as_tensor(top_p, dtype=torch.float32, device=values.device)
        probabilities = sorted_values.softmax(dim=-1)
        cumulative = probabilities.cumsum(dim=-1)
        removed = cumulative <= 1 - p.reshape(-1, 1)
        removed[:, -1] = False
        sorted_values.masked_fill_(removed, float("-inf"))
    if values.is_cuda and torch.version.hip is None:
        from rl_engine.backends.cuda.sampling.unique_scatter import scatter_permuted_columns

        mask = scatter_permuted_columns(torch.isfinite(sorted_values), ids)
    else:
        mask = torch.zeros_like(values, dtype=torch.bool).scatter_(
            1, ids, torch.isfinite(sorted_values)
        )
    return torch.where(greedy.reshape(-1, 1), torch.isfinite(values), mask)


@torch.no_grad()
def vocab_parallel_sampling_keep_mask(
    local_logits,
    *,
    real_vocab_size,
    tp_group=None,
    temperature=1.0,
    top_p=None,
    top_k=None,
    active_rows=None,
    chunk_size=None,
):
    """Compute global support in bounded chunks, then retain this TP shard.

    TP ranks have identical token ownership. CP groups deliberately do not
    participate: their token rows are independent. Inactive packed/prompt
    rows stay unmasked so discarded targets do not introduce infinities.
    """
    if chunk_size is None:
        # Each token row is independent. Amortize TP transport and sorting
        # dispatches on CUDA while bounding the larger vocabulary workspace.
        # Keep the existing ROCm/CPU workspace and explicit caller overrides.
        chunk_size = (
            max(32, min(128, (512 * 1024 * 1024) // (28 * real_vocab_size)))
            if local_logits.is_cuda and torch.version.hip is None and real_vocab_size > 0
            else 32
        )
    if chunk_size <= 0:
        raise ValueError("sampling mask chunk size must be positive")
    initialized = dist.is_available() and dist.is_initialized()
    world = dist.get_world_size(tp_group) if initialized else 1
    rank = dist.get_rank(tp_group) if initialized else 0
    width = local_logits.size(1)
    if not 0 < real_vocab_size <= width * world:
        raise ValueError("real vocabulary must fit the TP shards")
    keep = torch.ones_like(local_logits, dtype=torch.bool)
    indices = (
        torch.arange(local_logits.size(0), device=local_logits.device)
        if active_rows is None
        else active_rows.nonzero().reshape(-1)
    )
    for chunk in indices.split(chunk_size):
        local = local_logits.detach().index_select(0, chunk).contiguous()
        if world > 1:
            shards = [torch.empty_like(local) for _ in range(world)]
            dist.all_gather(shards, local, group=tp_group)
            complete = torch.cat(shards, dim=1)[:, :real_vocab_size]
        else:
            complete = local[:, :real_vocab_size]
        mask = sampling_keep_mask(complete, temperature=temperature, top_p=top_p, top_k=top_k)
        start = rank * width
        count = max(0, min(width, real_vocab_size - start))
        if local.is_cuda and torch.version.hip is None and count == width:
            selected = mask[:, start : start + count]
        else:
            selected = torch.zeros_like(local, dtype=torch.bool)
            selected[:, :count] = mask[:, start : start + count]
        if keep.is_cuda and torch.version.hip is None and keep.stride(1) == 1:
            from rl_engine.backends.cuda.sampling.unique_scatter import copy_unique_rows_

            copy_unique_rows_(keep, chunk, selected)
        else:
            keep.index_copy_(0, chunk, selected)
    return keep
