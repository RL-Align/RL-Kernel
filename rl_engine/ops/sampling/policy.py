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
    "stable_ascending_sort_vllm_contract",
    "top_k_threshold_preserve_ties",
    "top_p_ascending_nucleus_filter",
    "padding_invariant_fp32_log_softmax",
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
            raise ValueError(f"temperature must be >= 0.0, got {temp!r}")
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
            object.__setattr__(self, "top_p", None if p == 1.0 else p)
        mk = _validate_plain_int(self.min_tokens_to_keep, "min_tokens_to_keep")
        if mk < 1:
            raise ValueError(f"min_tokens_to_keep must be >= 1, got {mk!r}")
        object.__setattr__(self, "min_tokens_to_keep", mk)

    @property
    def is_greedy(self) -> bool:
        return self.temperature < GREEDY_TEMPERATURE_EPS

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "is_greedy": self.is_greedy,
            "tie_breaking_rule": TIE_BREAKING_RULE,
        }


@dataclass(frozen=True)
class SamplingPolicyResult:
    masked_logits: torch.Tensor
    keep_mask: torch.Tensor
    log_probs: torch.Tensor
    probs: torch.Tensor
    is_greedy: bool
    policy: SamplingPolicy


@dataclass(frozen=True)
class SamplingOutput:
    token_ids: torch.Tensor
    token_logprobs: torch.Tensor
    log_probs: torch.Tensor
    probs: torch.Tensor
    keep_mask: torch.Tensor
    policy: SamplingPolicy
    provenance: dict[str, Any]


@dataclass(frozen=True)
class SamplingBackendCapability:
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
        if not self.platforms:
            raise ValueError("platforms must not be empty")
        if not isinstance(self.deterministic, bool):
            raise TypeError("deterministic must be a bool")
        if self.implementation_kind not in ("production", "reference"):
            raise ValueError(f"invalid implementation_kind: {self.implementation_kind!r}")
        object.__setattr__(self, "backend_id", self.backend_id.strip())
        object.__setattr__(self, "platforms", frozenset(p.strip().lower() for p in self.platforms))
        object.__setattr__(self, "dtypes", frozenset(d.strip().lower() for d in self.dtypes))
        object.__setattr__(self, "transform_rules", tuple(self.transform_rules))

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "platforms": sorted(self.platforms),
            "dtypes": sorted(self.dtypes),
            "transform_rules": list(self.transform_rules),
        }


@dataclass(frozen=True)
class SamplingDispatchResult:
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
    explicit = (temperature, top_k, top_p, min_tokens_to_keep)
    if policy is not None:
        if not isinstance(policy, SamplingPolicy):
            raise TypeError(f"policy must be a SamplingPolicy, got {type(policy).__name__}")
        if any(v is not _UNSET for v in explicit):
            raise ValueError("pass either policy or explicit sampling args, not both")
        return policy
    return SamplingPolicy(
        temperature=1.0 if temperature is _UNSET else temperature,
        top_k=None if top_k is _UNSET else top_k,
        top_p=None if top_p is _UNSET else top_p,
        min_tokens_to_keep=1 if min_tokens_to_keep is _UNSET else min_tokens_to_keep,
    )


def _check_finite_unmasked(tensor: torch.Tensor, mask: torch.Tensor | None, msg: str) -> None:
    selected = tensor if mask is None else tensor.masked_select(mask)
    if not bool(torch.isfinite(selected).all().item()):
        raise ValueError(msg)


def _resolve_valid_mask(
    logits: torch.Tensor, valid_mask: torch.Tensor | None
) -> torch.Tensor | None:
    if valid_mask is None:
        return None
    if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must be a bool torch.Tensor")
    if valid_mask.device != logits.device:
        raise ValueError("valid_mask device must match logits device")
    bsz, vocab = logits.shape
    if valid_mask.ndim == 1 and valid_mask.shape[0] == vocab:
        resolved = valid_mask.unsqueeze(0).expand(bsz, vocab)
    elif valid_mask.shape == logits.shape:
        resolved = valid_mask
    else:
        raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} mismatches logits")
    if bsz > 0 and not bool(resolved.any(dim=-1).all().item()):
        raise ValueError("valid_mask must keep at least one valid token per row")
    return resolved


def validate_sampling_logits(
    logits: torch.Tensor, *, valid_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if logits.ndim != 2:
        raise ValueError(f"logits must have rank 2 [batch, vocab], got shape {tuple(logits.shape)}")
    if logits.dtype not in SUPPORTED_SAMPLING_DTYPES:
        raise TypeError(f"logits dtype must be in {SUPPORTED_SAMPLING_DTYPES}, got {logits.dtype}")
    bsz, vocab = logits.shape
    if vocab <= 0:
        raise ValueError(f"vocab dimension must be >= 1, got {vocab}")
    resolved = _resolve_valid_mask(logits, valid_mask)
    logits_fp32 = logits.to(dtype=torch.float32)
    if bsz > 0:
        _check_finite_unmasked(logits_fp32, resolved, "unmasked logits contain non-finite values")
    return logits_fp32, resolved


def _pairwise_sum_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Trailing-zero-invariant dyadic pairwise tree sum over dim=-1 (shape [B, 1])."""
    cur = x
    while cur.size(-1) > 1:
        half = cur.size(-1) // 2
        paired = cur[:, : 2 * half].view(cur.size(0), half, 2)
        reduced = paired[:, :, 0] + paired[:, :, 1]
        cur = torch.cat((reduced, cur[:, -1:]), dim=-1) if cur.size(-1) % 2 else reduced
    return cur


def _padding_invariant_log_softmax(
    scaled_logits: torch.Tensor, keep_mask: torch.Tensor
) -> torch.Tensor:
    """Compute FP32 log-softmax strictly over ``keep_mask`` with fixed reduction order."""
    row_max = (
        scaled_logits.detach().masked_fill(~keep_mask, float("-inf")).max(dim=-1, keepdim=True)
    ).values
    shifted = torch.where(keep_mask, scaled_logits - row_max, torch.zeros_like(scaled_logits))
    exp_vals = torch.where(keep_mask, torch.exp(shifted), torch.zeros_like(scaled_logits))
    log_sum_exp = torch.log(_pairwise_sum_last_dim(exp_vals))
    return torch.where(
        keep_mask, shifted - log_sum_exp, torch.full_like(scaled_logits, float("-inf"))
    )


@torch.no_grad()
def _deterministic_argmax(values: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
    """Deterministic argmax over ``keep_mask`` breaking ties by ascending token ID."""
    vocab_size, device = values.size(-1), values.device
    masked = values.masked_fill(~keep_mask, float("-inf"))
    is_max = keep_mask & (masked == masked.max(dim=-1, keepdim=True).values)
    ids = torch.arange(vocab_size, dtype=torch.long, device=device).unsqueeze(0)
    return torch.where(is_max, ids, torch.full_like(ids, vocab_size)).min(dim=-1).values


@torch.no_grad()
def _compute_sampling_keep_mask(
    values: torch.Tensor,
    *,
    greedy: torch.Tensor,
    top_k: Any = None,
    top_p: Any = None,
    min_tokens_to_keep: int = 1,
    stable: bool = False,
) -> torch.Tensor:
    """Canonical ascending-sort support mask shared by sampling, vLLM, and TP entrypoints."""
    batch_size, vocab_size = values.shape
    device = values.device
    finite_mask = torch.isfinite(values)
    if batch_size == 0 or vocab_size == 0 or (top_p is None and top_k is None):
        return finite_mask

    sorted_values, ids = (
        values.sort(dim=-1, descending=False, stable=True)
        if stable
        else values.sort(dim=-1, descending=False)
    )
    min_keep = min(min_tokens_to_keep, vocab_size)

    if top_k is not None:
        k = torch.as_tensor(top_k, dtype=torch.long, device=device).reshape(-1)
        k = torch.where(k <= 0, vocab_size, k)
        if min_keep > 1:
            k = torch.maximum(k, torch.tensor(min_keep, dtype=torch.long, device=device))
        k = k.clamp(max=vocab_size).expand(batch_size)
        threshold = sorted_values.gather(1, (vocab_size - k).unsqueeze(1))
        sorted_values.masked_fill_(sorted_values < threshold, float("-inf"))

    if top_p is not None:
        p = torch.as_tensor(top_p, dtype=torch.float32, device=device)
        cumulative = sorted_values.softmax(dim=-1).cumsum(dim=-1)
        removed = cumulative <= 1 - p.reshape(-1, 1)
        removed[:, -min_keep:] = False
        sorted_values.masked_fill_(removed, float("-inf"))

    keep_sorted = torch.isfinite(sorted_values)
    if values.is_cuda and torch.version.hip is None:
        from rl_engine.backends.cuda.sampling.unique_scatter import scatter_permuted_columns

        mask = scatter_permuted_columns(keep_sorted, ids)
    else:
        mask = torch.zeros_like(values, dtype=torch.bool).scatter_(1, ids, keep_sorted)
    return torch.where(greedy.reshape(-1, 1), finite_mask, mask)


def _row_param(param: Any, row_idx: int) -> Any:
    if isinstance(param, torch.Tensor) and param.ndim > 0 and param.numel() > 1:
        return param.reshape(-1)[row_idx : row_idx + 1]
    return param


def _uniform_valid_cols(
    valid_mask: torch.Tensor | None, resolved: torch.Tensor
) -> torch.Tensor | None:
    if valid_mask is not None and valid_mask.ndim == 1:
        return valid_mask
    return resolved[0] if bool((resolved == resolved[:1]).all().item()) else None


def _scatter_policy_tensors(
    batch_size: int,
    vocab_size: int,
    indices: torch.Tensor,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    c_masked, c_keep, c_log_probs, c_probs = tensors
    dev = c_masked.device
    neg_inf = torch.full((batch_size, vocab_size), float("-inf"), dtype=torch.float32, device=dev)
    zeros = torch.zeros((batch_size, vocab_size), dtype=torch.float32, device=dev)
    keep = torch.zeros((batch_size, vocab_size), dtype=torch.bool, device=dev)
    keep.index_copy_(1, indices, c_keep)
    return (
        neg_inf.index_copy(1, indices, c_masked),
        keep,
        neg_inf.index_copy(1, indices, c_log_probs),
        zeros.index_copy(1, indices, c_probs),
    )


def _apply_policy_unmasked(
    logits_fp32: torch.Tensor, resolved_policy: SamplingPolicy
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = logits_fp32.device
    clean_logits = logits_fp32 + 0.0  # Canonicalize -0.0 to +0.0.
    greedy = torch.tensor(resolved_policy.is_greedy, dtype=torch.bool, device=device)
    if resolved_policy.is_greedy or resolved_policy.temperature == 1.0:
        scaled = clean_logits
    else:
        scaled = clean_logits / resolved_policy.temperature
        _check_finite_unmasked(
            scaled, None, "temperature scaling produced non-finite logits; increase temperature"
        )
    if resolved_policy.is_greedy:
        keep_mask = torch.isfinite(scaled)
    else:
        keep_mask = _compute_sampling_keep_mask(
            scaled.detach().clone(),
            greedy=greedy,
            top_k=resolved_policy.top_k,
            top_p=resolved_policy.top_p,
            min_tokens_to_keep=resolved_policy.min_tokens_to_keep,
            stable=True,
        )
    masked_logits = scaled.masked_fill(~keep_mask, float("-inf"))
    log_probs = _padding_invariant_log_softmax(scaled, keep_mask)
    safe_lp = torch.where(keep_mask, log_probs, torch.zeros_like(log_probs))
    probs = torch.where(keep_mask, torch.exp(safe_lp), torch.zeros_like(log_probs))
    return masked_logits, keep_mask, log_probs, probs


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
    """Apply deterministic FP32 policy transforms using the canonical vLLM support contract."""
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
        return SamplingPolicyResult(
            masked_logits=empty_f32,
            keep_mask=torch.empty((0, vocab_size), dtype=torch.bool, device=device),
            log_probs=empty_f32.clone(),
            probs=empty_f32.clone(),
            is_greedy=resolved_policy.is_greedy,
            policy=resolved_policy,
        )

    if resolved_mask is None or bool(resolved_mask.all().item()):
        outputs = _apply_policy_unmasked(logits_fp32, resolved_policy)
    else:
        uniform_cols = _uniform_valid_cols(valid_mask, resolved_mask)
        if uniform_cols is not None:
            idx = uniform_cols.nonzero(as_tuple=False).squeeze(-1)
            outputs = _scatter_policy_tensors(
                batch_size,
                vocab_size,
                idx,
                _apply_policy_unmasked(logits_fp32.index_select(1, idx), resolved_policy),
            )
        else:
            rows = []
            for row_idx in range(batch_size):
                idx = resolved_mask[row_idx].nonzero(as_tuple=False).squeeze(-1)
                row_compact = logits_fp32[row_idx : row_idx + 1].index_select(1, idx)
                rows.append(
                    _scatter_policy_tensors(
                        1, vocab_size, idx, _apply_policy_unmasked(row_compact, resolved_policy)
                    )
                )
            outputs = tuple(torch.cat(parts, dim=0) for parts in zip(*rows, strict=True))

    masked_logits, keep_mask, log_probs, probs = outputs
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
    if not isinstance(token_ids, torch.Tensor) or token_ids.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError("token_ids must be an integer torch.Tensor")
    bsz, vocab = logits.shape
    if token_ids.device != logits.device or token_ids.shape != (bsz,):
        raise ValueError("token_ids device/shape must match logits")
    if bsz == 0:
        return torch.empty((0,), dtype=torch.float32, device=logits.device)
    ids_long = token_ids.to(torch.long)
    if bool(((ids_long < 0) | (ids_long >= vocab)).any().item()):
        raise ValueError(f"token_ids must be in [0, {vocab})")
    return result.log_probs.gather(-1, ids_long.unsqueeze(-1)).squeeze(-1)


def compute_policy_probs(logits: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    return apply_sampling_policy(logits, *args, **kwargs).probs


def _validate_rng_args(
    batch_size: int, *, generator: torch.Generator | None, seed: int | Sequence[int] | None
) -> int | list[int] | None:
    if generator is not None and seed is not None:
        raise ValueError("pass at most one of generator or seed, not both")
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator")
    if seed is None:
        return None
    if isinstance(seed, bool):
        raise TypeError("seed must be an int or sequence of ints (not bool)")
    if isinstance(seed, int):
        return seed
    if isinstance(seed, Sequence) and not isinstance(seed, (str, bytes)):
        if len(seed) != batch_size:
            raise ValueError("per-row seed sequence length must match batch size")
        return [_validate_plain_int(s, "seed") for s in seed]
    raise TypeError("seed must be an int or sequence of ints")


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
        ).to(device=device)
    if isinstance(validated_seed, int):
        gen = torch.Generator(device="cpu").manual_seed(validated_seed)
        return torch.rand((batch_size, 1), generator=gen, dtype=torch.float32).to(device=device)
    if isinstance(validated_seed, list):
        draws = [
            torch.rand((1,), generator=torch.Generator(device="cpu").manual_seed(s))
            for s in validated_seed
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
        token_ids = _deterministic_argmax(policy_result.masked_logits, policy_result.keep_mask)
    else:
        u = _draw_uniforms(batch_size, device, generator=generator, validated_seed=validated_seed)
        cdf = torch.cumsum(policy_result.probs, dim=-1)
        sampled = torch.searchsorted(cdf, u * cdf[:, -1:], right=True).squeeze(-1)
        fallback_ids = _deterministic_argmax(policy_result.probs, policy_result.keep_mask)
        safe_sampled = sampled.clamp(min=0, max=vocab_size - 1)
        valid_pick = (sampled < vocab_size) & policy_result.keep_mask.gather(
            1, safe_sampled.unsqueeze(1)
        ).squeeze(1)
        token_ids = torch.where(valid_pick, safe_sampled, fallback_ids).to(torch.long)

    token_logprobs = policy_result.log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    return token_ids, token_logprobs


@torch.no_grad()
def sampling_keep_mask(
    logits,
    *,
    temperature=1.0,
    top_p=None,
    top_k=None,
    min_tokens_to_keep: int = 1,
    valid_mask: torch.Tensor | None = None,
):
    """Return the full support for scalar or per-row sampling parameters."""
    if logits.ndim != 2:
        raise ValueError("sampling logits must be [rows, real_vocab]")
    if min_tokens_to_keep < 1:
        raise ValueError(f"min_tokens_to_keep must be >= 1, got {min_tokens_to_keep!r}")
    res = _resolve_valid_mask(logits, valid_mask)
    # Conversion already owns new storage for BF16/FP16 inputs. A single
    # explicit copy also keeps FP32 callers safe from the in-place masking.
    values = logits.detach().to(dtype=torch.float32, copy=True)
    temp = torch.as_tensor(temperature, dtype=torch.float32, device=values.device)
    greedy = temp < GREEDY_TEMPERATURE_EPS
    values.div_(torch.where(greedy, 1.0, temp).reshape(-1, 1))
    if res is None or bool(res.all().item()):
        return _compute_sampling_keep_mask(
            values,
            greedy=greedy,
            top_k=top_k,
            top_p=top_p,
            min_tokens_to_keep=min_tokens_to_keep,
            stable=False,
        )
    bsz, vocab = values.shape
    full = torch.zeros((bsz, vocab), dtype=torch.bool, device=values.device)
    kw = dict(top_k=top_k, top_p=top_p, min_tokens_to_keep=min_tokens_to_keep)
    ucols = _uniform_valid_cols(valid_mask, res)
    if ucols is not None:
        idx = ucols.nonzero(as_tuple=False).squeeze(-1)
        cm = _compute_sampling_keep_mask(values.index_select(1, idx), greedy=greedy, **kw)
        return full.index_copy_(1, idx, cm)
    for r in range(bsz):
        idx = res[r].nonzero(as_tuple=False).squeeze(-1)
        rm = _compute_sampling_keep_mask(
            values[r : r + 1].index_select(1, idx),
            greedy=_row_param(greedy, r),
            top_k=_row_param(top_k, r),
            top_p=_row_param(top_p, r),
            min_tokens_to_keep=min_tokens_to_keep,
        )
        full[r].index_copy_(0, idx, rm.squeeze(0))
    return full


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
