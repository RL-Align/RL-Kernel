# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Runtime ``linear_logp`` provider shared by every Megatron training backend.

Callers own token-row construction and loss composition. The provider
owns the numerical backend, TP reduction, and provenance.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    LogprobDType,
    LogprobRole,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.reference.logprob.vocab_parallel_logp import BACKEND_ID, DEFAULT_NUM_VOCAB_TILES
from rl_engine.runtime.plan import Implementation, operator_ablation_case
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode
from rl_engine.runtime.registry import kernel_registry


class LinearLogpProviderUnavailable(RuntimeError):
    """Request the caller's native provider fallback in ``auto`` mode."""

    linear_logp_provider_unavailable = True


@dataclass(frozen=True)
class LinearLogpResult:
    """Result returned to the training caller."""

    logp: torch.Tensor
    entropy: torch.Tensor | None
    backend_id: str
    contract_id: str
    provenance: Mapping[str, Any]


_DEFAULT_STRICT_LINEAR_LOGP: Any | None = None
_REQUEST_TEMPERATURE = object()
_UNSET_ENV = "__rl_kernel_env_unset__"
_TRUTHY_STRICT_FLAGS = frozenset({"1", "true", "yes", "on"})
_COMMITTED_STRICT_ENV: ContextVar[tuple[str, str, str] | None] = ContextVar(
    "_COMMITTED_STRICT_ENV", default=None
)


def _default_strict_linear_logp() -> Any:
    global _DEFAULT_STRICT_LINEAR_LOGP
    if _DEFAULT_STRICT_LINEAR_LOGP is None:
        from rl_engine.integrations.common.linear_logp import LinearLogpWrapper

        _DEFAULT_STRICT_LINEAR_LOGP = LinearLogpWrapper()
    return _DEFAULT_STRICT_LINEAR_LOGP


def _as_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise LinearLogpProviderUnavailable(f"{name} must be a positive integer; got {value!r}")
    return value


def _metadata(request: Any) -> Mapping[str, Any]:
    value = getattr(request, "metadata", None)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise LinearLogpProviderUnavailable("request.metadata must be a mapping")
    return value


def _token_layout(request: Any) -> Any:
    layout = getattr(request, "token_layout", None)
    if layout is None:
        raise LinearLogpProviderUnavailable(
            "request.token_layout must describe local token ownership"
        )
    return layout


def _cp_coordinates(layout: Any) -> tuple[int, int]:
    cp_world_size = _as_positive_int(getattr(layout, "world_size", None), "token_layout.world_size")
    cp_rank = getattr(layout, "rank", None)
    if (
        isinstance(cp_rank, bool)
        or not isinstance(cp_rank, int)
        or not 0 <= cp_rank < cp_world_size
    ):
        raise LinearLogpProviderUnavailable(
            f"token_layout.rank={cp_rank!r} is invalid for CP={cp_world_size}"
        )
    return cp_rank, cp_world_size


def _request_tensor(request: Any, name: str) -> torch.Tensor:
    value = getattr(request, name, None)
    if not isinstance(value, torch.Tensor):
        raise LinearLogpProviderUnavailable(f"request.{name} must be a torch.Tensor")
    return value


def _tp_coordinates(tp_group: Any) -> tuple[int, int]:
    if tp_group is None:
        return 0, 1
    group_rank = getattr(tp_group, "rank", None)
    group_size = getattr(tp_group, "size", None)
    if not callable(group_rank) or not callable(group_size):
        raise TypeError("TP group must expose callable rank() and size() methods")
    rank, size = group_rank(), group_size()
    if type(size) is not int or size <= 0:
        raise ValueError(f"TP group size must be a positive integer; got {size!r}")
    if type(rank) is not int or not 0 <= rank < size:
        raise ValueError(f"TP group rank must be an integer in [0, {size}); got {rank!r}")
    return rank, size


def _validate_tp_metadata(metadata: Mapping[str, Any], rank: int, size: int) -> None:
    declared_size = metadata.get("tp_world_size")
    if declared_size is not None:
        if type(declared_size) is not int or declared_size <= 0:
            raise ValueError(
                f"metadata tp_world_size must be a positive integer; got {declared_size!r}"
            )
        if declared_size != size:
            raise LinearLogpProviderUnavailable(
                f"metadata tp_world_size={declared_size} disagrees with TP group size={size}"
            )
    declared_rank = metadata.get("tp_rank")
    if declared_rank is not None:
        if type(declared_rank) is not int or not 0 <= declared_rank < size:
            raise ValueError(
                f"metadata tp_rank must be an integer in [0, {size}); got {declared_rank!r}"
            )
        if declared_rank != rank:
            raise LinearLogpProviderUnavailable(
                f"metadata tp_rank={declared_rank} disagrees with TP group rank={rank}"
            )


def _tile_count(metadata: Mapping[str, Any], padded_vocab_size: int) -> int:
    configured = metadata.get("num_vocab_tiles", os.getenv("RL_KERNEL_LOGPROB_NUM_VOCAB_TILES"))
    if configured is None or configured == "":
        configured = DEFAULT_NUM_VOCAB_TILES
    try:
        tiles = int(configured)
    except (TypeError, ValueError) as exc:
        raise LinearLogpProviderUnavailable(
            f"num_vocab_tiles must be an integer; got {configured!r}"
        ) from exc
    if tiles <= 0 or padded_vocab_size % tiles:
        raise LinearLogpProviderUnavailable(
            f"num_vocab_tiles={tiles} must divide padded_vocab_size={padded_vocab_size}"
        )
    return tiles


def _vocab_partition(
    request: Any, local_vocab_width: int, tp_rank: int, tp_world_size: int
) -> tuple[int, int, int, int]:
    metadata = _metadata(request)
    context = getattr(request, "context", None)
    partition = getattr(context, "vocab_partition", None)
    if partition is not None:
        local_start = getattr(partition, "local_start", None)
        local_size = getattr(partition, "local_size", None)
        real_vocab_size = getattr(partition, "real_size", None)
        padded_vocab_size = getattr(partition, "padded_size", None)
    else:
        local_start = tp_rank * local_vocab_width
        local_size = local_vocab_width
        real_vocab_size = metadata.get("real_vocab_size")
        padded_vocab_size = metadata.get("padded_vocab_size")

    local_start = 0 if local_start is None else local_start
    local_size = local_vocab_width if local_size is None else local_size
    if isinstance(local_start, bool) or not isinstance(local_start, int):
        raise LinearLogpProviderUnavailable(
            f"linear_logp vocab local_start must be an integer; got {local_start!r}"
        )
    if isinstance(local_size, bool) or not isinstance(local_size, int):
        raise LinearLogpProviderUnavailable(
            f"linear_logp vocab local_size must be an integer; got {local_size!r}"
        )
    real_vocab_size = _as_positive_int(real_vocab_size, "real_vocab_size")
    padded_vocab_size = _as_positive_int(padded_vocab_size, "padded_vocab_size")
    if local_start != tp_rank * local_vocab_width or local_size != local_vocab_width:
        raise LinearLogpProviderUnavailable(
            "linear_logp vocabulary partition must be rank-contiguous and match local logits: "
            f"start={local_start}, local={local_size}, rank={tp_rank}, width={local_vocab_width}"
        )
    if local_vocab_width * tp_world_size != padded_vocab_size:
        raise LinearLogpProviderUnavailable(
            "local vocab width and TP group do not cover padded_vocab_size exactly: "
            f"{local_vocab_width} * {tp_world_size} != {padded_vocab_size}"
        )
    if real_vocab_size > padded_vocab_size:
        raise LinearLogpProviderUnavailable("real_vocab_size must not exceed padded_vocab_size")
    return local_start, local_vocab_width, real_vocab_size, padded_vocab_size


def _contract_for_request(request: Any) -> tuple[LogprobContract, int]:
    logits = _request_tensor(request, "logits")
    targets = _request_tensor(request, "target_ids")
    metadata = _metadata(request)
    if logits.ndim != 2 or targets.shape != (logits.shape[0],):
        raise LinearLogpProviderUnavailable(
            "request must contain local [T, V] logits and aligned [T] targets"
        )
    if logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise LinearLogpProviderUnavailable(f"unsupported logit dtype {logits.dtype}")
    if targets.device != logits.device:
        raise LinearLogpProviderUnavailable("target_ids must share the local logits device")

    layout = _token_layout(request)
    cp_rank, cp_world_size = _cp_coordinates(layout)
    if getattr(layout, "layout", None) not in (
        {"single"} if cp_world_size == 1 else {"zigzag", "allgather"}
    ):
        raise LinearLogpProviderUnavailable("token_layout does not describe local token ownership")

    tp_rank, tp_world_size = _tp_coordinates(getattr(request, "tensor_parallel_group", None))
    _validate_tp_metadata(metadata, tp_rank, tp_world_size)

    _local_start, local_size, real_vocab_size, padded_vocab_size = _vocab_partition(
        request, logits.shape[1], tp_rank, tp_world_size
    )
    contract = _training_logprob_contract(
        logits,
        tp=(tp_rank, tp_world_size),
        cp=(cp_rank, cp_world_size),
        local_vocab_size=local_size,
        real_vocab_size=real_vocab_size,
        padded_vocab_size=padded_vocab_size,
    )
    return contract, _tile_count(metadata, padded_vocab_size)


def _training_logprob_contract(
    score_input: torch.Tensor,
    *,
    tp: tuple[int, int],
    cp: tuple[int, int],
    local_vocab_size: int,
    real_vocab_size: int,
    padded_vocab_size: int,
) -> LogprobContract:
    tp_rank, tp_world_size = tp
    cp_rank, cp_world_size = cp
    num_tokens = score_input.size(0)
    return LogprobContract(
        role=LogprobRole.TRAIN,
        dtype={
            torch.bfloat16: LogprobDType.BF16,
            torch.float16: LogprobDType.FP16,
            torch.float32: LogprobDType.FP32,
        }[score_input.dtype],
        mask=MaskSpec(num_tokens=num_tokens, active_mask=(True,) * num_tokens),
        sharding=ShardingSpec(
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
            vocab_shard_bounds=tuple(
                (rank * local_vocab_size, (rank + 1) * local_vocab_size)
                for rank in range(tp_world_size)
            ),
            real_vocab_size=real_vocab_size,
            padded_vocab_size=padded_vocab_size,
            cp_rank=cp_rank,
            cp_world_size=cp_world_size,
        ),
        reduction=ReductionSpec(),
    )


def _is_identity_temperature(value: Any) -> bool:
    return value is None or (not isinstance(value, torch.Tensor) and float(value) == 1.0)


def _metric_entropy_tile_width(metadata: Mapping[str, Any], padded_vocab_size: int) -> int | None:
    configured = metadata.get("num_vocab_tiles")
    if configured is None:
        configured = os.getenv("RL_KERNEL_LOGPROB_NUM_VOCAB_TILES")
    if configured is None or configured == "":
        return None
    # Re-validate through _tile_count with the resolved value so an explicit
    # metadata None falls back to the environment instead of the 64-tile default.
    tiles = _tile_count({"num_vocab_tiles": configured}, padded_vocab_size)
    return max(1, padded_vocab_size // tiles)


@torch.no_grad()
def _metric_entropy_from_strict_lse(
    local_logits: torch.Tensor,
    lse: torch.Tensor,
    *,
    vocab_start_index: int,
    real_vocab_size: int,
    tp_group: Any,
    tile_width: int | None = None,
) -> torch.Tensor:
    """Compute metric-only entropy without re-running selected-logp/LSE.

    Metric-only values are layout sensitive in two places: rank-local tiling
    (``tile_width`` unset partitions ``local_real`` columns per rank) and the
    rank-grouped partial summation (``gathered[0] + gathered[1:]``) can both
    shift least-significant bits across TP layouts. This is metric-only and
    never a gradient effect.
    """

    local_real = max(
        0,
        min(local_logits.size(1), int(real_vocab_size) - int(vocab_start_index)),
    )
    local_entropy = torch.zeros(
        local_logits.size(0), dtype=torch.float32, device=local_logits.device
    )
    if local_real > 0:
        step = (
            max(1, (local_real + DEFAULT_NUM_VOCAB_TILES - 1) // DEFAULT_NUM_VOCAB_TILES)
            if tile_width is None
            else max(1, min(local_real, int(tile_width)))
        )
        lse_col = lse.reshape(-1, 1).float()
        for start in range(0, local_real, step):
            end = min(start + step, local_real)
            centered = local_logits[:, start:end].float() - lse_col
            probabilities = centered.exp()
            centered.neg_()
            local_entropy.add_(torch.einsum("ij,ij->i", probabilities, centered))
    _rank, world = _tp_coordinates(tp_group)
    if tp_group is None or world == 1:
        return local_entropy
    import torch.distributed as dist

    gathered = [torch.empty_like(local_entropy) for _ in range(world)]
    dist.all_gather(gathered, local_entropy, group=tp_group)
    entropy = gathered[0].clone()
    for partial in gathered[1:]:
        entropy.add_(partial)
    return entropy


@contextmanager
def _use_committed_strict_env(
    configured_mode: str, linear_strict_flag: str, vime_strict_flag: str
) -> Iterator[None]:
    token = _COMMITTED_STRICT_ENV.set((configured_mode, linear_strict_flag, vime_strict_flag))
    try:
        yield
    finally:
        _COMMITTED_STRICT_ENV.reset(token)


def _strict_from_env_values(configured: str, linear_flag: str, vime_flag: str) -> bool:
    """Resolve one committed ``(mode, linear flag, vime flag)`` environment triple."""

    mode = RLKernelMode.AUTO if configured == _UNSET_ENV else rl_kernel_mode(configured)
    if mode in {RLKernelMode.STRICT, RLKernelMode.AUDIT}:
        return True
    if mode is RLKernelMode.OFF:
        return False
    if linear_flag.strip():
        return linear_flag.strip().lower() in _TRUTHY_STRICT_FLAGS
    return vime_flag.strip().lower() in _TRUTHY_STRICT_FLAGS


def linear_logp_strict_enabled() -> bool:
    """Resolve the shared committed-env strictness for every linear_logp entry point.

    Precedence: ``RL_KERNEL_MODE`` wins when it selects ``strict``, ``audit``, or
    ``off``; with the mode unset or ``auto`` a non-empty
    ``RL_KERNEL_LINEAR_LOGP_STRICT`` decides, and only then does the deprecated
    ``VIME_RL_KERNEL_STRICT`` alias apply.
    """

    snapshot = _COMMITTED_STRICT_ENV.get()
    if snapshot is not None:
        return _strict_from_env_values(*snapshot)

    from rl_engine.integrations.common.state import get_committed_env, read_committed

    def read_strict() -> tuple[str, str, str]:
        return (
            get_committed_env("RL_KERNEL_MODE", _UNSET_ENV),
            get_committed_env("RL_KERNEL_LINEAR_LOGP_STRICT", ""),
            get_committed_env("VIME_RL_KERNEL_STRICT", ""),
        )

    configured, linear_flag, vime_flag = read_committed(read_strict, lambda _tx: read_strict())
    return _strict_from_env_values(configured, linear_flag, vime_flag)


def _prepare_structural_logits(
    request: Any,
    context: Any,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    keep_mask: torch.Tensor | None,
    metadata: Mapping[str, Any],
) -> torch.Tensor | None:
    request_logits = getattr(request, "logits", None)
    local_logits: object
    # Reuse the materialized shard so backward stays attached to the output projection.
    if (
        isinstance(request_logits, torch.Tensor)
        and request_logits.ndim == 2
        and request_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and request_logits.shape == (hidden.size(0), weight.size(0))
        and (
            torch.version.hip is not None
            or keep_mask is not None
            or metadata.get("complete_sampling_support") is True
        )
    ):
        local_logits = request_logits
    elif getattr(context, "reuse_local_logits", False):
        local_logits = getattr(context, "local_logits", None)
    elif keep_mask is not None:
        raise RuntimeError("strict top-p replay requires reusable materialized local logits")
    else:
        return None

    if not isinstance(local_logits, torch.Tensor):
        raise RuntimeError("strict reusable LM-head context is missing local logits")
    if keep_mask is not None:
        if keep_mask.shape != local_logits.shape:
            raise RuntimeError("strict top-p replay mask must match local logits")
        local_logits = local_logits.masked_fill(~keep_mask, float("-inf"))
    return local_logits


def _score_reused_logits(
    linear_logp: Any,
    local_logits: torch.Tensor,
    target_ids: torch.Tensor,
    sparse_nucleus_ids: Any,
    *,
    diagnostics_hidden: torch.Tensor,
    diagnostics_lm_head_weight: torch.Tensor,
    temperature: Any,
    return_lse: bool,
    sparse_entropy: bool,
    **vocab: Any,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    from_local_logits = getattr(linear_logp, "from_local_logits", None)
    if not callable(from_local_logits):
        raise RuntimeError("strict reusable LM-head logits require a from_local_logits provider")
    if sparse_nucleus_ids is not None:
        scored = linear_logp.from_local_logits_sparse_nucleus(
            local_logits,
            target_ids,
            sparse_nucleus_ids,
            target="training",
            temperature=temperature,
            return_entropy=sparse_entropy,
            **vocab,
        )
        if sparse_entropy:
            logp, entropy = scored
            return logp, None, entropy
        return scored, None, None

    scored = from_local_logits(
        local_logits,
        target_ids,
        target="training",
        temperature=temperature,
        return_lse=return_lse,
        diagnostics_hidden=diagnostics_hidden,
        diagnostics_lm_head_weight=diagnostics_lm_head_weight,
        **vocab,
    )
    if return_lse:
        logp, lse = scored
        return logp, lse, None
    return scored, None, None


class _WithLogitsRequest:
    def __init__(self, base: Any, logits: Any) -> None:
        self._base = base
        self.logits = logits

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _score_structural_entropy(
    request: Any,
    *,
    local_logits: torch.Tensor | None = None,
    temperature: Any,
    tp_group: Any,
    with_entropy_grad: bool,
    strict: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if not _is_identity_temperature(temperature):
        if isinstance(temperature, torch.Tensor):
            invalid_temperature = temperature.numel() == 0 or not bool((temperature > 0).all())
        else:
            invalid_temperature = float(temperature) <= 0
        if invalid_temperature:
            message = (
                "structural entropy requires temperature > 0; got " f"temperature={temperature!r}"
            )
            if strict:
                raise RuntimeError(message)
            raise ValueError(message)
    source_logits = getattr(request, "logits", None) if local_logits is None else local_logits
    entropy_request = (
        request if local_logits is None else _WithLogitsRequest(request, source_logits)
    )
    if isinstance(source_logits, torch.Tensor) and not _is_identity_temperature(temperature):
        scale = temperature
        if isinstance(scale, torch.Tensor) and scale.ndim == 1:
            # A per-row [T] temperature broadcasts as a [T, 1] column vector.
            scale = scale.float().reshape(-1, 1)
        entropy_request = _WithLogitsRequest(request, source_logits.float() / scale)
    contract, num_vocab_tiles = _contract_for_request(entropy_request)
    dispatch = kernel_registry.get_logprob_op(contract, requested_backend=BACKEND_ID)
    if dispatch.provenance["actual_backend"] != BACKEND_ID or dispatch.provenance["fallback"]:
        raise RuntimeError(
            "explicit WS2 entropy dispatch changed during strict linear_logp execution"
        )
    _, _, entropy = dispatch.op.apply_with_entropy(
        entropy_request.logits,
        request.target_ids,
        contract=contract,
        tp_group=tp_group,
        num_vocab_tiles=num_vocab_tiles,
        with_entropy_grad=with_entropy_grad,
    )
    return entropy, {
        "backend_id": dispatch.capability.backend_id,
        "contract_id": contract.cross_rank_fingerprint(),
        "num_vocab_tiles": num_vocab_tiles,
        "logits_materialized": True,
    }


def _structural_result(
    request: Any,
    linear_logp: Any,
    hidden: torch.Tensor,
    logp: torch.Tensor,
    entropy: torch.Tensor | None,
    contract: LogprobContract,
    *,
    execution_role: str,
    top_p_replay: bool,
    reuse_local_logits: bool,
    entropy_provenance: Mapping[str, Any],
) -> LinearLogpResult:
    provenance = dict(getattr(linear_logp, "provenance", {}))
    provenance["execution"] = {
        "role": execution_role,
        "strict_backend": True,
        "top_p_replay": top_p_replay,
        "cp_is_merge_axis": False,
        "logits_materialized": bool(reuse_local_logits or getattr(request, "with_entropy", False)),
        "lm_head_result_reused": reuse_local_logits,
        "entropy": entropy_provenance,
    }
    sharding = contract.sharding
    provenance["request"] = {
        "hidden_shape": list(hidden.shape),
        "hidden_dtype": str(hidden.dtype).replace("torch.", ""),
        "target_shape": list(request.target_ids.shape),
        "tp_world_size": sharding.tp_world_size,
        "tp_rank": sharding.tp_rank,
        "cp_world_size": sharding.cp_world_size,
        "cp_rank": sharding.cp_rank,
        "real_vocab_size": sharding.real_vocab_size,
        "padded_vocab_size": sharding.padded_vocab_size,
    }
    payload = contract.to_dict()
    provenance["contract"] = payload
    fingerprint = LogprobContract.cross_rank_fingerprint_from_dict(payload)
    contract_id = (
        f"linear_logp:tp={sharding.tp_world_size}:cp={sharding.cp_world_size}"
        f":vocab={sharding.padded_vocab_size}:sha256={fingerprint}"
    )
    return LinearLogpResult(
        logp=logp.reshape(-1, 1),
        entropy=entropy,
        backend_id=str(provenance.get("actual_backend", linear_logp.backend_id)),
        contract_id=contract_id,
        provenance=provenance,
    )


def _score_structural_request(
    request: Any,
    context: Any,
    hidden: torch.Tensor,
    linear_logp: Any,
    execution_role: str,
    local_logits_temperature: Any,
    *,
    strict: bool,
) -> LinearLogpResult:
    projection = getattr(context, "projection", None)
    partition = getattr(context, "vocab_partition", None)
    if projection is None or not isinstance(getattr(projection, "weight", None), torch.Tensor):
        raise RuntimeError("linear_logp context must expose projection.weight")
    if partition is None:
        raise RuntimeError("linear_logp context must expose vocab_partition")
    if projection.weight.ndim != 2:
        raise LinearLogpProviderUnavailable("linear_logp projection.weight must be 2-D")
    metadata = _metadata(request)
    tp_group = getattr(request, "tensor_parallel_group", None)
    tp_rank, tp_world_size = _tp_coordinates(tp_group)
    _validate_tp_metadata(metadata, tp_rank, tp_world_size)
    cp = _cp_coordinates(_token_layout(request))
    local_start, local_vocab_size, real_vocab_size, padded_vocab_size = _vocab_partition(
        request, int(projection.weight.shape[0]), tp_rank, tp_world_size
    )
    keep_mask = getattr(request, "log_prob_keep_mask", None)
    sparse_nucleus_ids = metadata.get("top_p_sparse_token_ids")
    local_logits = _prepare_structural_logits(
        request, context, hidden, projection.weight, keep_mask, metadata
    )
    with_entropy = bool(getattr(request, "with_entropy", False))
    with_entropy_grad = bool(getattr(request, "with_entropy_grad", False))
    if local_logits_temperature is _REQUEST_TEMPERATURE:
        local_logits_temperature = getattr(request, "temperature", None)
    fast_metric_entropy = (
        local_logits is not None
        and with_entropy
        and not with_entropy_grad
        and _is_identity_temperature(local_logits_temperature)
        and keep_mask is None
        and sparse_nucleus_ids is None
    )
    vocab = {
        "tp_group": tp_group,
        "vocab_start_index": local_start,
        "global_vocab_size": padded_vocab_size,
        "real_vocab_size": real_vocab_size,
    }
    strict_lse = sparse_metric_entropy = None
    if local_logits is None:
        logp = linear_logp(
            hidden,
            projection.weight,
            request.target_ids,
            getattr(projection, "bias", None),
            temperature=getattr(request, "temperature", None),
            **vocab,
        )
    else:
        logp, strict_lse, sparse_metric_entropy = _score_reused_logits(
            linear_logp,
            local_logits,
            request.target_ids,
            sparse_nucleus_ids,
            diagnostics_hidden=hidden,
            diagnostics_lm_head_weight=projection.weight,
            temperature=local_logits_temperature,
            return_lse=fast_metric_entropy,
            sparse_entropy=with_entropy and not with_entropy_grad,
            **vocab,
        )

    entropy = None
    entropy_provenance: dict[str, Any] = {}
    if fast_metric_entropy:
        if strict_lse is None:
            raise RuntimeError("metric-only entropy requires the strict local-logits LSE")
        assert local_logits is not None
        entropy = _metric_entropy_from_strict_lse(
            local_logits,
            strict_lse,
            vocab_start_index=local_start,
            real_vocab_size=real_vocab_size,
            tp_group=tp_group,
            tile_width=_metric_entropy_tile_width(metadata, padded_vocab_size),
        )
        entropy_provenance = {
            "backend_id": "rlkernel.strict-lse-metric-entropy.v1",
            "entropy_logits_source": "materialized_local_logits",
            "strict_entropy_logits": True,
            "logits_materialized": True,
            "strict_lse_reused": True,
            "with_entropy_grad": False,
        }
    elif sparse_metric_entropy is not None:
        entropy = sparse_metric_entropy
        entropy_provenance = {
            "backend_id": "rlkernel.sparse-nucleus-metric-entropy.v1",
            "entropy_logits_source": "sparse_nucleus_local_logits",
            "strict_entropy_logits": True,
            "sparse_nucleus_reused": True,
            "with_entropy_grad": False,
        }
    elif with_entropy:
        entropy_logits = local_logits
        entropy_temperature = local_logits_temperature
        request_logits = getattr(request, "logits", None)
        entropy_logits_source = (
            "materialized_local_logits" if local_logits is not None else "request_logits"
        )
        if entropy_logits is None and isinstance(request_logits, torch.Tensor):
            expected_shape = (hidden.size(0), projection.weight.size(0))
            if (
                request_logits.ndim != 2
                or request_logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                or tuple(request_logits.shape) != expected_shape
            ):
                message = (
                    "supplied request.logits must be a 2-D "
                    f"{expected_shape} bf16/f16/f32 tensor; got "
                    f"{tuple(request_logits.shape)} {request_logits.dtype}"
                )
                if strict:
                    raise RuntimeError(message)
                raise LinearLogpProviderUnavailable(message)
            if with_entropy_grad and not request_logits.requires_grad:
                if strict:
                    raise RuntimeError(
                        "strict entropy gradient with supplied request.logits requires "
                        "requires_grad=True; detached logits silently drop entropy gradients"
                    )
                raise LinearLogpProviderUnavailable(
                    "supplied request.logits with with_entropy_grad requires requires_grad=True"
                )
        if entropy_logits is None and not isinstance(request_logits, torch.Tensor):
            # Recomputing entropy logits here would run an untracked eager
            # F.linear GEMM whose backward also skips the TP all-reduce, so
            # TP>1 entropy gradients would silently be 1/TP wrong.
            if strict:
                raise RuntimeError(
                    "strict entropy requires materialized reusable local_logits or "
                    "supplied request.logits; recomputing them from hidden states "
                    "would run an untracked eager LM-head GEMM"
                )
            if tp_world_size > 1 and with_entropy_grad:
                raise LinearLogpProviderUnavailable(
                    "entropy gradients require reusable local_logits or supplied "
                    "request.logits when TP>1: eager F.linear backward skips the "
                    "TP all-reduce"
                )
            entropy_logits = torch.nn.functional.linear(
                hidden, projection.weight, getattr(projection, "bias", None)
            )
            entropy_temperature = getattr(request, "temperature", None)
            entropy_logits_source = "eager_f.linear"
        entropy, entropy_provenance = _score_structural_entropy(
            request,
            local_logits=entropy_logits,
            temperature=entropy_temperature,
            tp_group=tp_group,
            with_entropy_grad=with_entropy_grad,
            strict=strict,
        )
        entropy_provenance = {
            **entropy_provenance,
            "entropy_logits_source": entropy_logits_source,
            "strict_entropy_logits": entropy_logits_source != "eager_f.linear",
        }

    contract = _training_logprob_contract(
        hidden if local_logits is None else local_logits,
        tp=(tp_rank, tp_world_size),
        cp=cp,
        local_vocab_size=local_vocab_size,
        real_vocab_size=real_vocab_size,
        padded_vocab_size=padded_vocab_size,
    )
    return _structural_result(
        request,
        linear_logp,
        hidden,
        logp,
        entropy,
        contract,
        execution_role=execution_role,
        top_p_replay=keep_mask is not None or sparse_nucleus_ids is not None,
        reuse_local_logits=local_logits is not None,
        entropy_provenance=entropy_provenance,
    )


def _provider_impl(
    request: Any,
    *,
    linear_logp: Any = None,
    strict: bool | None = None,
    execution_role: str = "common_linear_logp",
    local_logits_temperature: Any = _REQUEST_TEMPERATURE,
) -> LinearLogpResult:
    """Compute training log-probabilities on the explicit TP/CP contract."""

    if strict is None:
        strict = linear_logp_strict_enabled()
    context = getattr(request, "context", None)
    hidden = getattr(context, "hidden", None)
    if not isinstance(hidden, torch.Tensor):
        # Mirror MegatronLogpOperator: a structural request may carry its own
        # hidden states when it does not expose a context object.
        hidden = getattr(request, "hidden", None)
    if strict and not isinstance(hidden, torch.Tensor):
        raise RuntimeError("strict linear_logp request is missing structural context")
    if linear_logp is None and strict:
        linear_logp = _default_strict_linear_logp()
    if linear_logp is not None and isinstance(hidden, torch.Tensor):
        return _score_structural_request(
            request,
            context,
            hidden,
            linear_logp,
            execution_role,
            local_logits_temperature,
            strict=strict,
        )
    return _score_logits_request(request, execution_role)


def _score_logits_request(request: Any, execution_role: str) -> LinearLogpResult:
    if getattr(request, "log_prob_keep_mask", None) is not None:
        raise LinearLogpProviderUnavailable(
            "RL-Kernel logp does not yet materialize top-p replay masks"
        )

    contract, num_vocab_tiles = _contract_for_request(request)
    tp_group = request.tensor_parallel_group if contract.sharding.tp_world_size > 1 else None
    dispatch = kernel_registry.get_logprob_op(contract, requested_backend=BACKEND_ID)
    if dispatch.provenance["actual_backend"] != BACKEND_ID or dispatch.provenance["fallback"]:
        raise RuntimeError("explicit WS2 backend dispatch changed during materialization")
    if getattr(request, "with_entropy", False):
        logp, _lse, entropy = dispatch.op.apply_with_entropy(
            request.logits,
            request.target_ids,
            contract=contract,
            tp_group=tp_group,
            num_vocab_tiles=num_vocab_tiles,
            with_entropy_grad=bool(getattr(request, "with_entropy_grad", False)),
        )
    else:
        logp, _lse = dispatch.op(
            request.logits,
            request.target_ids,
            contract=contract,
            tp_group=tp_group,
            num_vocab_tiles=num_vocab_tiles,
        )
        entropy = None
    provenance = dict(dispatch.provenance)
    provenance["request"] = {
        "logits_shape": list(request.logits.shape),
        "logits_dtype": str(request.logits.dtype).replace("torch.", ""),
        "target_shape": list(request.target_ids.shape),
        "target_dtype": str(request.target_ids.dtype).replace("torch.", ""),
        "real_vocab_size": contract.sharding.real_vocab_size,
        "padded_vocab_size": contract.sharding.padded_vocab_size,
        "tp_rank": contract.sharding.tp_rank,
        "tp_world_size": contract.sharding.tp_world_size,
        "cp_rank": contract.sharding.cp_rank,
        "cp_world_size": contract.sharding.cp_world_size,
    }
    provenance["execution"] = {
        "role": execution_role,
        "strict_backend": True,
        "top_p_replay": False,
    }
    provenance["token_row_ownership"] = {
        "rank": contract.sharding.cp_rank,
        "world_size": contract.sharding.cp_world_size,
        "layout": request.token_layout.layout,
        "local_token_rows": int(request.logits.shape[0]),
        "is_merge_axis": False,
    }
    provenance["num_vocab_tiles"] = num_vocab_tiles
    return LinearLogpResult(
        logp=logp.unsqueeze(-1),
        entropy=entropy,
        backend_id=dispatch.capability.backend_id,
        contract_id=contract.cross_rank_fingerprint(),
        provenance=provenance,
    )


_provider_impl.backend_id = BACKEND_ID  # type: ignore[attr-defined]


def provider(
    request: Any,
    *,
    strict: bool | None = None,
    execution_role: str | None = None,
    local_logits_temperature: Any = _REQUEST_TEMPERATURE,
) -> LinearLogpResult:
    """Route training logp through Megatron.

    An explicit local_logits_temperature applies only to supplied logits.
    Hidden-state recomputation always uses the request temperature.
    """

    from rl_engine.integrations.common.linear_logp import use_linear_logp_case
    from rl_engine.integrations.common.state import (
        get_active_integration,
        get_committed_env,
        read_committed,
    )

    def read_route():
        return (
            get_active_integration("megatron"),
            get_committed_env("RL_KERNEL_LOGP_CASE", "P/P"),
            get_committed_env("RL_KERNEL_MODE", _UNSET_ENV),
            get_committed_env("RL_KERNEL_LINEAR_LOGP_STRICT", ""),
            get_committed_env("VIME_RL_KERNEL_STRICT", ""),
        )

    integration, env_case, configured_mode, strict_flag, vime_strict_flag = read_committed(
        read_route, lambda _tx: read_route()
    )
    case = (
        operator_ablation_case("logp", env_case)
        if integration is None
        else integration.plan.cases["logp"]
    )
    if case.training is Implementation.PRODUCTION:
        raise RuntimeError(
            "the RL-Kernel linear_logp provider must not be configured for a "
            "production Megatron logp route; omit --linear-logp-provider to use native logp"
        )
    options: dict[str, Any] = {}
    if strict is not None:
        options["strict"] = strict
    if execution_role is not None:
        options["execution_role"] = execution_role
    if local_logits_temperature is not _REQUEST_TEMPERATURE:
        options["local_logits_temperature"] = local_logits_temperature

    def native_unavailable(_request: Any) -> LinearLogpResult:
        raise RuntimeError(
            "the structural provider was invoked for a production Megatron logp route"
        )

    with (
        use_linear_logp_case(case),
        _use_committed_strict_env(configured_mode, strict_flag, vime_strict_flag),
    ):
        if integration is None:
            return _provider_impl(request, **options)
        return integration.execute("logp", native_unavailable, request, **options)


__all__ = [
    "LinearLogpResult",
    "LinearLogpProviderUnavailable",
    "linear_logp_strict_enabled",
    "provider",
]
