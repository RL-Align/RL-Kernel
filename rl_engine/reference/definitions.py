# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import torch


def _bool_mask(mask: torch.Tensor, *, device: torch.device) -> torch.Tensor:
    return mask.to(device=device, dtype=torch.bool)


def selected_logprobs_reference(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference selected-token logprobs for RL kernel validation."""

    if temperature <= 0.0:
        raise ValueError("temperature must be greater than zero")
    if logits.shape[:-1] != token_ids.shape:
        raise ValueError(
            f"logits leading shape {tuple(logits.shape[:-1])} must match "
            f"token_ids shape {tuple(token_ids.shape)}"
        )
    if mask is not None and mask.shape != token_ids.shape:
        raise ValueError(f"mask shape {tuple(mask.shape)} must match token_ids shape")

    gather_token_ids = token_ids.long()
    active_mask = None
    if mask is not None:
        active_mask = _bool_mask(mask, device=token_ids.device)
        gather_token_ids = gather_token_ids.masked_fill(~active_mask, 0)

    scaled_logits = logits.float() / float(temperature)
    log_probs = torch.log_softmax(scaled_logits, dim=-1)
    selected = torch.gather(log_probs, dim=-1, index=gather_token_ids.unsqueeze(-1)).squeeze(-1)

    if active_mask is not None:
        selected = selected.masked_fill(~active_mask.to(device=selected.device), 0.0)

    return selected.to(dtype=output_dtype)


def masked_sum(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Sum values while ignoring masked-out entries."""

    values_fp32 = values.float()
    if mask is None:
        return values_fp32.sum()
    return values_fp32.masked_fill(~_bool_mask(mask, device=values.device), 0.0).sum()


def active_token_count(
    mask: torch.Tensor | None, values: torch.Tensor | None = None
) -> torch.Tensor:
    """Return the number of active tokens as an fp32 scalar tensor."""

    if mask is None:
        if values is None:
            raise ValueError("values must be provided when mask is None")
        return torch.tensor(values.numel(), device=values.device, dtype=torch.float32)
    return _bool_mask(mask, device=mask.device).sum().to(dtype=torch.float32)


def masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean values while ignoring masked-out entries."""

    denom = active_token_count(mask, values).clamp_min(eps)
    return masked_sum(values, mask) / denom


def _normalize_seq_dim(ndim: int, seq_dim: int) -> int:
    dim = seq_dim + ndim if seq_dim < 0 else seq_dim
    if dim < 0 or dim >= ndim:
        raise ValueError(f"seq_dim={seq_dim} is out of bounds for {ndim}-D tensor")
    return dim


def _parse_token_shard_bounds(
    token_shard_bounds: Sequence[tuple[int, int]],
    world_size: int,
) -> tuple[tuple[int, int], ...]:
    bounds_list: list[tuple[int, int]] = []
    try:
        outer = list(itertools.islice(token_shard_bounds, world_size + 1))
        if len(outer) != world_size:
            count_desc = f"more than {world_size}" if len(outer) > world_size else str(len(outer))
            raise ValueError(
                f"token_shard_bounds must have length sp_world_size={world_size}; got {count_desc}"
            )
        for pair in outer:
            if isinstance(pair, (str, bytes)):
                raise ValueError("token_shard_bounds entries must be (start, end) integer pairs")
            items = tuple(itertools.islice(pair, 3))
            if len(items) != 2:
                raise ValueError(
                    f"token_shard_bounds entries must each contain exactly 2 endpoints; "
                    f"got {pair!r}"
                )
            start, end = items
            if (
                isinstance(start, bool)
                or not isinstance(start, int)
                or isinstance(end, bool)
                or not isinstance(end, int)
            ):
                raise ValueError(f"token_shard_bounds endpoints must be integers; got {pair!r}")
            bounds_list.append((start, end))
    except TypeError as exc:
        raise ValueError(
            "token_shard_bounds must be an iterable of (start, end) integer pairs"
        ) from exc

    bounds = tuple(bounds_list)
    expected_start = 0
    for rank, (start, end) in enumerate(bounds):
        if end <= start:
            raise ValueError(f"token_shard_bounds[{rank}] must satisfy end > start")
        if start != expected_start:
            raise ValueError(
                f"token_shard_bounds must be contiguous from 0; rank {rank} starts at {start}, "
                f"expected {expected_start}"
            )
        expected_start = end
    return bounds


def _require_sp_group_world_size(sp_group: Any) -> int:
    if sp_group is None:
        return 0
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "sp_group was provided for a sequence-parallel reduction, "
            "but torch.distributed is not available or not initialized"
        )
    world_size = int(dist.get_world_size(group=sp_group))
    if world_size < 1:
        raise ValueError(
            f"caller is not a member of sp_group (get_world_size returned {world_size})"
        )
    return world_size


def _fp32_bits(values: torch.Tensor) -> tuple[int, ...]:
    return tuple(values.detach().float().reshape(-1).cpu().contiguous().view(torch.int32).tolist())


def _sp_reward_signature(
    rewards: torch.Tensor,
    group_boundaries: Sequence[int] | torch.Tensor | None,
    samples_per_prompt: int | None,
    eps: float,
) -> tuple:
    if samples_per_prompt is not None:
        bounds = tuple(range(0, rewards.numel() + 1, samples_per_prompt))
    else:
        bounds = tuple(torch.as_tensor(group_boundaries, dtype=torch.long).cpu().tolist())
    return ("rewards/grouping", tuple(rewards.shape), _fp32_bits(rewards), bounds, float(eps))


def _sp_loss_signature(sample_advantages: torch.Tensor, clip_eps: float, beta: float) -> tuple:
    return (
        "sample_advantages/clip_eps/beta",
        tuple(sample_advantages.shape),
        _fp32_bits(sample_advantages),
        float(clip_eps),
        float(beta),
    )


def _propagate_sp_error(
    sp_group: Any, local_error: Exception | None, signature: tuple | None
) -> None:
    world_size = _require_sp_group_world_size(sp_group)
    if world_size <= 1:
        if local_error is not None:
            raise local_error
        return

    import torch.distributed as dist

    err_msg = None if local_error is None else f"{type(local_error).__name__}: {local_error}"
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, (err_msg, signature), group=sp_group)
    if local_error is not None:
        raise local_error
    for rank, (other_err, _) in enumerate(gathered):
        if other_err is not None:
            raise RuntimeError(f"peer SP rank {rank} failed before SP reduction: {other_err}")
    assert signature is not None
    if any(other != signature for _, other in gathered):
        raise ValueError(f"SP ranks disagree on {signature[0]} before SP reduction")


def _masked_fp32_values(
    values: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, int]:
    values_fp32 = values.float().contiguous()
    if mask is None:
        return values_fp32, int(values_fp32.numel())
    bool_mask = _bool_mask(mask, device=values.device)
    try:
        bool_mask = bool_mask.expand_as(values_fp32)
    except RuntimeError as exc:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} is not broadcastable to "
            f"values shape {tuple(values.shape)}"
        ) from exc
    masked = values_fp32.masked_fill(~bool_mask, 0.0).contiguous()
    return masked, int(bool_mask.sum().item())


def _sp_prepare_and_gather(
    values: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    sp_group: Any,
    token_shard_bounds: Sequence[tuple[int, int]] | None,
    seq_dim: int,
) -> tuple[torch.Tensor, int]:
    """Validate and gather shards along ``seq_dim`` in rank order, preserving local gradients.

    Because peer shards are gathered as detached constants and only this rank's
    local shard stays connected to autograd, backward produces exact per-token
    gradients ``dL / d(local_tensor)`` on each SP rank without double-counting.
    Consequently, parameter gradients shared across ``sp_group`` must be
    SUM-reduced (not averaged), or the caller must scale the loss by
    ``sp_world_size`` before ``backward()`` if an optimizer/engine averages
    gradients across SP ranks.
    """

    import torch.distributed as dist

    world_size = _require_sp_group_world_size(sp_group)

    dim = 0
    local_len = 0
    non_seq_shape: tuple[int, ...] = ()
    local_active_count = 0
    parsed_bounds: tuple[tuple[int, int], ...] | None = None
    masked: torch.Tensor | None = None
    local_err: Exception | None = None

    try:
        if sp_group is None and token_shard_bounds is not None:
            raise ValueError("token_shard_bounds requires a non-None sp_group")
        if world_size > 1 and dist.get_backend(sp_group) == "nccl" and not values.is_cuda:
            raise ValueError(f"NCCL SP reduction requires CUDA values, got {values.device}")
        dim = _normalize_seq_dim(values.ndim, seq_dim)
        masked, local_active_count = _masked_fp32_values(values, mask)
        local_len = masked.size(dim)
        non_seq_shape = tuple(size for idx, size in enumerate(masked.shape) if idx != dim)
        if token_shard_bounds is not None:
            parsed_bounds = _parse_token_shard_bounds(token_shard_bounds, world_size)
    except Exception as exc:
        local_err = exc

    if world_size <= 1:
        if local_err is not None:
            raise local_err
        assert masked is not None
        if parsed_bounds is not None:
            declared_len = parsed_bounds[0][1] - parsed_bounds[0][0]
            if declared_len != local_len:
                raise ValueError(
                    f"local sequence length {local_len} does not match "
                    f"token_shard_bounds[0] length {declared_len}"
                )
        return masked, local_active_count

    sp_rank = dist.get_rank(group=sp_group)
    meta: list[Any] = [None] * world_size
    dist.all_gather_object(
        meta,
        (
            int(local_len),
            int(dim),
            non_seq_shape,
            int(local_active_count),
            parsed_bounds,
            None if local_err is None else (type(local_err).__name__, str(local_err)),
        ),
        group=sp_group,
    )

    for rank, (_, _, _, _, _, err_info) in enumerate(meta):
        if err_info is not None:
            if local_err is not None:
                raise local_err
            err_type, err_text = err_info
            if err_type == "ValueError":
                raise ValueError(f"SP shard validation failed on rank {rank}: {err_text}")
            raise RuntimeError(
                f"SP shard preparation failed on rank {rank}: {err_type}: {err_text}"
            )

    ref_dim = meta[0][1]
    for rank, (_, rank_dim, _, _, _, _) in enumerate(meta):
        if rank_dim != ref_dim:
            raise ValueError(
                f"SP ranks disagree on normalized seq_dim: rank 0 has {ref_dim} "
                f"but rank {rank} has {rank_dim}"
            )

    ref_non_seq = meta[0][2]
    for rank, (_, _, rank_non_seq, _, _, _) in enumerate(meta):
        if rank_non_seq != ref_non_seq:
            raise ValueError(
                f"SP ranks disagree on non-sequence tensor shape: rank 0 has {ref_non_seq} "
                f"but rank {rank} has {rank_non_seq}"
            )

    ref_bounds = meta[0][4]
    for rank, (_, _, _, _, rank_bounds, _) in enumerate(meta):
        if rank_bounds != ref_bounds:
            raise ValueError(
                f"SP ranks disagree on token_shard_bounds: rank 0 has {ref_bounds} "
                f"but rank {rank} has {rank_bounds}"
            )

    actual_lengths = tuple(int(entry[0]) for entry in meta)
    if ref_bounds is not None:
        declared_lengths = tuple(end - start for start, end in ref_bounds)
        for rank, (actual, declared) in enumerate(
            zip(actual_lengths, declared_lengths, strict=True)
        ):
            if actual != declared:
                raise ValueError(
                    f"rank {rank} local sequence length {actual} does not match "
                    f"token_shard_bounds[{rank}] length {declared}"
                )
        lengths = declared_lengths
    else:
        lengths = actual_lengths

    total_active_count = sum(int(entry[3]) for entry in meta)
    assert masked is not None
    max_local = max(lengths)
    if max_local == 0:
        return masked, total_active_count

    pad_shape = list(masked.shape)
    pad_shape[dim] = max_local
    padded = masked.new_zeros(pad_shape)
    dest = padded.narrow(dim, 0, local_len)
    dest.copy_(masked.detach())

    gathered = [torch.empty_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded.contiguous(), group=sp_group)
    pieces = [
        masked if rank == sp_rank else gathered[rank].narrow(dim, 0, length)
        for rank, length in enumerate(lengths)
    ]
    return torch.cat(pieces, dim=dim).contiguous(), total_active_count


def sp_masked_sum(
    values: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    sp_group: Any = None,
    token_shard_bounds: Sequence[tuple[int, int]] | None = None,
    seq_dim: int = -1,
) -> torch.Tensor:
    """Sum values over sequence-parallel shards in fixed rank order, preserving gradients.

    The returned scalar is globally summed across all SP ranks while keeping only
    this rank's local shard connected to autograd. ``backward()`` therefore yields
    exact local gradients ``dL / d(values)`` on each shard; parameter gradients
    shared across ``sp_group`` must be SUM-reduced (or the loss scaled by
    ``sp_world_size`` before ``backward()`` if an engine averages across SP ranks).
    """

    assembled, _ = _sp_prepare_and_gather(
        values,
        mask,
        sp_group=sp_group,
        token_shard_bounds=token_shard_bounds,
        seq_dim=seq_dim,
    )
    return assembled.sum()


def sp_masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
    *,
    sp_group: Any = None,
    token_shard_bounds: Sequence[tuple[int, int]] | None = None,
    seq_dim: int = -1,
) -> torch.Tensor:
    """Mean values over sequence-parallel shards in fixed rank order, preserving gradients.

    The returned scalar is globally normalized over active tokens across all SP
    ranks while keeping only this rank's local shard connected to autograd.
    ``backward()`` therefore yields exact local gradients ``dL / d(values)`` on
    each shard; parameter gradients shared across ``sp_group`` must be
    SUM-reduced (or the loss scaled by ``sp_world_size`` before ``backward()`` if
    an engine averages across SP ranks).
    """

    assembled, total_active = _sp_prepare_and_gather(
        values,
        mask,
        sp_group=sp_group,
        token_shard_bounds=token_shard_bounds,
        seq_dim=seq_dim,
    )
    denom = torch.tensor(total_active, device=assembled.device, dtype=assembled.dtype)
    return assembled.sum() / denom.clamp_min(eps)


def compute_policy_ratio(
    current_logps: torch.Tensor,
    old_logps: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exp(current - old) with masked entries set to zero."""

    ratio = torch.exp(current_logps.float() - old_logps.float())
    if mask is not None:
        ratio = ratio.masked_fill(~_bool_mask(mask, device=ratio.device), 0.0)
    return ratio


def compute_reference_kl(
    current_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the common GRPO/PPO reference KL approximation."""

    diff = ref_logps.float() - current_logps.float()
    kl = torch.exp(diff) - diff - 1.0
    if mask is not None:
        kl = kl.masked_fill(~_bool_mask(mask, device=kl.device), 0.0)
    return kl


def summarize_kernel_drift(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Summarize candidate-vs-reference drift for benchmark/test output."""

    if candidate.shape != reference.shape:
        raise ValueError(
            f"candidate shape {tuple(candidate.shape)} must match reference shape "
            f"{tuple(reference.shape)}"
        )

    diff = (candidate.float() - reference.float()).abs()
    if mask is not None:
        active = _bool_mask(mask, device=diff.device)
        active_diff = diff[active]
        active_count = int(active.sum().item())
    else:
        active_diff = diff.reshape(-1)
        active_count = int(diff.numel())

    if active_count == 0:
        max_abs = 0.0
        mean_abs = 0.0
    else:
        max_abs = float(active_diff.max().item())
        mean_abs = float(active_diff.mean().item())

    return {
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "active_count": active_count,
    }
