# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import math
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
        for pair in token_shard_bounds:
            if isinstance(pair, (str, bytes)):
                raise ValueError("token_shard_bounds entries must be (start, end) integer pairs")
            items = tuple(pair)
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
    if len(bounds) != world_size:
        raise ValueError(
            f"token_shard_bounds must have length sp_world_size={world_size}; got {len(bounds)}"
        )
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


def _resolve_sp_shard_lengths(
    local_len: int,
    world_size: int,
    sp_rank: int,
    token_shard_bounds: Sequence[tuple[int, int]] | None,
    *,
    sp_group: Any = None,
    non_seq_shape: tuple[int, ...] = (),
) -> tuple[int, ...]:
    if world_size <= 1:
        if token_shard_bounds is None:
            return (local_len,)
        bounds = _parse_token_shard_bounds(token_shard_bounds, 1)
        declared_len = bounds[0][1] - bounds[0][0]
        if declared_len != local_len:
            raise ValueError(
                f"local sequence length {local_len} does not match "
                f"token_shard_bounds[0] length {declared_len}"
            )
        return (local_len,)

    import torch.distributed as dist

    local_err: str | None = None
    parsed_bounds: tuple[tuple[int, int], ...] | None = None
    if token_shard_bounds is not None:
        try:
            parsed_bounds = _parse_token_shard_bounds(token_shard_bounds, world_size)
        except ValueError as exc:
            local_err = str(exc)

    meta: list[Any] = [None] * world_size
    dist.all_gather_object(
        meta,
        (int(local_len), tuple(non_seq_shape), parsed_bounds, local_err),
        group=sp_group,
    )

    for rank, (_, _, _, err) in enumerate(meta):
        if err is not None:
            raise ValueError(f"SP shard validation failed on rank {rank}: {err}")

    ref_non_seq = meta[0][1]
    for rank, (_, rank_non_seq, _, _) in enumerate(meta):
        if rank_non_seq != ref_non_seq:
            raise ValueError(
                f"SP ranks disagree on non-sequence tensor shape: rank 0 has {ref_non_seq} "
                f"but rank {rank} has {rank_non_seq}"
            )

    ref_bounds = meta[0][2]
    for rank, (_, _, rank_bounds, _) in enumerate(meta):
        if rank_bounds != ref_bounds:
            raise ValueError(
                f"SP ranks disagree on token_shard_bounds: rank 0 has {ref_bounds} "
                f"but rank {rank} has {rank_bounds}"
            )

    actual_lengths = tuple(int(entry[0]) for entry in meta)
    if ref_bounds is None:
        return actual_lengths

    declared_lengths = tuple(end - start for start, end in ref_bounds)
    for rank, (actual, declared) in enumerate(zip(actual_lengths, declared_lengths, strict=True)):
        if actual != declared:
            raise ValueError(
                f"rank {rank} local sequence length {actual} does not match "
                f"token_shard_bounds[{rank}] length {declared}"
            )
    return declared_lengths


def _gather_sp_tensor(
    local_tensor: torch.Tensor,
    *,
    sp_group: Any,
    token_shard_bounds: Sequence[tuple[int, int]] | None,
    seq_dim: int,
    keep_grad: bool,
    shard_lengths: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Gather shards along ``seq_dim`` in rank order while keeping local gradients live.

    Because peer shards are gathered as detached constants and only this rank's
    local shard stays connected to autograd, backward produces exact per-token
    gradients ``dL / d(local_tensor)`` on each SP rank without double-counting.
    Consequently, parameter gradients shared across ``sp_group`` must be
    SUM-reduced (not averaged), or the caller must scale the loss by
    ``sp_world_size`` before ``backward()`` if an optimizer/engine averages
    gradients across SP ranks.
    """

    if sp_group is None:
        lengths = (
            shard_lengths
            if shard_lengths is not None
            else _resolve_sp_shard_lengths(local_tensor.size(seq_dim), 1, 0, token_shard_bounds)
        )
        return local_tensor, lengths
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "sp_group was provided for a sequence-parallel reduction, "
            "but torch.distributed is not available or not initialized"
        )
    world_size = dist.get_world_size(group=sp_group)
    if world_size <= 1:
        lengths = (
            shard_lengths
            if shard_lengths is not None
            else _resolve_sp_shard_lengths(local_tensor.size(seq_dim), 1, 0, token_shard_bounds)
        )
        return local_tensor, lengths

    sp_rank = dist.get_rank(group=sp_group)
    local_len = local_tensor.size(seq_dim)
    non_seq_shape = tuple(size for idx, size in enumerate(local_tensor.shape) if idx != seq_dim)
    lengths = (
        shard_lengths
        if shard_lengths is not None
        else _resolve_sp_shard_lengths(
            local_len,
            world_size,
            sp_rank,
            token_shard_bounds,
            sp_group=sp_group,
            non_seq_shape=non_seq_shape,
        )
    )
    max_local = max(lengths)
    if max_local == 0:
        return local_tensor, lengths

    pad_shape = list(local_tensor.shape)
    pad_shape[seq_dim] = max_local
    padded = local_tensor.new_zeros(pad_shape)
    dest = padded.narrow(seq_dim, 0, local_len)
    dest.copy_(local_tensor.detach() if keep_grad else local_tensor)

    gathered = [torch.empty_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded.contiguous(), group=sp_group)
    pieces = [
        local_tensor if rank == sp_rank else gathered[rank].narrow(seq_dim, 0, length)
        for rank, length in enumerate(lengths)
    ]
    return torch.cat(pieces, dim=seq_dim), lengths


def _masked_fp32_values(
    values: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    values_fp32 = values.float()
    if mask is None:
        return values_fp32, None
    bool_mask = _bool_mask(mask, device=values.device)
    try:
        bool_mask = bool_mask.expand_as(values_fp32)
    except RuntimeError as exc:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} is not broadcastable to "
            f"values shape {tuple(values.shape)}"
        ) from exc
    return values_fp32.masked_fill(~bool_mask, 0.0), bool_mask.to(dtype=torch.long)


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

    dim = _normalize_seq_dim(values.ndim, seq_dim)
    masked, _ = _masked_fp32_values(values, mask)
    assembled, _ = _gather_sp_tensor(
        masked,
        sp_group=sp_group,
        token_shard_bounds=token_shard_bounds,
        seq_dim=dim,
        keep_grad=True,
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

    dim = _normalize_seq_dim(values.ndim, seq_dim)
    masked, counts = _masked_fp32_values(values, mask)
    assembled, lengths = _gather_sp_tensor(
        masked,
        sp_group=sp_group,
        token_shard_bounds=token_shard_bounds,
        seq_dim=dim,
        keep_grad=True,
    )
    if counts is None:
        non_seq_elems = math.prod(size for idx, size in enumerate(values.shape) if idx != dim)
        total_elems = non_seq_elems * sum(lengths)
        denom = torch.tensor(total_elems, device=assembled.device, dtype=assembled.dtype)
    else:
        gathered_counts, _ = _gather_sp_tensor(
            counts,
            sp_group=sp_group,
            token_shard_bounds=token_shard_bounds,
            seq_dim=dim,
            keep_grad=False,
            shard_lengths=lengths,
        )
        denom = gathered_counts.sum().to(dtype=assembled.dtype)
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
