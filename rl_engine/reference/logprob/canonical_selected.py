# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Chunked selected-token log probabilities for a replicated stream of TP tokens."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from rl_engine.distributed.algorithms.canonical_tp import CanonicalTP

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate(
    values: torch.Tensor,
    weight: torch.Tensor | None,
    targets: torch.Tensor,
    active_mask: torch.Tensor | None,
    tp: CanonicalTP,
    chunk_size: int,
) -> torch.Tensor:
    """Validate packed rows and return the mask shared by forward and backward."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    if values.ndim != 2 or values.size(1) == 0 or values.dtype not in _DTYPES:
        raise ValueError(
            f"expected floating-point packed rows, got {values.shape=}, {values.dtype=}"
        )
    if weight is None:
        if values.size(1) != tp.local.width:
            raise ValueError(f"expected {tp.local.width} local logits per row, got {values.shape}")
    elif (
        weight.shape != (tp.local.width, values.size(1))
        or weight.device != values.device
        or weight.dtype != values.dtype
    ):
        raise ValueError(
            f"expected weight [{tp.local.width}, {values.size(1)}] on {values.device} "
            f"in {values.dtype}, got {weight.shape}, {weight.device}, {weight.dtype}"
        )
    if (
        targets.shape != (values.size(0),)
        or targets.device != values.device
        or targets.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            f"expected integer targets [{values.size(0)}] on {values.device}, "
            f"got {targets.shape}, {targets.dtype}, {targets.device}"
        )
    if active_mask is None:
        active_mask = torch.ones_like(targets, dtype=torch.bool)
    if (
        active_mask.shape != targets.shape
        or active_mask.device != values.device
        or active_mask.dtype != torch.bool
    ):
        raise ValueError(
            f"expected bool active_mask {targets.shape} on {values.device}, "
            f"got {active_mask.shape}, {active_mask.dtype}, {active_mask.device}"
        )
    valid = ((targets >= 0) & (targets < tp.real_size)) | ~active_mask
    torch._assert_async(valid.all(), f"active targets must be in [0, {tp.real_size})")
    return active_mask


def _tiles(tp: CanonicalTP) -> Iterator[slice]:
    """Local spans of each physical tile, clipped before any padded weight rows."""
    valid = tp.valid_width
    for start in range(0, tp.local.width, tp.tile_size):
        yield slice(start, max(start, min(start + tp.tile_size, valid)))


def _logits(
    rows: torch.Tensor,
    weight: torch.Tensor | None,
    active: torch.Tensor,
    tp: CanonicalTP,
) -> torch.Tensor:
    """Project a token chunk one logical tile at a time. Ignore storage-only rows."""
    clean = torch.where(active[:, None], rows.float(), 0.0)
    if weight is None:
        return clean
    logits = clean.new_zeros((rows.size(0), tp.local.width))
    for tile in _tiles(tp):
        if tile.start < tile.stop:
            logits[:, tile] = clean @ weight[tile].float().t()
    return logits


def _target_logits(logits: torch.Tensor, ids: torch.Tensor, tp: CanonicalTP) -> torch.Tensor:
    """Select from the unique owner by copying a value, preserving its exact bits."""
    local_ids = (ids - tp.local.start).clamp(0, tp.local.width - 1)
    candidate = logits.gather(1, local_ids[:, None]).squeeze(1)
    if len(tp.shards) == 1:
        return candidate
    owned_here = (ids >= tp.local.start) & (ids < tp.local.end)
    candidate = torch.where(owned_here, candidate, 0.0)
    gathered = [torch.empty_like(candidate) for _ in tp.shards]
    dist.all_gather(gathered, candidate.contiguous(), group=tp.group)
    selected = torch.zeros_like(candidate)
    for shard, value in zip(tp.shards, gathered, strict=True):
        owned = (ids >= shard.start) & (ids < shard.end)
        selected = torch.where(owned, value, selected)
    return selected


class _SelectedLogp(torch.autograd.Function):
    """Save per-token normalization statistics and recompute local logits in backward."""

    @staticmethod
    def forward(
        ctx,
        values: torch.Tensor,
        weight: torch.Tensor | None,
        targets: torch.Tensor,
        active_mask: torch.Tensor,
        tp: CanonicalTP,
        chunk_size: int,
    ) -> torch.Tensor:
        safe_ids = torch.where(active_mask, targets.long(), 0)
        result = values.new_empty(targets.shape, dtype=torch.float32)
        maximum = torch.empty_like(result)
        sum_exp = torch.empty_like(result)
        with torch.autocast(device_type=values.device.type, enabled=False):
            for first in range(0, values.size(0), chunk_size):
                rows = slice(first, first + chunk_size)
                logits = _logits(values[rows], weight, active_mask[rows], tp)
                stats = tp.vocab_stats(logits)
                maximum[rows] = stats.maximum
                sum_exp[rows] = stats.sum_exp
                selected = _target_logits(logits, safe_ids[rows], tp)
                # Subtract the maximum first so a large common shift cannot
                # round away the small log denominator.
                logp = (selected - stats.maximum) - stats.sum_exp.log()
                result[rows] = torch.where(active_mask[rows], logp, 0.0)
        ctx.save_for_backward(values, weight, safe_ids, active_mask, maximum, sum_exp)
        ctx.tp = tp
        ctx.chunk_size = chunk_size
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        values, weight, ids, active, maximum, sum_exp = ctx.saved_tensors
        tp = ctx.tp
        grad_values = torch.zeros_like(values) if ctx.needs_input_grad[0] else None
        grad_weight = (
            torch.zeros_like(weight, dtype=torch.float32)
            if weight is not None and ctx.needs_input_grad[1]
            else None
        )
        with torch.autocast(device_type=values.device.type, enabled=False):
            for first in range(0, values.size(0), ctx.chunk_size):
                rows = slice(first, first + ctx.chunk_size)
                mask = active[rows]
                upstream = torch.where(mask, grad_output[rows], 0.0)
                hidden = None
                if weight is not None:
                    hidden = torch.where(mask[:, None], values[rows].float(), 0.0)
                contributions = []
                for tile in _tiles(tp):
                    if tile.start >= tile.stop:
                        if hidden is not None and grad_values is not None:
                            contributions.append(torch.zeros_like(hidden))
                        continue
                    if hidden is None:
                        logits = torch.where(mask[:, None], values[rows, tile].float(), 0.0)
                    else:
                        logits = hidden @ weight[tile].float().t()
                    probability = (logits - maximum[rows, None]).exp() / sum_exp[rows, None]
                    columns = torch.arange(
                        tp.local.start + tile.start,
                        tp.local.start + tile.stop,
                        device=values.device,
                    )
                    selected = ids[rows, None] == columns
                    dz = (selected.float() - probability) * upstream[:, None]
                    if hidden is None:
                        # The direct-logit path has a single differentiable input.
                        assert grad_values is not None
                        grad_values[rows, tile] = dz.to(values.dtype)
                        continue
                    if grad_weight is not None:
                        grad_weight[tile].add_(dz.t() @ hidden)
                    if grad_values is not None:
                        contributions.append(dz @ weight[tile].float())

                if grad_values is not None and contributions:
                    # One product per global tile. Summing by rank first would
                    # make the hidden gradient depend on the physical TP split.
                    partials = torch.stack(contributions, dim=-1)
                    grad_values[rows] = tp.sum_tiles(partials).to(values.dtype)

        if grad_weight is not None:
            grad_weight = grad_weight.to(weight.dtype)
        return grad_values, grad_weight, None, None, None, None


def selected_logp(
    local_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    tp: CanonicalTP,
    active_mask: torch.Tensor | None = None,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Score packed [tokens, local_vocab] logits against replicated global token IDs.

    Returns one replicated FP32 log probability per row. Masked rows may carry
    arbitrary IDs and return zero with zero gradients. Active logits must be
    finite over the real vocabulary. Every TP rank supplies the same mask and IDs.
    """
    mask = _validate(local_logits, None, targets, active_mask, tp, chunk_size)
    return _SelectedLogp.apply(local_logits, None, targets, mask, tp, chunk_size)


def linear_selected_logp(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    tp: CanonicalTP,
    active_mask: torch.Tensor | None = None,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Project replicated [tokens, hidden] rows with local [vocab, hidden] weights.

    The projection and selection share a single autograd boundary. Forward
    materializes at most chunk_size rows of local logits. Backward recomputes
    one tile at a time. Every rank supplies the same upstream gradient and
    participates in the hidden-gradient merge when hidden requires gradients.
    """
    mask = _validate(hidden, weight, targets, active_mask, tp, chunk_size)
    return _SelectedLogp.apply(hidden, weight, targets, mask, tp, chunk_size)
