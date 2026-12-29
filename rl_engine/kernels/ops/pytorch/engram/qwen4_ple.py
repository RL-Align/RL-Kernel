# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-11 semantic reference accepting precomputed, globally offset n-gram IDs.

This eager reference is not a strict CUDA numerical profile. Linear/reduction
dispatch is PyTorch-owned; see docs/operators/qwen4_ple.md for pinned sources,
rounding boundaries, and the remaining integration work.
"""

from dataclasses import dataclass
from math import sqrt

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class PLECheckpointTable:
    """Frozen checkpoint row shards, ordered by numeric shard ID.

    Global IDs use ``rows_per_shard`` as their stride, NOT physical tensor
    height. ``logical_rows`` excludes global vocabulary padding; each shard
    may additionally have trailing physical padding. This eager adapter does
    not implement distributed ownership or asynchronous prefetch.
    """

    shards: tuple[Tensor, ...]
    rows_per_shard: int
    logical_rows: int

    def __post_init__(self) -> None:
        if not self.shards:
            raise ValueError("at least one checkpoint shard is required")
        if type(self.rows_per_shard) is not int or self.rows_per_shard <= 0:
            raise ValueError("rows_per_shard must be a positive integer")
        if type(self.logical_rows) is not int or not (
            0 < self.logical_rows <= len(self.shards) * self.rows_per_shard
        ):
            raise ValueError("logical_rows must fit within checkpoint shard capacity")
        first = self.shards[0]
        if first.ndim != 2 or first.shape[1] == 0:
            raise ValueError("checkpoint shards must be [physical_rows, head_dim>0]")
        for shard in self.shards:
            if (
                shard.ndim != 2
                or shard.shape[0] < self.rows_per_shard
                or shard.shape[1] != first.shape[1]
                or shard.dtype != first.dtype
            ):
                raise ValueError("shards must cover their row span and share head width and dtype")

    def lookup(self, indices: Tensor, *, device: torch.device) -> Tensor:
        """Copy only requested rows, preserving original token/head order and bits."""
        _validate_indices(indices, self.logical_rows)
        # CPU routing is deliberate for this reference; not a CUDA graph-safe hot path.
        flat = indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        owners = torch.div(flat, self.rows_per_shard, rounding_mode="floor")
        local = flat.remainder(self.rows_per_shard)
        first = self.shards[0]
        out = torch.empty((flat.numel(), first.shape[1]), dtype=first.dtype, device=device)
        for shard_id, shard in enumerate(self.shards):
            positions = (owners == shard_id).nonzero().flatten()
            if positions.numel():
                rows = shard.detach().index_select(0, local[positions].to(shard.device))
                out.index_copy_(0, positions.to(device), rows.to(device))
        return out.reshape(indices.shape[0], indices.shape[1] * first.shape[1])


@dataclass(frozen=True)
class PLEWeights:
    """Only the table is frozen; projections/norms/convolution remain differentiable."""

    table: Tensor | PLECheckpointTable  # contiguous logical table or padded checkpoint shards
    key: Tensor  # [streams * hidden, ngram_heads * embedding_head_dim]
    value: Tensor  # [hidden, ngram_heads * embedding_head_dim]
    norm_key: Tensor  # [streams, hidden], zero-centred (effective weight 1 + w)
    norm_query: Tensor
    norm_conv: Tensor
    conv: Tensor  # [streams, hidden, taps], oldest tap first


def _validate_indices(indices: Tensor, logical_rows: int) -> None:
    if indices.ndim != 2 or indices.shape[1] == 0:
        raise ValueError("expected indices [tokens, heads>0]")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be int32 or int64")
    if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= logical_rows):
        raise ValueError("indices must be globally offset valid table rows")


def lookup_rows(
    table: Tensor | PLECheckpointTable, indices: Tensor, *, device: torch.device
) -> Tensor:
    """Gather frozen rows in supplied head order; do not hash or add offsets.

    Negative IDs (including mask sentinels) are rejected rather than wrapped.
    CPU-resident tables are supported; only selected rows move to ``device``.
    """
    if isinstance(table, PLECheckpointTable):
        return table.lookup(indices, device=device)
    if table.ndim != 2 or table.shape[1] == 0:
        raise ValueError("expected table [rows, dim>0]")
    _validate_indices(indices, table.shape[0])
    return table.detach()[indices.to(device=table.device, dtype=torch.long)].flatten(1).to(device)


def _norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    # FP64 is a diagnostic mode for numerical gradient checks, not a model profile.
    wide = x if x.dtype == torch.float64 else x.float()
    w = weight.to(wide.dtype)
    return (wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps) * (1 + w)).to(x.dtype)


def validate_gate_inputs(
    key: Tensor,
    value: Tensor,
    hidden: Tensor,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    eps: float,
) -> None:
    """Shared shape/dtype contract for the semantic and CUDA gate entry points."""
    if hidden.ndim != 3 or min(hidden.shape[1:]) < 1:
        raise ValueError("hidden must be [tokens, streams>0, hidden>0]")
    if not isinstance(eps, (float, int)) or not 0 < eps < float("inf"):
        raise ValueError("eps must be positive and finite")
    if hidden.dtype not in (torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("gate supports BF16 and FP32/FP64 diagnostics")
    shapes = (hidden.shape, (hidden.shape[0], hidden.shape[2]), *([hidden.shape[1:]] * 3))
    for tensor, shape in zip((key, value, norm_key, norm_query, norm_conv), shapes, strict=True):
        if tensor.shape != shape or tensor.dtype != hidden.dtype or tensor.device != hidden.device:
            raise ValueError("gate tensor shape, dtype or device mismatch")


def ple_gate_reference(
    key: Tensor,
    value: Tensor,
    hidden: Tensor,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Return gated values and normalized convolution inputs, both [T,C,H].

    Projections, masking and outer residual additions belong to the caller.
    Native autograd defines the reference backward, including materialized
    activation-dtype intermediates. This is not a strict GPU reduction contract.
    """
    validate_gate_inputs(key, value, hidden, norm_key, norm_query, norm_conv, eps)
    k = _norm(key, norm_key, eps)
    q = _norm(hidden, norm_query, eps)
    dot = (k * q).sum(-1, keepdim=True) / sqrt(hidden.shape[-1])
    gate = dot.abs().clamp_min(1e-6).sqrt() * dot.sign()
    gated = torch.sigmoid(gate) * value.unsqueeze(1)
    return gated, _norm(gated, norm_conv, eps)


def dilated_conv(
    x: Tensor,
    weight: Tensor,
    lengths: tuple[int, ...],
    *,
    dilation: int = 3,
    state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Packed [T, streams, hidden] causal depthwise conv + SiLU.

    History is [requests, (taps-1)*dilation, streams, hidden], oldest first.
    It contains normed gated values, not outputs. Each segment is independent;
    returned history is differentiable and never aliases/mutates input state.
    """
    if x.ndim != 3 or weight.ndim != 3 or weight.shape[:2] != x.shape[1:]:
        raise ValueError("expected x [T,C,H], weight [C,H,K]")
    if type(dilation) is not int or dilation < 1 or weight.shape[-1] < 1:
        raise ValueError("dilation and tap count must be positive")
    if not lengths or any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("lengths must contain nonnegative integers for at least one request")
    if sum(lengths) != x.shape[0]:
        raise ValueError("lengths must partition all input tokens")
    if weight.dtype != x.dtype or weight.device != x.device:
        raise ValueError("convolution weight must match input dtype/device")
    reach = (weight.shape[-1] - 1) * dilation
    shape = (len(lengths), reach, *x.shape[1:])
    if state is None:
        state = x.new_zeros(shape)
    if state.shape != shape or state.dtype != x.dtype or state.device != x.device:
        raise ValueError("state must match request count, history length, dtype and device")
    outputs, histories = [], []
    start = 0
    wide_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    for request, count in enumerate(lengths):
        history = torch.cat((state[request], x[start : start + count]), dim=0)
        # Share one cast across overlapping tap views so autograd combines
        # their contributions in FP32 before rounding back to BF16.
        wide_history = history.to(wide_dtype)
        # Fix temporal tap order for the reference. No fused multiply-add promise.
        acc = torch.zeros_like(x[start : start + count], dtype=wide_dtype)
        for tap in range(weight.shape[-1]):
            values = wide_history[tap * dilation : tap * dilation + count]
            acc = acc + values * weight[..., tap].to(wide_dtype)
        outputs.append(F.silu(acc.to(x.dtype)))
        histories.append(history[-reach:] if reach else history[:0])
        start += count
    return torch.cat(outputs, dim=0), torch.stack(histories)


def ple_forward(
    hidden: Tensor,
    indices: Tensor,
    weights: PLEWeights,
    lengths: tuple[int, ...],
    *,
    dilation: int = 3,
    eps: float = 1e-6,
    state: Tensor | None = None,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return residual-inclusive output and history from precomputed n-gram IDs.

    hidden: [T,C,H]; indices: [T,N]; optional bool mask: [T]. Masked rows
    contribute zero new gated/conv input but still advance convolution history,
    matching the upstream pre-convolution mask placement. Use lengths to reset
    history between packed requests. No token/hash-generation semantics live here.
    """
    if hidden.ndim != 3 or min(hidden.shape[1:]) < 1 or eps <= 0:
        raise ValueError("expected hidden [T,C>0,H>0] and positive eps")
    if hidden.dtype not in (torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("reference supports BF16 or FP32/FP64 diagnostics")
    if indices.ndim != 2 or indices.shape[0] != hidden.shape[0]:
        raise ValueError("indices and hidden must have the same token count")
    _, streams, h = hidden.shape
    embed = lookup_rows(weights.table, indices, device=hidden.device).to(hidden.dtype)
    shapes = {
        "key": (streams * h, embed.shape[-1]),
        "value": (h, embed.shape[-1]),
        "norm_key": (streams, h),
        "norm_query": (streams, h),
        "norm_conv": (streams, h),
    }
    for name, shape in shapes.items():
        tensor = getattr(weights, name)
        if tensor.shape != shape or tensor.device != hidden.device or tensor.dtype != hidden.dtype:
            raise ValueError(f"{name} must have shape {shape} and match hidden dtype/device")
    if mask is not None and (
        mask.shape != hidden.shape[:1] or mask.dtype != torch.bool or mask.device != hidden.device
    ):
        raise ValueError("mask must be bool [T] on the hidden device")
    key = F.linear(embed, weights.key).unflatten(-1, (streams, h))
    value = F.linear(embed, weights.value)
    gated, conv_input = ple_gate_reference(
        key, value, hidden, weights.norm_key, weights.norm_query, weights.norm_conv, eps=eps
    )
    if mask is not None:
        gated = gated * mask[:, None, None]
        conv_input = conv_input * mask[:, None, None]
    conv, new_state = dilated_conv(
        conv_input, weights.conv, lengths, dilation=dilation, state=state
    )
    # VeOmni adds this branch at the caller; vLLM fuses the same two additions.
    return hidden + (gated + conv), new_state
