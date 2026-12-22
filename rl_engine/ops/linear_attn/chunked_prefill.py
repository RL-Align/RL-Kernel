# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Packed GDN prefill with the same per-token arithmetic as the decode reference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.reference.linear_attn import GatedDeltaRuleRecurrentStepOp


@dataclass(frozen=True)
class GDNPrefillResult:
    """Local outputs and continuation state for the next prefill or decode call."""

    output: torch.Tensor
    """[rows, value_heads, value_dim] in QKV dtype. Padded rows are zero."""

    state: torch.Tensor
    """New [slots, value_heads, value_dim, key_dim] bank in the input state dtype."""


def _run_chunk(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    contract: GDNContract,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance one nonempty, unpadded slice using only its own state slot."""
    # The decode provider reserves slot zero. Translate the caller's selected
    # slot (including a real slot zero) to private slot one for this chunk.
    bank = torch.cat((torch.zeros_like(state), state))
    slot = torch.ones(1, device=mixed_qkv.device, dtype=torch.long)
    step = GatedDeltaRuleRecurrentStepOp()
    outputs = []
    for row in range(mixed_qkv.size(0)):
        token = slice(row, row + 1)
        output, bank = step(
            mixed_qkv[token],
            a[token],
            b[token],
            A_log,
            dt_bias,
            bank,
            slot,
            scale=contract.scale,
            num_k_heads=contract.num_k_heads,
            use_qk_l2norm=contract.use_qk_l2norm,
        )
        # Each step emits its output before rounding the stored state.
        outputs.append(output[:, 0])
    return torch.cat(outputs), bank[1:]


def chunked_gdn_prefill(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    contract: GDNContract,
    chunk_size: int = 64,
    valid_lengths: tuple[int, ...] | None = None,
    checkpoint_chunks: bool = False,
) -> GDNPrefillResult:
    """Process packed post-convolution QKV without crossing sequence boundaries.

    CPU cu_seqlens describes allocated rows, including optional right padding.
    Each valid length counts a sequence's real prefix. The default consumes
    every allocated row. Indices select distinct zero-based slots. Carry the
    returned bank into another invocation to continue without a boundary cast.
    During training checkpoint_chunks recomputes each slice in backward.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    boundaries = contract.validate(mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens)
    widths = tuple(end - start for start, end in zip(boundaries, boundaries[1:], strict=False))
    lengths = widths if valid_lengths is None else valid_lengths
    if len(lengths) != len(widths) or any(
        type(length) is not int or not 0 <= length <= width
        for length, width in zip(lengths, widths, strict=True)
    ):
        raise ValueError(f"valid_lengths={lengths!r} must fit allocated sequence widths {widths}")

    # Select once and write once. The decode step never clones unrelated slots.
    selected = state.index_select(0, indices.long())
    outputs: list[torch.Tensor] = []
    final_states: list[torch.Tensor] = []
    for seq, length in enumerate(lengths):
        current = selected[seq : seq + 1]
        start = boundaries[seq]
        end = start + length
        for first in range(start, end, chunk_size):
            rows = slice(first, min(first + chunk_size, end))
            args = (mixed_qkv[rows], a[rows], b[rows], A_log, dt_bias, current, contract)
            if checkpoint_chunks and torch.is_grad_enabled():
                output, current = checkpoint(_run_chunk, *args, use_reentrant=False)
            else:
                output, current = _run_chunk(*args)
            outputs.append(output)
        final_states.append(current)
        padding = widths[seq] - length
        if padding:
            outputs.append(mixed_qkv.new_zeros(padding, contract.num_v_heads, contract.value_dim))

    # Keep a differentiable zero-row slice when all rows are padding. Never
    # multiply padding by zero, since padding may contain NaNs.
    empty = mixed_qkv[:0].reshape(0, contract.num_v_heads, contract.value_dim)
    output = torch.cat([empty, *outputs])
    if not final_states:
        return GDNPrefillResult(output, state.clone())
    updated = state.index_copy(0, indices.long(), torch.cat(final_states))
    return GDNPrefillResult(output, updated)
