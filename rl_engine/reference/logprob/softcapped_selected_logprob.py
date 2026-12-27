# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch softcapped selected logprob with Triton's FP32 reduction and backward order."""

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.softcapped_selected_logprob import TILE_SIZE, validate_inputs
from rl_engine.reference.reduction import ordered


def ordered_exp_sum(
    exponentials: torch.Tensor, *, tile_size: int = TILE_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum each padded tile, then accumulate its FP32 totals in vocabulary order."""
    if exponentials.ndim != 2 or exponentials.shape[1] == 0:
        raise ValueError("exponentials must have shape [M, V] with V > 0")
    if exponentials.dtype != torch.float32:
        raise TypeError("exponentials must be FP32")
    if tile_size <= 0 or tile_size & (tile_size - 1):
        raise ValueError("tile_size must be a positive power of two")
    n_rows, vocab_size = exponentials.shape
    n_tiles = (vocab_size + tile_size - 1) // tile_size
    padding = n_tiles * tile_size - vocab_size
    if padding:
        exponentials = torch.nn.functional.pad(exponentials, (0, padding))
    tiles = exponentials.reshape(n_rows, n_tiles, tile_size)
    partials = ordered.sum(tiles, axis=-1)
    total = partials.new_zeros(n_rows)
    for partial in partials.unbind(dim=1):
        total = total + partial
    return partials, total


@torch.no_grad()
def ordered_forward(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    softcap: float,
    tile_size: int = TILE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the FP32 selected logprob, row maximum and shifted log-sum, each shaped [M]."""
    validate_inputs(logits, token_ids, softcap)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        # A device divisor avoids rounding a reciprocal before multiplication on CUDA.
        divisor = torch.full((), softcap, device=logits.device, dtype=torch.float32)
        values = logits.to(torch.float32)
        row_max = softcap * torch.tanh(values.amax(dim=-1) / divisor)
        row_max = torch.where(row_max == 0.0, 0.0, row_max)

        scores = softcap * torch.tanh(values / divisor)
        _, sum_exp = ordered_exp_sum(torch.exp(scores - row_max[:, None]), tile_size=tile_size)
        log_sum = torch.log(sum_exp)

        # Mask invalid reads and keep both FP32 subtractions separate.
        valid = (token_ids >= 0) & (token_ids < logits.shape[1])
        indices = torch.where(valid, token_ids, 0)
        selected = scores.gather(1, indices[:, None]).squeeze(1)
        output = (selected - row_max) - log_sum
        return output.masked_fill(~valid, float("nan")), row_max, log_sum


@torch.no_grad()
def ordered_backward(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    grad_selected_logprob: torch.Tensor,
    row_max: torch.Tensor,
    log_sum_exp_shifted: torch.Tensor,
    softcap: float,
) -> torch.Tensor:
    """Recompute scores from logits and both saved statistics, then cast the final gradient."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        divisor = torch.full((), softcap, device=logits.device, dtype=torch.float32)
        tanh_scaled = torch.tanh(logits.to(torch.float32) / divisor)
        softcapped = softcap * tanh_scaled
        probability = torch.exp((softcapped - row_max[:, None]) - log_sum_exp_shifted[:, None])

        columns = torch.arange(logits.shape[1], device=logits.device)
        is_selected = (columns[None, :] == token_ids[:, None]).to(torch.float32)
        upstream = grad_selected_logprob.to(torch.float32)[:, None]
        grad_softcapped = upstream * (is_selected - probability)
        grad_logits = grad_softcapped * (1.0 - tanh_scaled * tanh_scaled)
        valid = (token_ids >= 0) & (token_ids < logits.shape[1])
        return grad_logits.masked_fill_(~valid[:, None], float("nan")).to(logits.dtype)


def softcapped_selected_logprob(
    logits: torch.Tensor, token_ids: torch.Tensor, softcap: float
) -> torch.Tensor:
    """Functional entry point with the same ordered forward and backward as the module."""
    return _SoftcappedSelectedLogprobNativeFunction.apply(logits, token_ids, softcap)


class _SoftcappedSelectedLogprobNativeFunction(torch.autograd.Function):
    """Save the same inputs and two FP32 row statistics as the Triton implementation."""

    @staticmethod
    def forward(ctx, logits, token_ids, softcap):
        """Compute one selected logprob per row and retain the cap for this graph."""
        softcap = float(softcap)
        logits, token_ids = logits.contiguous(), token_ids.contiguous()
        output, row_max, log_sum = ordered_forward(logits, token_ids, softcap=softcap)
        ctx.save_for_backward(logits, token_ids, row_max, log_sum)
        ctx.softcap = softcap
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_selected_logprob):
        """Return the first-order logits gradient in the input dtype."""
        logits, token_ids, row_max, log_sum = ctx.saved_tensors
        grad_logits = ordered_backward(
            logits, token_ids, grad_selected_logprob, row_max, log_sum, ctx.softcap
        )
        return grad_logits, None, None


class NativeSoftcappedSelectedLogprobOp(nn.Module):
    """Ordered PyTorch implementation for logits [M, V] and int64 token IDs [M]."""

    op_class = "logprob"

    def forward(
        self, logits: torch.Tensor, token_ids: torch.Tensor, *, softcap: float
    ) -> torch.Tensor:
        """Return the selected token's FP32 log probability for each row."""
        return _SoftcappedSelectedLogprobNativeFunction.apply(logits, token_ids, softcap)
