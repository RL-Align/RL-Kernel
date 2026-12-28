# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash final norm, FP32 lm_head, and vocab-parallel selected logprob (RFC #1408 row 20).

Qualifies:
- Final RMSNorm (``eps=1e-5``, ``rmsnorm_triton``)
- Strict FP32 ``lm_head`` (``enable_lm_head_fp32=True`` mandatory, autocast
  disabled, ``_triton_gemm_fp32`` forward and backward with ``allow_tf32=False``)
- Vocab-parallel selected log-softmax and backward over ``120,832`` real tokens
  (including padded shards with adversarial values in padding columns) via
  ``triton_vocab_tile_stats`` / ``triton_vocab_logp_backward`` and canonical
  ascending global tile-order FP32 merge
- Shifted target alignment (``[:, :-1] -> [:, 1:]``) with EOS scoring and
  post-EOS / ``ignore_index`` masking.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.fp32_head_logp import (
    _MAX_PARTIAL_BYTES,
    KERNEL_CANONICAL_DH_SUM_ID,
    KERNEL_FP32_LM_HEAD_ID,
    KERNEL_TILED_DH_ID,
    canonical_tile_sum_dh_triton,
    hy41_fp32_lm_head_gemm_triton,
    merge_global_tile_stats_triton,
    tiled_fp32_dh_partials_triton,
)
from rl_engine.backends.shared.triton.logprob.vocab_parallel_logp import (
    triton_vocab_logp_backward,
    triton_vocab_tile_stats,
)
from rl_engine.backends.shared.triton.norm.rmsnorm import rmsnorm_triton
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-fp32-head-selected-logp-v1"
HY41_HIDDEN_SIZE = 3072
HY41_VOCAB_SIZE = 120_832
HY41_RMS_NORM_EPS = 1e-5
HY41_DEFAULT_NUM_VOCAB_TILES = 64


def prepare_shifted_targets(
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
    response_mask: Tensor | None = None,
    eos_token_id: int | None = None,
    ignore_index: int = -100,
    vocab_size: int = HY41_VOCAB_SIZE,
) -> tuple[Tensor, Tensor]:
    """Align next-token targets ``input_ids[:, 1:]`` with hidden positions ``[:, :-1]``.

    The first EOS token (if present) stays active and scored; all positions
    strictly after the first EOS are masked out. Active target IDs must lie in
    ``[0, vocab_size)`` so padded vocab IDs can never be selected.
    """
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError(f"input_ids must be 2D [B, S] with S >= 2, got {tuple(input_ids.shape)}.")
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}.")

    shifted_targets = input_ids[:, 1:].to(torch.long).contiguous()
    active = shifted_targets != int(ignore_index)

    if attention_mask is not None:
        if attention_mask.shape != input_ids.shape:
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} != {tuple(input_ids.shape)}."
            )
        active = active & attention_mask[:, 1:].bool()

    if response_mask is not None:
        if response_mask.shape != input_ids.shape:
            raise ValueError(
                f"response_mask shape {tuple(response_mask.shape)} != {tuple(input_ids.shape)}."
            )
        active = active & response_mask[:, 1:].bool()

    if eos_token_id is not None:
        is_eos = shifted_targets == int(eos_token_id)
        # Keep positions up to and including the FIRST EOS token.
        prior_eos = torch.cumsum(is_eos.to(torch.long), dim=1) - is_eos.to(torch.long)
        active = active & (prior_eos == 0)

    if active.any():
        active_ids = shifted_targets[active]
        if (active_ids < 0).any() or (active_ids >= vocab_size).any():
            raise ValueError(
                f"Active shifted targets must lie in [0, {vocab_size}); "
                "padded or negative target IDs are forbidden."
            )

    return shifted_targets, active.contiguous()


class _Hy41FP32LMHeadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: Tensor, weight: Tensor) -> Tensor:
        device_type = hidden.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            h_2d = hidden.reshape(-1, hidden.shape[-1]).float().contiguous()
            w_c = weight.float().contiguous()
            logits_2d = hy41_fp32_lm_head_gemm_triton(h_2d, w_c.t())
        ctx.save_for_backward(h_2d, w_c)
        ctx.orig_shape = hidden.shape[:-1] + (w_c.shape[0],)
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        return logits_2d.reshape(ctx.orig_shape)

    @staticmethod
    def backward(ctx, grad_logits: Tensor):
        h_2d, w_c = ctx.saved_tensors
        device_type = h_2d.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            g_2d = grad_logits.reshape(-1, w_c.shape[0]).float().contiguous()
            dh = None
            if ctx.needs_input_grad[0]:
                dh = (
                    hy41_fp32_lm_head_gemm_triton(g_2d, w_c)
                    .reshape(ctx.orig_shape[:-1] + (w_c.shape[1],))
                    .to(ctx.hidden_dtype)
                )
            dw = None
            if ctx.needs_input_grad[1]:
                dw = hy41_fp32_lm_head_gemm_triton(g_2d.t(), h_2d).to(ctx.weight_dtype)
        record_backward(
            "hy41_fp32_lm_head",
            kernel_id=KERNEL_FP32_LM_HEAD_ID,
            impl="triton_hy41_fp32_lm_head_ieee",
            family="triton",
        )
        return dh, dw


def hy41_fp32_lm_head(
    hidden: Tensor,
    weight: Tensor,
    *,
    enable_lm_head_fp32: bool = True,
) -> Tensor:
    """Strict autocast-off IEEE FP32 lm_head projection."""
    if not enable_lm_head_fp32:
        raise ValueError(
            "Hy4.1-flash requires enable_lm_head_fp32=True; BF16/FP16 lm_head logits are forbidden."
        )
    if not hidden.is_cuda or not weight.is_cuda:
        raise RuntimeError("hy41_fp32_lm_head requires CUDA tensors.")
    if hidden.device != weight.device:
        raise RuntimeError(f"Device mismatch: hidden={hidden.device} vs weight={weight.device}.")
    if weight.ndim != 2 or hidden.ndim < 2:
        raise ValueError(
            f"Expected hidden.ndim >= 2 and weight.ndim == 2, "
            f"got {tuple(hidden.shape)} and {tuple(weight.shape)}."
        )
    if hidden.shape[-1] != weight.shape[1]:
        raise ValueError(f"hidden_size mismatch: {hidden.shape[-1]} vs {weight.shape[1]}.")
    if weight.dtype != torch.float32:
        raise TypeError(f"FP32 lm_head weight must be float32, got {weight.dtype}.")
    return _Hy41FP32LMHeadFn.apply(hidden, weight)


class HYV4FlashFP32LMHead(nn.Module):
    """Bias-free strict FP32 lm_head module (``enable_lm_head_fp32=True``)."""

    def __init__(
        self,
        hidden_size: int = HY41_HIDDEN_SIZE,
        vocab_size: int = HY41_VOCAB_SIZE,
        *,
        enable_lm_head_fp32: bool = True,
    ) -> None:
        super().__init__()
        if not enable_lm_head_fp32:
            raise ValueError("Hy4.1-flash requires enable_lm_head_fp32=True.")
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.enable_lm_head_fp32 = True
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size, dtype=torch.float32))

    def forward(self, hidden: Tensor) -> Tensor:
        return hy41_fp32_lm_head(hidden, self.weight, enable_lm_head_fp32=self.enable_lm_head_fp32)


def _merge_global_tile_stats_fp32(all_max: Tensor, all_sum: Tensor) -> Tensor:
    """Merge ``[rows, num_vocab_tiles]`` stats in canonical ascending tile order."""
    return merge_global_tile_stats_triton(all_max, all_sum)


class _Hy41VocabParallelSelectedLogpFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        targets: Tensor,
        active_mask: Tensor,
        real_vocab_size: int,
        num_vocab_tiles: int,
        *shards: Tensor,
    ) -> tuple[Tensor, Tensor]:
        tp_world = len(shards)
        rows = shards[0].shape[0]
        device = shards[0].device
        local_tiles = num_vocab_tiles // tp_world

        tile_max_parts: list[Tensor] = []
        tile_sum_parts: list[Tensor] = []
        vocab_starts: list[int] = []
        local_targets: list[Tensor] = []
        selected_logit = torch.zeros((rows,), device=device, dtype=torch.float32)

        offset = 0
        for shard in shards:
            local_v = shard.shape[1]
            t_max, t_sum = triton_vocab_tile_stats(shard, offset, real_vocab_size, local_tiles)
            tile_max_parts.append(t_max)
            tile_sum_parts.append(t_sum)
            vocab_starts.append(offset)

            owned = active_mask & (targets >= offset) & (targets < offset + local_v)
            owned = owned & (targets < real_vocab_size)
            loc_t = torch.where(owned, targets - offset, torch.full_like(targets, -1))
            local_targets.append(loc_t.contiguous())

            if owned.any():
                safe_col = loc_t.clamp(min=0).unsqueeze(1)
                gathered = shard.gather(1, safe_col).squeeze(1)
                selected_logit = torch.where(owned, gathered, selected_logit)
            offset += local_v

        all_max = torch.cat(tile_max_parts, dim=1)
        all_sum = torch.cat(tile_sum_parts, dim=1)
        lse = _merge_global_tile_stats_fp32(all_max, all_sum)
        selected_logp = torch.where(active_mask, selected_logit - lse, torch.zeros_like(lse))

        ctx.save_for_backward(lse, active_mask, *local_targets, *shards)
        ctx.tp_world = tp_world
        ctx.vocab_starts = tuple(vocab_starts)
        ctx.real_vocab_size = real_vocab_size
        return selected_logp, lse

    @staticmethod
    def backward(ctx, grad_logp: Tensor, grad_lse: Tensor):
        saved = ctx.saved_tensors
        tp_world = ctx.tp_world
        lse = saved[0]
        active_mask = saved[1]
        local_targets = saved[2 : 2 + tp_world]
        shards = saved[2 + tp_world :]
        rows = lse.shape[0]
        device = lse.device

        if grad_logp is None:
            coef_logp = torch.zeros((rows,), device=device, dtype=torch.float32)
        else:
            coef_logp = torch.where(
                active_mask, grad_logp.float(), torch.zeros((rows,), device=device)
            )
        has_lse_grad = grad_lse is not None
        coef_lse = (
            grad_lse.float().contiguous()
            if has_lse_grad
            else torch.zeros((rows,), device=device, dtype=torch.float32)
        )

        grads: list[Tensor | None] = []
        for idx in range(tp_world):
            if ctx.needs_input_grad[4 + idx]:
                grads.append(
                    triton_vocab_logp_backward(
                        shards[idx],
                        lse,
                        coef_logp,
                        coef_lse,
                        local_targets[idx],
                        ctx.vocab_starts[idx],
                        ctx.real_vocab_size,
                        has_lse_grad,
                    )
                )
            else:
                grads.append(None)

        record_backward(
            "hy41_vocab_parallel_selected_logp",
            kernel_id=(
                "rl_engine.backends.shared.triton.logprob.vocab_parallel_logp"
                "._vocab_logp_backward_kernel"
            ),
            impl="triton_hy41_vocab_parallel_selected_logp_fp32",
            family="triton",
        )
        return (None, None, None, None, *grads)


def hy41_vocab_parallel_selected_logp(
    logit_shards: Sequence[Tensor],
    targets: Tensor,
    active_mask: Tensor,
    *,
    real_vocab_size: int = HY41_VOCAB_SIZE,
    num_vocab_tiles: int = HY41_DEFAULT_NUM_VOCAB_TILES,
) -> tuple[Tensor, Tensor]:
    """Compute TP-invariant FP32 selected log-probabilities over vocab shards.

    Each shard must be 2D ``[rows, local_vocab]`` in ``torch.float32``. Padding
    columns ``>= real_vocab_size`` are masked in both forward and backward.
    """
    if not logit_shards:
        raise ValueError("logit_shards must be non-empty.")
    tp_world = len(logit_shards)
    if num_vocab_tiles <= 0 or num_vocab_tiles % tp_world != 0:
        raise ValueError(
            f"num_vocab_tiles={num_vocab_tiles} must be positive and divisible by "
            f"tp_world={tp_world}."
        )
    local_tiles = num_vocab_tiles // tp_world
    first = logit_shards[0]
    if first.ndim != 2:
        raise ValueError(f"logit shard must be 2D [rows, local_vocab], got {tuple(first.shape)}.")
    rows, local_v = first.shape
    padded_vocab = 0
    for idx, shard in enumerate(logit_shards):
        if shard.dtype != torch.float32:
            raise TypeError(
                f"logit_shards[{idx}] must be float32 (BF16/FP16 logits are forbidden), "
                f"got {shard.dtype}."
            )
        if not shard.is_cuda or shard.device != first.device:
            raise RuntimeError("All logit_shards must reside on the same CUDA device.")
        if shard.shape != (rows, local_v):
            raise ValueError(
                f"All logit_shards must share shape {(rows, local_v)}, "
                f"got {tuple(shard.shape)} at shard {idx}."
            )
        if local_v % local_tiles != 0:
            raise ValueError(
                f"local_vocab={local_v} must be divisible by local_tiles={local_tiles}."
            )
        padded_vocab += local_v
    if padded_vocab < real_vocab_size:
        raise ValueError(
            f"Total vocab {padded_vocab} is smaller than real_vocab_size={real_vocab_size}."
        )
    if targets.shape != (rows,) or active_mask.shape != (rows,):
        raise ValueError(
            f"targets/active_mask must have shape {(rows,)}, "
            f"got {tuple(targets.shape)} and {tuple(active_mask.shape)}."
        )
    mask_b = active_mask.bool().contiguous()
    tgt_l = targets.to(torch.long).contiguous()
    if mask_b.any():
        active_t = tgt_l[mask_b]
        if (active_t < 0).any() or (active_t >= real_vocab_size).any():
            raise ValueError(
                f"Active targets must lie in [0, {real_vocab_size}); "
                "padded-vocab winner or negative target rejected."
            )
    return _Hy41VocabParallelSelectedLogpFn.apply(
        tgt_l, mask_b, int(real_vocab_size), int(num_vocab_tiles), *logit_shards
    )


class _Hy41TiledFP32HeadLogpFn(torch.autograd.Function):
    """Fused FP32 lm_head + vocab-parallel selected logprob with TP-invariant d_hidden.

    Each shard computes forward logits over the unsplit hidden dim ``H`` (already
    identical across vocab-TP degrees) and backward ``dw`` per row (also
    TP-identical). For ``d_hidden``, gradients are accumulated per global vocab
    tile and summed in canonical ascending tile order ``0 .. num_vocab_tiles - 1``
    so ``d_hidden`` and ``d_norm_weight`` remain bitwise identical across
    ``TP = 1, 2, 4, 8``.
    """

    @staticmethod
    def forward(
        ctx,
        normed: Tensor,
        targets: Tensor,
        active_mask: Tensor,
        real_vocab_size: int,
        num_vocab_tiles: int,
        *weight_shards: Tensor,
    ) -> tuple[Tensor, Tensor]:
        tp_world = len(weight_shards)
        rows = normed.shape[0]
        device = normed.device
        local_tiles = num_vocab_tiles // tp_world

        with torch.amp.autocast(device_type=device.type, enabled=False):
            normed_f = normed.float().contiguous()
            tile_max_parts: list[Tensor] = []
            tile_sum_parts: list[Tensor] = []
            vocab_starts: list[int] = []
            local_targets: list[Tensor] = []
            logit_shards: list[Tensor] = []
            selected_logit = torch.zeros((rows,), device=device, dtype=torch.float32)

            offset = 0
            for w_shard in weight_shards:
                w_f = w_shard.float().contiguous()
                shard_logits = hy41_fp32_lm_head_gemm_triton(normed_f, w_f.t())
                logit_shards.append(shard_logits)
                local_v = w_f.shape[0]
                t_max, t_sum = triton_vocab_tile_stats(
                    shard_logits, offset, real_vocab_size, local_tiles
                )
                tile_max_parts.append(t_max)
                tile_sum_parts.append(t_sum)
                vocab_starts.append(offset)

                owned = active_mask & (targets >= offset) & (targets < offset + local_v)
                owned = owned & (targets < real_vocab_size)
                loc_t = torch.where(owned, targets - offset, torch.full_like(targets, -1))
                local_targets.append(loc_t.contiguous())
                if owned.any():
                    safe_col = loc_t.clamp(min=0).unsqueeze(1)
                    gathered = shard_logits.gather(1, safe_col).squeeze(1)
                    selected_logit = torch.where(owned, gathered, selected_logit)
                offset += local_v

            all_max = torch.cat(tile_max_parts, dim=1)
            all_sum = torch.cat(tile_sum_parts, dim=1)
            lse = _merge_global_tile_stats_fp32(all_max, all_sum)
            selected_logp = torch.where(active_mask, selected_logit - lse, torch.zeros_like(lse))

        ctx.save_for_backward(
            normed_f, lse, active_mask, *local_targets, *logit_shards, *weight_shards
        )
        ctx.tp_world = tp_world
        ctx.local_tiles = local_tiles
        ctx.vocab_starts = tuple(vocab_starts)
        ctx.real_vocab_size = real_vocab_size
        ctx.normed_dtype = normed.dtype
        return selected_logp, lse

    @staticmethod
    def backward(ctx, grad_logp: Tensor, grad_lse: Tensor):
        saved = ctx.saved_tensors
        tp_world = ctx.tp_world
        local_tiles = ctx.local_tiles
        normed_f = saved[0]
        lse = saved[1]
        active_mask = saved[2]
        local_targets = saved[3 : 3 + tp_world]
        logit_shards = saved[3 + tp_world : 3 + 2 * tp_world]
        weight_shards = saved[3 + 2 * tp_world :]
        rows, hidden_dim = normed_f.shape
        device = normed_f.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            if grad_logp is None:
                coef_logp = torch.zeros((rows,), device=device, dtype=torch.float32)
            else:
                coef_logp = torch.where(
                    active_mask, grad_logp.float(), torch.zeros((rows,), device=device)
                )
            has_lse_grad = grad_lse is not None
            coef_lse = (
                grad_lse.float().contiguous()
                if has_lse_grad
                else torch.zeros((rows,), device=device, dtype=torch.float32)
            )

            need_dh = ctx.needs_input_grad[0]
            dh_partials_by_shard: list[Tensor] = []
            dw_grads: list[Tensor | None] = []
            g_logits_by_shard: list[Tensor] = []
            for idx in range(tp_world):
                g_logits = triton_vocab_logp_backward(
                    logit_shards[idx],
                    lse,
                    coef_logp,
                    coef_lse,
                    local_targets[idx],
                    ctx.vocab_starts[idx],
                    ctx.real_vocab_size,
                    has_lse_grad,
                )
                g_logits_by_shard.append(g_logits)
                if ctx.needs_input_grad[5 + idx]:
                    dw_grads.append(
                        hy41_fp32_lm_head_gemm_triton(g_logits.t(), normed_f).to(
                            weight_shards[idx].dtype
                        )
                    )
                else:
                    dw_grads.append(None)

            dh_out = None
            if need_dh:
                total_tiles = tp_world * local_tiles
                bytes_per_row = total_tiles * hidden_dim * 4
                if rows * bytes_per_row <= _MAX_PARTIAL_BYTES:
                    for idx in range(tp_world):
                        w_f = weight_shards[idx].float().contiguous()
                        dh_partials_by_shard.append(
                            tiled_fp32_dh_partials_triton(g_logits_by_shard[idx], w_f, local_tiles)
                        )
                    dh_acc = canonical_tile_sum_dh_triton(dh_partials_by_shard)
                else:
                    chunk_rows = max(1, _MAX_PARTIAL_BYTES // bytes_per_row)
                    dh_acc = torch.empty((rows, hidden_dim), device=device, dtype=torch.float32)
                    for r0 in range(0, rows, chunk_rows):
                        r1 = min(rows, r0 + chunk_rows)
                        chunk_parts = [
                            tiled_fp32_dh_partials_triton(
                                g_logits_by_shard[idx][r0:r1],
                                weight_shards[idx].float().contiguous(),
                                local_tiles,
                            )
                            for idx in range(tp_world)
                        ]
                        dh_acc[r0:r1] = canonical_tile_sum_dh_triton(chunk_parts)
                dh_out = dh_acc.to(ctx.normed_dtype)

        record_backward(
            "hy41_tiled_fp32_head_selected_logp",
            kernel_id=(
                f"{KERNEL_TILED_DH_ID}+{KERNEL_CANONICAL_DH_SUM_ID}+{KERNEL_FP32_LM_HEAD_ID}"
            ),
            impl="triton_hy41_tiled_fp32_head_selected_logp_sota",
            family="triton",
        )
        return (dh_out, None, None, None, None, *dw_grads)


def hy41_final_norm_fp32_head_selected_logp(
    hidden: Tensor,
    norm_weight: Tensor,
    lm_head_weight_shards: Sequence[Tensor],
    targets: Tensor,
    active_mask: Tensor,
    *,
    real_vocab_size: int = HY41_VOCAB_SIZE,
    num_vocab_tiles: int = HY41_DEFAULT_NUM_VOCAB_TILES,
    rms_norm_eps: float = HY41_RMS_NORM_EPS,
    enable_lm_head_fp32: bool = True,
) -> tuple[Tensor, Tensor]:
    """End-to-end Final RMSNorm -> FP32 lm_head -> vocab-parallel selected logprob."""
    if not enable_lm_head_fp32:
        raise ValueError(
            "Hy4.1-flash requires enable_lm_head_fp32=True; BF16/FP16 lm_head logits are forbidden."
        )
    if hidden.ndim != 2:
        raise ValueError(f"hidden must be 2D [rows, H], got {tuple(hidden.shape)}.")
    if not lm_head_weight_shards:
        raise ValueError("lm_head_weight_shards must be non-empty.")
    tp_world = len(lm_head_weight_shards)
    if num_vocab_tiles <= 0 or num_vocab_tiles % tp_world != 0:
        raise ValueError(
            f"num_vocab_tiles={num_vocab_tiles} must be positive and divisible by "
            f"tp_world={tp_world}."
        )
    local_tiles = num_vocab_tiles // tp_world
    rows, hidden_dim = hidden.shape
    first_w = lm_head_weight_shards[0]
    padded_vocab = 0
    for idx, w_shard in enumerate(lm_head_weight_shards):
        if w_shard.dtype != torch.float32:
            raise TypeError(
                f"FP32 lm_head weight shard {idx} must be float32, got {w_shard.dtype}."
            )
        if not w_shard.is_cuda or w_shard.device != hidden.device:
            raise RuntimeError("All lm_head_weight_shards must reside on hidden's CUDA device.")
        if w_shard.ndim != 2 or w_shard.shape != first_w.shape or w_shard.shape[1] != hidden_dim:
            raise ValueError(
                f"Invalid lm_head weight shard shape {tuple(w_shard.shape)} at shard {idx}."
            )
        if w_shard.shape[0] % local_tiles != 0:
            raise ValueError(
                f"local_vocab={w_shard.shape[0]} must be divisible by local_tiles={local_tiles}."
            )
        padded_vocab += w_shard.shape[0]
    if padded_vocab < real_vocab_size:
        raise ValueError(
            f"Total vocab {padded_vocab} is smaller than real_vocab_size={real_vocab_size}."
        )
    if targets.shape != (rows,) or active_mask.shape != (rows,):
        raise ValueError(
            f"targets/active_mask must have shape {(rows,)}, "
            f"got {tuple(targets.shape)} and {tuple(active_mask.shape)}."
        )
    mask_b = active_mask.bool().contiguous()
    tgt_l = targets.to(torch.long).contiguous()
    if mask_b.any():
        active_t = tgt_l[mask_b]
        if (active_t < 0).any() or (active_t >= real_vocab_size).any():
            raise ValueError(
                f"Active targets must lie in [0, {real_vocab_size}); "
                "padded-vocab winner or negative target rejected."
            )
    normed = rmsnorm_triton(hidden.contiguous(), norm_weight.contiguous(), eps=float(rms_norm_eps))
    return _Hy41TiledFP32HeadLogpFn.apply(
        normed,
        tgt_l,
        mask_b,
        int(real_vocab_size),
        int(num_vocab_tiles),
        *lm_head_weight_shards,
    )


__all__ = [
    "CONTRACT",
    "HY41_DEFAULT_NUM_VOCAB_TILES",
    "HY41_HIDDEN_SIZE",
    "HY41_RMS_NORM_EPS",
    "HY41_VOCAB_SIZE",
    "HYV4FlashFP32LMHead",
    "hy41_final_norm_fp32_head_selected_logp",
    "hy41_fp32_lm_head",
    "hy41_vocab_parallel_selected_logp",
    "prepare_shifted_targets",
]
