# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.autotuning import TunableKernel
from rl_engine.backends.shared.triton.loss.ratio_kl import TritonRatioKLOp
from rl_engine.backends.shared.triton.pair_tree import pair_tree_sum
from rl_engine.reference.definitions import (
    _propagate_sp_error,
    _sp_loss_signature,
    _sp_reward_signature,
    sp_masked_mean,
)
from rl_engine.reference.loss.group_advantages import variance_floor


def _next_pow2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()


_MAX_GROUP_SIZE = 1024


def _check_group_block_limit(max_group: int) -> None:
    if max_group > _MAX_GROUP_SIZE:
        raise ValueError(
            f"max group size {max_group} exceeds the Triton GRPO kernel limit of "
            f"{_MAX_GROUP_SIZE}. Reduce samples_per_prompt / group sizes, or use a "
            "tiled reduction kernel for larger groups."
        )


@triton.jit
def _group_norm_kernel(
    rewards_ptr,
    bounds_ptr,  # int32[num_groups + 1], CSR-style group offsets
    adv_ptr,  # float32[N], per-sequence advantages (output)
    var_floor,  # variance_floor(eps)
    GROUP_BLOCK: tl.constexpr,
):
    g = tl.program_id(0)
    start = tl.load(bounds_ptr + g)
    end = tl.load(bounds_ptr + g + 1)
    size = end - start

    offs = tl.arange(0, GROUP_BLOCK)
    keep = offs < size
    rewards = tl.load(rewards_ptr + start + offs, mask=keep, other=0.0).to(tl.float32)

    # The same IEEE operations, in the same order, as group_advantages_fixed_order in
    # rl_engine/reference/loss/group_advantages.py, so this kernel agrees with the native and the
    # distributed reference to the bit: shift by the group's first reward, adjacent-pair tree sums
    # (pair_tree), correctly rounded division and square root, and no FMA contraction (the launch
    # sets enable_fp_fusion=False). Masked lanes are re-zeroed after every step that moves them.
    count = size.to(tl.float32)
    shifted = tl.where(keep, rewards - tl.load(rewards_ptr + start).to(tl.float32), 0.0)
    mean = tl.div_rn(pair_tree_sum(shifted), count)
    centered = tl.where(keep, shifted - mean, 0.0)  # two-pass: centre before squaring
    variance = tl.div_rn(pair_tree_sum(centered * centered), count)
    std = tl.sqrt_rn(tl.maximum(variance, var_floor))

    tl.store(adv_ptr + start + offs, tl.div_rn(centered, std), mask=keep)


class TritonGRPOLossOp:
    """Triton fused GRPO loss op.

    The per-token ``policy_ratio`` / ``kl_penalty`` are produced by the fused
    ``ratio_kl`` Triton kernel (logits -> ratio/KL via online softmax, with an
    analytic backward into ``policy_logits``); reward normalization runs in the
    ``_group_norm_kernel``; the clipped surrogate + reference-KL reduction are a
    thin autograd-friendly PyTorch layer on top. ``forward`` takes raw rewards;
    ``apply`` takes the per-sequence advantage vector directly.
    """

    def __init__(self) -> None:
        self._ratio_kl = TritonRatioKLOp()

    def __call__(
        self,
        policy_logits: torch.Tensor,
        ref_logits: torch.Tensor,
        action_ids: torch.Tensor,
        old_logps: torch.Tensor,
        rewards: torch.Tensor,
        completion_mask: torch.Tensor,
        *,
        clip_eps: float = 0.2,
        beta: float = 0.0,
        samples_per_prompt: Optional[int] = None,
        group_boundaries: Optional[Sequence[int] | torch.Tensor] = None,
        eps: float = 1e-6,
        sp_group: Any = None,
        token_shard_bounds: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(
            policy_logits,
            ref_logits,
            action_ids,
            old_logps,
            rewards,
            completion_mask,
            clip_eps=clip_eps,
            beta=beta,
            samples_per_prompt=samples_per_prompt,
            group_boundaries=group_boundaries,
            eps=eps,
            sp_group=sp_group,
            token_shard_bounds=token_shard_bounds,
        )

    @staticmethod
    def _build_bounds(
        num_sequences: int,
        device: torch.device,
        samples_per_prompt: Optional[int],
        group_boundaries: Optional[Sequence[int] | torch.Tensor],
    ) -> Tuple[torch.Tensor, int]:
        """Return CSR-style group offsets (int32) and the max group size."""
        provided = [spec is not None for spec in (samples_per_prompt, group_boundaries)]
        if sum(provided) != 1:
            raise ValueError("Provide exactly one of samples_per_prompt or group_boundaries.")

        if samples_per_prompt is not None:
            if samples_per_prompt < 2:
                raise ValueError("samples_per_prompt must be at least 2 for group normalization.")
            if num_sequences % samples_per_prompt != 0:
                raise ValueError(
                    f"num_sequences ({num_sequences}) must be divisible by "
                    f"samples_per_prompt ({samples_per_prompt})."
                )
            _check_group_block_limit(samples_per_prompt)
            bounds = torch.arange(
                0, num_sequences + 1, samples_per_prompt, device=device, dtype=torch.int32
            )
            return bounds, samples_per_prompt

        bounds = torch.as_tensor(group_boundaries, device=device, dtype=torch.int32)
        if bounds.ndim != 1 or bounds.numel() < 2:
            raise ValueError("group_boundaries must be a 1D tensor of length num_groups + 1.")
        sizes = bounds[1:] - bounds[:-1]
        if int(bounds[0].item()) != 0 or int(bounds[-1].item()) != num_sequences:
            raise ValueError("group_boundaries must start at 0 and end at num_sequences.")
        if bool((sizes < 1).any().item()):
            raise ValueError("each group must contain at least one sequence.")
        max_group = int(sizes.max().item())
        _check_group_block_limit(max_group)
        return bounds, max_group

    def group_advantages(
        self,
        rewards: torch.Tensor,
        *,
        samples_per_prompt: Optional[int] = None,
        group_boundaries: Optional[Sequence[int] | torch.Tensor] = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Per-sequence reward normalization, computed by the Triton group kernel."""
        if rewards.device.type not in ("cuda", "hip", "xpu", "musa"):
            raise RuntimeError(
                "TritonGRPOLossOp requires accelerator tensors " "(CUDA / ROCm / XPU / MUSA)."
            )
        flat = rewards.reshape(-1).to(torch.float32)
        n = flat.numel()
        bounds, max_group = self._build_bounds(n, flat.device, samples_per_prompt, group_boundaries)
        num_groups = bounds.numel() - 1
        adv = torch.empty(n, device=flat.device, dtype=torch.float32)

        # TODO: for larger groups, implement a tiled reduction version of the
        # kernel that can handle >1024 sequences per group.
        # enable_fp_fusion=False: ptxas could otherwise fold a square into the first addition of a
        # tree as an FMA, and whether it does follows the block's register layout (GROUP_BLOCK).
        _group_norm_kernel[(num_groups,)](
            flat,
            bounds,
            adv,
            variance_floor(float(eps)),
            GROUP_BLOCK=_next_pow2(max_group),
            enable_fp_fusion=False,
        )
        return adv

    @staticmethod
    def expand_advantages(
        sample_advantages: torch.Tensor,
        completion_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast per-sequence advantages to per-token, zeroing masked tokens."""
        bool_mask = completion_mask.bool()
        expanded = sample_advantages.reshape(-1, 1).expand_as(bool_mask).clone()
        return expanded.masked_fill(~bool_mask, 0.0)

    @staticmethod
    def _masked_mean(
        values: torch.Tensor, bool_mask: torch.Tensor, eps: float = 1e-8
    ) -> torch.Tensor:
        masked = values.masked_fill(~bool_mask, 0.0)
        denom = bool_mask.sum().to(values.dtype).clamp_min(eps)
        return masked.sum() / denom

    def apply(
        self,
        policy_logits: torch.Tensor,
        ref_logits: torch.Tensor,
        action_ids: torch.Tensor,
        old_logps: torch.Tensor,
        sample_advantages: torch.Tensor,
        completion_mask: torch.Tensor,
        *,
        clip_eps: float = 0.2,
        beta: float = 0.0,
        sp_group: Any = None,
        token_shard_bounds: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate the loss from logits + per-sequence advantages.

        When ``sp_group`` is provided, ``loss`` is globally normalized over
        active tokens across ``sp_group`` while keeping only the local shard live
        in autograd; ``backward()`` produces exact local per-token gradients, so
        shared parameter gradients across ``sp_group`` must be SUM-reduced (or
        ``loss`` scaled by ``sp_world_size`` before ``backward()`` if an engine
        averages across SP ranks).
        """
        if sp_group is None:
            if token_shard_bounds is not None:
                raise ValueError("token_shard_bounds requires a non-None sp_group")
            if policy_logits.device.type not in ("cuda", "hip", "xpu", "musa"):
                raise RuntimeError(
                    "TritonGRPOLossOp requires accelerator tensors " "(CUDA / ROCm / XPU / MUSA)."
                )
            if completion_mask.ndim != 2:
                raise ValueError("completion_mask must be 2D [num_sequences, completion_len].")

            ratio, kl_terms = self._ratio_kl(
                policy_logits, ref_logits, action_ids, completion_mask, old_logps
            )
            bool_mask = completion_mask.bool()
            adv = self.expand_advantages(sample_advantages, completion_mask).float()
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            policy_loss_terms = -torch.minimum(unclipped, clipped)

            policy_loss = self._masked_mean(policy_loss_terms, bool_mask)
            kl = self._masked_mean(kl_terms, bool_mask)
            return policy_loss + beta * kl, policy_loss, kl

        prep_error: Exception | None = None
        signature: tuple[Any, ...] | None = None
        sp_bool_mask: torch.Tensor | None = None
        sp_policy_loss_terms: torch.Tensor | None = None
        sp_kl_terms: torch.Tensor | None = None
        try:
            if policy_logits.device.type not in ("cuda", "hip", "xpu", "musa"):
                raise RuntimeError(
                    "TritonGRPOLossOp requires accelerator tensors (CUDA / ROCm / XPU / MUSA)."
                )
            if completion_mask.ndim != 2:
                raise ValueError("completion_mask must be 2D [num_sequences, completion_len].")
            ratio, sp_kl_terms = self._ratio_kl(
                policy_logits, ref_logits, action_ids, completion_mask, old_logps
            )
            sp_bool_mask = completion_mask.bool()
            adv = self.expand_advantages(sample_advantages, completion_mask).float()
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            sp_policy_loss_terms = -torch.minimum(unclipped, clipped)
            signature = _sp_loss_signature(sample_advantages, clip_eps, beta)
        except Exception as exc:
            prep_error = exc
        _propagate_sp_error(sp_group, prep_error, signature)
        assert (
            sp_policy_loss_terms is not None
            and sp_kl_terms is not None
            and sp_bool_mask is not None
        )

        policy_loss = sp_masked_mean(
            sp_policy_loss_terms,
            sp_bool_mask,
            sp_group=sp_group,
            token_shard_bounds=token_shard_bounds,
            seq_dim=1,
        )
        kl = sp_masked_mean(
            sp_kl_terms,
            sp_bool_mask,
            sp_group=sp_group,
            token_shard_bounds=token_shard_bounds,
            seq_dim=1,
        )
        return policy_loss + beta * kl, policy_loss, kl

    def forward(
        self,
        policy_logits: torch.Tensor,
        ref_logits: torch.Tensor,
        action_ids: torch.Tensor,
        old_logps: torch.Tensor,
        rewards: torch.Tensor,
        completion_mask: torch.Tensor,
        *,
        clip_eps: float = 0.2,
        beta: float = 0.0,
        samples_per_prompt: Optional[int] = None,
        group_boundaries: Optional[Sequence[int] | torch.Tensor] = None,
        eps: float = 1e-6,
        sp_group: Any = None,
        token_shard_bounds: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if sp_group is None:
            sample_advantages = self.group_advantages(
                rewards,
                samples_per_prompt=samples_per_prompt,
                group_boundaries=group_boundaries,
                eps=eps,
            )
        else:
            adv_error: Exception | None = None
            signature: tuple[Any, ...] | None = None
            sp_advantages: torch.Tensor | None = None
            try:
                sp_advantages = self.group_advantages(
                    rewards,
                    samples_per_prompt=samples_per_prompt,
                    group_boundaries=group_boundaries,
                    eps=eps,
                )
                signature = _sp_reward_signature(rewards, group_boundaries, samples_per_prompt, eps)
            except Exception as exc:
                adv_error = exc
            _propagate_sp_error(sp_group, adv_error, signature)
            assert sp_advantages is not None
            sample_advantages = sp_advantages
        return self.apply(
            policy_logits,
            ref_logits,
            action_ids,
            old_logps,
            sample_advantages,
            completion_mask,
            clip_eps=clip_eps,
            beta=beta,
            sp_group=sp_group,
            token_shard_bounds=token_shard_bounds,
        )


_group_norm_kernel = TunableKernel(_group_norm_kernel, outputs=(2,))
