# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 guidance pass plan for joint video and audio denoising (RFC #1208 row 05).

Reference: ``_guided_denoise``, ``BatchedPerturbationConfig`` and ``BatchSplitAdapter`` from
Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code).

The plan only declares which model passes run, on which context and with which attention sites
perturbed. The attention blocks apply the perturbations and the guidance reducer combines the
results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

NUM_BLOCKS = 48

# Logical pass order. A pass that no stream needs is left out; the others keep this order.
PASS_IDS = ("cond", "uncond", "ptb", "mod")

# Rows of the keep-mask, in the reference's PerturbationType order. A perturbed self-attention
# still runs its value and output projections; a perturbed AV cross-attention adds nothing.
PERTURBATIONS = (
    "video_self_attn_value_passthrough",
    "audio_self_attn_value_passthrough",
    "skip_a2v_cross_attn",
    "skip_v2a_cross_attn",
)


class GuidancePlanError(ValueError):
    """Raised when guidance parameters or a pass plan violate the native contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GuidancePlanError(message)


@dataclass(frozen=True)
class GuidanceParams:
    """One stream's guidance scales. The defaults are neutral, so only ``cond`` runs.

    ``stg_blocks`` holds zero-based block indices of the 48-block model, or ``None`` for every
    block. ``rescale_scale`` does not affect the plan; it is kept here for the guidance reducer.
    """

    cfg_scale: float = 1.0
    stg_scale: float = 0.0
    modality_scale: float = 1.0
    rescale_scale: float = 0.0
    stg_blocks: tuple[int, ...] | None = ()
    skip_step: int = 0

    def __post_init__(self) -> None:
        for name in ("cfg_scale", "stg_scale", "modality_scale", "rescale_scale"):
            value = getattr(self, name)
            _require(math.isfinite(value), f"{name} must be finite, got {value}")
        _require(self.skip_step >= 0, f"skip_step must not be negative, got {self.skip_step}")
        # The reference ignores a block outside the model, so STG silently loses that block.
        for block in self.stg_blocks or ():
            _require(
                isinstance(block, int) and 0 <= block < NUM_BLOCKS,
                f"STG block {block!r} is not an integer in [0, {NUM_BLOCKS})",
            )
        # The reference would run a perturbed pass identical to cond.
        _require(
            not self.needs_ptb or self.stg_blocks is None or len(self.stg_blocks) > 0,
            f"stg_scale={self.stg_scale} needs at least one STG block",
        )

    @property
    def needs_uncond(self) -> bool:
        return not math.isclose(self.cfg_scale, 1.0)

    @property
    def needs_ptb(self) -> bool:
        return not math.isclose(self.stg_scale, 0.0)

    @property
    def needs_mod(self) -> bool:
        return not math.isclose(self.modality_scale, 1.0)

    def skips(self, step_index: int) -> bool:
        return step_index % (self.skip_step + 1) != 0


# The parameters that the reference's ``detect_params`` selects for a 2.5 checkpoint header.
ONE_STAGE_VIDEO_GUIDANCE = GuidanceParams(
    cfg_scale=3.0, stg_scale=1.0, modality_scale=3.0, rescale_scale=0.7, stg_blocks=(28,)
)
ONE_STAGE_AUDIO_GUIDANCE = GuidanceParams(
    cfg_scale=7.0, stg_scale=1.0, modality_scale=3.0, rescale_scale=0.7, stg_blocks=(28,)
)


@dataclass(frozen=True)
class Perturbation:
    """One attention perturbation and its blocks, where ``None`` means every block."""

    kind: str
    blocks: tuple[int, ...] | None = None


@dataclass(frozen=True)
class GuidancePass:
    """One model pass. Both streams share its context polarity and its perturbations."""

    pass_id: str
    negative_context: bool = False
    perturbations: tuple[Perturbation, ...] = ()


@dataclass(frozen=True)
class GuidancePlan:
    """The model passes of one denoising step, in execution order.

    A stream whose ``*_enabled`` flag is false is disabled in the model call and reuses its
    previous guided prediction. When both are false there is no call and ``passes`` is empty.
    """

    step_index: int
    passes: tuple[GuidancePass, ...]
    video_enabled: bool = True
    audio_enabled: bool = True
    force_uncond_pass: bool = False

    @property
    def pass_ids(self) -> tuple[str, ...]:
        return tuple(p.pass_id for p in self.passes)

    def rows(self, batch_size: int = 1) -> tuple[tuple[str, int], ...]:
        """Return ``(pass_id, sample)`` for each row of the batched call, one pass at a time."""
        _require(batch_size > 0, f"batch_size must be positive, got {batch_size}")
        return tuple((pass_id, i) for pass_id in self.pass_ids for i in range(batch_size))

    def microbatches(
        self, batch_size: int = 1, max_batch_size: int = 1
    ) -> tuple[tuple[tuple[str, int], ...], ...]:
        """Split the batched rows into sequential model calls of at most ``max_batch_size``."""
        _require(max_batch_size > 0, f"max_batch_size must be positive, got {max_batch_size}")
        rows = self.rows(batch_size)
        return tuple(rows[i : i + max_batch_size] for i in range(0, len(rows), max_batch_size))

    def keep_mask(
        self,
        batch_size: int = 1,
        num_blocks: int = NUM_BLOCKS,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Build the CPU ``[perturbation, block, row]`` mask: 1 keeps the site, 0 perturbs it."""
        rows = self.rows(batch_size)
        mask = torch.ones(len(PERTURBATIONS), num_blocks, len(rows), dtype=dtype, device="cpu")
        for i, guidance_pass in enumerate(self.passes):
            samples = slice(i * batch_size, (i + 1) * batch_size)
            for perturbation in guidance_pass.perturbations:
                kind = PERTURBATIONS.index(perturbation.kind)
                blocks = range(num_blocks) if perturbation.blocks is None else perturbation.blocks
                for block in blocks:
                    # ``num_blocks`` can be smaller than the model that the parameters allow.
                    _require(
                        0 <= block < num_blocks,
                        f"{perturbation.kind} block {block} is outside [0, {num_blocks})",
                    )
                    mask[kind, block, samples] = 0
        return mask


def plan_guidance(
    video: GuidanceParams,
    audio: GuidanceParams,
    step_index: int,
    force_uncond_pass: bool = False,
) -> GuidancePlan:
    """Plan one step's passes for a call that denoises both streams.

    The streams share every pass, so a pass runs when either stream needs it. Only the ``ptb``
    perturbations are per stream. ``force_uncond_pass`` runs ``uncond`` even at CFG 1; the
    one-stage pipeline leaves it off.
    """
    _require(step_index >= 0, f"step_index must not be negative, got {step_index}")
    video_enabled, audio_enabled = not video.skips(step_index), not audio.skips(step_index)

    passes: list[GuidancePass] = []
    if video_enabled or audio_enabled:
        passes.append(GuidancePass("cond"))
        if video.needs_uncond or audio.needs_uncond or force_uncond_pass:
            passes.append(GuidancePass("uncond", negative_context=True))
        stg = tuple(
            Perturbation(kind, params.stg_blocks)
            for kind, params in zip(PERTURBATIONS[:2], (video, audio))
            if params.needs_ptb
        )
        if stg:
            passes.append(GuidancePass("ptb", perturbations=stg))
        if video.needs_mod or audio.needs_mod:
            both_directions = tuple(Perturbation(kind) for kind in PERTURBATIONS[2:])
            passes.append(GuidancePass("mod", perturbations=both_directions))
    return GuidancePlan(step_index, tuple(passes), video_enabled, audio_enabled, force_uncond_pass)


def check_one_stage_plan(plan: GuidancePlan) -> None:
    """Reject a plan that differs from the P0 one-stage plan of its step, naming the first mismatch.

    A plan does not hold the guidance scales, so CFG 5 and 2 in place of 3 and 7 pass too. The
    caller must also compare its parameters with ``ONE_STAGE_VIDEO_GUIDANCE`` and
    ``ONE_STAGE_AUDIO_GUIDANCE``.
    """
    expected = plan_guidance(ONE_STAGE_VIDEO_GUIDANCE, ONE_STAGE_AUDIO_GUIDANCE, plan.step_index)
    for i, (actual_pass, expected_pass) in enumerate(zip(plan.passes, expected.passes)):
        _require(
            actual_pass == expected_pass, f"pass {i} is {actual_pass}, expected {expected_pass}"
        )
    _require(
        plan.pass_ids == expected.pass_ids,
        f"passes are {plan.pass_ids}, expected {expected.pass_ids}",
    )
    _require(plan == expected, f"plan is {plan}, expected {expected}")
