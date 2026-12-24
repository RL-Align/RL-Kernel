# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the LTX-2.5 guidance pass plan (RFC #1208 row 05).

To also compare against the reference planner, point ``LTX2_REF`` at a checkout of
Lightricks/LTX-2 at ``PINNED_COMMIT`` with its ltx-pipelines dependencies installed.
"""

from __future__ import annotations

import collections
import itertools
import os
import pathlib
import subprocess
from dataclasses import replace

import pytest
import torch

from rl_engine.models.ltx.guidance import (
    NUM_BLOCKS,
    ONE_STAGE_AUDIO_GUIDANCE,
    ONE_STAGE_VIDEO_GUIDANCE,
    PASS_IDS,
    PERTURBATIONS,
    GuidanceParams,
    GuidancePlanError,
    Perturbation,
    check_one_stage_plan,
    plan_guidance,
)

PINNED_COMMIT = "c3a7efb18256cba2d76cc32f5b47811d7c9ad642"
VIDEO, AUDIO = ONE_STAGE_VIDEO_GUIDANCE, ONE_STAGE_AUDIO_GUIDANCE
VIDEO_STG, AUDIO_STG, SKIP_A2V, SKIP_V2A = PERTURBATIONS
NEUTRAL = GuidanceParams()


def _count_model_calls(plan, batch_size=1, max_batch_size=1):
    """Stand in for the transformer: run each microbatch and count what each row executes."""
    mask = plan.keep_mask(batch_size)
    calls, counts, row = [], collections.defaultdict(collections.Counter), 0
    for microbatch in plan.microbatches(batch_size, max_batch_size):
        calls.append(microbatch)
        for pass_id, sample in microbatch:
            for block, kind in itertools.product(range(NUM_BLOCKS), range(len(PERTURBATIONS))):
                if mask[kind, block, row] == 0:
                    counts[pass_id, sample][PERTURBATIONS[kind]] += 1
            row += 1
    assert row == mask.shape[-1]
    return calls, counts


def test_one_stage_defaults():
    shared = dict(stg_scale=1.0, modality_scale=3.0, rescale_scale=0.7, stg_blocks=(28,))
    assert VIDEO == GuidanceParams(cfg_scale=3.0, **shared)
    assert AUDIO == GuidanceParams(cfg_scale=7.0, **shared)


def test_one_stage_step_calls_the_model_once_per_pass_in_order():
    plan = plan_guidance(VIDEO, AUDIO, step_index=0)
    calls, counts = _count_model_calls(plan)
    assert calls == [(("cond", 0),), (("uncond", 0),), (("ptb", 0),), (("mod", 0),)]
    assert [p.negative_context for p in plan.passes] == [False, True, False, False]
    assert counts == {
        ("ptb", 0): {VIDEO_STG: 1, AUDIO_STG: 1},
        ("mod", 0): {SKIP_A2V: 48, SKIP_V2A: 48},
    }
    mask = plan.keep_mask()
    assert mask.dtype == torch.bfloat16 and mask.shape == (4, 48, 4)
    assert (mask[:2, 28, PASS_IDS.index("ptb")] == 0).all()


def test_one_stage_plan_is_the_same_for_all_30_steps():
    for step in range(30):
        plan = plan_guidance(VIDEO, AUDIO, step)
        check_one_stage_plan(plan)
        assert plan.pass_ids == PASS_IDS and plan.video_enabled and plan.audio_enabled


@pytest.mark.parametrize(
    "neutral, dropped",
    [({"cfg_scale": 1.0}, "uncond"), ({"stg_scale": 0.0}, "ptb"), ({"modality_scale": 1.0}, "mod")],
)
def test_pass_is_dropped_only_when_both_streams_are_neutral(neutral, dropped):
    video, audio = replace(VIDEO, **neutral), replace(AUDIO, **neutral)
    assert plan_guidance(video, AUDIO, 0).pass_ids == PASS_IDS
    assert plan_guidance(VIDEO, audio, 0).pass_ids == PASS_IDS
    expected = tuple(p for p in PASS_IDS if p != dropped)
    assert plan_guidance(video, audio, 0).pass_ids == expected


def test_neutral_guidance_runs_only_cond():
    assert plan_guidance(NEUTRAL, NEUTRAL, 0).pass_ids == ("cond",)


def test_stg_perturbs_only_streams_with_a_nonzero_scale():
    no_video_stg = plan_guidance(replace(VIDEO, stg_scale=0.0), AUDIO, 0)
    no_audio_stg = plan_guidance(VIDEO, replace(AUDIO, stg_scale=0.0), 0)
    assert no_video_stg.passes[2].perturbations == (Perturbation(AUDIO_STG, (28,)),)
    assert no_audio_stg.passes[2].perturbations == (Perturbation(VIDEO_STG, (28,)),)


@pytest.mark.parametrize("active", ["video", "audio"])
def test_modality_isolation_always_skips_both_directions(active):
    only = GuidanceParams(modality_scale=3.0)
    streams = (only, NEUTRAL) if active == "video" else (NEUTRAL, only)
    plan = plan_guidance(*streams, 0)
    assert plan.pass_ids == ("cond", "mod")
    assert plan.passes[1].perturbations == (Perturbation(SKIP_A2V), Perturbation(SKIP_V2A))


def test_call_is_dropped_only_when_both_streams_skip():
    video, audio = replace(VIDEO, skip_step=1), replace(AUDIO, skip_step=2)
    plans = [plan_guidance(video, audio, step) for step in range(6)]
    assert [(p.video_enabled, p.audio_enabled) for p in plans] == [
        (True, True),
        (False, False),
        (True, False),
        (False, True),
        (True, False),
        (False, False),
    ]
    # A half-skipped step still runs every pass, with the skipped stream disabled.
    assert [len(_count_model_calls(p)[0]) for p in plans] == [4, 0, 4, 4, 4, 0]
    assert plans[1].keep_mask().shape == (4, 48, 0)


def test_forced_uncond_pass_is_recorded():
    plan = plan_guidance(NEUTRAL, NEUTRAL, 0, force_uncond_pass=True)
    assert plan.pass_ids == ("cond", "uncond") and plan.force_uncond_pass
    forced = plan_guidance(VIDEO, AUDIO, 0, force_uncond_pass=True)
    assert forced.pass_ids == PASS_IDS
    with pytest.raises(GuidancePlanError, match="force_uncond_pass=True"):
        check_one_stage_plan(forced)


def test_samples_expand_within_each_pass():
    calls, counts = _count_model_calls(plan_guidance(VIDEO, AUDIO, 0), 2, max_batch_size=3)
    assert calls == [
        (("cond", 0), ("cond", 1), ("uncond", 0)),
        (("uncond", 1), ("ptb", 0), ("ptb", 1)),
        (("mod", 0), ("mod", 1)),
    ]
    assert set(counts) == {("ptb", 0), ("ptb", 1), ("mod", 0), ("mod", 1)}
    assert counts["ptb", 0] == counts["ptb", 1]


def test_stg_blocks_none_means_every_block():
    params = GuidanceParams(stg_scale=1.0, stg_blocks=None)
    assert (plan_guidance(params, NEUTRAL, 0).keep_mask()[0, :, 1] == 0).all()


def test_wrong_plans_are_rejected_at_the_first_bad_pass():
    plan = plan_guidance(VIDEO, AUDIO, 0)

    no_negative = plan_guidance(replace(VIDEO, cfg_scale=1.0), replace(AUDIO, cfg_scale=1.0), 0)
    with pytest.raises(GuidancePlanError, match="pass 1 is .*'ptb'.*'uncond'"):
        check_one_stage_plan(no_negative)

    positive_uncond = replace(plan.passes[1], negative_context=False)
    with pytest.raises(GuidancePlanError, match="pass 1 "):
        check_one_stage_plan(
            replace(plan, passes=(plan.passes[0], positive_uncond) + plan.passes[2:])
        )

    moved_stg = plan_guidance(replace(VIDEO, stg_blocks=(29,)), AUDIO, 0)
    with pytest.raises(GuidancePlanError, match=r"pass 2 .*29"):
        check_one_stage_plan(moved_stg)

    one_direction = replace(plan.passes[3], perturbations=(Perturbation(SKIP_A2V),))
    with pytest.raises(GuidancePlanError, match="pass 3 "):
        check_one_stage_plan(replace(plan, passes=plan.passes[:3] + (one_direction,)))

    with pytest.raises(GuidancePlanError, match="passes are"):
        check_one_stage_plan(replace(plan, passes=plan.passes[:3]))


def test_invalid_parameters_are_rejected():
    with pytest.raises(GuidancePlanError, match="at least one STG block"):
        GuidanceParams(stg_scale=1.0)
    with pytest.raises(GuidancePlanError, match="cfg_scale must be finite"):
        GuidanceParams(cfg_scale=float("nan"))
    with pytest.raises(GuidancePlanError, match="skip_step"):
        GuidanceParams(skip_step=-1)
    with pytest.raises(GuidancePlanError, match="step_index"):
        plan_guidance(VIDEO, AUDIO, -1)
    plan = plan_guidance(VIDEO, AUDIO, 0)
    with pytest.raises(GuidancePlanError, match="max_batch_size"):
        plan.microbatches(max_batch_size=0)
    with pytest.raises(GuidancePlanError, match="batch_size"):
        plan.rows(0)
    for block in (-1, NUM_BLOCKS, 28.0, "28"):
        for params in (VIDEO, NEUTRAL):  # also where the scale turns STG off
            with pytest.raises(GuidancePlanError, match=f"STG block {block!r} is not an integer"):
                replace(params, stg_blocks=(28, block))
    assert replace(VIDEO, stg_blocks=(0, NUM_BLOCKS - 1)).needs_ptb
    with pytest.raises(GuidancePlanError, match="block 28 is outside"):
        plan.keep_mask(num_blocks=28)


@pytest.fixture
def ltx_ref(monkeypatch):
    root = os.environ.get("LTX2_REF")
    if not root:
        pytest.skip("LTX2_REF does not point at a Lightricks/LTX-2 checkout")
    head = subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == PINNED_COMMIT
    for package in ("ltx-core", "ltx-pipelines"):
        monkeypatch.syspath_prepend(str(pathlib.Path(root) / "packages" / package / "src"))


def _reference_params(params: GuidanceParams):
    from ltx_core.components.guiders import MultiModalGuiderParams

    blocks = None if params.stg_blocks is None else list(params.stg_blocks)
    return MultiModalGuiderParams(
        cfg_scale=params.cfg_scale,
        stg_scale=params.stg_scale,
        stg_blocks=blocks,
        rescale_scale=params.rescale_scale,
        modality_scale=params.modality_scale,
        skip_step=params.skip_step,
    )


def test_live_reference_params_and_perturbation_order(ltx_ref, tmp_path):
    from ltx_core.guidance.perturbations import PerturbationType
    from ltx_pipelines.utils.constants import detect_params
    from safetensors.torch import save_file

    header = tmp_path / "header.safetensors"
    save_file({"x": torch.zeros(1)}, header, metadata={"model_version": "2.5.0"})
    params = detect_params(str(header))
    assert params.num_inference_steps == 30
    assert params.video_guider_params == _reference_params(VIDEO)
    assert params.audio_guider_params == _reference_params(AUDIO)
    assert [t.name for t in sorted(PerturbationType)] == [
        "SKIP_VIDEO_SELF_ATTN",
        "SKIP_AUDIO_SELF_ATTN",
        "SKIP_A2V_CROSS_ATTN",
        "SKIP_V2A_CROSS_ATTN",
    ]


@pytest.mark.parametrize("batch_size, max_batch_size", [(1, 1), (2, 1), (2, 3), (1, 8)])
def test_live_reference_makes_the_planned_calls(ltx_ref, batch_size, max_batch_size):
    """Compare every model call over all on/off scale, skip and forced-uncond combinations."""
    from ltx_core.batch_split import BatchSplitAdapter
    from ltx_core.components.guiders import MultiModalGuider
    from ltx_core.types import DenoiseMask, LatentState
    from ltx_pipelines.utils.denoisers import GuidedDenoiser

    calls = []

    class CountingModel(torch.nn.Module):
        num_blocks = NUM_BLOCKS

        def forward(self, video, audio, perturbations):
            calls.append((video, audio, perturbations.block_masks.clone()))
            return video.latent, audio.latent

    def state(tokens):
        # Each sample's latent holds its index, so a call shows which samples it carries.
        samples = torch.arange(batch_size, dtype=torch.bfloat16).reshape(-1, 1, 1)
        latent = samples.expand(batch_size, tokens, 4).clone()
        mask = DenoiseMask(torch.ones(batch_size, tokens, 1)).compact(torch.device("cpu"))
        return LatentState(latent, mask, torch.zeros(batch_size, 1, tokens, 2), latent.clone())

    def context(value):
        return torch.full((batch_size, 1, 1), float(value))

    model = BatchSplitAdapter(CountingModel(), max_batch_size=max_batch_size)
    states, sigmas = (state(3), state(2)), torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0])
    scales = [
        GuidanceParams(cfg_scale=cfg, stg_scale=stg, modality_scale=mod, stg_blocks=(28,))
        for cfg, stg, mod in itertools.product((1.0, 3.0), (0.0, 1.0), (1.0, 3.0))
    ]
    seen = set()
    for video, audio, skips, force in itertools.product(
        scales, scales, ((0, 0), (1, 0), (0, 2), (1, 2)), (False, True)
    ):
        video, audio = replace(video, skip_step=skips[0]), replace(audio, skip_step=skips[1])
        denoiser = GuidedDenoiser(
            MultiModalGuider(_reference_params(video), context(-1)),
            MultiModalGuider(_reference_params(audio), context(-2)),
            force_uncond_pass=force,
        )
        # Skip patterns 1 and 2 repeat every six steps.
        for step in range(6 if any(skips) else 1):
            calls.clear()
            denoiser(model, *states, sigmas, step, context(1), context(2))
            plan = plan_guidance(video, audio, step, force)
            planned = plan.microbatches(batch_size, max_batch_size)
            assert len(calls) == len(planned), plan
            negative = {p.pass_id: p.negative_context for p in plan.passes}
            for (video_in, audio_in, _), rows in zip(calls, planned):
                assert (video_in.enabled, audio_in.enabled) == (
                    plan.video_enabled,
                    plan.audio_enabled,
                )
                signs = [-1.0 if negative[pass_id] else 1.0 for pass_id, _ in rows]
                assert video_in.context.flatten().tolist() == signs
                assert audio_in.context.flatten().tolist() == [2 * s for s in signs]
                assert video_in.latent[:, 0, 0].tolist() == [sample for _, sample in rows]
                assert audio_in.latent[:, 0, 0].tolist() == [sample for _, sample in rows]
            if calls:
                mask = torch.cat([call[2] for call in calls], dim=2)
                expected = plan.keep_mask(batch_size)
                assert mask.dtype == expected.dtype and torch.equal(mask, expected)
            seen.add(plan.pass_ids)
    # Both-skipped steps, and every subset of the optional passes.
    assert len(seen) == 1 + 2**3
