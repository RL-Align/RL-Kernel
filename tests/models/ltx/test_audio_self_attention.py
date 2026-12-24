# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 audio self-attention (RFC #1208 row 13).

Audio runs row 12's code with 32 heads of 64 and one position axis, so these tests give row 12's
``_check_*`` helpers an audio site: the released clip has 126 tokens, the reduced one 51. Tests that
only audio needs compare the time of each token with exact fractions, and read row 05's keep-mask.
Set ``LTX2_REF`` to also compare bits with the pinned code. The GPU tests need row 07's approved
card; ``-s`` shows the ratios.
"""

from __future__ import annotations

import functools
import math

import pytest
import torch

from rl_engine.models.ltx import guidance, rope, strict_probe
from rl_engine.models.ltx.attention import AUDIO_HEADS
from rl_engine.models.ltx.rope import middle_positions
from rl_engine.models.ltx.strict_profile import check_strict_run, record_routes
from tests.models.ltx import test_attention_qk_gate as row11
from tests.models.ltx import test_strict_cuda_profile as row07
from tests.models.ltx import test_video_self_attention as row12
from tests.models.ltx.test_attention_qk_gate import BF16, FP32, _environment  # noqa: F401
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits
from tests.models.ltx.test_strict_cuda_profile import needs_approved_gpu, needs_newer_torch

SITES = {n: row12.Site(AUDIO_HEADS, rope.TIME_ROTARY, (1, 8, n, 16)) for n in (126, 51)}
on_both_lengths = row12.on_sites([126, 51], [126, 51])
both_dtypes = pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])


# --- time ---------------------------------------------------------------------------------------


def _of_next_token(x):
    return torch.cat([x[:, :, 1:], x[:, :, -1:] + 0.04], 2)


def _of_previous_token(x):
    """The first token keeps its own time."""
    return torch.cat([x[:, :, :1], x[:, :, :-1]], 2)


def _without_causal_first_token(x):
    """Every token covers 0.04 s, also the first one."""
    edges = torch.arange(x.shape[2] + 1, device=x.device) * 0.04
    return torch.stack([edges[:-1], edges[1:]], -1)[None, None]


WRONG_TIMES = {
    "time of the next token": _of_next_token,
    "time of the previous token": _of_previous_token,
    "no causal first token": _without_causal_first_token,
}


def _wrong_angles(site):
    """After the first token, the last frequency makes exactly 10 turns per token, so its cos hides
    a shift by one token. The checks therefore cover the times and the angles of all frequencies."""
    wrong = {name: lambda x, f=f: site.angles(f(x)) for name, f in WRONG_TIMES.items()}
    return wrong | {"start, not middle": lambda x: site.angles(x[..., :1].expand_as(x))}


def test_time_layout_has_the_pinned_values():
    """``audio_positional_embedding_max_pos`` is [20] and ``positional_embedding_theta`` 10000 in
    ``model_configurator.py`` at c3a7efb. Without ``LTX2_REF`` only this test compares them. The
    others take both from the site, so a wrong value would also change what they expect.

    The last of 126 tokens covers 4.97 s to 5.01 s.
    """
    angles = SITES[126].angles(SITES[126].positions("cpu"))[0, -1, [0, -1]]
    slowest = (2 * 4.99 / 20 - 1) * math.pi / 2
    expected = torch.tensor([slowest, 10000 * slowest], dtype=torch.float64)
    row12._assert_in_tier("angles", [row12._scaled_ratio(x, y) for x, y in zip(angles, expected)])


def test_base_grid_is_correctly_rounded():
    row12._check_base_grid(SITES[126])


@on_both_lengths
def test_time_indices_match_exact_fractions(device, site):
    positions, exact = SITES[site].positions(device), SITES[site].exact_middle(device)

    def ratios(positions):
        middle = middle_positions(positions)
        return [row12._scaled_ratio(middle[..., i], exact[..., i]) for i in range(site)]

    assert exact[0, 0, :2].tolist() == pytest.approx([0.005, 0.03], rel=1e-6)
    row12._assert_in_tier("all tokens", [row12._scaled_ratio(middle_positions(positions), exact)])
    missed = [row11._missed(ratios(change(positions))) for change in WRONG_TIMES.values()]
    tokens = list(range(site))
    assert missed == [tokens, tokens[1:], tokens]


@on_both_lengths
def test_table_matches_fp64(device, site):
    row12._check_table(device, SITES[site], _wrong_angles(SITES[site]))


@on_both_lengths
def test_shifted_time_index_fails_before_attention(device, site):
    """The shifted positions have the right shape and dtype, so only values can stop the run."""
    site = SITES[site]
    module, positions = row12._module(site, device, BF16), site.positions(device)
    hidden, _ = row12._inputs(site, device, BF16)

    def staged(positions):
        ratio = row12._scaled_ratio(middle_positions(positions), site.exact_middle(device))
        if row11._missed([ratio]):
            raise row11._BoundaryFailure("time index", ratio)
        module(hidden, rope.rotary_table(site.angles(positions), site.heads, BF16))

    with record_routes() as recorder:
        staged(positions)
    assert recorder.attention_batches == [1]
    for shifted in (_of_next_token, _of_previous_token):
        with record_routes() as recorder, pytest.raises(row11._BoundaryFailure, match="time index"):
            staged(shifted(positions))
        assert recorder.attention_batches == []


# --- the rotation and the module ----------------------------------------------------------------


def _one_token_late(site):
    return _wrong_angles(SITES[site])["time of the previous token"]


@both_dtypes
@on_both_lengths
def test_rotation_meets_its_tier(device, site, dtype):
    """For Gaussian values, as in row 12."""
    row12._check_rotation(device, SITES[site], dtype, _one_token_late(site))


@pytest.mark.parametrize("site", SITES)
def test_module_meets_the_fp32_tier(site):
    """The output and all 13 gradients."""
    row12._check_module("cpu", SITES[site], FP32, _one_token_late(site))


@needs_approved_gpu
@pytest.mark.parametrize("site", SITES)
def test_projections_meet_their_tier(site):
    """The BF16 value and gradients of each linear, on what it received inside the module."""
    row12._check_projections(SITES[site])


@needs_approved_gpu
@pytest.mark.parametrize("site", SITES)
def test_cuda_module(site):
    """The BF16 output and hidden-state gradient, as a check of these fixed inputs only.

    The gradients of the weights are only printed, and some miss the tier here. The test above
    grades those of the linears.
    """
    checks = {"graded": ["output", "hidden"]}
    row12._check_module("cuda", SITES[site], BF16, _one_token_late(site), **checks)


# --- the perturbed pass -------------------------------------------------------------------------

STG = guidance.GuidanceParams(stg_scale=1.0, modality_scale=3.0, stg_blocks=(28,))
NO_STG = guidance.GuidanceParams(modality_scale=3.0)
ONE_STAGE = guidance.ONE_STAGE_VIDEO_GUIDANCE, guidance.ONE_STAGE_AUDIO_GUIDANCE
VIDEO_ROW, AUDIO_ROW, *AV_ROWS = range(len(guidance.PERTURBATIONS))


@pytest.mark.parametrize(
    "streams, perturbed",
    [
        (ONE_STAGE, [VIDEO_ROW, AUDIO_ROW]),
        ((NO_STG, STG), [AUDIO_ROW]),
        ((STG, NO_STG), [VIDEO_ROW]),
    ],
    ids=["one-stage", "audio-only", "video-only"],
)
def test_audio_perturbation_touches_only_audio_self_attention(streams, perturbed):
    """Each pass alone, with the audio row of row 05's mask for block 28."""
    assert guidance.PERTURBATIONS[AUDIO_ROW] == "audio_self_attn_value_passthrough"
    plan = guidance.plan_guidance(*streams, step_index=0)
    mask, expected_mask = plan.keep_mask(), torch.ones(4, 48, len(plan.passes), dtype=BF16)
    # STG leaves the AV rows at 1. Only the modality pass turns AV attention off.
    expected_mask[perturbed, 28, plan.pass_ids.index("ptb")] = 0
    expected_mask[AV_ROWS, :, plan.pass_ids.index("mod")] = 0
    assert torch.equal(mask, expected_mask)

    site = SITES[51]
    module, table = row12._module(site, "cpu", FP32), site.table("cpu", FP32)
    hidden, cotangent = row12._inputs(site, "cpu", FP32)
    run = functools.partial(row12._module_outcome, module, hidden, cotangent, table=table)
    unperturbed = run()
    only_v = row12._oracle_outcome(module, site.heads, hidden, cotangent, table, keep=[0])

    def passes_values(row, column):
        """Whether V replaces the attention output. If not, no bit may change."""
        with record_routes() as recorder:
            actual = run(keep=mask[row, 28, [column]])
        if recorder.attention_batches:
            assert recorder.attention_batches == [1]
            assert all(_same_bits(x, unperturbed[name]) for name, x in actual.items())
            return False
        row12._assert_in_tier("V only", list(row12._module_ratios(actual, only_v).values()))
        return True

    wanted = [name == "ptb" and AUDIO_ROW in perturbed for name in plan.pass_ids]
    columns = range(len(wanted))
    assert [passes_values(AUDIO_ROW, i) for i in columns] == wanted
    # The video row gives another result as soon as only one stream has STG.
    from_video_row = [passes_values(VIDEO_ROW, i) for i in columns]
    assert (from_video_row != wanted) == (len(perturbed) == 1)


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("keep", [[0], [1, 0]], ids=str)
def test_perturbed_sample_passes_its_values(site, keep):
    row12._check_perturbed(SITES[site], torch.tensor(keep, dtype=BF16))


@pytest.mark.parametrize("zeros", [False, True], ids=["plain", "negative-zeros"])
@on_both_lengths
def test_mixed_batch_keeps_the_all_perturbed_bits(device, site, zeros):
    """Against the same two samples with keep ``[0, 0]``. As in row 12, no sample is compared with a
    run of that sample alone, because the linears depend on the number of rows."""
    for dtype in row12.DTYPES[device]:
        row12._check_mixed_batch(device, SITES[site], dtype, zeros)


@both_dtypes
@pytest.mark.parametrize("samplewise", [False, True], ids=["B T D", "B 1 D"])
@on_both_lengths
def test_gated_residual_meets_its_tier(device, site, samplewise, dtype):
    gate_shape = (1 if samplewise else site, AUDIO_HEADS.width)
    row12._check_residual(device, SITES[site], dtype, gate_shape)


@pytest.mark.parametrize("keep", [None, [0], [1, 0]], ids=str)
@on_both_lengths
def test_callers_tensors_are_unchanged(device, site, keep):
    keep = None if keep is None else torch.tensor(keep, dtype=BF16)
    row12._check_inputs_are_unchanged(device, SITES[site], keep)


# --- the pinned code and recorded runs ----------------------------------------------------------


@needs_newer_torch
@on_both_lengths
def test_live_reference_matches_table_bits(ltx_ref, device, site):  # noqa: F811
    """The pinned configurator chooses ``max_pos`` and ``theta``."""
    row12._check_table_bits("audio", device, SITES[site])


@needs_newer_torch
@on_both_lengths
def test_live_reference_matches_bits(ltx_ref, device, site):  # noqa: F811
    for dtype in row12.DTYPES[device]:
        row12._check_module_bits(device, SITES[site], dtype, gated=True)


@needs_approved_gpu
@pytest.mark.parametrize("site", SITES)
def test_cuda_run_records_its_kernels(site):
    row12._check_recorded_run(SITES[site])
    module, table = row12._module(SITES[site], "cuda", BF16), SITES[site].table("cuda", BF16)
    hidden, cotangent = row12._inputs(SITES[site], "cuda", BF16)
    masked = functools.partial(module, table=table, mask=row12._bias(SITES[site], "cuda", BF16))
    with record_routes() as recorder:
        strict_probe.run_probe("masked", masked, [hidden], ["BTD"], cotangent, "BTD")
    routes = row12.LINEAR_ROUTES + row11.NORM_ROUTES + row11.MASKED_ROUTES
    check_strict_run(row07.manifest(recorder.runtime()), routes)
