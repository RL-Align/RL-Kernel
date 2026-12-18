# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``h3_image_ablation_overlay`` (RFC #738): one ablation at a time on the image pipeline.

Tiny random models (the ``phase_b_image_full_chain`` test models) stand in for the released
weights; the released-weight run is ``tools/validation/models/h3_image_ablation.py``. Pins:

* the registry covers I1-I24 and the reused RFC #420 rows A0-A7 / C0-C2, and every row has
  arms or says why not;
* a spec names exactly one known arm: unknown rows and arms, rows without arms and
  combinations are refused; a run is labelled ``ablation(<row>:<arm>)``, never ``R/R``;
* with no ablation the overlay reproduces ``full_chain.run_chain`` bit for bit (A0), with every
  strict guard passing, and an ablated run leaves no state behind;
* each arm that runs here moves the checkpoint its factor feeds first, and the strict guards
  that refuse it are recorded; guard arms are refused by the strict contract.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.models.minimax_h3_image import full_chain as fc
from rl_engine.models.minimax_h3_image import image_vae as iv
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.validation.models import h3_image_ablation as ab

pytest.importorskip("diffusers.modular_pipelines.minimax_h3_image.before_denoise")
sys.path.insert(0, str(Path(__file__).parent))

import test_h3_image_full_chain as chain_tests  # noqa: E402

T2I, UPSCALED, EDIT = chain_tests.T2I, chain_tests.UPSCALED, chain_tests.EDIT2
REQUESTS = {"t2i": T2I, "upscaled": UPSCALED, "edit": EDIT}


def _ctx() -> ab.AblationContext:
    transformer, vae = chain_tests._models("cpu")
    return ab.AblationContext(
        vae_contract=iv.ImageVAEContract(vae, require_release=False),
        denoiser=fc.DiffusersTransformerDenoiser(transformer),
        device="cpu",
    )


_STRICT: dict[str, ab.AblationRun] = {}


def _strict(request: fc.ImageRequest) -> ab.AblationRun:
    key = next(name for name, r in REQUESTS.items() if r is request)
    if key not in _STRICT:
        _STRICT[key] = ab.run(request, chain_tests._text(request, "cpu"), _ctx())
    return _STRICT[key]


# --- registry and parsing ----------------------------------------------------------------------


def test_registry_covers_the_rfc_matrix() -> None:
    assert [r for r in ab.ROWS if r.startswith("I")] == list(ab.IMAGE_ROWS)
    assert [r for r in ab.ROWS if not r.startswith("I")] == list(ab.H3_ROWS)
    for name, row in ab.ROWS.items():
        assert row.arms or row.not_runnable or row.covered_by, name
        for arm in row.arms.values():
            assert arm.kind in ("run", "guard") and arm.needs in ("", "strict", "text")
    body = ab.registry()
    assert body["sha256"] == ab.registry()["sha256"]


@pytest.mark.parametrize("spec", [None, "", "  "])
def test_empty_spec_is_the_strict_run(spec) -> None:
    assert ab.ImageAblation.parse(spec) is None


def test_parse_one_arm() -> None:
    a = ab.ImageAblation.parse(" I5:round64 ")
    assert a == ab.ImageAblation("I5", "round64")
    assert a.label == "ablation(I5:round64)"
    assert a.artifact()["expected_first_drift"] == "latent geometry/layout"


@pytest.mark.parametrize(
    "spec, match",
    [
        ("I5:round64,I3:generic", "one ablation at a time"),
        ("I5:round64;I5:round16", "one ablation at a time"),
        ("I5", "<row>:<arm>"),
        ("I5:", "<row>:<arm>"),
        ("I99:x", "unknown ablation row"),
        ("I5:round17", "has arms"),
        ("A5:cache", "no runnable arm"),
        ("C1:batch", "no runnable arm"),
        ("A0:replay", "no runnable arm"),
    ],
)
def test_parse_refuses(spec, match) -> None:
    with pytest.raises(ab.AblationError, match=match):
        ab.ImageAblation.parse(spec)


def test_guard_arms_do_not_run_and_task_arms_check_the_task() -> None:
    with pytest.raises(ab.AblationError, match="guard arm"):
        ab.run(T2I, chain_tests._text(T2I, "cpu"), _ctx(), ab.ImageAblation("I2", "missing"))
    with pytest.raises(ab.NotApplicable, match="applies to"):
        ab.run(T2I, chain_tests._text(T2I, "cpu"), _ctx(), ab.ImageAblation("I14", "all_rows"))
    with pytest.raises(ab.NotApplicable, match="strict transformer"):
        ab.run(T2I, chain_tests._text(T2I, "cpu"), _ctx(), ab.ImageAblation("A2", "native_qk_norm"))


# --- A0: the overlay off is the strict chain ---------------------------------------------------


@pytest.mark.parametrize("request_", [T2I, UPSCALED, EDIT], ids=["t2i", "upscaled", "edit2"])
def test_strict_run_equals_run_chain(request_) -> None:
    ctx = _ctx()
    text = chain_tests._text(request_, "cpu")
    chain = fc.run_chain(
        request_, text, vae_contract=ctx.vae_contract, denoiser=ctx.denoiser, device="cpu"
    )
    ours = _strict(request_)
    assert ours.case_id == "R/R" and ours.label == "R/R" and ours.refused is None
    assert set(ours.guards.values()) == {"pass"}
    result = ab.strict_equal(ours, chain.artifact)
    assert result["equal"], result
    assert torch.equal(ours.output, chain.output)
    again = ab.run(request_, text, ctx)
    assert ab.compare(ours, again)["changed"] == []


def test_ablated_runs_leave_no_state_behind() -> None:
    ctx = _ctx()
    vae = ctx.vae_contract.vae
    before = (vae.use_tiling, vae.tile_sample_min_overlap_height, iv.normalize_pixels)
    text = chain_tests._text(EDIT, "cpu")
    for arm in ("I16:untiled", "I16:overlap_half", "I17:minus1_1", "I18:round", "I15:none"):
        ab.run(EDIT, text, ctx, ab.ImageAblation.parse(arm))
    assert (vae.use_tiling, vae.tile_sample_min_overlap_height, iv.normalize_pixels) == before
    ctx.vae_contract.check_state()
    assert ab.compare(_strict(EDIT), ab.run(EDIT, text, ctx))["changed"] == []


# --- arms --------------------------------------------------------------------------------------

# (request, arm) -> first checkpoint that moves, and the strict guard that refuses it (if any)
EXPECTED = {
    ("t2i", "I1:previous"): ("step.1.velocity", "trajectory_recorder"),
    ("t2i", "I1:next"): ("step.0.velocity", "trajectory_recorder"),
    ("t2i", "I1:shared"): ("step.1.velocity", "trajectory_recorder"),
    ("t2i", "I3:generic"): ("schedule.sigmas", "released_schedule"),
    ("t2i", "I3:shifted"): ("schedule.sigmas", "released_schedule"),
    ("t2i", "I4:x0_blend"): ("step.0.latent", None),
    ("t2i", "I4:sample_dtype"): ("step.0.latent", None),
    ("upscaled", "I5:round64"): ("media_preprocess", "canvas_contract"),
    ("upscaled", "I6:no_min_area"): ("media_preprocess", "canvas_contract"),
    ("t2i", "I7:channel_last"): ("reference_conditioning.image_rows", None),
    ("t2i", "I8:unscaled"): ("packed_layout.position_ids", None),
    ("t2i", "I15:scalar"): ("decode.canvas_uint8", None),
    ("t2i", "I15:none"): ("decode.canvas_uint8", None),
    ("t2i", "I16:untiled"): ("decode.canvas_uint8", None),
    ("t2i", "I17:minus1_1"): ("decode.canvas_uint8", None),
    ("t2i", "I18:round"): ("decode.canvas_uint8", None),
    ("upscaled", "I18:resize_float"): ("resize.output_uint8", None),
    ("t2i", "I20:flip_text_row"): ("packed_layout.token_tags", None),
    ("t2i", "I21:next_index"): ("step.0.timestep_table", None),
    ("t2i", "A1:bump_target_h"): ("packed_layout.position_ids", None),
    ("edit", "I1:next"): ("step.0.velocity", "trajectory_recorder"),
    ("edit", "I7:channel_last"): ("reference_conditioning.reference_rows", None),
    ("edit", "I9:swap_vae"): ("media_preprocess", None),
    ("edit", "I10:target_geometry"): ("media_preprocess", None),
    ("edit", "I11:fp32_sample"): ("reference_encode.0", None),
    ("edit", "I12:refs_first"): ("reference_conditioning.target_noise", "draw_order"),
    ("edit", "I13:clean"): ("reference_conditioning.reference_rows", None),
    ("edit", "I14:all_rows"): ("step.0.reference_rows", "fixed_reference_rows"),
    ("edit", "I15:none"): ("reference_encode.0", None),
    ("edit", "I16:untiled"): ("reference_encode.0", None),
    ("edit", "I17:minus1_1"): ("reference_encode.0", None),
    ("edit", "I20:flip_vision_row"): ("packed_layout.token_tags", None),
    ("edit", "I21:shared"): ("step.0.timestep_table", None),
}


@pytest.mark.parametrize("name, spec", list(EXPECTED), ids=[f"{n}-{s}" for n, s in EXPECTED])
def test_arm_moves_its_factor_first(name, spec) -> None:
    request_ = REQUESTS[name]
    ablation = ab.ImageAblation.parse(spec)
    probe = ab.run(request_, chain_tests._text(request_, "cpu"), _ctx(), ablation)
    report = ab.compare(_strict(request_), probe)
    checkpoint, guard = EXPECTED[(name, spec)]
    assert probe.case_id == "ablation" and probe.label == ablation.label
    assert report["ran_to_end"], report["refused"]
    assert report["first_drift"]["checkpoint"] == checkpoint, report["first_drift"]
    if guard is None:
        assert guard not in report["strict_guards_refusing"]
    else:
        assert guard in report["strict_guards_refusing"], report["strict_guards_refusing"]
    assert probe.trajectory is None
    assert len(report["per_step"]) == 6


def test_rounding_to_16_is_refused_at_the_patch_grid() -> None:
    probe = ab.run(
        UPSCALED, chain_tests._text(UPSCALED, "cpu"), _ctx(), ab.ImageAblation("I5", "round16")
    )
    assert probe.refused is not None and probe.guards["canvas_contract"] != "pass"
    assert probe.output is None


def test_row_identity_of_a_reference_drift() -> None:
    probe = ab.run(
        EDIT, chain_tests._text(EDIT, "cpu"), _ctx(), ab.ImageAblation("I14", "all_rows")
    )
    drift = ab.compare(_strict(EDIT), probe)["first_drift"]
    assert drift["row"]["source_kind"] == "reference" and drift["row"]["reference_index"] == 0
    assert drift["row"]["modality_tag"] == 0


def test_text_variant_arms() -> None:
    edit_text = chain_tests._text(EDIT, "cpu")
    as_t2i = chain_tests._text(dataclasses.replace(EDIT, references=()), "cpu")
    probe = ab.run(EDIT, as_t2i, _ctx(), ab.ImageAblation("I23", "edit_as_t2i"))
    report = ab.compare(_strict(EDIT), probe)
    assert report["first_drift"]["checkpoint"] == "media_preprocess"
    assert probe.layout is not None and probe.layout.num_reference_rows == 0
    rewritten = dataclasses.replace(
        edit_text, prompt=EDIT.prompt + ", detailed", token_ids=[t + 1 for t in edit_text.token_ids]
    )
    probe = ab.run(EDIT, rewritten, _ctx(), ab.ImageAblation("I24", "rewrite"))
    assert ab.compare(_strict(EDIT), probe)["first_drift"]["checkpoint"] == "text.token_ids"
    with pytest.raises(ValueError, match="another prompt"):
        ab.run(EDIT, rewritten, _ctx(), ab.ImageAblation("I19", "no_labels"))


@pytest.mark.parametrize("spec", [a.label[9:-1] for a in ab.all_arms(kind="guard")])
def test_guard_arms_are_refused(spec) -> None:
    generator = torch.Generator().manual_seed(0)
    heads = ph.PDDHeads(
        [torch.randn(ph.HEAD_WIDTH, ph.HIDDEN, generator=generator) for _ in range(6)],
        [torch.randn(ph.HEAD_WIDTH, generator=generator) for _ in range(6)],
        sealed=False,
    )
    result = ab.guard_refusal(ab.ImageAblation.parse(spec), heads)
    assert result["refused"], result


def test_heads_view_and_cast() -> None:
    generator = torch.Generator().manual_seed(0)
    heads = ph.PDDHeads(
        [torch.randn(ph.HEAD_WIDTH, ph.HIDDEN, generator=generator) for _ in range(6)],
        [torch.randn(ph.HEAD_WIDTH, generator=generator) for _ in range(6)],
        sealed=False,
    )
    cast = ab.cast_heads(heads)
    assert not cast.sealed and cast.digests != heads.digests
    assert all(torch.equal(w, w.to(torch.bfloat16).float()) for w in cast.weights)
    assert [ab.head_for(ab.ImageAblation("I1", "next"), i) for i in range(6)] == [1, 2, 3, 4, 5, 5]
    assert [ab.head_for(ab.ImageAblation("I1", "previous"), i) for i in range(6)] == [
        0,
        0,
        1,
        2,
        3,
        4,
    ]
    assert [ab.head_for(None, i) for i in range(6)] == list(range(6))


@pytest.mark.parametrize("step", range(6))
@pytest.mark.parametrize("arm", ["x0_blend", "sample_dtype"])
def test_euler_probe_forms_are_the_released_update_up_to_rounding(arm, step) -> None:
    from rl_engine.models.minimax_h3_image import velocity_step as vs

    def update(ablation):
        sampler = vs.ImageVelocitySampler()
        sampler.step_index = step
        out = ab._update(sampler, step, velocity, rows.clone(), 8, ablation)
        assert sampler.step_index == step + 1
        return out

    generator = torch.Generator().manual_seed(4)
    rows = torch.randn(40, 96, generator=generator)
    velocity = torch.randn(1, 40, 96, generator=generator)
    strict, probe = update(None), update(ab.ImageAblation("I4", arm))
    assert torch.equal(probe[:8], rows[:8])  # references untouched
    torch.testing.assert_close(probe, strict, rtol=0, atol=1e-5 if arm == "x0_blend" else 5e-2)
