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
import importlib.util
import json
import sys
import types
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
    # the registry the published B200 and H100 evidence ran; change it on purpose only
    assert ab.registry()["sha256"] == REGISTRY_SHA256


REGISTRY_SHA256 = "1f52e6487f2cc3ad99bf7b75701abce758383bc96f03559c09dbb7f28c1721d4"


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
    for arm in ("I16:untiled", "I17:minus1_1", "I18:round", "I15:none"):
        assert ab.run(EDIT, text, ctx, ab.ImageAblation.parse(arm)).refused is None
    # the tiny VAE's overlap (8) halves to 4, not a whole latent: the arm fails here (it runs on
    # the released VAE), and must still restore the shared VAE
    with pytest.raises(ValueError, match="tile geometry must be multiples of 16"):
        ab.run(EDIT, text, ctx, ab.ImageAblation("I16", "overlap_half"))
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
    ("upscaled", "I8:torch_grid"): ("packed_layout.position_ids", None),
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


# run arms without an EXPECTED entry: where they are tested instead
ELSEWHERE = {
    "I5:round16": "test_rounding_to_16_is_refused_at_the_patch_grid",
    "I16:overlap_half": "test_ablated_runs_leave_no_state_behind",
    "I23:edit_as_t2i": "test_text_variant_arms",
    "I24:rewrite": "test_text_variant_arms",
}


def test_every_cpu_run_arm_has_a_first_drift_test() -> None:
    covered = {spec for _, spec in EXPECTED} | set(ELSEWHERE)
    # "strict" arms need the released kernels, the I19 texts the released text encoder (GPU runs)
    cpu = {a.label[9:-1] for a in ab.all_arms(kind="run") if a.arm_spec.needs != "strict"}
    assert cpu - {"I19:truncate64", "I19:no_labels"} <= covered, sorted(cpu - covered)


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
        assert report["strict_guards_refusing"] == {}
    else:
        assert guard in report["strict_guards_refusing"], report["strict_guards_refusing"]
    assert probe.trajectory is None
    assert len(report["per_step"]) == 6


def test_rounding_to_16_is_refused_at_the_patch_grid() -> None:
    probe = ab.run(
        UPSCALED, chain_tests._text(UPSCALED, "cpu"), _ctx(), ab.ImageAblation("I5", "round16")
    )
    assert probe.refused is not None and probe.guards["canvas_contract"] != "pass"
    assert probe.refused["by"] == "ValueError"
    assert "is not divisible by the 2x2 spatial patch" in probe.refused["message"]
    assert probe.output is None


@pytest.mark.parametrize("spec", ["I4:x0_blend", "I5:round16"])
@pytest.mark.parametrize("error", [RuntimeError, ValueError, TypeError, torch.OutOfMemoryError])
def test_an_error_that_is_no_declared_refusal_propagates(spec, error, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise error("not a refusal")

    monkeypatch.setattr(ab, "_prepare" if spec.startswith("I5") else "_update", broken)
    request_ = EDIT if spec.startswith("I5") else T2I
    with pytest.raises(error, match="not a refusal"):
        ab.run(request_, chain_tests._text(request_, "cpu"), _ctx(), ab.ImageAblation.parse(spec))


def test_a_broken_strict_check_is_not_a_refusal(monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise TypeError("broken check")

    monkeypatch.setattr(ab.pl, "validate", broken)
    with pytest.raises(TypeError, match="broken check"):
        ab.run(T2I, chain_tests._text(T2I, "cpu"), _ctx(), ab.ImageAblation("I8", "unscaled"))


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


def test_the_guard_arms() -> None:
    assert {a.label[9:-1] for a in ab.all_arms(kind="guard")} == set(GUARD_ERRORS)


@pytest.mark.parametrize("spec", [a.label[9:-1] for a in ab.all_arms(kind="guard")])
def test_guard_arms_are_refused(spec) -> None:
    generator = torch.Generator().manual_seed(0)
    heads = ph.PDDHeads(
        [torch.randn(ph.HEAD_WIDTH, ph.HIDDEN, generator=generator) for _ in range(6)],
        [torch.randn(ph.HEAD_WIDTH, generator=generator) for _ in range(6)],
        sealed=False,
    )
    result = ab.guard_refusal(ab.ImageAblation.parse(spec), heads)
    assert result["refused"] and result["by"] == GUARD_ERRORS[spec], result


GUARD_ERRORS = {
    "I2:missing": "HeadArtifactError",
    "I2:reordered": "HeadArtifactError",
    "I22:local_indices": "OutputGatherError",
    "I23:t2i_as_edit": "PresentationError",
}


def test_a_broken_guard_arm_is_not_a_refusal(monkeypatch) -> None:
    from rl_engine.models.minimax_h3_image import text_presentation as tp

    def broken(*args, **kwargs):
        raise AttributeError("broken guard")

    monkeypatch.setattr(tp, "present_edit", broken)
    with pytest.raises(AttributeError, match="broken guard"):
        ab.guard_refusal(ab.ImageAblation("I23", "t2i_as_edit"))
    with pytest.raises(ab.AblationError, match="not a guard arm"):
        ab.guard_refusal(ab.ImageAblation("I4", "x0_blend"))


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


# --- runner ------------------------------------------------------------------------------------


@pytest.fixture()
def tool(monkeypatch):
    path = Path(__file__).parents[3] / "tools/validation/models/h3_image_ablation.py"
    spec = importlib.util.spec_from_file_location("h3_image_ablation_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = _ctx()
    heads = types.SimpleNamespace(digests=ph.released_digests())
    fixtures = {
        "t2i_upscaled": {"request": T2I, "source": "test"},
        "edit_two_refs": {"request": EDIT, "source": "test"},
    }
    monkeypatch.setattr(module, "_Context", lambda root: types.SimpleNamespace(ab=ctx, heads=heads))
    monkeypatch.setattr(module, "_sync", lambda: None)
    monkeypatch.setattr(module.STEP_TOOL, "_chain_fixtures", lambda root: fixtures)
    monkeypatch.setattr(module.STEP_TOOL, "_environment", lambda: {"gpu": "test"})
    return module


def _tool_main(tool, monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["h3_image_ablation.py", *map(str, argv)])
    return tool.main()


def _texts(tool, out: Path) -> None:
    (out / "texts").mkdir(parents=True)
    for name, request_ in (("t2i_upscaled", T2I), ("edit_two_refs", EDIT)):
        tool._save_text(out / "texts" / f"{name}.strict.pt", chain_tests._text(request_, "cpu"), {})


def test_every_text_arm_has_a_text_variant(tool) -> None:
    needs = {a.label[9:-1] for a in ab.all_arms() if a.arm_spec.needs == "text"}
    assert set(tool.TEXT_VARIANTS) == needs


def test_runner_arms_of_the_other_task_and_failed_arms(tool, monkeypatch, tmp_path) -> None:
    _texts(tool, tmp_path)
    run = ("run", "--root", tmp_path, "--out", tmp_path, "--no-trace")
    arms = "I23:edit_as_t2i,I23:t2i_as_edit,I4:x0_blend"
    fixtures = ("--fixtures", "t2i_upscaled")
    assert _tool_main(tool, monkeypatch, *run, *fixtures, "--arms", arms) == 0
    row = json.loads((tmp_path / "shard-0of1.json").read_text())["fixtures"]["t2i_upscaled"]
    assert "applies to" in row["arms"]["I23:edit_as_t2i"]["not_applicable"]
    assert (tmp_path / "t2i_upscaled" / "I23_edit_as_t2i.json").exists()
    assert row["arms"]["I23:t2i_as_edit"]["guard"]["refused"]
    assert row["arms"]["I4:x0_blend"]["first_drift"]["checkpoint"] == "step.0.latent"

    strict_update = ab._update

    def out_of_memory(sampler, step, velocity, image_rows, r, ablation):
        if ablation is not None and ablation.is_("I4", "x0_blend"):
            raise torch.OutOfMemoryError("CUDA out of memory")
        return strict_update(sampler, step, velocity, image_rows, r, ablation)

    monkeypatch.setattr(ab, "_update", out_of_memory)
    arms = "I4:x0_blend,I4:sample_dtype"
    assert _tool_main(tool, monkeypatch, *run, *fixtures, "--arms", arms) == 1
    shard = json.loads((tmp_path / "shard-0of1.json").read_text())
    row = shard["fixtures"]["t2i_upscaled"]["arms"]
    assert not shard["ok"]
    assert row["I4:x0_blend"]["error"]["by"] == "OutOfMemoryError"
    assert "refused" not in row["I4:x0_blend"]
    assert row["I4:sample_dtype"]["ran_to_end"]  # the other arms still run
    assert _tool_main(tool, monkeypatch, "merge", "--out", tmp_path, *fixtures) == 1

    def broken_guard(ablation, heads=None):
        raise TypeError("broken guard")

    monkeypatch.setattr(ab, "guard_refusal", broken_guard)
    arms = "I23:t2i_as_edit,I24:rewrite,I8:unscaled"  # no I24 text was saved
    assert _tool_main(tool, monkeypatch, *run, *fixtures, "--arms", arms) == 1
    row = json.loads((tmp_path / "shard-0of1.json").read_text())["fixtures"]["t2i_upscaled"]
    assert row["arms"]["I23:t2i_as_edit"]["error"]["by"] == "TypeError"
    assert row["arms"]["I24:rewrite"]["error"]["by"] == "FileNotFoundError"
    assert row["arms"]["I8:unscaled"]["ran_to_end"]


@pytest.mark.parametrize("shard", ["0/0", "2/2", "3/2", "1", "a/b"])
def test_runner_refuses_a_bad_shard(tool, monkeypatch, tmp_path, shard) -> None:
    with pytest.raises(SystemExit, match="--shard"):
        _tool_main(
            tool, monkeypatch, "run", "--root", tmp_path, "--out", tmp_path, "--shard", shard
        )


def _shard(tool, k: int, n: int, name: str, **change) -> dict:
    digest = {"final_latent_sha256": "a", "decoded_sha256": "b"}
    arms = [f"arm-{name}-{i}" for i in range(n)]
    fixture = {"source": "s", "task": "t2i", "size": [1, 1], "strict": digest}
    fixture["selection"] = {"arms": arms, "trace": True}
    return {
        "contract_id": ab.CONTRACT_ID,
        "registry_sha256": ab.registry()["sha256"],
        "environment": {"gpu": "test"},
        "heads_released": True,
        "shard": f"{k}/{n}",
        "fixtures": {name: {**fixture, "arms": {arms[k]: {}}}},
        "ok": True,
        **change,
    }


def _merge(tool, monkeypatch, out: Path, shards: list[dict]) -> tuple[int, dict]:
    for old in out.glob("*.json"):
        old.unlink()
    for i, shard in enumerate(shards):
        (out / f"shard-{i}.json").write_text(json.dumps(shard))
    code = _tool_main(tool, monkeypatch, "merge", "--out", out)
    return code, json.loads((out / "summary.json").read_text())


def test_merge_needs_every_shard_of_one_setup(tool, monkeypatch, tmp_path) -> None:
    with pytest.raises(SystemExit, match="no shard"):
        _tool_main(tool, monkeypatch, "merge", "--out", tmp_path)
    t2i, edit = "t2i_upscaled", "edit_two_refs"
    full = [_shard(tool, 0, 1, t2i), _shard(tool, 0, 2, edit), _shard(tool, 1, 2, edit)]
    code, summary = _merge(tool, monkeypatch, tmp_path, full)
    assert code == 0 and summary["ok"] and "problems" not in summary
    assert len(summary["fixtures"][edit]["arms"]) == 2

    no_selection, no_row = _shard(tool, 1, 2, edit), _shard(tool, 1, 2, edit)
    del no_selection["fixtures"][edit]["selection"]  # a shard file of an older runner
    no_row["fixtures"][edit]["arms"].clear()
    cases = {
        f"{edit}: shard 1/2 does not record its --arms selection": [*full[:2], no_selection],
        f"{edit}: shard 1/2 has no row for ['arm-{edit}-1']": [*full[:2], no_row],
        f"{edit}: missing shards [1] of 2": full[:2],
        f"{t2i}: no shard": full[1:],
        "shards differ in environment": [
            *full[:2],
            _shard(tool, 1, 2, edit, environment={"gpu": "other"}),
        ],
        "shards differ in registry_sha256": [
            *full[:2],
            _shard(tool, 1, 2, edit, registry_sha256="x"),
        ],
        "the shards ran another registry than this checkout's": [
            {**s, "registry_sha256": "x"} for s in full
        ],
    }
    for problem, shards in cases.items():
        code, summary = _merge(tool, monkeypatch, tmp_path, shards)
        assert code == 1 and not summary["ok"]
        assert summary["problems"] == [problem]

    first_unreleased = [_shard(tool, 0, 1, t2i, heads_released=False), *full[1:]]
    code, summary = _merge(tool, monkeypatch, tmp_path, first_unreleased)
    assert code == 1 and not summary["heads_released"]


@pytest.mark.parametrize(
    "second, problem",
    [
        # the same arms in another order: both shards run I8:unscaled, no shard runs I4:x0_blend
        (("--arms", "I4:x0_blend,I8:unscaled"), "--arms"),
        (("--arms", "I8:unscaled,I4:x0_blend", "--no-trace"), "--no-trace"),
    ],
)
def test_merge_refuses_shards_of_different_selections(
    tool, monkeypatch, tmp_path, second, problem
) -> None:
    _texts(tool, tmp_path)
    monkeypatch.setattr(tool, "_trace_step", lambda report: None)  # no transformer to trace
    fixtures = ("--fixtures", "t2i_upscaled")
    run = ("run", "--root", tmp_path, "--out", tmp_path, *fixtures)
    first = ("--arms", "I8:unscaled,I4:x0_blend")
    assert _tool_main(tool, monkeypatch, *run, "--shard", "0/2", *first) == 0
    assert _tool_main(tool, monkeypatch, *run, "--shard", "1/2", *first) == 0
    assert _tool_main(tool, monkeypatch, "merge", "--out", tmp_path, *fixtures) == 0
    arms = json.loads((tmp_path / "summary.json").read_text())["fixtures"]["t2i_upscaled"]["arms"]
    assert set(arms) == {"I8:unscaled", "I4:x0_blend"}

    assert _tool_main(tool, monkeypatch, *run, "--shard", "1/2", *second) == 0
    assert _tool_main(tool, monkeypatch, "merge", "--out", tmp_path, *fixtures) == 1
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert not summary["ok"]
    assert summary["problems"] == [f"t2i_upscaled: the shards of 2 differ in {problem}"]
