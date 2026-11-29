# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``final_distributed_h3_image_run`` (RFC #738): sealed runs against a single-rank reference.

Tiny random models (``test_h3_image_full_chain``) stand in for the released weights; the
released-weight runs are ``tools/validation/models/h3_image_final_distributed.py``. Pins:

* six steps from the reference's start (``run_trajectory``) equal ``run_chain``'s trajectory
  field by field, decoded bytes included, for T2I and an edit;
* a start that is not what entered the reference's step 0 is refused, naming the tensor;
* envelopes seal and verify; tampering with the seal, a step, a rank's chain hash or flag, the
  geometry plan or the chain fails; a one-ULP drift at step ``k`` is reported at step ``k``;
* a repeat of the same topology must be the identical artifact; a different environment or
  source commit fails the comparison; step tensors re-hash to the records.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.models.minimax_h3_image import full_chain as fc
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_image_final_run as fr
from rl_engine.validation.models import h3_image_geometry as geo

pytest.importorskip("diffusers.modular_pipelines.minimax_h3_image.before_denoise")
sys.path.insert(0, str(Path(__file__).parent))

import test_h3_image_full_chain as chain_tests  # noqa: E402

ENV = {
    "gpu": "cpu",
    "compute_capability": None,
    "torch": torch.__version__,
    "cuda": None,
    "diffusers": "x",
    "triton": "x",
    "python": "3",
    "source_commit": "c" * 40,
    "source_dirty": False,
    "extension_in_checkout": True,
}


def _vae():
    from rl_engine.models.minimax_h3_image import image_vae as iv

    _, vae = chain_tests._models("cpu")
    return iv.ImageVAEContract(vae, require_release=False)


def _denoiser():
    transformer, _ = chain_tests._models("cpu")
    return fc.DiffusersTransformerDenoiser(transformer)


_REFS: dict[str, tuple] = {}


def _reference(name: str):
    """(chain run, start tensors) of a tiny request, cached per request."""

    if name not in _REFS:
        request = {"t2i": chain_tests.T2I, "edit": chain_tests.EDIT1}[name]
        text = chain_tests._text(request, "cpu")
        run = fc.run_chain(
            request,
            text,
            vae_contract=_vae(),
            denoiser=_denoiser(),
            device="cpu",
            label=name,
            keep_tensors=True,
        )
        _REFS[name] = (run, fr.start_tensors(run, text))
    return _REFS[name]


def _plan(run, topology=geo.Topology(1, 1, "ring")):
    from rl_engine.validation.models import h3_image_trajectory as ht

    layout = ht.chain_layout(run.artifact, _reference_tags(run))
    return geo.plan(layout, topology).artifact()


def _reference_tags(run):
    return run.tensors["text_conditions.text_token_tags"]


def _run(topology=(1, 1, "ring", False), world=1):
    tp, cp, mode, sp = topology
    return {
        "topology": {
            "tp": tp,
            "cp": cp,
            "cp_mode": mode,
            "sp": sp,
            "world_size": world,
            "local_size": 8,
        },
        "denoiser": "test",
        "readback": [{} for _ in range(world)],
        "bindings": {},
        "environment": dict(ENV),
    }


def _reference_envelope(names=("t2i",)):
    entries = {}
    for name in names:
        run, _ = _reference(name)
        traj = run.artifact["trajectory"]
        entries[name] = fr.fixture_entry(
            traj,
            geometry=_plan(run),
            per_rank=[{"steps_sha256": fr.steps_sha256(traj), "flags": {"six_calls": True}}],
            chain=run.artifact,
        )
    return fr.seal("reference", _run(), entries)


def _grid_trajectory(name, *, on_step=None, keep_tensors=False, denoiser=None):
    run, start = _reference(name)
    recorder, rows, _ = fr.run_trajectory(
        denoiser or _denoiser(),
        run.artifact,
        start,
        sampler=vs.ImageVelocitySampler(device="cpu"),
        device="cpu",
        label=name,
        keep_tensors=keep_tensors,
        on_step=on_step,
    )
    fr.decode(recorder, rows, _vae())
    return recorder


def _grid_envelope(names=("t2i",), **kwargs):
    entries = {}
    for name in names:
        run, _ = _reference(name)
        traj = _grid_trajectory(name, **kwargs).seal()
        entries[name] = fr.fixture_entry(
            traj,
            geometry=_plan(run),
            per_rank=[{"steps_sha256": fr.steps_sha256(traj), "flags": {"six_calls": True}}],
        )
    return fr.seal("grid", _run(), entries)


# --- the trajectory from the reference's start ---------------------------------------------------


@pytest.mark.parametrize("name", ["t2i", "edit"])
def test_six_steps_from_the_start_equal_the_chain(name) -> None:
    run, _ = _reference(name)
    traj = _grid_trajectory(name).seal()
    assert fr.tj.first_drift(traj, run.artifact["trajectory"]) is None
    assert traj["artifact_sha256"] == run.artifact["trajectory"]["artifact_sha256"]


@pytest.mark.parametrize(
    "field", ["image_rows", "target_noise", "prompt_embeds", "text_token_tags"]
)
def test_a_start_that_did_not_enter_step_0_is_refused(field) -> None:
    run, start = _reference("edit")
    bad = {k: v.clone() for k, v in start.items()}
    flat = bad[field].view(-1)
    if flat.dtype.is_floating_point:
        flat[-1] = torch.nextafter(flat[-1], flat[-1] + 1)
    else:
        flat[-1] = 1 - flat[-1]
    with pytest.raises(fr.SealError, match=field if field != "image_rows" else "image_rows"):
        fr.check_start(run.artifact, bad)


def test_a_changed_reference_row_is_named() -> None:
    run, start = _reference("edit")
    bad = {k: v.clone() for k, v in start.items()}
    bad["image_rows"][0, 0] += 1.0
    with pytest.raises(fr.SealError, match="conditioned_reference_rows"):
        fr.check_start(run.artifact, bad)


# --- envelopes -----------------------------------------------------------------------------------


def test_reference_and_grid_envelopes_seal_and_compare_bitwise() -> None:
    ref = _reference_envelope(("t2i", "edit"))
    grid = _grid_envelope(("t2i", "edit"))
    report = fr.compare(grid, ref)
    assert report["ok"] and report["mode"] == "repeat"
    assert all(
        r["first_drift"] is None and r["identical_artifact"] for r in report["fixtures"].values()
    )


def _tampered(envelope, mutate, *, reseal=True):
    bad = copy.deepcopy(envelope)
    mutate(bad)
    if reseal:
        body = {k: v for k, v in bad.items() if k != "seal_sha256"}
        bad["seal_sha256"] = fr._sha(body)
    return bad


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e["fixtures"]["t2i"]["trajectory"]["step_records"][3].update(
            latent_sha256="0" * 64
        ),
        lambda e: e["fixtures"]["t2i"]["per_rank"][0].update(steps_sha256="0" * 64),
        lambda e: e["fixtures"]["t2i"]["per_rank"][0]["flags"].update(six_calls=False),
        lambda e: e["fixtures"]["t2i"]["geometry"].update(sequence_length=3),
        lambda e: e["fixtures"]["t2i"]["chain"]["stages"][2]["tensors"].update(prompt_embeds="0"),
        lambda e: e["fixtures"]["t2i"].pop("chain"),
        lambda e: e["run"]["topology"].update(world_size=2),
        lambda e: e["run"].update(readback=[]),
    ],
)
def test_tampered_envelopes_fail(mutate) -> None:
    ref = _reference_envelope()
    with pytest.raises(fr.SealError):
        fr.verify(_tampered(ref, mutate))


def test_an_unsealed_edit_fails() -> None:
    ref = _reference_envelope()
    bad = _tampered(ref, lambda e: e["run"].update(denoiser="other"), reseal=False)
    with pytest.raises(fr.SealError, match="seal_sha256"):
        fr.verify(bad)


def test_geometry_of_another_topology_is_refused() -> None:
    run, _ = _reference("t2i")
    traj = run.artifact["trajectory"]
    entry = fr.fixture_entry(
        traj,
        geometry=_plan(run, geo.Topology(1, 2, "ring")),
        per_rank=[{"steps_sha256": fr.steps_sha256(traj)}] * 2,
    )
    with pytest.raises(fr.SealError, match="topology"):
        fr.verify(fr.seal("grid", _run((1, 1, "ring", False), 1), {"t2i": entry}))


@pytest.mark.parametrize("step", [0, 3, 5])
def test_one_ulp_drift_is_reported_at_its_step(step) -> None:
    def bump(i, rows):
        if i == step:
            rows[-1, 0] = torch.nextafter(rows[-1, 0], rows[-1, 0] + 1)
        return rows

    grid = _grid_envelope(on_step=bump)
    report = fr.compare(grid, _reference_envelope())
    drift = report["fixtures"]["t2i"]["first_drift"]
    assert not report["ok"]
    assert drift["stage"] == "step" and drift["step"] == step and drift["kind"] == "latent"


def test_a_repeat_must_be_the_identical_artifact() -> None:
    class Renamed:
        backend_id = "another backend"

        def __init__(self) -> None:
            self.inner = _denoiser()

        def __call__(self, *args):
            return self.inner(*args)

    grid = _grid_envelope(denoiser=Renamed())
    report = fr.compare(grid, _reference_envelope())
    row = report["fixtures"]["t2i"]
    assert row["first_drift"] is None and row["identical_artifact"] is False and not report["ok"]


def test_a_different_environment_fails_the_comparison() -> None:
    ref = _reference_envelope()
    other = _tampered(ref, lambda e: e["run"]["environment"].update(source_commit="d" * 40))
    report = fr.compare(other, ref)
    assert report["environment_mismatches"] == ["source_commit"] and not report["ok"]
    dirty = _tampered(ref, lambda e: e["run"]["environment"].update(source_dirty=True))
    assert "lhs.source_dirty" in fr.compare(dirty, ref)["environment_mismatches"]


def test_missing_fixture_fails_the_comparison() -> None:
    report = fr.compare(_reference_envelope(("t2i", "edit")), _reference_envelope(("t2i",)))
    assert report["missing_fixtures"] == ["edit"] and not report["ok"]


def test_step_tensors_rehash_to_the_records() -> None:
    recorder = _grid_trajectory("edit", keep_tensors=True)
    traj = recorder.seal()
    fr.check_tensors(traj, recorder.tensors)
    run, _ = _reference("edit")
    fr.check_tensors(run.artifact["trajectory"], fr.chain_step_tensors(run.tensors))
    bad = dict(recorder.tensors)
    bad["4.latent"] = bad["4.latent"].clone()
    bad["4.latent"][0, 0, 0] += 1.0
    with pytest.raises(fr.SealError, match="step 4"):
        fr.check_tensors(traj, bad)


def test_a_run_whose_ranks_disagree_is_sealed_and_named() -> None:
    run, _ = _reference("t2i")
    traj = run.artifact["trajectory"]
    entry = fr.fixture_entry(
        traj,
        geometry=_plan(run, geo.Topology(1, 2, "ring")),
        per_rank=[{"steps_sha256": fr.steps_sha256(traj)}, {"steps_sha256": "0" * 64}],
    )
    envelope = fr.seal("grid", _run((1, 2, "ring", False), 2), {"t2i": entry})
    with pytest.raises(fr.SealError, match="rank 1 ended on another trajectory"):
        fr.verify(envelope)
