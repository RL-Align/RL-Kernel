# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 20 tests on synthetic fixtures with a stub denoiser. No network, no GPU."""

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.models.sana_video25 import trajectory_ledger_replay as ref
from rl_engine.models.sana_video25.evidence import (
    AdapterProvenance,
    ArtifactRef,
    EvidenceManifest,
    Schedule,
    SourceRevision,
    StepLedger,
    StreamGuidance,
    TensorStore,
    compute_profile_digest,
)
from rl_engine.reference.sana_video25.base_schedule_rng import initial_noise, sigma_tables

pytestmark = pytest.mark.unit
STEPS, GUIDED = 5, (0, 3)
ALL_CALLS = [(0, False), (0, True), (1, False), (2, False), (3, False), (3, True), (4, False)]
CHECKPOINT = ArtifactRef("fixture", "none", 0, "0" * 64)
PROFILE = {
    "profile_id": "synthetic-cpu",
    "device": {"kind": "cpu", "name": "synthetic", "count": 1},
    "software": {"torch": "synthetic", "rl_kernel_revision": "synthetic"},
}


class Stub:
    """Denoiser with power-of-two coefficients; ``calls`` lists ``(step, null)`` in call order."""

    def __init__(self, scale=0.5):
        self.scale, self.calls = scale, []

    def __call__(self, video, audio, sigma_v, sigma_a, step, null):
        self.calls.append((step, null))
        k = self.scale * (0.25 if null else 1.0)
        v = k * video - 0.25 * video.flip(-1) + 0.125 * sigma_v.view(-1, 1, 1, 1, 1)
        return v, k * audio.roll(1, dims=1) + 0.25 * sigma_a.view(-1, 1, 1)


def make_guide(*steps):
    def guide(step, sigma_v, sigma_a, velocity, call_null):
        if step not in steps:
            return velocity
        # In place, as a real guide may: 2 * velocity - null, written into the null video.
        return call_null()[0].mul_(-1.0).add_(velocity[0], alpha=2.0), velocity[1]

    return guide


GUIDE = make_guide(*GUIDED)


@pytest.fixture
def store(tmp_path):
    return TensorStore(tmp_path / "tensors")


@pytest.fixture
def manifest(store):
    video, audio = initial_noise((2, 2, 1, 2, 2), (2, 3, 2), 7)
    sigmas = [tuple(table.tolist()) for table in sigma_tables(STEPS)]
    inputs = {
        "video_latent_init": video,
        "audio_latent_init": audio,
        "text_features": torch.zeros(1, 3, 8),
        "text_mask": torch.ones(1, 3, dtype=torch.bool),
    }
    revision = SourceRevision("synthetic", "synthetic")
    return EvidenceManifest.create(
        case_id="synthetic",
        split="synthetic",
        profile=PROFILE | {"profile_digest": compute_profile_digest(PROFILE)},
        reference=revision,
        candidate=revision,
        artifacts={"base": CHECKPOINT},
        adapter=AdapterProvenance.base("base"),
        inputs={name: store.put(tensor) for name, tensor in inputs.items()},
        schedule=Schedule(
            STEPS, *sigmas, tuple(StreamGuidance(i in GUIDED, False) for i in range(STEPS))
        ),
        fps=24,
        prompt_id="synthetic",
        tool="tests",
        tool_version="1",
    )


@pytest.fixture
def ledger(manifest, store):
    return ref.record(Stub(), manifest, store, 7, guide=GUIDE, eta=0.5)


def expect_reject(manifest, ledger, store, message, calls=0, stub=None, **options):
    """Replay must raise ``message`` after exactly the first ``calls`` denoiser calls."""
    stub = stub or Stub()
    options = {"checkpoint": CHECKPOINT, "guide": GUIDE, "eta": 0.5} | options
    with pytest.raises(ValueError, match=message):
        ref.replay(stub, manifest, ledger, store, **options)
    assert stub.calls == ALL_CALLS[:calls]


def test_replay_from_files(manifest, ledger, store, tmp_path):
    ref.write(tmp_path, manifest, ledger)
    assert ref.read(tmp_path) == (manifest, ledger)
    stub = Stub()
    options = {"checkpoint": CHECKPOINT, "guide": GUIDE, "eta": 0.5}
    final = ref.replay(stub, *ref.read(tmp_path), store, **options)
    last = ledger.steps[-1].latent_after
    assert torch.equal(final[0], store.load(last.video))
    assert torch.equal(final[1], store.load(last.audio))
    assert stub.calls == ALL_CALLS


def test_record_copies(ledger, store):
    # The guide overwrites the null video with the guided one, so a ledger that stored
    # references would hold the guided value twice.
    step = ledger.steps[0]
    pairs = step.guided_velocity, step.cond_velocity, step.null_velocity
    guided, velocity, null = (store.load(pair.video) for pair in pairs)
    assert torch.equal(guided, 2.0 * velocity - null) and not torch.equal(guided, null)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda draws: draws.pop(0), r"steps\[2\].*draw order \['audio'\]"),
        # RFC ablation A02: video and audio swapped within one update.
        (lambda draws: draws.reverse(), r"steps\[2\].*draw order \['audio', 'video'\]"),
    ],
    ids=["missing", "swapped"],
)
def test_draw_order(manifest, ledger, tmp_path, edit, message):
    ref.write(tmp_path, manifest, ledger)
    path = tmp_path / "ledger.json"
    document = json.loads(path.read_text())
    edit(document["steps"][2]["renoise_draws"])
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        ref.read(tmp_path)


def test_checkpoint(manifest, ledger, store):
    other = replace(CHECKPOINT, id="other")
    expect_reject(manifest, ledger, store, "checkpoint is .*'fixture'", checkpoint=other)


def test_eta(manifest, ledger, store):
    expect_reject(manifest, ledger, store, "step 1: video latent_before", 2, eta=0.5000001)


def test_sigmas(manifest, ledger, store):
    schedule = manifest.schedule
    other = replace(manifest, schedule=replace(schedule, audio_sigmas=schedule.video_sigmas))
    expect_reject(other, ledger, store, "audio_sigmas: not the sigma table")
    with pytest.raises(ValueError, match="audio_sigmas: not the sigma table"):
        ref.record(Stub(), other, store)


def test_guidance_flag(manifest, ledger, store):
    message = "step 3: guidance flag"
    expect_reject(manifest, ledger, store, message, 5, guide=make_guide(0))  # call missing
    # A null call the ledger does not have is refused before it reaches the denoiser.
    message = "step 1: guidance flag"
    expect_reject(manifest, ledger, store, message, 3, guide=make_guide(0, 1, 3))


def test_denoiser_change(manifest, ledger, store):
    expect_reject(manifest, ledger, store, "step 0: video cond_velocity", 1, stub=Stub(1.0))


@pytest.mark.parametrize(
    ("step", "name", "stream", "message", "calls"),
    [
        (1, "cond_velocity", "video", "step 1: video cond_velocity", 3),
        (3, "null_velocity", "audio", "step 3: audio null_velocity", 6),
        (3, "guided_velocity", "video", "step 3: video guided_velocity", 6),
        (4, "latent_after", "audio", "step 4: audio latent_after", 7),
    ],
)
def test_tensor_change(manifest, ledger, store, step, name, stream, message, calls):
    steps = list(ledger.steps)
    pair = getattr(steps[step], name)
    changed = store.put(store.load(getattr(pair, stream)) + 1.0)
    steps[step] = replace(steps[step], **{name: replace(pair, **{stream: changed})})
    sealed = StepLedger.create(manifest=manifest, steps=steps)
    expect_reject(manifest, sealed, store, message, calls)


def test_noise_change(manifest, ledger, store):
    steps = list(ledger.steps)
    video, audio = steps[1].renoise_draws
    noise = store.put(-store.load(audio.noise))
    steps[1] = replace(steps[1], renoise_draws=(video, replace(audio, noise=noise)))
    sealed = StepLedger.create(manifest=manifest, steps=steps)
    expect_reject(manifest, sealed, store, "step 2: audio latent_before", 3)
