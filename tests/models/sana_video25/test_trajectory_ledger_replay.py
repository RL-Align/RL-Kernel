# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 20 tests on synthetic fixtures with a stub denoiser. No network, no GPU."""

import json
import math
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
    StreamPair,
    TensorRecord,
    TensorStore,
    compute_profile_digest,
)
from rl_engine.reference.sana_video25.base_schedule_rng import initial_noise, rollout, sigma_tables

pytestmark = pytest.mark.unit
STEPS, NOISE = 5, initial_noise((2, 2, 1, 2, 2), (2, 3, 2), 3)
SIGMAS = [table.tolist() for table in sigma_tables(STEPS)]
GUIDANCE = (StreamGuidance(3, 2), StreamGuidance(3, 1), *[StreamGuidance(1, 1)] * 3)
ETA = 0.5  # not the default of row 04
ALL_CALLS = [(0, False), (0, True), (1, False), (1, True), (2, False), (3, False), (4, False)]
CHECKPOINT = ArtifactRef("fixture", "none", 0, "0" * 64)
PROFILE = {
    "profile_id": "synthetic-cpu",
    "device": {"kind": "cpu", "name": "synthetic", "count": 1},
    "software": {"torch": "synthetic", "rl_kernel_revision": "synthetic"},
}


def check_sigmas(step, *sigmas):
    """Both callbacks get the sigmas of their step, one per row of the batch."""
    assert [sigma.tolist() for sigma in sigmas] == [[table[step]] * 2 for table in SIGMAS]


class Stub:
    def __init__(self, scale=0.5):
        self.scale, self.calls = scale, []

    def __call__(self, video, audio, sigma_v, sigma_a, step, null):
        self.calls.append((step, null))
        check_sigmas(step, sigma_v, sigma_a)
        k = self.scale * (0.25 if null else 1.0)
        v = k * video - 0.25 * video.flip(-1) + 0.125 * sigma_v[:, None, None, None, None]
        return v, k * audio.roll(1, dims=1) + 0.25 * sigma_a[:, None, None]


def make_guide(video_above=0.96, audio_above=0.95, video_scale=3, audio_scale=2):
    def guide(step, sigma_v, sigma_a, velocity, call_null):
        check_sigmas(step, sigma_v, sigma_a)
        scales = (
            video_scale if sigma_v[0] > video_above else 1,
            audio_scale if sigma_a[0] > audio_above else 1,
        )
        if scales == (1, 1):
            return velocity
        null = call_null(StreamGuidance(*scales))
        # Written into the null velocity, as a real guide may.
        return tuple(
            n.mul_(1 - scale).add_(v, alpha=scale)
            for v, n, scale in zip(velocity, null, scales, strict=True)
        )

    return guide


GUIDE = make_guide()


@pytest.fixture
def store(tmp_path):
    return TensorStore(tmp_path / "tensors")


@pytest.fixture
def manifest(store):
    inputs = {
        "video_latent_init": NOISE[0],
        "audio_latent_init": NOISE[1],
        "text_features": torch.zeros(1, 3, 8),
        "text_mask": torch.ones(1, 3, dtype=torch.bool),
        "null_text_features": torch.zeros(1, 3, 8),
        "null_text_mask": torch.ones(1, 3, dtype=torch.bool),
    }
    revision = SourceRevision("synthetic", "synthetic")
    return EvidenceManifest.create(
        case_id="synthetic",
        split="synthetic",
        profile=PROFILE | {"profile_digest": compute_profile_digest(PROFILE)},
        reference=revision,
        candidate=revision,
        artifacts={"other": replace(CHECKPOINT, id="other"), "weights": CHECKPOINT},
        adapter=AdapterProvenance.base("weights"),
        inputs={name: store.put(tensor) for name, tensor in inputs.items()},
        schedule=Schedule(STEPS, *SIGMAS, GUIDANCE, video_cfg_rescale=0.0, eta=ETA),
        fps=24,
        prompt_id="synthetic",
        tool="tests",
        tool_version="1",
    )


@pytest.fixture
def ledger(manifest, store):
    return ref.record(Stub(), GUIDE, manifest, store, seed=7)


def pair(tensors):
    return StreamPair(*map(TensorRecord.from_tensor, tensors))


def expect_reject(manifest, ledger, store, message, calls=0, stub=None, guide=GUIDE, **options):
    """Replay must raise ``message`` after exactly the first ``calls`` denoiser calls."""
    stub, options = stub or Stub(), {"checkpoint": CHECKPOINT} | options
    with pytest.raises(ValueError, match=message):
        ref.replay(stub, guide, manifest, ledger, store, **options)
    assert stub.calls == ALL_CALLS[:calls]


def test_record(manifest, ledger, store):
    """The ledger holds what the row 04 rollout gives for the same seed, denoiser and guide."""
    stub, pairs = Stub(), []

    def velocity_fn(video, audio, sigma_v, sigma_a, step):
        def call(null):
            velocity = stub(video, audio, sigma_v, sigma_a, step, null)
            pairs.append(pair(velocity))
            return velocity

        pairs.append(pair((video, audio)))
        velocity = GUIDE(step, sigma_v, sigma_a, call(False), lambda scales: call(True))
        pairs.append(pair(velocity))
        return velocity

    *final, draws = rollout(velocity_fn, *NOISE, 7, steps=STEPS, eta=ETA)
    names = ("latent_before", "cond_velocity", "null_velocity", "guided_velocity")
    recorded = (getattr(step, name) for step in ledger.steps for name in names)
    assert [p for p in recorded if p] == pairs
    noise = [TensorRecord.from_tensor(noise) for _, _, noise in draws]
    assert [draw.noise for step in ledger.steps for draw in step.renoise_draws] == noise
    assert ledger.steps[-1].latent_after == pair(final)
    assert ref.record(Stub(), GUIDE, manifest, store, draws=draws) == ledger


def test_replay(manifest, ledger, store, tmp_path):
    ref.write(tmp_path, manifest, ledger)
    documents = ref.read(tmp_path)
    assert documents == (manifest, ledger)
    stub = Stub()
    with torch.device("meta"):  # the stored tensors decide on the device, not the default
        final = ref.replay(stub, GUIDE, *documents, store, checkpoint=CHECKPOINT)
    assert pair(final) == ledger.steps[-1].latent_after
    assert stub.calls == ALL_CALLS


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


@pytest.mark.parametrize(
    ("field", "value"), [("id", "other"), ("revision", "other"), ("size", 1), ("sha256", "1" * 64)]
)
def test_checkpoint(manifest, ledger, store, field, value):
    other = replace(CHECKPOINT, **{field: value})
    expect_reject(manifest, ledger, store, "ledger's checkpoint is", checkpoint=other)


def test_seals(manifest, ledger, store):
    changed = replace(manifest, tool_version="2")
    expect_reject(changed, ledger, store, "manifest_digest: corrupted")
    sealed = replace(changed, manifest_digest=changed.compute_digest())
    expect_reject(sealed, ledger, store, "ledger.manifest_digest")
    steps = (replace(ledger.steps[0], step_digest="0" * 64), *ledger.steps[1:])
    expect_reject(manifest, replace(ledger, steps=steps), store, "step_digest: corrupted")


def test_stored_bytes(manifest, ledger, store):
    for tensor in (ledger.steps[2].cond_velocity.audio, manifest.inputs["text_features"]):
        path = store.path_for(tensor.sha256)
        path.write_bytes(b"x" * tensor.nbytes)
        expect_reject(manifest, ledger, store, f"recorded {tensor.sha256}")
        path.unlink()
        expect_reject(manifest, ledger, store, f"no stored bytes for sha256 {tensor.sha256}")


def test_first_latents(manifest, ledger, store, monkeypatch):
    """Both sides notice a rollout that does not start from the latents of the manifest."""

    def moved(velocity_fn, video, audio, **options):
        return rollout(velocity_fn, video + 1.0, audio, **options)

    monkeypatch.setattr(ref.base, "rollout", moved)
    expect_reject(manifest, ledger, store, "step 0: video latent_before")
    with pytest.raises(ValueError, match="latent_before.video: is not manifest"):
        ref.record(Stub(), GUIDE, manifest, store)


@pytest.mark.parametrize("stream", ["video", "audio"])
def test_sigmas(manifest, ledger, store, stream):
    """A table that was computed in float64 differs from the one the rollout uses."""
    message, name = "sigmas are not those of 5 steps", f"{stream}_sigmas"
    first, second, *rest = getattr(manifest.schedule, name)
    sigmas = (first, math.nextafter(second, 0.0), *rest)
    schedule = replace(manifest.schedule, **{name: sigmas})
    changed = replace(manifest, schedule=schedule)
    sealed = replace(changed, manifest_digest=changed.compute_digest())
    with pytest.raises(ValueError, match=message):
        ref.record(Stub(), GUIDE, sealed, store)
    steps = [replace(s, **{f"sigma_{stream}": sigmas[s.step : s.step + 2]}) for s in ledger.steps]
    expect_reject(sealed, StepLedger.create(manifest=sealed, steps=steps), store, message)
    other = StepLedger.create(manifest=changed, steps=steps)  # carries the seal of ``manifest``
    expect_reject(manifest, other, store, rf"steps\[0\].sigma_{stream}")


@pytest.mark.parametrize(
    ("change", "message", "calls"),
    [
        ({"video_scale": 4}, r"step 0: .*video=4.0.* has .*video=3.0", 1),
        ({"audio_scale": 3}, r"step 0: .*audio=3.0.* has .*audio=2.0", 1),
        ({"video_above": 1.0}, r"step 0: .*video=1.0.* has .*video=3.0", 1),
        ({"video_above": 0.99}, r"step 1: .*video=1.0.* has .*video=3.0", 3),
        ({"audio_above": 0.9}, r"step 1: .*audio=2.0.* has .*audio=1.0", 3),
        ({"video_above": 0.94}, r"step 2: .*video=3.0.* has .*video=1.0", 5),
    ],
    ids=["video scale", "audio scale", "one stream", "call missing", "other stream", "extra call"],
)
def test_guidance(manifest, ledger, store, change, message, calls):
    """RFC ablation A06: another scale or interval is refused at the first step it changes."""
    guide = make_guide(**change)
    expect_reject(manifest, ledger, store, message, calls, guide=guide)
    with pytest.raises(ValueError, match=message):
        ref.record(Stub(), guide, manifest, store)


def test_denoiser_change(manifest, ledger, store):
    stub = Stub(0.5 + 2**-24)
    expect_reject(manifest, ledger, store, "step 0: video cond_velocity", 1, stub=stub)


@pytest.mark.parametrize("stream", ["video", "audio"])
@pytest.mark.parametrize(
    ("step", "name", "calls"),
    [
        (1, "cond_velocity", 3),
        (1, "null_velocity", 4),
        (1, "guided_velocity", 4),
        (2, "cond_velocity", 5),
        (2, "guided_velocity", 5),
        (4, "latent_after", 7),
    ],
)
def test_tensor_change(manifest, ledger, store, step, name, stream, calls):
    steps = list(ledger.steps)
    recorded = getattr(steps[step], name)
    changed = store.put(store.load(getattr(recorded, stream)) + 1.0)
    steps[step] = replace(steps[step], **{name: replace(recorded, **{stream: changed})})
    sealed = StepLedger.create(manifest=manifest, steps=steps)
    expect_reject(manifest, sealed, store, f"step {step}: {stream} {name}", calls)


def test_noise_change(manifest, ledger, store):
    steps = list(ledger.steps)
    video, audio = steps[1].renoise_draws
    noise = store.put(-store.load(audio.noise))
    steps[1] = replace(steps[1], renoise_draws=(video, replace(audio, noise=noise)))
    sealed = StepLedger.create(manifest=manifest, steps=steps)
    expect_reject(manifest, sealed, store, "step 1: audio latent_after", 4)
