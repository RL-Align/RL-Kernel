# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 06 tests: NVIDIA's pinned sampler with a stub model. No network and no Sana checkout."""

import copy
import runpy
import sys
from math import inf, nan
from pathlib import Path
from unittest import mock

import pytest
import torch

from rl_engine.models.sana_video25 import reference_capture as ref
from rl_engine.models.sana_video25.evidence import (
    STREAMS,
    AdapterProvenance,
    Comparison,
    ComparisonMetrics,
    EvidenceManifest,
    EvidenceReport,
    NoiseDraw,
    Schedule,
    SourceRevision,
    StepGuidance,
    StepLedger,
    StepRecord,
    StreamGuidance,
    TensorRecord,
    TensorStore,
    verify_tensors,
)
from rl_engine.models.sana_video25.trajectory_ledger_replay import replay
from rl_engine.reference.sana_video25.base_schedule_rng import initial_noise
from tests.models.sana_video25.test_evidence_schema import BASE_WEIGHTS, CPU_PROFILE
from tests.models.sana_video25.test_trajectory_ledger_replay import pair
from tests.reference.sana_video25.make_upstream_fixture import BLOB_SHA, COMMIT

pytestmark = pytest.mark.unit
# diffusion/scheduler/sana_video25_sampler.py, byte for byte. As text, no formatter changes it.
SAMPLER = Path(__file__).with_name("sana_video25_sampler.py.txt")
OFFICIAL = runpy.run_path(str(SAMPLER))
AVSamplerConfig = OFFICIAL["AVSamplerConfig"]
IDENTITY = {
    "case_id": "stub",
    "split": "calibration",
    "profile": CPU_PROFILE,
    "candidate": SourceRevision("RL-Align/RL-Kernel", "0"),
    "artifacts": {"weights": BASE_WEIGHTS},
    "adapter": AdapterProvenance.base("weights"),
    "prompt_id": "random",
    "tool": "tests",
    "tool_version": "1",
}
# Guidance scales of video and audio with the released settings. Two steps need no null call.
RELEASED = [(3, 7)] * 21 + [(6, 7)] * 6 + [(6, 1)] + [(1, 1)] * 2
# steps, video_shift, audio_shift, video_cfg_high_noise, video_cfg, cfg_threshold, audio_cfg,
# video_cfg_interval, audio_cfg_interval, video_cfg_rescale, eta. Fractions show any rounding.
SIGNED = AVSamplerConfig(5, 9, 2, -7 / 3, 5, 0.9, -4.39, (0.8, 0.95), (0.7, 0.95), -1 / 3, -2 / 7)
ZEROS = AVSamplerConfig(1, 12, 3, 0, 0, 0.85, 11 / 7, (0.5, 1), (0.8, 1), 0, 0)
AUDIO = AVSamplerConfig(2, 12, 3, 1, 1, 0.85, 0, (0.5, 1), (0, 0.8), 1.5513, 0)
UNGUIDED = AVSamplerConfig(1, video_cfg_high_noise=1, audio_cfg=1)
SEED = torch.tensor(5_000_000_000)  # the sampler converts its seed with ``int``
make_record = TensorRecord.from_tensor
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
DEVICES = ("cpu", pytest.param("cuda", marks=requires_cuda))


def guide(cond, null, scales, rescale):
    """The guided velocities of both streams. Only that of the video is rescaled."""
    video, audio = (u + w * (v - u) if w != 1 else v for v, u, w in zip(cond, null, scales))
    if scales[0] != 1:
        video = OFFICIAL["rescale_cfg"](cond[0], video, rescale)
    return video, audio


def stub(video, audio, sigma_v, sigma_a, text, text_mask, fps):
    """Both velocities depend on the sigma, the text, its mask and the frame rate."""
    bias = text.masked_fill(~text_mask[..., None], 0).mean(dim=(1, 2)) + fps / 96
    video = 0.5 * video - 0.25 * video.flip(-1) + (sigma_v + bias).view(-1, 1, 1, 1, 1)
    return video, 0.5 * audio.roll(1, dims=1) + (sigma_a - bias).view(-1, 1, 1)


@pytest.fixture
def store(tmp_path):
    return TensorStore(tmp_path)


@pytest.fixture
def inputs():
    """The text features are in BF16, as the official encoder returns them."""
    text = torch.randn(4, 3, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(1))
    mask = torch.tensor([[255, 1, 0], [1, 255, 1], [1, 1, 1], [0, 255, 1]], dtype=torch.uint8)
    mask = mask.view(torch.bool)
    return [*initial_noise((3, 4, 2, 5, 7), (3, 6, 4), 3), text[:3], mask[:3], text[3:], mask[3:]]


@pytest.fixture
def run(store, inputs, monkeypatch):
    """Capture without the official package, which would load the VAEs."""
    monkeypatch.setitem(sys.modules, "diffusion", None)

    def run(*options, model=stub, device="cpu", fps=25):
        """``options`` are the config and the seed, as in the call of the official script."""
        args = (*(tensor.to(device) for tensor in inputs), fps, *options)
        report = ref.capture(SAMPLER, model, *args, store=store, **copy.deepcopy(IDENTITY))
        verify_tensors(report, store)
        return report

    return run


def test_ledger_replay(run, store):
    """Row 20 computes each velocity, guided velocity and next latent of the ledger again."""
    report = run()
    manifest = report.manifest

    def denoise(video, audio, sigma_v, sigma_a, step, null):
        names = ("null_text_features", "null_text_mask") if null else ("text_features", "text_mask")
        conditioning = (store.load(manifest.inputs[name]) for name in names)
        return stub(video, audio, sigma_v, sigma_a, *conditioning, torch.full((3,), 25.0))

    def guide_step(step, sigma_v, sigma_a, velocity, call_null):
        scales = RELEASED[step]
        if scales == (1, 1):
            return velocity
        return guide(velocity, call_null(StreamGuidance(*scales)), scales, 0.7)

    assert report.verdict == "pass"
    replay(denoise, guide_step, manifest, report.ledger, store, checkpoint=BASE_WEIGHTS)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "batch, fps, guidance, special, options",
    [
        (1, 24, RELEASED, None, ()),
        (2, 29.97, [(1, 1), (1, -4.39), (-7 / 3, -4.39), (5, 1), (1, 1)], inf, (SIGNED, SEED)),
        (1, 25, [(0, 11 / 7)], nan, (ZEROS, SEED)),
        (3, 23.98, [(1, 1), (1, 0)], -inf, (AUDIO, SEED)),
        (2, 29.97, [(1, 1)], -inf, (UNGUIDED, -(2**53) - 1)),
    ],
    ids=["released", "signed", "zeros", "audio", "unguided"],
)
def test_report(run, inputs, request, monkeypatch, device, batch, fps, guidance, special, options):
    """The report equals one made from direct calls.

    With ``options`` the model also draws from all generators in the second run, so the runs differ.
    """
    cfg, seed = options or (AVSamplerConfig(), 0)
    num_calls = sum(1 + (scales != (1, 1)) for scales in guidance)  # in each run
    inputs[:] = (tensor[:batch] for tensor in inputs)
    if cfg == SIGNED:  # an empty prompt equals the null prompt
        # A contiguous copy of this mask has other bytes.
        inputs[3] = inputs[3].view(torch.uint8).T.contiguous().T.view(torch.bool)
        inputs[4:] = inputs[2:4]
        monkeypatch.setitem(IDENTITY, "split", "validation")
        request.addfinalizer(lambda: torch.set_default_dtype(torch.float32))
        torch.set_default_dtype(torch.bfloat16)  # the sampler draws in FP32 all the same
    noise, dtype = [*range(20)], torch.float32
    if special is not None:  # NaN and Inf in the velocities, and one of them in the inputs
        noise, dtype = [*noise, nan, inf, -inf], torch.float16
        for tensor in inputs[:3]:
            tensor[0, 2] = special  # of the text a token behind its mask
        inputs[:] = (x if x.dtype == torch.bool else x.to(dtype) for x in inputs)
    noise = torch.tensor(noise, dtype=dtype, device=device, requires_grad=True)
    calls, velocity = [], []

    def draw_numbers(generator=None):
        torch.rand(1)
        torch.rand(1, device=device)
        torch.rand(1, device=device, generator=generator)

    def step(*args):  # has the name of the update that the hook reads
        assert torch.is_autocast_enabled(device) == (special is None)
        assert torch.get_autocast_dtype(device) == torch.bfloat16
        assert not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        if options and len(calls) == num_calls:
            frame = sys._getframe()
            while frame.f_code.co_name != "sample_av":
                frame = frame.f_back
            draw_numbers(frame.f_locals["generator"])
        with torch.enable_grad():
            values = noise.roll(len(calls) % num_calls)
            velocity[:] = [
                (x + values[torch.randint_like(x, len(noise)).long()]).to(dtype)
                for x in stub(*args)
            ]
        if special is None:  # on a GPU a copy with another layout can change the rescaled velocity
            video = velocity[0].movedim(1, -1)
            padded = torch.nn.functional.pad(video.flatten(), (1, 0))
            velocity[0] = torch.from_dlpack(padded[1:].view_as(video).movedim(-1, 1))
        calls.append((*args, *velocity))
        return velocity  # the same list in every call

    def observe(function, *args, **kwargs):
        """The result of a call and the states of the global generators after it."""
        torch.manual_seed(1)
        draw_numbers()  # so that the state is not the one right after the seed
        with torch.autocast(device, dtype=torch.bfloat16, enabled=special is None):
            result = function(*args, **kwargs)
        cuda = {"cuda": torch.cuda.get_rng_state()} if device == "cuda" else {}
        return result, {"cpu": torch.get_rng_state(), **cuda}

    tensors = [tensor.to(device) for tensor in inputs]
    (plain_latents, plain_states), (latents, states) = (
        observe(OFFICIAL["sample_av"], step, *tensors, fps, *options) for _ in range(2)
    )
    expected_calls, calls = calls, []
    comparisons, steps = [], []

    def compare(boundary, stream, name, index, *sides):
        lhs, rhs = map(make_record, sides)
        finite = (x.numel - x.nan_count - x.posinf_count - x.neginf_count for x in (lhs, rhs))
        metrics = ComparisonMetrics(lhs.numel, None, None, None, *finite, lhs == rhs)
        roles = ("transformed_config", "canonical_config")
        verdict = "pass" if lhs == rhs and lhs.finite else "fail"
        comparisons.append(
            Comparison(boundary, stream, name, index, *roles, lhs, rhs, metrics, verdict)
        )

    names = [
        *((stream, name) for name in ("latent", "sigma") for stream in STREAMS),
        *(("shared", name) for name in ("text_features", "text_mask", "fps")),
        *((stream, "velocity") for stream in STREAMS),
    ]
    # The calls of each step, always that of the run with hooks and that of the plain run.
    call_pairs = zip(expected_calls[num_calls:], expected_calls[:num_calls])
    step_calls = [[next(call_pairs) for _ in range(1 + (x != (1, 1)))] for x in guidance]
    trajectory = [step_call[0][0][:2] for step_call in step_calls] + [latents]
    clock = torch.linspace(1, 0, cfg.steps + 1, device=device)
    shifts = (cfg.video_shift, cfg.audio_shift)
    sigmas = [OFFICIAL["shift_sigma"](clock, shift).tolist() for shift in shifts]
    generators = [torch.Generator(device).manual_seed(int(seed) + 7919) for _ in range(2)]
    if options:
        torch.rand(1, device=device, generator=generators[0])
    for index, scales in enumerate(guidance):
        for boundary, call_pair in zip(("cond_call", "null_call"), step_calls[index]):
            for name, *sides in zip(names, *call_pair):
                compare(boundary, *name, index, *sides)
        draws = [
            [
                torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
                for x in latents
                if index < cfg.steps - 1
            ]
            for generator in generators
        ]
        for stream, *sides in zip(STREAMS, *draws):
            compare("renoise_draw", stream, "noise", index, *sides)
        cond, *null = (hooked[-2:] for hooked, _ in step_calls[index])
        guided = guide(cond, *null, scales, cfg.video_cfg_rescale) if null else cond
        steps.append(
            StepRecord(
                step=index,
                sigma_video=tuple(sigmas[0][index : index + 2]),
                sigma_audio=tuple(sigmas[1][index : index + 2]),
                guidance=StepGuidance(*scales, bool(null)),
                cond_velocity=pair(cond),
                null_velocity=pair(*null) if null else None,
                guided_velocity=pair(guided),
                latent_before=pair(trajectory[index]),
                latent_after=pair(trajectory[index + 1]),
                renoise_draws=tuple(map(NoiseDraw, STREAMS, map(make_record, draws[0]))),
            )
        )
    for stream, *sides in zip(STREAMS, latents, plain_latents):
        compare("final_latent", stream, "latent", None, *sides)
    for name, state in states.items():
        compare("rng_state", "shared", name, None, state, plain_states[name])
    compare("rng_state", "shared", "sampler", None, *(x.get_state() for x in generators))

    video, audio, text, mask, null_text, null_mask = tensors
    expected_inputs = {
        "video_latent_init": video.float(),
        "audio_latent_init": audio.float(),
        "text_features": text,
        "text_mask": mask,
    }
    if num_calls > cfg.steps:
        expected_inputs["null_text_features"] = null_text.expand_as(text)
        expected_inputs["null_text_mask"] = null_mask.expand_as(mask)
    manifest = EvidenceManifest.create(
        reference=SourceRevision("NVlabs/Sana", COMMIT),
        inputs={name: make_record(tensor) for name, tensor in expected_inputs.items()},
        schedule=Schedule(
            cfg.steps,
            *sigmas,
            guidance=tuple(StreamGuidance(*scales) for scales in guidance),
            video_cfg_rescale=cfg.video_cfg_rescale,
            eta=cfg.eta,
        ),
        fps=torch.tensor(float(fps)).item(),
        **IDENTITY,
    )
    expected_report = EvidenceReport.create(
        report_kind="forward_invariance",
        manifest=manifest,
        ledger=StepLedger.create(manifest=manifest, steps=steps),
        comparisons=comparisons,
    )

    report, final_states = observe(run, *options, model=step, device=device, fps=fps)
    assert report == expected_report
    assert sys.getprofile() is None
    assert len(calls) == len(expected_calls) == 2 * num_calls
    for actual, expected in zip(
        (*calls, final_states.values()), (*expected_calls, states.values())
    ):
        assert [*map(make_record, actual)] == [*map(make_record, expected)]


def test_nonfinite_latent(run, inputs):
    """NaN and Inf fail and are counted, also if both runs have the same bits."""
    inputs[0][0, 2, 0, 0, :2] = torch.tensor([nan, inf])
    comparisons = run(AVSamplerConfig(2, video_cfg_high_noise=1, audio_cfg=1)).comparisons
    failed = [x for x in comparisons if x.verdict == "fail"]
    assert {x.stream for x in failed} == {"video"}
    assert [(x.boundary, x.tensor, x.lhs.numel - x.metrics.finite_lhs) for x in failed] == [
        ("cond_call", "latent", 2),
        ("cond_call", "velocity", 4),
        ("cond_call", "latent", 4),
        ("cond_call", "velocity", 4),
        ("final_latent", "latent", 4),
    ]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "fault, step, failure",
    [
        ("text", 0, ("null_call", "text_features", "shared", 1)),
        ("latent", 2, ("final_latent", "latent", "video", None)),
        ("global", 0, ("rng_state", "global", "shared", None)),
        ("sampler", 0, ("renoise_draw", "noise", "video", 1)),
        ("sampler", 2, ("rng_state", "sampler", "shared", None)),
        ("seed", 0, ("renoise_draw", "noise", "video", 1)),
    ],
)
def test_faulty_hook(run, monkeypatch, device, fault, step, failure):
    """The report names the first failed comparison, also if a hook only draws a number."""
    make_step = ref._make_step

    def make_faulty(loop, calls, updates, store):
        if loop["i"] == step:
            if fault == "seed":
                loop["generator"].manual_seed(1)
            elif fault in ("global", "sampler"):
                generator = loop["generator"] if fault == "sampler" else None
                torch.rand(1, device=device, generator=generator)
            else:
                sample = (loop["null_text"] if fault == "text" else updates[0]["result"])[0]
                sample.nextafter_(sample + 1)
        return make_step(loop, calls, updates, store)

    monkeypatch.setattr(ref, "_make_step", make_faulty)
    report = run(AVSamplerConfig(steps=3), device=device)
    comparison = report.comparisons[report.first_failure]
    name = "global" if comparison.tensor == device else comparison.tensor
    assert (comparison.boundary, name, comparison.stream, comparison.step) == failure


def test_faulty_recorder(run, store, monkeypatch):
    """A recorder that draws a number for each call of both runs, and stores other values in one."""
    put = store.put

    def put_changed(tensor):
        is_mask = tensor.dtype == torch.bool  # once in every call
        if is_mask:
            torch.rand(1)
        if sys.getprofile():
            tensor = ~tensor if is_mask else tensor + 1
        return put(tensor)

    monkeypatch.setattr(store, "put", put_changed)
    comparisons = run(AVSamplerConfig(steps=2)).comparisons
    passed = {(x.boundary, x.tensor) for x in comparisons if x.verdict == "pass"}
    assert passed == {("final_latent", "latent"), ("rng_state", "sampler")}


@pytest.mark.parametrize(
    "audio_cfg, hooked_audio_cfg, extra", [(7, 1, False), (7, 1, True), (1, 7, False)]
)
def test_changed_calls(run, monkeypatch, audio_cfg, hooked_audio_cfg, extra):
    """A null call less or more is an error, also if an extra call before makes up for it."""
    make_step = ref._make_step

    def change_guidance(loop, calls, updates, store):
        if loop["i"] == 1:
            loop["cfg"].audio_cfg = hooked_audio_cfg
            if extra:
                names = ("video", "audio", "sigma_v", "sigma_a", "text", "text_mask", "fps")
                loop["model"](*map(loop.get, names))
        return make_step(loop, calls, updates, store)

    monkeypatch.setattr(ref, "_make_step", change_guidance)
    with pytest.raises(RuntimeError, match="^the hooks changed the number of model calls$"):
        run(AVSamplerConfig(3, video_cfg_high_noise=1, video_cfg=1, audio_cfg=audio_cfg))


@pytest.mark.parametrize("error", [ArithmeticError, KeyboardInterrupt])
def test_profile_hook(run, error):
    """No hook is left after an error of the model, and none is replaced."""

    def fail_under_hook(*args):
        if sys.getprofile():
            raise error
        return stub(*args)

    with pytest.raises(error):
        run(UNGUIDED, model=fail_under_hook)
    assert sys.getprofile() is None

    profiler = mock.MagicMock(**{"__bool__.return_value": False})
    sys.setprofile(profiler)
    try:
        with pytest.raises(RuntimeError, match="^another profiler is active$"):
            run()
        assert sys.getprofile() is profiler
    finally:
        sys.setprofile(None)


def test_changed_file(tmp_path):
    """A file whose line ends change after a first load is refused before it runs."""
    path = tmp_path / "sampler.py"
    with mock.patch.object(Path, "read_bytes", return_value=SAMPLER.read_bytes()) as read:
        ref.load_sampler(path)
    read.assert_called_once()  # so the checked bytes are those that run
    path.write_bytes(SAMPLER.read_bytes().replace(b"\n", b"\r\n") + b"1 / 0\n\n")
    with pytest.raises(ValueError) as error:
        ref.capture(path, stub, store=None)
    blob = "b6b2b63b9f5f5d3528b12a13a6282264dac76db8"  # from ``git hash-object``
    assert str(error.value) == f"{path} has the git blob {blob}, not {BLOB_SHA}"
