# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the capture harness of the pinned one-stage pipeline (RFC #1208 row 06).

``pinned`` is the unmodified ``TI2VidOneStagePipeline`` on the tiny release of
``tiny_release.py``. It needs ``LTX2_REF``, as for row 05's tests. ``stand_in`` is a small pipeline
with the same seams, made of the native rows 04, 05, 21 and 22. It keeps the main checks alive
everywhere, but its model is a stub, so it is no evidence for the release. ``release`` is both.

A test that breaks a run patches a part of the pipeline, not the harness.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import itertools
import sys
import types
from dataclasses import dataclass, fields, replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from rl_engine.models.ltx.evidence import EvidenceError, TensorRecord
from rl_engine.models.ltx.guidance import GuidanceParams, plan_guidance
from rl_engine.models.ltx.guidance_combine import combine_clean, guide_stream
from rl_engine.models.ltx.layout import audio_positions, video_positions
from rl_engine.models.ltx.ledger import LedgerWriter, StreamInput, read_ledger, replay, write_ledger
from rl_engine.models.ltx.reference_pipeline import (
    CaptureError,
    ModuleTap,
    capture_prompts,
    capture_rollout,
)
from rl_engine.models.ltx.schedule import (
    StreamState,
    apply_denoise_mask,
    compute_sigma_schedule,
    euler_step,
)
from tests.models.ltx.test_evidence_schema import ProfileIds, _manifest
from tests.models.ltx.test_guidance_branch_plan import _reference_params, ltx_ref  # noqa: F401
from tests.models.ltx.test_trajectory_ledger import (
    _caller,
    _stub_inputs,
    _timesteps,
    _velocities,
    _whole_batch,
)
from tests.models.ltx.tiny_release import (
    CALL,
    NUM_BLOCKS,
    WORDS,
    build_pipeline,
    write_lora,
    write_release,
)

STREAMS = ("video", "audio")
VIDEO = GuidanceParams(3.0, stg_scale=1.0, modality_scale=3.0, rescale_scale=0.7, stg_blocks=(1,))
AUDIO = replace(VIDEO, cfg_scale=7.0)
NEUTRAL = GuidanceParams()
STEPS = CALL["num_inference_steps"]
PARTS = ["video encoder", "video decoder", "audio decoder", "vocoder"]
PASSES = ("cond", "uncond", "ptb", "mod")


# The stand-in

_Pair = collections.namedtuple("_Pair", STREAMS)
_State = dataclasses.make_dataclass(
    "_State",
    "latent clean_latent denoise_mask positions attention_mask keyframes_mask".split(),
    frozen=True,
)
_Perturbations = dataclasses.make_dataclass("_Perturbations", ["block_masks", "block_masks_cpu"])


class _Modality(StreamInput):
    timesteps = property(lambda self: SimpleNamespace(per_token=lambda: _timesteps(self)))


class _Block(torch.nn.Module):
    def forward(self, x):
        return x * 0.75


class _VelocityModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(_Block() for _ in range(NUM_BLOCKS))

    def forward(self, video, audio, perturbations):
        inputs = [_stub_inputs(x, _timesteps(x)) for x in (video, audio)]
        latent = video.latent
        for block in self.transformer_blocks:
            latent = block(latent)
        return _velocities((latent, *inputs[0][1:]), inputs[1], perturbations.block_masks)


class _CleanModel(torch.nn.Module):
    num_blocks = NUM_BLOCKS

    def __init__(self):
        super().__init__()
        self.velocity_model = _VelocityModel()

    def forward(self, video, audio, perturbations):
        velocities = self.velocity_model(video, audio, perturbations)
        return tuple(
            (x.latent.float() - v.float() * _timesteps(x)).to(x.latent.dtype)
            for x, v in zip((video, audio), velocities, strict=True)
        )


class _Noiser:
    def __init__(self, generator):
        self.generator = generator

    def _sample_noise(self, state):
        x = state.latent
        return torch.randn(*x.shape, dtype=x.dtype, generator=self.generator)

    def __call__(self, state, noise_scale=1.0):
        noise = self._sample_noise(state)
        latent = torch.lerp(state.latent.float(), noise.float(), noise_scale)
        latent = torch.lerp(state.clean_latent.float(), latent, state.denoise_mask.tensor)
        return replace(state, latent=latent.to(state.latent.dtype))


class _Denoiser:
    force_uncond_pass = False

    def __init__(self, params, negative_contexts):
        self.video_guider_factory, self.audio_guider_factory = (
            SimpleNamespace(negative_context=context, _params_by_sigma=((float("inf"), p),))
            for p, context in zip(params, negative_contexts, strict=True)
        )
        self.guided = {}

    def __call__(self, transformer, video_state, audio_state, sigmas, step_index, *contexts):
        states = _Pair(video_state, audio_state)._asdict()
        factories = _Pair(self.video_guider_factory, self.audio_guider_factory)
        params = {}
        for stream, factory in factories._asdict().items():
            values = vars(factory._params_by_sigma[0][1])
            params[stream] = GuidanceParams(**{**values, "stg_blocks": tuple(values["stg_blocks"])})
        plan = plan_guidance(*params.values(), step_index)
        if plan.passes:
            modalities = {}
            for (stream, state), factory, context in zip(states.items(), factories, contexts):
                inputs = {k: v for k, v in vars(state).items() if v is not None}
                inputs |= dict(context_positive=context, context_negative=factory.negative_context)
                inputs = {f"{stream}.{name}": value for name, value in inputs.items()}
                native = replace(state, denoise_mask=state.denoise_mask.tensor)
                batch = _whole_batch(
                    stream, native, inputs, plan, sigmas[step_index : step_index + 1]
                )
                modalities[stream] = _Modality(**vars(batch))
            keep = plan.keep_mask(num_blocks=NUM_BLOCKS)
            outputs = transformer(**modalities, perturbations=_Perturbations(keep, keep))
            for (stream, state), output in zip(states.items(), outputs, strict=True):
                if getattr(plan, f"{stream}_enabled"):
                    clean = dict(zip(plan.pass_ids, output.split(1), strict=True))
                    mask = state.denoise_mask.tensor
                    self.guided[stream] = combine_clean(clean, mask, params[stream])
        return _Pair(*(SimpleNamespace(denoised=self.guided[stream]) for stream in STREAMS))


class _EulerDiffusionStep:
    def step(self, sample, denoised_sample, sigmas, step_index):
        state = StreamState(sample, sample, torch.ones(*sample.shape[:2], 1))
        return euler_step(state, denoised_sample, sigmas, step_index).latent


def _euler_denoising_loop(
    sigmas, video_state, audio_state, transformer, denoiser, v_context=None, a_context=None
):
    stepper = sys.modules["ltx_pipelines.utils.samplers"].EulerDiffusionStep()
    states = [video_state, audio_state]
    for i in range(len(sigmas) - 1):
        results = denoiser(transformer, *states, sigmas, i, v_context, a_context)
        for j, (state, result) in enumerate(zip(states, results, strict=True)):
            native = StreamState(state.latent, state.clean_latent, state.denoise_mask.tensor)
            blended = apply_denoise_mask(native, result.denoised)
            states[j] = replace(state, latent=stepper.step(state.latent, blended, sigmas, i))
    return _Pair(*states)


class _Stage:
    _model_wrapper = _compilation_config = _quantization = None
    _transformer_builder = SimpleNamespace(loras=())
    _dtype, _device = torch.bfloat16, "cpu"

    def __init__(self):
        self.model = _CleanModel()

    def with_model_wrapper(self, wrapper):
        stage = copy.copy(self)
        stage._model_wrapper = wrapper
        return stage

    def __call__(self, denoiser, sigmas, noiser, modalities, loop=None, max_batch_size=1):
        model = self.model if self._model_wrapper is None else self._model_wrapper(self.model, None)
        states = [_stand_in_state(stream) for stream in STREAMS]
        states = [noiser(state, 1.0) for state in states]

        def split(video, audio, perturbations):
            outputs = []
            for start in range(0, video.latent.shape[0], max_batch_size):
                rows = slice(start, start + max_batch_size)
                masks = [x[:, :, rows] for x in vars(perturbations).values()]
                inputs = _Pair(_rows(video, rows), _rows(audio, rows))._asdict()
                outputs.append(model(**inputs, perturbations=_Perturbations(*masks)))
            return tuple(torch.cat(x) for x in zip(*outputs, strict=True))

        split.num_blocks = NUM_BLOCKS
        loop = loop or sys.modules["ltx_pipelines.utils.samplers"].euler_denoising_loop
        states = loop(
            sigmas=sigmas,
            video_state=states[0],
            audio_state=states[1],
            transformer=split,
            denoiser=denoiser,
            v_context=modalities.video.context,
            a_context=modalities.audio.context,
        )
        return _Pair(*(replace(x, latent=x.latent.transpose(1, 2)) for x in states))


def _stand_in_state(stream):
    """The video is a transposed view, holds one token, moves one halfway and has two masks."""
    video = stream == "video"
    tokens, channels = (6, 4) if video else (5, 3)
    generator = torch.Generator().manual_seed(tokens)
    clean = torch.randn(1, tokens, channels, generator=generator).bfloat16()
    clean = clean.mT.contiguous().mT if video else clean
    mask = torch.ones(1, tokens, 1)
    if video:
        mask[0, :2, 0] = torch.tensor([0.0, 0.5])
    return _State(
        latent=torch.zeros_like(clean),
        clean_latent=clean,
        denoise_mask=SimpleNamespace(tensor=mask),
        positions=torch.rand(1, 3 if video else 1, tokens, 2, generator=generator),
        attention_mask=torch.rand(1, tokens, tokens, generator=generator) if video else None,
        keyframes_mask=(mask < 1).float() if video else None,
    )


class _PromptEncoder:
    def __call__(self, prompts):
        contexts = []
        for prompt in prompts:
            generator = torch.Generator().manual_seed(sum(prompt.encode()))
            video, audio = (torch.randn(1, 7, n, generator=generator).bfloat16() for n in (6, 4))
            contexts.append(SimpleNamespace(video_encoding=video, audio_encoding=audio))
        return contexts


class _VideoDecoder:
    def __call__(self, latent, generator):
        return iter([latent.float() + torch.randn(latent.shape, generator=generator)])


class _StandInPipeline:
    def __init__(self):
        self.prompt_encoder, self.stage = _PromptEncoder(), _Stage()
        self.video_decoder = _VideoDecoder()
        self.built, self.decoder_generator_states = [], []

    def __call__(self, *, tiling_config="automatic", max_batch_size=1, **call):
        assert tiling_config is None, "the automatic tiling needs a GPU"
        generator = torch.Generator().manual_seed(call["seed"])
        noiser = _Noiser(generator)
        contexts = self.prompt_encoder([call["prompt"], call["negative_prompt"]])
        positive, negative = ((x.video_encoding, x.audio_encoding) for x in contexts)
        self.built.append(PARTS[0])
        params = [call[f"{stream}_guider_params"] for stream in STREAMS]
        video, audio = self.stage(
            denoiser=_Denoiser(params, negative),
            sigmas=compute_sigma_schedule(call["num_inference_steps"]),
            noiser=noiser,
            modalities=_Pair(*(SimpleNamespace(context=x) for x in positive)),
            max_batch_size=max_batch_size,
        )
        self.built += PARTS[1:]
        self.decoder_generator_states.append(generator.get_state())
        return SimpleNamespace(
            video=self.video_decoder(video.latent, generator),
            audio=SimpleNamespace(waveform=audio.latent.float()[0]),
        )


# Both releases behind one interface


class _StandIn:
    kind = "stand-in"
    noiser, denoiser, clean_model = _Noiser, _Denoiser, _CleanModel
    velocity_model, block, stage = _VelocityModel, _Block, _Stage
    perturbations = _Perturbations

    def __init__(self, monkeypatch):
        names = "ltx_pipelines.utils.samplers", "ltx_pipelines.utils", "ltx_pipelines"
        samplers, utils, package = (types.ModuleType(name) for name in names)
        samplers.EulerDiffusionStep = _EulerDiffusionStep
        samplers.euler_denoising_loop = _euler_denoising_loop
        utils.samplers, package.utils = samplers, utils
        for module in (package, utils, samplers):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        self.samplers, self.pipeline = samplers, _StandInPipeline()

    def guider_params(self, params):
        return SimpleNamespace(**{**vars(params), "stg_blocks": list(params.stg_blocks)})

    def model(self):
        return self.pipeline.stage.model

    def with_timesteps(self, x, values):
        return replace(x, denoise_mask=values / x.sigma.view(-1, 1, 1))

    def modality(self, x, run_mask):
        return _Modality(**vars(x))


class _Pinned:
    kind = "pinned"
    guider_params = staticmethod(_reference_params)

    def __init__(self, paths, duration_head=False):
        from ltx_core.components.noisers import GaussianNoiser
        from ltx_core.model.transformer import LTXModel, X0Model
        from ltx_core.model.transformer.transformer import BasicAVTransformerBlock
        from ltx_pipelines.utils import samplers
        from ltx_pipelines.utils.blocks import DiffusionStage
        from ltx_pipelines.utils.denoisers import FactoryGuidedDenoiser

        self.samplers, self.noiser, self.denoiser = samplers, GaussianNoiser, FactoryGuidedDenoiser
        self.velocity_model, self.clean_model = LTXModel, X0Model
        self.block, self.stage = BasicAVTransformerBlock, DiffusionStage
        self.pipeline = build_pipeline(paths, duration_head)

    def model(self):
        return self.pipeline.stage._build_transformer()

    def perturbations(self, device_mask, host_mask):
        from ltx_core.guidance.perturbations import BatchedPerturbationConfig
        from ltx_core.types import HostDeviceTensorPair

        return BatchedPerturbationConfig.from_masks(HostDeviceTensorPair(host_mask, device_mask))

    def with_timesteps(self, x, values):
        return replace(x, timesteps=type(x.timesteps)(values[..., 0]))

    def modality(self, x, run_mask):
        """Build the input as ``modality_from_latent_state``, with the table of the run's mask."""
        from ltx_core.model.transformer.modality import Modality, TokenTimesteps

        table, (rows, tokens) = torch.unique(run_mask), x.latent.shape[:2]
        indices = torch.searchsorted(table, x.denoise_mask.reshape(rows, tokens), out_int32=True)
        zero_index = 0 if table[0] == 0 else None
        timesteps = TokenTimesteps(table.view(1, -1) * x.sigma.view(-1, 1), indices, zero_index)
        values = {k: v for k, v in vars(x).items() if k != "denoise_mask"}
        return Modality(timesteps=timesteps, **values)


_PATHS: dict[str, str] = {}


@pytest.fixture
def pinned_paths(ltx_ref, tmp_path_factory):  # noqa: F811
    if not _PATHS:
        _PATHS.update(write_release(tmp_path_factory.mktemp("tiny-release")))
    return _PATHS


@pytest.fixture
def pinned(pinned_paths):
    return _Pinned(pinned_paths)


@pytest.fixture
def stand_in(monkeypatch):
    return _StandIn(monkeypatch)


@pytest.fixture(params=["stand_in", "pinned"])
def release(request):
    return request.getfixturevalue(request.param)


# Helpers


def _call(release, video=VIDEO, audio=AUDIO, **changes):
    params = [release.guider_params(p) for p in (video, audio)]
    return {**CALL, "video_guider_params": params[0], "audio_guider_params": params[1], **changes}


def _decoded(output):
    with torch.inference_mode():
        return torch.cat(list(output.video)), output.audio.waveform


def _plain(release, **changes):
    """Run the pipeline without the harness and return the bits of the video and the audio."""
    with torch.inference_mode():
        return [_bits(x) for x in _decoded(release.pipeline(**_call(release, **changes)))]


def _bits(x):
    x = x.detach().clone(memory_format=torch.contiguous_format)
    return x.dtype, tuple(x.shape), x.reshape(-1).view(torch.uint8).numpy().tobytes()


def _writer(sink=None, kind=LedgerWriter, **changes):
    """Return an ``open_writer`` whose manifest follows the run, except for ``changes``."""

    def open_writer(start):
        runtime = {"torch_version": str(torch.__version__), "max_batch_size": start.max_batch_size}
        values = dict(
            producer="official",
            adapter=None,
            seed=start.seed,
            inputs=start.records(),
            absent_inputs=start.absent_inputs,
            plan=start.trajectory_plan(),
            runtime={**_manifest().runtime, **runtime},
        )
        values.update({name: change(values.get(name)) for name, change in changes.items()})
        lora = "synthetic-lora" if values["adapter"] else None
        values["profiles"] = ProfileIds("official-cpu-synthetic", "ltx-2.5-22b-dev", lora)
        return kind(_manifest(run_id="capture", **values), sink)

    return open_writer


def _capture(release, open_writer=None, module_taps=(), latent_only=True, **changes):
    options = dict(module_taps=module_taps, latent_only=latent_only)
    return capture_rollout(
        release.pipeline, open_writer or _writer(), **options, **_call(release, **changes)
    )


def _fails(release, *messages, error=CaptureError, **options):
    with pytest.raises(error) as caught:
        _capture(release, **options)
    assert all(message in str(caught.value) for message in messages), caught.value


def _tensors(value):
    """Yield the tensors inside tuples, lists, mappings and objects with attributes."""
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _tensors(item)
    elif hasattr(value, "__dict__"):
        yield from _tensors(vars(value))


def _assert_equal_copies(actual, expected):
    """Equal bits and equal strides, tensor by tensor."""
    actual, expected = list(_tensors(actual)), list(_tensors(expected))
    assert len(actual) == len(expected) > 0
    for x, y in zip(actual, expected):
        assert _bits(x) == _bits(y) and x.stride() == y.stride()


def _hooks(model):
    names = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    return sum(len(getattr(m, name)) for m in model.modules() for name in names)


def _rows(x, index):
    """Take rows of every tensor in a modality."""
    if isinstance(x, torch.Tensor):
        return x[index]
    if dataclasses.is_dataclass(x):
        return replace(x, **{f.name: _rows(getattr(x, f.name), index) for f in fields(x)})
    return x


CASES = {
    "one-stage": {},
    "microbatches of 3": dict(max_batch_size=3),
    "one batch": dict(max_batch_size=8),
    "audio skips": dict(audio=replace(AUDIO, skip_step=1)),
    "both skip": dict(video=replace(VIDEO, skip_step=2), audio=replace(AUDIO, skip_step=2)),
    "neutral audio": dict(audio=NEUTRAL),
    "only cond": dict(video=NEUTRAL, audio=NEUTRAL),
}
TAPS = (
    ModuleTap("transformer_blocks.1", (0, 3), ("cond", "ptb")),
    ModuleTap("transformer_blocks.2", (3,), ("mod",)),
)


@dataclass
class _Run:
    """A latent-only capture and what its sink received."""

    capture: Any
    sunk: dict[str, torch.Tensor]

    @property
    def inputs(self):
        return self.capture.start.inputs


_RUNS: dict[str, _Run] = {}


def _run(release):
    """Capture the one-stage case once per process. Do not change the result."""
    if release.kind not in _RUNS:
        sunk = {}
        _RUNS[release.kind] = _Run(_capture(release, _writer(sunk.__setitem__), TAPS), sunk)
    return _RUNS[release.kind]


# The tiny release


def test_the_tiny_transformer_has_the_dtypes_of_the_release(pinned):
    """The pinned stage keeps the FP32 tables of the file: six per block and two of the model."""
    dtypes = {name: p.dtype for name, p in pinned.model().velocity_model.named_parameters()}
    tables = [name for name, dtype in dtypes.items() if dtype == torch.float32]
    assert len(tables) == 6 * NUM_BLOCKS + 2 and all("scale_shift_table" in x for x in tables)
    assert set(dtypes.values()) == {torch.float32, torch.bfloat16}


@pytest.mark.parametrize("value", ["missing", "automatic", None, True, 0, 16, 121.0, -7])
def test_a_missing_frame_count_fails_before_the_duration_predictor(pinned_paths, value):
    """The release's real duration head is loaded, and neither it nor the encoder is called."""
    from ltx_pipelines.utils.blocks import DurationPredictor
    from ltx_pipelines.utils.types import AutoDuration

    release, calls = _Pinned(pinned_paths, duration_head=True), []
    call = _call(release, num_frames=AutoDuration() if value == "automatic" else value)
    if value == "missing":
        del call["num_frames"]
    assert isinstance(release.pipeline.duration_predictor, DurationPredictor)
    for name in ("prompt_encoder", "duration_predictor"):
        setattr(release.pipeline, name, lambda *args, **kwargs: calls.append(args))
    with pytest.raises(CaptureError, match="num_frames"):
        capture_rollout(release.pipeline, _writer(), **call)
    assert calls == [] and release.pipeline.built == []


def test_the_release_itself_predicts_a_missing_frame_count(pinned_paths):
    """The control for the test above: the same call runs 25 frames, and 16 frames run as 9."""
    release = _Pinned(pinned_paths, duration_head=True)
    call = _call(release)
    with torch.inference_mode():
        off_grid = release.pipeline(**{**call, "num_frames": 16})
        assert off_grid.num_frames == 16 and _decoded(off_grid)[0].shape[2] == 2
        del call["num_frames"]
        predicted = release.pipeline(**call)
        assert predicted.num_frames == 25 and _decoded(predicted)[0].shape[2] == 4


# The run is not changed


@pytest.mark.parametrize("case", ["one-stage", "microbatches of 3", "both skip"])
def test_observed_run_equals_the_plain_run(release, case):
    """The outputs and both RNG states, with every tap, a sink and block captures attached."""
    options, pipeline = CASES[case], release.pipeline
    torch.manual_seed(3)
    rng = torch.get_rng_state()
    plain = _plain(release, **options)
    capture = _capture(release, _writer(lambda *args: None), TAPS, latent_only=False, **options)
    assert torch.equal(torch.get_rng_state(), rng)
    video, audio = _decoded(capture.output)
    assert [_bits(video), _bits(audio)] == plain and pipeline.built == 2 * PARTS
    before, after = pipeline.decoder_generator_states
    assert torch.equal(before, after) and torch.equal(capture.decoder_generator_state, before)

    # The final latents are what the decoders got: the stubs return them, the video with noise.
    generator, latents = torch.Generator(), capture.latents
    generator.set_state(capture.decoder_generator_state)
    noise = torch.randn(latents["video"].shape, generator=generator)
    assert torch.equal(latents["video"].float() + noise, video)
    assert _bits(latents["audio"].float()[0]) == _bits(audio)

    # Without the decoders, the rest is the same.
    pipeline.built.clear()
    alone = _capture(release, **options)
    assert pipeline.built == PARTS[:1] and alone.output is None
    assert alone.trace.sha256 == capture.trace.sha256
    assert torch.equal(alone.decoder_generator_state, before)
    _assert_equal_copies(alone.latents, latents)


def test_a_changed_output_or_rng_state_shows_in_the_comparison(release):
    """The control for the test above: a wrapper that scales a velocity, or draws a number."""
    plain, stage = _plain(release), release.pipeline.stage

    def run_with(hook):
        def wrapper(model, tools):
            handles.append(model.velocity_model.register_forward_hook(hook))
            return model

        handles, rng = [], torch.get_rng_state()
        release.pipeline.stage = stage.with_model_wrapper(wrapper)
        result = _plain(release)
        handles[0].remove()
        return result, torch.equal(torch.get_rng_state(), rng)

    scaled, same_rng = run_with(lambda module, args, output: tuple(x * 1.01 for x in output))
    assert same_rng and all(a != b for a, b in zip(scaled, plain))
    drawn, same_rng = run_with(lambda module, args, output: torch.rand(1) and None)
    assert not same_rng and drawn == plain


def test_a_run_without_a_writer_has_no_taps(release, monkeypatch):
    """The call has no tiling config either: the automatic one, the default, needs a GPU."""
    seen, owner = [], release.samplers
    if release.kind == "pinned":  # the pinned stage holds its own name of the default loop
        from ltx_pipelines.utils.blocks import diffusion_stage as owner
    loop, step = owner.euler_denoising_loop, release.samplers.EulerDiffusionStep

    def spy(**kwargs):
        seen.extend([release.samplers.EulerDiffusionStep, *_hooked_models(kwargs["transformer"])])
        return loop(**kwargs)

    monkeypatch.setattr(owner, "euler_denoising_loop", spy)
    call = _call(release)
    del call["tiling_config"]
    capture = capture_rollout(release.pipeline, None, **call)
    assert seen == [step] and release.pipeline.built == PARTS[:1]
    assert (capture.start, capture.trace, capture.modules) == (None, None, ())
    observed = _run(release).capture
    _assert_equal_copies(capture.latents, observed.latents)
    assert torch.equal(capture.decoder_generator_state, observed.decoder_generator_state)


def _hooked_models(transformer):
    is_module = isinstance(transformer, torch.nn.Module)
    return [transformer] if is_module and _hooks(transformer) else []


def test_copies_have_the_layout_that_their_reader_needs(release, monkeypatch):
    """Contiguous in the ledger, because the DiT always gets a contiguous latent, and a strided one
    can give other bits. Whether it does depends on the CPU, so this checks the layout itself.
    The final latents keep the strides that the decoders get."""
    capture, noised, returned = _run(release).capture, [], []

    def recorded(cls, results):
        call = cls.__call__

        def spy(self, *args, **kwargs):
            results.append(call(self, *args, **kwargs))
            return results[-1]

        monkeypatch.setattr(cls, "__call__", spy)

    recorded(release.noiser, noised)
    recorded(release.stage, returned)
    _plain(release)
    assert not noised[0].latent.is_contiguous()  # the video starts as a transposed view
    copies = {**_run(release).inputs, **capture.start.ledger_inputs(), **_run(release).sunk}
    assert not [name for name, tensor in copies.items() if not tensor.is_contiguous()]
    final = [state.latent for state in returned[0]]
    assert not all(latent.is_contiguous() for latent in final)
    _assert_equal_copies([capture.latents[stream] for stream in STREAMS], final)


# What the run starts from


def test_run_start_describes_the_call(release):
    start, inputs = _run(release).capture.start, _run(release).inputs
    size = [CALL[name] for name in ("height", "width", "num_frames", "frame_rate")]
    sigmas = compute_sigma_schedule(STEPS)
    for described in (start, start.trajectory_plan()):
        assert [described.height, described.width, described.num_frames, described.fps] == size
        assert (described.video_guidance, described.audio_guidance) == (VIDEO, AUDIO)
        assert described.force_uncond_pass is False
        assert torch.equal(torch.as_tensor(described.sigmas), sigmas)
    assert (start.seed, start.max_batch_size) == (CALL["seed"], 1)

    # Both draws come from one fresh generator, video first, in the packed shape.
    generator, expected = torch.Generator().manual_seed(CALL["seed"]), {}
    for stream in STREAMS:
        shape = inputs[f"{stream}.initial_latent"].shape
        noise = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
        expected[f"{stream}.initial_noise"] = noise
    encoded = release.pipeline.prompt_encoder([CALL["prompt"], CALL["negative_prompt"]])
    for sign, context in zip(("positive", "negative"), encoded, strict=True):
        expected[f"video.context_{sign}"] = context.video_encoding
        expected[f"audio.context_{sign}"] = context.audio_encoding
    if release.kind == "stand-in":
        for stream in STREAMS:
            state = _stand_in_state(stream)
            state = replace(state, denoise_mask=state.denoise_mask.tensor, latent=None)
            expected.update({f"{stream}.{k}": v for k, v in vars(state).items() if v is not None})
    else:
        frames, rate = inputs["audio.initial_latent"].shape[1], CALL["frame_rate"]
        expected["video.positions"] = video_positions((1, 128, 2, 2, 3), rate, device="cpu")
        expected["audio.positions"] = audio_positions((1, 8, frames, 16), device="cpu")
        # The first of the two latent frames covers one pixel frame.
        marks = (torch.arange(12) < 6).view(1, 12, 1).to(inputs["video.keyframes_mask"].dtype)
        expected["video.keyframes_mask"] = marks
        for stream in STREAMS:
            latent = inputs[f"{stream}.initial_latent"]
            expected[f"{stream}.clean_latent"] = torch.zeros_like(latent)
            expected[f"{stream}.denoise_mask"] = torch.ones(1, latent.shape[1], 1)
    assert start.ledger_inputs().keys() == expected.keys()
    assert not [key for key, x in expected.items() if _bits(inputs[key]) != _bits(x)]

    masks = [f"{s}.{m}_mask" for s in STREAMS for m in ("context", "attention", "keyframes")]
    assert set(start.absent_inputs) == set(masks) - inputs.keys()
    assert [f"{r.stream}.{r.name}" for r in start.records()] == list(inputs)
    for record, tensor in zip(start.records(), inputs.values()):
        layout = {"positions": "BATE", "attention_mask": "BTS"}.get(record.name, "BTC")
        named = dict(name=record.name, layout=layout, stream=record.stream)
        assert record == TensorRecord.capture(tensor, **named)


# The ledger replays


def _replay(release, capture, trace=None):
    """Replay with the release's own velocity model and row 21's reducer."""
    trace, model = trace or capture.trace, release.model()
    inputs = capture.start.ledger_inputs()

    def denoise(call):
        keep = call.keep_mask[:, :NUM_BLOCKS]
        modalities = [
            release.modality(getattr(call, s), inputs[f"{s}.denoise_mask"]) for s in STREAMS
        ]
        return model.velocity_model(*modalities, release.perturbations(keep, keep))

    with torch.inference_mode():
        return replay(trace, inputs, _caller(trace.manifest), denoise, guide_stream)


def _check_replay(release, tmp_path, video=VIDEO, audio=AUDIO, max_batch_size=1):
    options = dict(video=video, audio=audio, max_batch_size=max_batch_size)
    capture = _capture(release, **options)
    write_ledger(tmp_path, capture.trace, capture.start.ledger_inputs())
    ledger, _ = read_ledger(tmp_path)
    assert ledger == capture.trace
    assert _replay(release, capture, ledger).steps == ledger.steps
    for i, step in enumerate(ledger.steps):
        assert step.model_calls == plan_guidance(video, audio, i).microbatches(1, max_batch_size)
    return capture


@pytest.mark.parametrize("case", CASES)
def test_captured_ledger_replays(release, case, tmp_path):
    _check_replay(release, tmp_path, **CASES[case])


@pytest.mark.parametrize("strength", [1.0, 0.5])
def test_captured_ledger_with_a_held_first_frame_replays(pinned, strength, tmp_path):
    from ltx_core.conditioning import VideoConditionByLatentIndex

    latent = torch.randn(1, 128, 1, 2, 3, generator=torch.Generator().manual_seed(5)).bfloat16()
    item = VideoConditionByLatentIndex(latent=latent, strength=strength, latent_idx=0)
    conditioner = type(pinned.pipeline.image_conditioner)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(conditioner, "__call__", lambda self, function: [item])
        inputs = _check_replay(pinned, tmp_path).start.inputs
    assert inputs["video.denoise_mask"].flatten().tolist() == [1 - strength] * 6 + [1.0] * 6
    held = inputs["video.clean_latent"][0, :6]
    assert torch.equal(held, latent[0].flatten(1).T)


class _NeighbouringPass(LedgerWriter):
    """Records the velocity of ``cond`` for ``uncond`` too."""

    def record(self, name, tensors, pass_id=None):
        if name == "velocity" and pass_id == "cond":
            self.cond = {**getattr(self, "cond", {}), **tensors}
        if name == "velocity" and pass_id == "uncond":
            tensors = {stream: self.cond[stream] for stream in tensors}
        super().record(name, tensors, pass_id)


def test_replay_names_the_first_wrong_velocity(release):
    capture = _capture(release, _writer(kind=_NeighbouringPass))
    with pytest.raises(EvidenceError) as caught:
        _replay(release, capture)
    assert caught.value.path == "steps[0].passes[1].velocity.video", caught.value


# The module taps


def _own_block_captures(release, wanted, **options):
    """Hook the blocks of a plain run. ``wanted`` lists each (block, model call) to keep."""
    kept, calls, handles = {}, collections.Counter(), []

    def hook(index, module, args, kwargs, output):
        kept[index, calls[index]] = copy.deepcopy((args, kwargs, output))
        calls[index] += 1

    for index, block in enumerate(release.model().velocity_model.transformer_blocks):
        own = functools.partial(hook, index)
        handles.append(block.register_forward_hook(own, with_kwargs=True))
    _plain(release, **options)
    for handle in handles:
        handle.remove()
    return [kept[key] for key in wanted]


EXPECTED_CALLS = {  # max_batch_size -> (block, model call of the run), step, passes of the call
    1: [
        ((1, 0), 0, ("cond",)),
        ((1, 2), 0, ("ptb",)),
        ((1, 12), 3, ("cond",)),
        ((1, 14), 3, ("ptb",)),
        ((2, 15), 3, ("mod",)),
    ],
    3: [((1, 0), 0, PASSES[:3]), ((1, 6), 3, PASSES[:3]), ((2, 7), 3, ("mod",))],
}


@pytest.mark.parametrize("limit", EXPECTED_CALLS)
def test_module_tap_copies_what_the_module_got(release, limit):
    expected = EXPECTED_CALLS[limit]
    own = _own_block_captures(release, [key for key, _, _ in expected], max_batch_size=limit)
    captured = _capture(release, module_taps=TAPS, max_batch_size=limit).modules
    for call, theirs, ((block, _), step, passes) in zip(captured, own, expected, strict=True):
        rows = tuple((pass_id, 0) for pass_id in passes)
        described = call.module, call.step_index, call.rows
        assert described == (f"transformer_blocks.{block}", step, rows)
        _assert_equal_copies((call.args, call.kwargs, call.output), theirs)


def test_module_input_is_copied_before_the_forward(release, monkeypatch):
    forward = release.block.forward

    def overwrite(self, *args, **kwargs):
        output = copy.deepcopy(forward(self, *args, **kwargs))
        next(_tensors((args, kwargs))).zero_()
        return output

    monkeypatch.setattr(release.block, "forward", overwrite)
    taps = [ModuleTap(f"transformer_blocks.{i}", (0,), ("cond",)) for i in (1, 2)]
    first, second = _capture(release, module_taps=taps).modules
    given = next(_tensors((second.args, second.kwargs)))
    assert given.any() and _bits(given) == _bits(next(_tensors(first.output)))


def test_captured_tensors_work_in_autograd(release):
    """The release runs under inference_mode, whose tensors a backward rejects."""
    with torch.inference_mode():
        rejected = torch.ones(2)
    weight = torch.ones(2, requires_grad=True)
    with pytest.raises(RuntimeError, match="[Ii]nference tensor"):
        (weight * rejected).sum().backward()

    run = _run(release)
    for group in (run.capture.modules, run.inputs, run.sunk, run.capture.latents):
        tensors = list(_tensors(group))
        assert tensors and not any(tensor.is_inference() for tensor in tensors)
        weight = torch.ones_like(tensors[0], dtype=torch.float32, requires_grad=True)
        (weight * tensors[0]).sum().backward()
        assert torch.equal(weight.grad, tensors[0].float())


BLOCK = "transformer_blocks.1"
BAD_TAPS = [  # the tap, a part of the message, the case
    (("blocks.9", (0,), ("cond",)), "has no module 'blocks.9'", "one-stage"),
    ((BLOCK, (0, STEPS), ("cond",)), f"step {STEPS}", "one-stage"),
    ((BLOCK, (0, 1), ("cond",)), "step 1", "both skip"),
    ((BLOCK, (0,), ("cond", "ptb")), "step 0", "only cond"),
    ((BLOCK, (-1,), ("cond",)), "needs steps from 0 and passes", "one-stage"),
    ((BLOCK, (), ("cond",)), "needs steps from 0 and passes", "one-stage"),
    ((BLOCK, (0,), ()), "needs steps from 0 and passes", "one-stage"),
    ((BLOCK, (0,), ("positive",)), "needs steps from 0 and passes", "one-stage"),
]


@pytest.mark.parametrize("tap, message, case", BAD_TAPS)
def test_a_module_tap_that_cannot_fire_is_rejected(release, monkeypatch, tap, message, case):
    calls = []
    monkeypatch.setattr(release.velocity_model, "forward", lambda *args: calls.append(args))
    _fails(release, f"'{tap[0]}'", message, module_taps=(ModuleTap(*tap),), **CASES[case])
    assert calls == []


# Every tap must fire


@pytest.mark.parametrize("step", [0, 2])
@pytest.mark.parametrize("name", ["velocity", "clean", BLOCK])
def test_a_model_tap_that_does_not_fire_is_named(release, monkeypatch, name, step):
    """From ``step`` on, the model runs a forward without its hooks."""
    owners = {"velocity": release.velocity_model, "clean": release.clean_model}
    calls, hooked = itertools.count(), step * len(PASSES) * (1 if name in owners else NUM_BLOCKS)

    def call(self, *args, **kwargs):
        run = torch.nn.Module.__call__ if next(calls) < hooked else type(self).forward
        return run(self, *args, **kwargs)

    monkeypatch.setattr(owners.get(name, release.block), "__call__", call)
    tap = ModuleTap(BLOCK, tuple(range(STEPS)), PASSES)
    _fails(release, f"steps[{step}]", f"'{name}' fired 0 times", module_taps=(tap,))


@pytest.mark.parametrize(
    "steps, case", [((0, 1, 2), "one-stage"), ((2,), "one-stage"), ((1,), "both skip")]
)
def test_a_denoiser_tap_that_does_not_fire_is_named(release, monkeypatch, steps, case):
    """At ``steps``, the loop calls the denoiser of the pipeline. A skipped step calls no model."""
    own = []

    def bypassed(loop, inputs):
        tapped = inputs.pop("denoiser")
        # The index of the step is the fifth argument.
        return loop(denoiser=lambda *x: (own[0] if x[4] in steps else tapped)(*x), **inputs)

    _patch_stage(release, monkeypatch, lambda kwargs: own.append(kwargs["denoiser"]) or {})
    _patch_loop(release, monkeypatch, bypassed)
    _fails(release, f"steps[{steps[0]}]: tap 'latent' fired 0 times", **CASES[case])


def test_an_unseen_prompt_encoder_is_named(release):
    """The pipeline keeps calling its own encoder, whatever the harness puts in its place."""
    pipeline = release.pipeline
    encoder = vars(pipeline).pop("prompt_encoder")
    own = property(lambda self: encoder, lambda self, value: None, lambda self: None)
    pipeline.__class__ = type("Deaf", (type(pipeline),), {"prompt_encoder": own})
    _fails(release, "'contexts' fired 0 times")


@pytest.mark.parametrize("draws", [0, 2])
def test_a_wrong_number_of_noise_draws_is_named(release, monkeypatch, draws):
    noise = release.noiser.__call__

    def call(self, state, noise_scale=1.0):
        if draws == 2:
            self._sample_noise(state)
            return noise(self, state, noise_scale)
        x = state.latent
        return replace(state, latent=torch.randn(x.shape, dtype=x.dtype, generator=self.generator))

    monkeypatch.setattr(release.noiser, "__call__", call)
    _fails(release, f"'initial_noise' fired {2 * draws} times, expected 2")


# The noise and the contexts


def test_the_first_draw_needs_a_fresh_generator(release, monkeypatch):
    init = release.noiser.__init__

    def drawn_from(generator):
        torch.randn(1, generator=generator)
        return generator

    other_seed = torch.Generator().manual_seed(CALL["seed"] + 1)
    for change in (drawn_from, lambda generator: other_seed):
        monkeypatch.setattr(
            release.noiser, "__init__", lambda self, generator, f=change: init(self, f(generator))
        )
        _fails(release, "generator", "seed")


def _patch_stage(release, monkeypatch, change):
    """Let the stage run with other arguments than the pipeline and the harness gave it."""
    call = release.stage.__call__
    monkeypatch.setattr(
        release.stage, "__call__", lambda self, **kwargs: call(self, **{**kwargs, **change(kwargs)})
    )


@pytest.mark.parametrize("name", ["video_state", "audio_state", "v_context", "a_context"])
def test_the_loop_must_start_from_what_was_drawn_and_encoded(release, monkeypatch, name):
    """An equal copy is enough to fail."""

    def change(kwargs):
        def loop(**inputs):
            x = inputs[name]
            state = name.endswith("state")
            x = replace(x, latent=x.latent.clone()) if state else x.clone()
            return kwargs["loop"](**{**inputs, name: x})

        return {"loop": loop}

    _patch_stage(release, monkeypatch, change)
    _fails(release, "'initial_noise'" if name.endswith("state") else "'contexts'")


def test_the_noise_must_have_scale_one(release, monkeypatch):
    def change(kwargs):
        return {"noiser": lambda state, noise_scale: kwargs["noiser"](state, 0.5)}

    _patch_stage(release, monkeypatch, change)
    _fails(release, "'initial_noise' has scale 0.5")


# Every model call is compared with the plan


def _tamper(release, monkeypatch, change):
    """Let ``change`` run the transformer on the whole batch of step 0."""
    denoise = release.denoiser.__call__

    def call(self, transformer, video_state, audio_state, sigmas, step_index, *contexts):
        def tampered(video, audio, perturbations):
            return change(transformer, _Pair(video, audio), perturbations)

        tampered.num_blocks = transformer.num_blocks
        used = transformer if step_index else tampered
        return denoise(self, used, video_state, audio_state, sigmas, step_index, *contexts)

    monkeypatch.setattr(release.denoiser, "__call__", call)


def _wrong_input(release, x, name):
    """Return ``x`` with one field wrong, and the first model call that shows it.

    Only the last row, ``mod``, is wrong, unless the field has one value for the whole batch.
    """
    rows, tokens = x.latent.shape[:2]
    if name == "enabled":
        return replace(x, enabled=not x.enabled), 0
    if name == "timesteps":
        value = x.timesteps.per_token().clone()
    elif (value := getattr(x, name)) is None:
        shape = {"context_mask": (7,), "attention_mask": (tokens, tokens)}.get(name, (tokens, 1))
        return replace(x, **{name: torch.ones(rows, *shape)}), 0
    value = value.clone(memory_format=torch.contiguous_format)
    if name == "context":
        value[-1] = value[1]  # the negative one
    else:
        last = value[-1].view(-1)
        last[-1] = last[-1] / 2 + 0.25
    if name == "timesteps":
        return release.with_timesteps(x, value), 3
    return replace(x, **{name: value}), 3


FIELDS = ("latent", "sigma", "timesteps", "positions", "context", "enabled")
MASKS = ("context_mask", "attention_mask", "keyframes_mask")


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("name", FIELDS + MASKS)
def test_a_model_input_that_is_not_the_plan_is_named(release, monkeypatch, name, stream):
    first = []

    def change(transformer, inputs, perturbations):
        wrong, call = _wrong_input(release, getattr(inputs, stream), name)
        first.append(f"steps[0].model_calls[{call}].{stream}.{name}")
        inputs = inputs._replace(**{stream: wrong})
        return transformer(**inputs._asdict(), perturbations=perturbations)

    _tamper(release, monkeypatch, change)
    with pytest.raises(CaptureError) as caught:
        _capture(release)
    assert first[0] in str(caught.value), caught.value


@pytest.mark.parametrize("wrong", ["both masks", "device mask", "host mask"])
def test_stg_on_another_block_is_named(release, monkeypatch, wrong):
    def change(transformer, inputs, perturbations):
        planned = perturbations.block_masks_cpu
        moved = planned.roll(1, 1)  # block 2 instead of 1
        device = planned if wrong == "host mask" else moved
        host = planned if wrong == "device mask" else moved
        return transformer(**inputs._asdict(), perturbations=release.perturbations(device, host))

    _tamper(release, monkeypatch, change)
    _fails(release, "steps[0].model_calls[2].keep_mask")


def _run_rows(release, transformer, inputs, perturbations, index):
    inputs = {stream: _rows(x, index) for stream, x in inputs._asdict().items()}
    mask = perturbations.block_masks_cpu[:, :, index]
    return transformer(**inputs, perturbations=release.perturbations(mask, mask))


def test_other_model_calls_than_the_planned_ones_are_named(release, monkeypatch):
    def reordered(*args):
        """The results go back to their passes, so only the recorded names would be wrong."""
        order = torch.tensor([0, 2, 1, 3])
        return tuple(x[order] for x in _run_rows(release, *args, order))

    def repeated(*args):
        _run_rows(release, *args, slice(None))
        return _run_rows(release, *args, slice(None))

    def without_mod(*args):
        return tuple(torch.cat([x, x[:1]]) for x in _run_rows(release, *args, slice(3)))

    for change, message in (
        (reordered, "steps[0].model_calls[1].video.context"),
        (repeated, "steps[0].model_calls[4] is not planned"),
        (without_mod, "steps[0]: tap 'velocity' fired 3 times, expected 4"),
    ):
        with monkeypatch.context() as patch:
            _tamper(release, patch, change)
            _fails(release, message)


# The loop


def _patch_loop(release, monkeypatch, change):
    loop = release.samplers.euler_denoising_loop
    monkeypatch.setattr(
        release.samplers, "euler_denoising_loop", lambda **inputs: change(loop, inputs)
    )


@pytest.mark.parametrize("first", [0, STEPS - 1])
def test_every_euler_step_is_seen(release, monkeypatch, first):
    """From step ``first`` on, the loop steps with the release's own class."""
    samplers, own = release.samplers, release.samplers.EulerDiffusionStep

    def bypassed(loop, inputs):
        tapped = samplers.EulerDiffusionStep

        class Stepper:
            def step(self, sample, denoised, sigmas, step_index):
                stepper = own() if step_index >= first else tapped()
                return stepper.step(sample, denoised, sigmas, step_index)

        with monkeypatch.context() as patch:
            patch.setattr(samplers, "EulerDiffusionStep", Stepper)
            return loop(**inputs)

    _patch_loop(release, monkeypatch, bypassed)
    _fails(release, f"steps[{first}]: tap 'next_latent' fired 0 times")


def _copy_of(state):
    return replace(state, latent=state.latent.clone())


def _with_denoiser(change):
    """Return a loop whose denoiser gets the arguments that ``change`` returns."""

    def changed(loop, inputs):
        denoiser = inputs["denoiser"]
        return loop(**{**inputs, "denoiser": lambda *args: denoiser(*change(*args))})

    return changed


def _one_step_ahead(loop, inputs):
    samplers = sys.modules["ltx_pipelines.utils.samplers"]

    class Ahead(samplers.EulerDiffusionStep):
        def step(self, sample, denoised, sigmas, step_index):
            return super().step(sample, denoised, sigmas, step_index + 1)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(samplers, "EulerDiffusionStep", Ahead)
        return loop(**inputs)


LOOP_FAULTS = {
    "steps with the next sigma": (_one_step_ahead, "steps[0]: the Euler step 1"),
    "returns a copy": (
        lambda loop, inputs: _Pair(*map(_copy_of, loop(**inputs))),
        "the loop returned another video latent",
    ),
    "steps from another latent": (
        _with_denoiser(lambda x, v, a, *rest: (x, _copy_of(v), _copy_of(a), *rest)),
        "steps[0]: the Euler step 0 got a latent that the denoiser did not get",
    ),
}


@pytest.mark.parametrize("fault", LOOP_FAULTS)
def test_a_loop_that_leaves_the_plan_is_named(release, monkeypatch, fault):
    change, message = LOOP_FAULTS[fault]
    _patch_loop(release, monkeypatch, change)
    _fails(release, message)


def test_the_pipeline_must_call_its_stage_once(release, monkeypatch):
    pipeline = type(release.pipeline)
    call = pipeline.__call__
    monkeypatch.setattr(pipeline, "__call__", lambda self, **inputs: None)
    _fails(release, "did not call its stage")
    monkeypatch.setattr(
        pipeline, "__call__", lambda self, **inputs: (call(self, **inputs), call(self, **inputs))
    )
    _fails(release, "called its stage twice", latent_only=False)


# The callbacks and the manifest


@pytest.mark.parametrize("where", ["open_writer", "sink"])
@pytest.mark.parametrize("source", ["global", "pipeline"])
def test_a_callback_that_draws_random_numbers_is_rejected(release, monkeypatch, where, source):
    generators, init = [None], release.noiser.__init__

    def spy(self, generator):
        generators[0] = generator if source == "pipeline" else None
        init(self, generator)

    def draw(*args):
        torch.rand(1, generator=generators[0])

    def drawing(start):
        draw()
        return _writer()(start)

    monkeypatch.setattr(release.noiser, "__init__", spy)
    open_writer = drawing if where == "open_writer" else _writer(draw)
    _fails(release, "drew random numbers", open_writer=open_writer)


def test_a_callback_that_moves_a_cuda_generator_is_rejected(stand_in, monkeypatch):
    state = torch.zeros(4, dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [state.clone()])
    _capture(stand_in)
    _fails(stand_in, "drew random numbers", open_writer=_writer(lambda *args: state.add_(1)))


def _plan_with(change):
    return dict(plan=lambda plan: replace(plan, **change(plan)))


def _moved_sigmas(plan):
    first, second, *rest = plan.sigmas
    return dict(sigmas=(first, torch.tensor(second * 0.9999).item(), *rest))


def _context_mask(records=()):
    mask = torch.ones(1, 7)
    record = TensorRecord.capture(mask, name="context_mask", layout="BT", stream="video")
    return (*records, record)


def _other_input(name):
    def change(records):
        """Replace one record of the audio by that of another tensor."""
        old = next(r for r in records if (r.stream, r.name) == ("audio", name))
        other = torch.full(old.shape, 0.5, dtype=getattr(torch, old.dtype))
        new = TensorRecord.capture(other, name=name, layout=old.layout, stream="audio")
        return tuple(new if record is old else record for record in records)

    return dict(inputs=change)


def _runtime(**wrong):
    return dict(runtime=lambda runtime: {**runtime, **wrong})


FUSED = replace(_manifest().adapter, merge_mode="fused", strength=0.5)
CONTRADICTIONS = {
    "producer": dict(producer=lambda _: "native"),
    "entry point": dict(entry_point=lambda _: "training"),
    "an adapter that the run lacks": dict(adapter=lambda _: FUSED),
    "device": _runtime(device_kind="cuda"),
    "dtype": _runtime(compute_dtype="float32"),
    "torch version": _runtime(torch_version="1.0"),
    "seed": dict(seed=lambda seed: seed + 1),
    "scales": _plan_with(lambda plan: dict(audio_guidance=replace(AUDIO, cfg_scale=5.0))),
    "frames": _plan_with(lambda plan: dict(num_frames=17)),
    "sigmas": _plan_with(_moved_sigmas),
    "forced uncond": _plan_with(lambda plan: dict(force_uncond_pass=True)),
    "batch size": _runtime(max_batch_size=2),
    "state source": dict(state_source=lambda _: "reference"),
    "initial noise": _other_input("initial_noise"),
    "negative context": _other_input("context_negative"),
    "positions": _other_input("positions"),
    "a mask that the run lacks": dict(
        inputs=_context_mask,
        absent_inputs=lambda names: tuple(n for n in names if n != "video.context_mask"),
    ),
}


@pytest.mark.parametrize("name", CONTRADICTIONS)
def test_a_manifest_that_contradicts_the_run_is_rejected(release, name):
    _fails(release, "manifest.", open_writer=_writer(**CONTRADICTIONS[name]))


def test_an_input_that_open_writer_changes_is_rejected(release):
    def open_writer(start):
        start.inputs["video.initial_noise"].zero_()
        return _writer()(start)

    _fails(release, "manifest.inputs: video.initial_noise", open_writer=open_writer)


def _with_loras(stage, *strengths):
    if isinstance(stage, _Stage):
        loras = tuple(SimpleNamespace(strength=strength) for strength in strengths)
        stage = copy.copy(stage)
        stage._transformer_builder = SimpleNamespace(loras=loras)
        return stage
    from ltx_core.loader import LoraPathStrengthAndSDOps
    from ltx_core.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP as sd_ops

    path = _PATHS["transformer"].replace("transformer", "lora")
    write_lora(path, _PATHS["transformer"])
    return stage.with_loras(tuple(LoraPathStrengthAndSDOps(path, x, sd_ops) for x in strengths))


def test_the_manifest_must_name_the_lora_of_the_run(release):
    """Row 31's use: the manifest of a base run must not seal a run with a LoRA."""
    base, stage = _run(release).capture, release.pipeline.stage
    release.pipeline.stage = _with_loras(stage, 0.5)
    trace = _capture(release, _writer(adapter=lambda _: FUSED)).trace
    if release.kind == "pinned":  # the LoRA of the stand-in does nothing
        velocity = [x.steps[0].passes[0].velocity.video.sha256 for x in (trace, base.trace)]
        assert velocity[0] != velocity[1]
    for wrong in (None, replace(FUSED, strength=1.0), replace(FUSED, merge_mode="unmerged")):
        _fails(release, "manifest.adapter", open_writer=_writer(adapter=lambda _, x=wrong: x))
    release.pipeline.stage = _with_loras(stage, 0.5, 0.5)
    _fails(release, "several LoRAs")


# What is left after a run


@contextlib.contextmanager
def _unchanged(release):
    """Compare every object that the harness could replace, and the plain run after it."""

    def snapshot():
        pipeline = release.pipeline
        parts = [vars(x) for x in (pipeline, pipeline.prompt_encoder, pipeline.stage)]
        objects = [{name: id(value) for name, value in part.items()} for part in parts]
        # The registry hands the same model to the next run, so a leftover hook would fire again.
        model = release.model().velocity_model
        return objects, dict(vars(release.samplers)), model, _hooks(release.model())

    plain, before = _plain(release), snapshot()
    yield
    assert snapshot() == before and before[-1] == 0
    assert _plain(release) == plain


@pytest.mark.parametrize("where", ["prompt encoder", "open_writer", "model", "sink", "decoder"])
def test_a_failed_capture_leaves_nothing_behind(release, monkeypatch, where):
    def fail(*args, **kwargs):
        raise ArithmeticError(where)

    def sink(path, tensor):
        if where == "sink" and path.startswith("steps[2].guided"):
            fail()

    with _unchanged(release):
        with monkeypatch.context() as patch:
            owners = {
                "prompt encoder": type(release.pipeline.prompt_encoder),
                "decoder": type(release.pipeline.video_decoder),
            }
            if where in owners:
                patch.setattr(owners[where], "__call__", fail)
            if where == "model":
                _tamper(release, patch, fail)
            open_writer = fail if where == "open_writer" else _writer(sink)
            options = dict(module_taps=TAPS, latent_only=where != "decoder")
            _fails(release, where, error=ArithmeticError, open_writer=open_writer, **options)
        _capture(release)


# Calls and pipelines that the records could not describe


def test_unsupported_calls_are_rejected_before_anything_runs(release, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("the prompt encoder ran")

    monkeypatch.setattr(type(release.pipeline.prompt_encoder), "__call__", unexpected)
    for frames in (None, True, 0, 16, 121.0, -7):
        _fails(release, "num_frames", num_frames=frames)
    for name in ("enhance_prompt", "generated_keyframes"):
        _fails(release, name, **{name: True})
    _fails(release, "generated_keyframes", generated_keyframes=(8,))
    with pytest.raises(CaptureError, match="open_writer"):
        capture_rollout(release.pipeline, None, module_taps=TAPS, **_call(release))

    stage = release.pipeline.stage
    release.pipeline.stage = stage.with_model_wrapper(lambda model, tools: model)
    _fails(release, "model wrapper")
    wrapper = type("Recorder", (), {"__getattr__": lambda self, name: getattr(stage, name)})
    release.pipeline.stage = wrapper()
    _fails(release, "wrapped in a Recorder")
    for name, message in (
        ("_compilation_config", "compilation config"),
        ("_quantization", "quantization policy"),
    ):
        release.pipeline.stage = copy.copy(stage)
        setattr(release.pipeline.stage, name, object())
        _fails(release, message)


def test_open_writer_must_return_a_writer(release):
    _fails(release, "must return a LedgerWriter", open_writer=lambda start: None)


def test_guidance_that_changes_with_sigma_is_rejected(pinned):
    from ltx_core.components.guiders import MultiModalGuiderFactory

    params = {bound: _reference_params(VIDEO) for bound in (1.0, 0.5)}
    changing = MultiModalGuiderFactory.from_dict(params)
    _fails(pinned, "one set of scales", video_guider_params=changing)


# The prompt features


def test_prompt_capture_equals_a_direct_call(pinned):
    encoder, prompts = pinned.pipeline.prompt_encoder, [CALL["prompt"], CALL["negative_prompt"]]
    with torch.inference_mode():
        contexts = encoder(prompts)
        with encoder._text_encoder_ctx() as text_encoder:
            encoded = text_encoder.encode(prompts)

    capture = capture_prompts(encoder, prompts)
    assert "_text_encoder_ctx" not in vars(encoder)
    _assert_equal_copies(list(capture.contexts), contexts)
    assert len(capture.hidden_states) == 3  # the embedding and two layers
    for i, (hidden_states, mask) in enumerate(encoded):
        own = capture.attention_mask, *capture.hidden_states
        theirs = mask, *hidden_states
        assert all(_bits(a[i : i + 1]) == _bits(b) for a, b in zip(own, theirs, strict=True))
        # Each word of the prompt has one token, and the rest is padding.
        words = [WORDS.index(word) for word in prompts[i].split()]
        tokens = capture.token_ids[i][mask[0].bool()].tolist()
        assert tokens[-len(words) :] == words and WORDS.index("a") not in tokens[: -len(words)]
    assert not any(tensor.is_inference() for tensor in _tensors(capture))

    inputs = _run(pinned).inputs  # the rollout has the same contexts
    for sign, context in zip(("positive", "negative"), capture.contexts, strict=True):
        assert _bits(inputs[f"video.context_{sign}"]) == _bits(context.video_encoding)
        assert _bits(inputs[f"audio.context_{sign}"]) == _bits(context.audio_encoding)

    swapped = capture_prompts(encoder, prompts[::-1])
    assert torch.equal(swapped.token_ids, capture.token_ids.flip(0))
    for ours, theirs in zip(capture.contexts, swapped.contexts, strict=True):
        assert _bits(ours.video_encoding) != _bits(theirs.video_encoding)


def test_prompt_capture_names_a_missing_tap_and_cleans_up(pinned, monkeypatch):
    encoder = pinned.pipeline.prompt_encoder
    for prompts in ("a red fox runs", []):
        with pytest.raises(CaptureError, match="prompts"):
            capture_prompts(encoder, prompts)
    with torch.inference_mode(), encoder._text_encoder_ctx() as text_encoder:
        text_encoder.encode(["a"])
        gemma = text_encoder.model.model
        hooks = _hooks(gemma)  # Transformers adds its own in the first call

    def fail(*args, **kwargs):
        raise ArithmeticError("Gemma failed")

    for name, replacement, error, message in (
        ("__call__", type(gemma).forward, CaptureError, "'hidden_states' fired 0 times"),
        ("forward", fail, ArithmeticError, "Gemma failed"),
    ):
        with monkeypatch.context() as patch, pytest.raises(error, match=message):
            patch.setattr(type(gemma), name, replacement)
            capture_prompts(encoder, ["a"])
    assert _hooks(gemma) == hooks and "_text_encoder_ctx" not in vars(encoder)
    assert capture_prompts(encoder, ["a"]).token_ids.shape[0] == 1
