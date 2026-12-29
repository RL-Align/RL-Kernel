# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky 6.0 Lite image tail (RFC #1209 row 20).

``_native`` builds every keyword of each transformer call. The reference is the pinned pipeline with
reduced random parts, or the same inputs written from its source around a stub VAE, for machines
without Diffusers. Both sides call the same VAE, so equal bits say nothing about its accuracy. The
loop takes the recorded velocities, so a wrong input shows at its own pass and does not spread.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_map_only

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky import image_tail_conditioning as image_tail
from rl_engine.models.kandinsky.av_layout import VideoPatchSpec
from rl_engine.models.kandinsky.checkpoint import load_lite_manifest, verify_config, verify_file
from rl_engine.models.kandinsky.image_tail_conditioning import ImageTail, ImageTailError
from rl_engine.models.kandinsky.schedule import (
    KANDINSKY_LITE_EULER_CONFIG,
    DualStreamEulerScheduler,
    StaticShiftEulerSchedule,
)
from rl_engine.models.kandinsky.strict_cuda_profile import (
    DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS,
    strict_cuda_environment,
)

BF16, FP32 = torch.bfloat16, torch.float32
CONTRACT = load_contract()
STEPS = 3
# Pixels and frames of the pipeline call, then the latents of one sample without the tail.
SMALL = (32, 48, 17), (5, 4, 6, 4), (31, 4)
PROFILE = (480, 864, 121), (31, 60, 108, 16), (218, 4)
RELEASE_DIR = os.environ.get("KANDINSKY_LITE_RELEASE_DIR")


class Case(NamedTuple):
    tail: bool = True
    batch: int = 1
    dtype: torch.dtype = BF16
    vae_dtype: torch.dtype = BF16
    guidance: float = 5.0
    cpu_generator: bool = False


CASES = {
    "tail": Case(),
    "tail_2_samples": Case(batch=2),
    "tail_fp32_no_cfg": Case(batch=2, dtype=FP32, vae_dtype=FP32, guidance=1.0),
    "tail_fp32_vae": Case(vae_dtype=FP32),
    "tail_cpu_generator": Case(cpu_generator=True),
    "t2av": Case(tail=False, batch=2),
    "t2av_fp32": Case(tail=False, dtype=FP32, vae_dtype=FP32),
}


@pytest.fixture(scope="module", autouse=True)
def _discard_first_exp():
    """With PyTorch 2.13 on the CPU, the first threaded ``exp`` of a process can be partly wrong."""
    torch.ones(1 << 20).exp()


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
        ),
    ]
)
def device(request):
    """The device, inside the strict environment on CUDA."""
    if request.param == "cpu":
        yield "cpu"
        return
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS:
        pytest.skip("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before the run")
    with strict_cuda_environment():
        yield "cuda"


def _normal(shape, seed, device="cpu", dtype=FP32):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(device, dtype)


def _generator(case, device):
    return torch.Generator("cpu" if case.cpu_generator else device).manual_seed(17)


def _text(case, device):
    """States, pooled states and mask of the conditional and the unconditional pass. Only the first
    has padded prompts, and each sample has its own length."""
    lengths = torch.arange(case.batch, device=device)[:, None]
    mask = torch.arange(6, device=device) < 5 - lengths
    return [
        (_normal((case.batch, 6, 32), 30 + i, device), _normal((case.batch, 16), 40 + i, device), m)
        for i, m in enumerate((mask, None))
    ][: 2 if case.guidance > 1 else 1]


class StubVAE(torch.nn.Module):
    """The interface of the pinned VAE around a small posterior."""

    config = SimpleNamespace(
        scaling_factor=0.476986, spatial_compression_ratio=8, latent_channels=4
    )

    def __init__(self, dtype, device):
        super().__init__()
        self.weight = torch.nn.Parameter(_normal((4, 3), 1, device, dtype))

    @property
    def dtype(self):
        return self.weight.dtype

    def encode(self, x):
        mean = torch.einsum("bcthw,dc->bdthw", x[..., ::8, ::8], self.weight)

        def sample(generator):
            noise = torch.randn(
                mean.shape, generator=generator, device=generator.device, dtype=mean.dtype
            )
            return mean + (mean / 4).exp() * noise.to(mean.device)

        return SimpleNamespace(latent_dist=SimpleNamespace(mean=mean, sample=sample))


def _call(text, dtype, hidden_states, audio, timestep, positions, ids):
    """The keywords of one transformer call. The text inputs are supplied, on both sides."""
    states, pooled, mask = text
    return dict(
        hidden_states=hidden_states,
        audio_hidden_states=audio,
        encoder_hidden_states=states.to(dtype),
        pooled_projections=pooled.to(dtype),
        timestep=timestep,
        visual_rope_pos=positions,
        encoder_attention_mask=mask,
        visual_token_type_ids=ids,
        return_dict=False,
    )


def _pinned_pipeline(channels, case, device, vae):
    """The pinned pipeline with random reduced parts, or with ``vae`` as its video VAE."""
    pytest.importorskip("transformers")
    diffusers = pytest.importorskip("diffusers")
    if not diffusers.utils.is_torch_available():
        pytest.skip("the pinned Diffusers needs PyTorch 2.6 or newer")
    torch.manual_seed(0)
    vae = vae or diffusers.AutoencoderKLHunyuanVideo(
        latent_channels=channels, block_out_channels=(8,) * 4, layers_per_block=1, norm_num_groups=2
    )
    streams = dict(in_visual_dim=channels, out_visual_dim=channels, in_audio_dim=4, out_audio_dim=4)
    widths = dict(in_text_dim=32, in_text_dim2=16, time_dim=16, model_dim=16, ff_dim=24)
    layers = dict(num_text_blocks=1, num_visual_blocks=1, axes_dims=(4, 2, 2))
    options = dict(ca_rope=True, cross_gates=True, fix_modulation=True, audio_freqs_scaling=0.144)
    transformer = diffusers.Kandinsky6Transformer3DModel(
        **streams, **widths, **layers, **options, visual_token_type_num_embeddings=2
    )
    # 345 / 8 audio latents per second: 218 for 121 frames, as in the Lite profile.
    audio = dict(mel_bins=8, latent_channels=4, hidden_channels=8, layers_per_block=1)
    audio_vae = diffusers.MMAudioVAE(**audio, sample_rate=345, n_fft=16, hop_length=4)
    pipe = diffusers.Kandinsky6TI2VAPipeline(
        transformer=transformer.to(case.dtype),
        vae=vae.to(case.vae_dtype),
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(shift=5.0),
        audio_vae=audio_vae,
        vocoder=diffusers.MMAudioVocoder(num_mels=8, upsample_initial_channel=64),
        **dict.fromkeys(("text_encoder", "tokenizer", "text_encoder_2", "tokenizer_2")),
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def _pinned(case, device, sizes=SMALL, vae=None):
    """Run the pinned pipeline and record what it gives the transformer, and what it returns."""
    (height, width, frames), video_shape, _ = sizes
    pipe = _pinned_pipeline(video_shape[-1], case, device, vae)
    model, generator = pipe.transformer, _generator(case, device)
    size = dict(height=height, width=width)
    from PIL import Image

    # Another aspect ratio than the video, so the pinned processor resizes and crops.
    images = [
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (50, 60, 3), dtype=np.uint8))
        for i in range(case.batch)
    ]
    ref = SimpleNamespace(passes=[], velocities=[], after=[], kept=[], tokens=[], block=[])
    ref.text, ref.vae = _text(case, device), pipe.vae
    ref.type_weight = model.visual_token_type_embeddings.weight.detach()
    ref.pixels = pipe.video_processor.preprocess(images, **size, resize_mode="crop")

    def before_transformer(module, args, kwargs):
        ref.passes.append(tree_map_only(torch.Tensor, torch.clone, kwargs))

    def after_projection(module, args, out):
        ref.tokens.append((args[0].clone(), out.clone()))

    def before_noise(*args, _prepare_latents=pipe.prepare_latents, **kwargs):
        ref.noise_rng_state = generator.get_state()
        return _prepare_latents(*args, **kwargs)

    def after_step(pipe, step, timestep, tensors):
        ref.kept.append(tensors["latents"])
        ref.after.append(tensors["latents"].clone())
        return {}

    model.register_forward_pre_hook(before_transformer, with_kwargs=True)
    model.register_forward_hook(lambda m, args, out: ref.velocities.append(out))
    model.visual_embeddings.in_layer.register_forward_hook(after_projection)
    model.visual_transformer_blocks[0].register_forward_pre_hook(
        lambda m, args: ref.block.append(args[0].clone())
    )
    pipe.prepare_latents = before_noise
    pipe._get_prompt_embeds = lambda prompt, *_: ref.text[prompt[0] == "negative"]
    out = pipe(
        prompt=["prompt"] * case.batch,
        negative_prompt="negative",
        image=images if case.tail else None,
        num_frames=frames,
        num_inference_steps=STEPS,
        guidance_scale=case.guidance,
        generator=generator,
        output_type="latent",
        callback_on_step_end=after_step,
        **size,
    )
    ref.frames, ref.audio, ref.final_rng_state = out.frames, out.audio, generator.get_state()
    return ref


def _formula(case, device):
    """The same record, written from the source of the pinned pipeline, with random velocities."""
    (height, width, _), (frames, h, w, channels), audio_shape = SMALL
    ref = SimpleNamespace(passes=[], velocities=[], after=[], kept=[])
    ref.text, ref.vae = _text(case, device), StubVAE(case.vae_dtype, device)
    ref.pixels = _normal((case.batch, 3, height, width), 5).clamp(-1, 1)
    generator = _generator(case, device)

    def draw(*shape):
        return torch.randn(
            shape, generator=generator, device=generator.device, dtype=case.dtype
        ).to(device)

    options = dict(dtype=case.dtype, device=device)
    video = torch.zeros(case.batch, frames + case.tail, h, w, channels, **options)
    ids = positions = None
    if case.tail:
        pixels = ref.pixels.to(device, case.vae_dtype)[:, :, None]
        latents = ref.vae.encode(pixels).latent_dist.sample(generator) * 0.476986
        tail = latents.detach()[:, :, 0].movedim(1, -1).to(case.dtype)
        ids = torch.tensor([[0] * frames + [1]] * case.batch, device=device)
        axes = [*range(frames), 0], range(h // 2), range(w // 2)
        positions = tuple(torch.tensor(list(axis), device=device) for axis in axes)
    ref.noise_rng_state = generator.get_state()
    video[:, :frames] = draw(case.batch, frames, h, w, channels)
    audio = draw(case.batch, *audio_shape)
    ref.final_rng_state = generator.get_state()
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, STEPS, device=device)
    for step in range(STEPS):
        model_input = torch.zeros(*video.shape[:-1], 2 * channels + 1, **options)
        if case.tail:
            video[:, frames] = tail
            model_input[:, frames, ..., 2 * channels] = 1
        model_input[..., :channels] = video
        for text in ref.text:
            timestep = schedule.timesteps[step].repeat(case.batch)
            ref.passes.append(_call(text, case.dtype, model_input, audio, timestep, positions, ids))
            shapes = enumerate((video.shape, audio.shape), 50 + 2 * len(ref.passes))
            ref.velocities.append(
                tuple(_normal(shape, seed, device, case.dtype) for seed, shape in shapes)
            )
        delta = schedule.sigmas[step + 1] - schedule.sigmas[step]
        velocity = _guided(ref, step, case)
        video, audio = (
            (x.float() + delta * v).to(case.dtype) for x, v in zip((video, audio), velocity)
        )
        ref.after.append(video.clone())
    ref.frames, ref.audio = video[:, :frames].movedim(-1, 1), audio.mT
    return ref


REFERENCES = {"formula": _formula, "pinned": _pinned}
every_reference = pytest.mark.parametrize("reference", REFERENCES)


def _guided(ref, step, case):
    if case.guidance == 1:
        return ref.velocities[step]
    conditional, unconditional = ref.velocities[2 * step : 2 * step + 2]
    return tuple(u + case.guidance * (c - u) for c, u in zip(conditional, unconditional))


def _native(ref, case, device, sizes=SMALL, **change):
    """Every keyword of each transformer call. The module makes the video input, the noise, the
    positions and the types; ``timestep`` and the updates are row 04's, and the text inputs and the
    velocities come from ``ref``. ``change`` replaces one function of the module with a wrong one.
    """
    run = SimpleNamespace(passes=[], after=[], kept=[])
    generator = _generator(case, device)
    start = change.get("draw", image_tail.draw_initial_latents)(
        (case.batch, *sizes[1]),
        (case.batch, *sizes[2]),
        generator=generator,
        device=device,
        dtype=case.dtype,
        vae=ref.vae if case.tail else None,
        pixels=ref.pixels if case.tail else None,
    )
    run.noise_rng_state, run.final_rng_state = start.noise_rng_state, generator.get_state()
    video, audio, tail, ids, positions = start.video, start.audio, None, None, None
    if case.tail:
        tail = ImageTail(start.clean, num_frames=sizes[1][0])
        video = change.get("append", ImageTail.append)(tail, video)
        ids, positions = tail.token_type_ids, tail.positions
    ids = change.get("ids", lambda x: x)(ids)
    positions = change.get("positions", lambda x: x)(positions)
    model_input = change.get("model_input", image_tail.visual_model_input)
    scheduler = DualStreamEulerScheduler(
        StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, STEPS, device=device)
    )
    for step, timestep in enumerate(scheduler.schedule.timesteps):
        video, hidden = model_input(video, tail)
        run.kept.append((video, video.clone()))
        t = timestep.expand(case.batch)
        run.passes += [_call(x, case.dtype, hidden, audio, t, positions, ids) for x in ref.text]
        velocity = _guided(ref, step, case)
        video = scheduler.step("video", velocity[0], timestep, video)
        audio = scheduler.step("audio", velocity[1], timestep, audio)
        run.after.append(video)
        run.kept.append((video, video.clone()))
    run.frames = (tail.strip(video) if case.tail else video).permute(0, 4, 1, 2, 3)
    run.audio = audio.permute(0, 2, 1)
    return run


def _same_bits(actual, expected):
    """Unlike ``torch.equal``, this tells -0.0 from 0.0."""
    if not isinstance(expected, torch.Tensor) or not isinstance(actual, torch.Tensor):
        return actual is expected
    same = actual.dtype == expected.dtype and actual.device == expected.device
    return (
        same and torch.equal(actual, expected) and torch.equal(actual.signbit(), expected.signbit())
    )


def _differences(run, ref):
    """(pass, input) of every model input that differs, in the order of the calls. The layout of the
    two streams counts too, because it can change the bits of the forward."""
    found = []
    for index, (actual, expected) in enumerate(zip(run.passes, ref.passes, strict=True)):
        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            got = actual[name]
            if isinstance(value, tuple) and isinstance(got, tuple):
                pairs = zip(got, value, strict=True)
                found += [
                    (index, f"{name}[{i}]") for i, p in enumerate(pairs) if not _same_bits(*p)
                ]
            elif not _same_bits(got, value):
                found.append((index, name))
            elif name.endswith("hidden_states") and got.stride() != value.stride():
                found.append((index, f"{name} layout"))
    return found


@every_reference
@pytest.mark.parametrize("case", CASES.values(), ids=CASES)
def test_inputs_match_the_reference(reference, case, device):
    ref = REFERENCES[reference](case, device)
    assert len(ref.passes) == STEPS * len(ref.text)
    assert (ref.passes[0]["encoder_attention_mask"] == 0).any()
    for _ in range(2):  # exact repeats, the VAE included
        run = _native(ref, case, device)
        assert _differences(run, ref) == []
        assert all(_same_bits(x, y) for x, y in zip(run.after, ref.after, strict=True))
        for name in ("noise_rng_state", "final_rng_state", "frames", "audio"):
            assert _same_bits(getattr(run, name), getattr(ref, name)), name
        assert run.frames.shape[2] == SMALL[1][0]


def _posterior_after_the_noise(*shapes, vae, pixels, **options):
    noise = image_tail.draw_initial_latents(*shapes, **options)
    return noise._replace(clean=image_tail.encode_reference_image(vae, pixels, **options))


def _audio_before_video(video_shape, audio_shape, *, vae, pixels, generator, device, dtype):
    options = dict(generator=generator, device=device, dtype=dtype)
    clean = image_tail.encode_reference_image(vae, pixels, **options)
    state = generator.get_state()
    audio, video = (torch.randn(shape, **options) for shape in (audio_shape, video_shape))
    return image_tail.InitialLatents(video, audio, clean, state)


def _with_clean(change):
    """The draws, with ``change(clean, vae, pixels)`` as the clean latents."""

    def draw(*shapes, vae, pixels, **options):
        start = image_tail.draw_initial_latents(*shapes, vae=vae, pixels=pixels, **options)
        return start._replace(clean=change(start.clean, vae, pixels).detach())

    return draw


def _posterior_mean(clean, vae, pixels):
    mean = vae.encode(pixels.to(clean.device, vae.dtype)[:, :, None]).latent_dist.mean
    return (mean * vae.config.scaling_factor)[:, :, 0].permute(0, 2, 3, 1).to(clean.dtype)


def _scaled_after_the_cast(clean, vae, pixels):
    posterior = vae.encode(pixels.to(clean.device, vae.dtype)[:, :, None]).latent_dist
    latents = posterior.sample(torch.Generator(clean.device).manual_seed(17)).to(clean.dtype)
    return (latents * vae.config.scaling_factor)[:, :, 0].permute(0, 2, 3, 1)


def _with_mask(video, tail):
    """The model input with mask 1 on the last frame, whatever ``tail`` is."""
    video, hidden = image_tail.visual_model_input(video, tail)
    hidden[:, -1, ..., -1] = 1
    return video, hidden


def _tail_first(tail, video):
    return torch.cat([tail.clean[:, None], video], 1)


def _tail_position(value):
    return lambda axes: (torch.cat([axes[0][:-1], axes[0].new_tensor([value])]), *axes[1:])


# The first input that differs, in pass 0; the replaced function; the wrong one.
WRONG = {
    "posterior after the noise": ("hidden_states", "draw", _posterior_after_the_noise),
    "audio noise before the video": ("hidden_states", "draw", _audio_before_video),
    "posterior mean": ("hidden_states", "draw", _with_clean(_posterior_mean)),
    "samples exchanged": ("hidden_states", "draw", _with_clean(lambda x, *_: x.flip(0))),
    "tail before the frames": ("hidden_states", "append", _tail_first),
    "mask omitted": ("hidden_states", "model_input", lambda x, _: image_tail.visual_model_input(x)),
    "tail at the next position": ("visual_rope_pos[0]", "positions", _tail_position(5)),
    "tail at position 1": ("visual_rope_pos[0]", "positions", _tail_position(1)),
    "types omitted": ("visual_token_type_ids", "ids", lambda x: None),
    "types all 0": ("visual_token_type_ids", "ids", torch.zeros_like),
    "types exchanged": ("visual_token_type_ids", "ids", lambda x: 1 - x),
}


@every_reference
def test_wrong_variants_fail_at_the_named_input(reference, device):
    case = CASES["tail_2_samples"]
    ref = REFERENCES[reference](case, device)
    for label, (name, replaced, wrong) in WRONG.items():
        run = _native(ref, case, device, **{replaced: wrong})
        assert _differences(run, ref)[0] == (0, name), label
    # Without the mask, only the mask channel of the tail differs.
    run = _native(ref, case, device, model_input=WRONG["mask omitted"][2])
    changed = run.passes[0]["hidden_states"] != ref.passes[0]["hidden_states"]
    assert changed[:, -1, ..., -1].all() and changed.sum() == changed[:, -1, ..., -1].numel()

    case = CASES["tail_fp32_vae"]
    ref = REFERENCES[reference](case, device)
    run = _native(ref, case, device, draw=_with_clean(_scaled_after_the_cast))
    assert _differences(run, ref)[0] == (0, "hidden_states")

    case = CASES["t2av"]
    ref = REFERENCES[reference](case, device)
    zeros = torch.zeros(case.batch, SMALL[1][0], dtype=torch.long, device=device)
    run = _native(ref, case, device, ids=lambda x: zeros)
    assert _differences(run, ref)[0] == (0, "visual_token_type_ids")
    run = _native(ref, case, device, model_input=_with_mask)
    assert _differences(run, ref)[0] == (0, "hidden_states")


@every_reference
def test_the_tail_is_reset_before_each_forward(reference, device):
    """Without the reset, step 0 is right and both passes of each later step have a wrong tail."""
    case = CASES["tail"]
    ref = REFERENCES[reference](case, device)

    def without_reset(video, tail):
        return video, _with_mask(video, None)[1]

    run = _native(ref, case, device, model_input=without_reset)
    assert _differences(run, ref) == [(i, "hidden_states") for i in range(2, 2 * STEPS)]
    for actual, expected in zip(run.passes, ref.passes, strict=True):
        assert torch.equal(actual["hidden_states"][:, :-1], expected["hidden_states"][:, :-1])


def test_a_kept_record_does_not_change(device):
    """The module never writes to its input, so a record needs no copy."""
    case = CASES["tail"]
    ref = _formula(case, device)
    run = _native(ref, case, device)
    assert all(torch.equal(kept, copy) for kept, copy in run.kept)
    clean = run.passes[0]["hidden_states"][:, -1, ..., :4].clone()
    tail = ImageTail(clean.requires_grad_(), num_frames=5)
    clean.detach().zero_()
    assert tail.clean.any() and not tail.clean.requires_grad


def test_the_pinned_pipeline_changes_a_kept_record(device):
    """It writes the clean tail into the latents of the step before."""
    ref = _pinned(CASES["tail"], device)
    changed = [kept != copy for kept, copy in zip(ref.kept, ref.after, strict=True)]
    assert [x[:, -1].any().item() for x in changed] == [True] * (STEPS - 1) + [False]
    assert not any(x[:, :-1].any() for x in changed)


@pytest.mark.parametrize("case", [CASES["tail_2_samples"], CASES["tail_fp32_no_cfg"]], ids=str)
def test_pinned_patch_tokens_and_token_types(case, device):
    """The model input goes into the projection of row 10, and its output into add_token_types."""
    ref = _pinned(case, device)
    run = _native(ref, case, device)
    spec = VideoPatchSpec(channels=9, patch_size=(1, 2, 2))
    for inputs, (patches, tokens), block in zip(run.passes, ref.tokens, ref.block, strict=True):
        video = inputs["hidden_states"].permute(0, 4, 1, 2, 3)
        assert _same_bits(spec.patchify_input(video), patches.flatten(1, 3))
        exchanged = spec.patchify_input(video.transpose(3, 4))
        assert not torch.equal(exchanged, patches.flatten(1, 3))
        tokens, ids = tokens.flatten(1, 3), inputs["visual_token_type_ids"]
        assert _same_bits(image_tail.add_token_types(tokens, ids, ref.type_weight), block)
        for wrong in (torch.zeros_like(ids), 1 - ids):
            typed = image_tail.add_token_types(tokens, wrong, ref.type_weight)
            assert not torch.equal(typed, block)


def _ratio(actual, expected, dtype, op_class, judgment):
    """The largest error divided by the allowed one, both tensors over the RMS of the reference."""
    tier = resolve_tolerance(CONTRACT, judgment=judgment, op_class=op_class, dtype=dtype)
    actual, expected = actual.double(), expected.double()
    rms = expected.square().mean().sqrt()
    allowed = tier.atol + tier.rtol * expected.abs() / rms
    return ((actual - expected).abs() / rms / allowed).max().item()


def _pinned_token_types(tokens, ids, weight, grid):
    """The operators of the pinned forward, on ``[B, T, h, w, D]``."""
    types = F.embedding(ids, weight)
    return (tokens.unflatten(1, grid) + types[:, :, None, None, :]).flatten(1, 3)


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("centred", [False, True], ids=["independent", "centred"])
@pytest.mark.parametrize("grid", [(32, 30, 54), (6, 2, 3)], ids=["profile", "small"])
def test_token_types_meet_their_tier(grid, centred, dtype, device):
    """The value and the token gradient: elementwise. The weight gradient of each type: reduction,
    only printed if the mean of the output gradient is removed. The bits are always the pinned ones.
    The reference is in FP64, because on the CPU its weight gradient in FP32 is less exact than the
    graded FP32 one, and changes from run to run.
    """
    batch, frames, width = 1 if grid[0] == 32 else 2, grid[0], 256
    tokens = _normal((batch, math.prod(grid), width), 60, device, dtype)
    weight = _normal((2, width), 61, device, dtype)
    cotangent = _normal(tokens.shape, 62)
    if centred:
        cotangent -= cotangent.mean(1, keepdim=True)
    cotangent = cotangent.to(device, dtype)
    ids = torch.zeros(batch, frames, dtype=torch.long, device=device)
    ids[:, -1] = 1
    ids[1:, 0] = 1  # each sample its own

    def run(call, *inputs):
        inputs = [x.detach().requires_grad_() for x in inputs]
        value = call(inputs[0], ids, inputs[1])
        d_tokens, d_weight = torch.autograd.grad(value, inputs, cotangent.to(value.dtype))
        return [value.detach(), d_tokens, *d_weight]

    def reference(tokens, ids, weight):
        return tokens + weight[ids.repeat_interleave(grid[1] * grid[2], 1)]

    actual = run(image_tail.add_token_types, tokens, weight)
    pinned = run(lambda *args: _pinned_token_types(*args, grid), tokens, weight)
    assert all(_same_bits(x, y) for x, y in zip(actual, pinned, strict=True))
    expected = run(reference, tokens.double(), weight.double())
    tiers = [("elementwise", "forward_accuracy"), ("elementwise", "gradient_accuracy")]
    tiers += [("reduction", "gradient_accuracy")] * 2

    def ratios(factor=1.0):
        return [
            _ratio(x.double() * factor, y, dtype, *tier)
            for x, y, tier in zip(actual, expected, tiers, strict=True)
        ]

    held = 2 if centred else 4
    print(f"\n{device} {dtype} {grid} centred={centred}: {[f'{x:.3g}' for x in ratios()]}", end="")
    assert all(x <= 1 for x in ratios()[:held])
    for factor in (0.0, 0.5, 1.1, math.nan):
        assert not any(x <= 1 for x in ratios(factor)[:held]), factor
    omitted = _ratio(tokens, expected[0], dtype, *tiers[0])
    assert omitted > 1


def test_one_frame(device):
    """The smallest video: one frame and its tail, and token types of a single frame."""
    video, clean = _normal((2, 1, 4, 6, 4), 1, device), _normal((2, 4, 6, 4), 2, device)
    tail = ImageTail(clean, num_frames=1)
    latents, model_input = image_tail.visual_model_input(tail.append(video), tail)
    assert torch.equal(tail.strip(latents), video) and torch.equal(latents[:, 1], clean)
    assert model_input[..., -1].flatten(2).unique(dim=2).tolist() == [[[0], [1]]] * 2
    tokens, weight = _normal((2, 6, 8), 3, device), _normal((2, 8), 4, device)
    ids = tail.token_type_ids[:, 1:]
    assert torch.equal(image_tail.add_token_types(tokens, ids, weight), tokens + weight[1])


def _strided(x):
    """The same values with gaps in memory and the dimensions stored in reverse order."""
    order = tuple(reversed(range(x.dim())))
    stored = x.permute(order).repeat_interleave(2, dim=-1).contiguous()
    view = stored[..., ::2].permute(order)
    assert torch.equal(view, x) and not view.is_contiguous()
    return view


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
def test_memory_layout_does_not_change_values(dtype, device):
    video = _normal((2, 5, 4, 6, 4), 1, device, dtype)
    clean = _normal((2, 4, 6, 4), 2, device, dtype)
    tokens, weight = _normal((2, 36, 8), 3, device, dtype), _normal((2, 8), 4, device, dtype)
    pixels = _normal((2, 3, 32, 48), 5, device).tanh()
    ids = ImageTail(clean, 5).token_type_ids

    def outputs(change):
        tail = ImageTail(change(clean), 5)
        latents, model_input = image_tail.visual_model_input(change(tail.append(video)), tail)
        draws = _draw(
            video_shape=video.shape,
            audio_shape=(2, 6, 4),
            device=device,
            dtype=dtype,
            vae=StubVAE(FP32, device),
            pixels=change(pixels),
        )
        added = image_tail.add_token_types(change(tokens), change(ids), change(weight))
        return [tail.append(change(video)), tail.strip(latents), model_input, added, *draws[:3]]

    for strided, contiguous in zip(outputs(_strided), outputs(torch.clone), strict=True):
        assert torch.equal(strided, contiguous)


def test_strip_returns_a_view(device):
    """Writing to the result changes the latents that the caller still holds."""
    tail = ImageTail(torch.zeros(1, 4, 6, 4, device=device), num_frames=5)
    latents = tail.append(torch.zeros(1, 5, 4, 6, 4, device=device))
    tail.strip(latents).fill_(1)
    assert latents[:, :-1].all() and not latents[:, -1].any()


def _draw(**change):
    options = dict(
        video_shape=(1, 5, 4, 6, 4),
        audio_shape=(1, 6, 4),
        generator=torch.Generator().manual_seed(17),
        device="cpu",
        dtype=BF16,
        vae=StubVAE(FP32, "cpu"),
        pixels=torch.zeros(1, 3, 32, 48),
    )
    return image_tail.draw_initial_latents(**{**options, **change})


class TwoFrameVAE(StubVAE):
    def encode(self, x):
        return super().encode(x.repeat(1, 1, 2, 1, 1))


@pytest.mark.parametrize(
    "change, message",
    [
        ({"video_shape": (1, 5, 4, 6)}, "video_shape must be a 5D"),
        ({"video_shape": (1, 0, 4, 6, 4)}, "video_shape entries must be positive"),
        ({"video_shape": (1, 5, 3, 6, 4), "vae": None, "pixels": None}, "divisible by 2"),
        ({"audio_shape": (1, 6)}, "audio_shape must be a 3D"),
        ({"audio_shape": (2, 6, 4)}, "same batch size"),
        ({"video_shape": (2, 5, 4, 6, 4), "audio_shape": (2, 6, 4)}, "needs a VAE"),
        ({"video_shape": (1, 5, 6, 4, 4)}, "needs a VAE"),
        ({"video_shape": (1, 5, 4, 6, 8)}, "needs a VAE"),
        ({"generator": None}, "one torch.Generator"),
        ({"generator": [torch.Generator()]}, "one torch.Generator"),
        ({"generator": None, "vae": None, "pixels": None}, "one torch.Generator"),
        ({"dtype": torch.int64}, "floating-point"),
        ({"dtype": "bf16"}, "floating-point"),
        ({"vae": None}, "together"),
        ({"pixels": None}, "together"),
        ({"pixels": torch.zeros(3, 32, 48)}, "needs a VAE"),
        ({"pixels": torch.zeros(1, 3, 32, 48, dtype=torch.uint8)}, "floating-point"),
        ({"pixels": torch.full((1, 3, 32, 48), 1.01)}, "finite and lie"),
        ({"pixels": torch.full((1, 3, 32, 48), -1.01)}, "finite and lie"),
        ({"pixels": torch.full((1, 3, 32, 48), math.nan)}, "finite and lie"),
        ({"vae": TwoFrameVAE(FP32, "cpu")}, "one latent frame"),
    ],
)
def test_wrong_draws_leave_the_generator_unchanged(change, message):
    right = _draw().clean
    assert right.shape == (1, 4, 6, 4) and not right.requires_grad
    generator = torch.Generator().manual_seed(3)
    before = generator.get_state()
    with pytest.raises(ValueError, match=message):
        _draw(**{"generator": generator, **change})
    assert torch.equal(generator.get_state(), before)


def test_wrong_tensors_are_rejected():
    clean, video = torch.zeros(1, 4, 6, 4), torch.zeros(1, 5, 4, 6, 4)
    tail = ImageTail(clean, num_frames=5)
    latents = tail.append(video)
    ids, tokens, weight = tail.token_type_ids, torch.zeros(1, 36, 8), torch.zeros(2, 8)
    encode, add = image_tail.encode_reference_image, image_tail.add_token_types
    model_input, vae = image_tail.visual_model_input, StubVAE(FP32, "cpu")
    pixels = torch.zeros(1, 3, 32, 48)
    options = dict(generator=torch.Generator(), device="cpu", dtype=BF16)
    nan = clean.clone()
    nan[0, 0, 0, 0] = math.nan
    wrong = {
        "encode: no generator": lambda: encode(vae, pixels, **{**options, "generator": None}),
        "encode: int64": lambda: encode(vae, pixels, **{**options, "dtype": torch.int64}),
        "encode: one color": lambda: encode(vae, torch.zeros(1, 1, 32, 48), **options),
        "encode: odd latent height": lambda: encode(vae, torch.zeros(1, 3, 40, 48), **options),
        "encode: odd latent width": lambda: encode(vae, torch.zeros(1, 3, 32, 40), **options),
        "tail: rank": lambda: ImageTail(clean[0], 5),
        "tail: no samples": lambda: ImageTail(clean[:0], 5),
        "tail: dtype": lambda: ImageTail(clean.long(), 5),
        "tail: NaN": lambda: ImageTail(nan, 5),
        "tail: odd height": lambda: ImageTail(clean[:, :3], 5),
        "tail: odd width": lambda: ImageTail(clean[:, :, :5], 5),
        "tail: no frames": lambda: ImageTail(clean, 0),
        "append: twice": lambda: tail.append(latents),
        "append: dtype": lambda: tail.append(video.double()),
        "append: channels": lambda: tail.append(video[..., :3]),
        "append: samples": lambda: tail.append(video.repeat(2, 1, 1, 1, 1)),
        "strip: twice": lambda: tail.strip(tail.strip(latents)),
        "model input: no tail yet": lambda: model_input(video, tail),
        "model input: dtype": lambda: model_input(latents.double(), tail),
        "model input: device": lambda: model_input(latents.to("meta"), tail),
        "model input: rank": lambda: model_input(video[0]),
        "model input: dtype, T2AV": lambda: model_input(video.long()),
        "model input: odd grid, T2AV": lambda: model_input(video[:, :, :3]),
        "types: tokens on their grid": lambda: add(tokens.unflatten(1, (6, 6)), ids, weight),
        "types: tokens of another length": lambda: add(tokens[:, :-1], ids, weight),
        "types: samples": lambda: add(tokens, ids.repeat(2, 1), weight),
        "types: none": lambda: add(tokens, None, weight),
        "types: one dimension": lambda: add(tokens, ids[0], weight),
        "types: int32": lambda: add(tokens, ids.int(), weight),
        "types: no frames": lambda: add(tokens, ids[:, :0], weight),
        "types: 2": lambda: add(tokens, ids * 2, weight),
        "types: -1": lambda: add(tokens, -ids, weight),
        "types: weight dtype": lambda: add(tokens.to(BF16), ids, weight),
        "types: weight rank": lambda: add(tokens, ids, weight[0]),
        "types: weight width": lambda: add(tokens, ids, weight[:, :1]),
    }
    for label, call in wrong.items():
        with pytest.raises(ImageTailError):
            call()
            pytest.fail(f"{label} was accepted")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_a_cuda_generator_cannot_draw_for_the_cpu():
    with pytest.raises(ImageTailError, match="cannot draw for cpu"):
        _draw(generator=torch.Generator("cuda"))


@pytest.mark.skipif(
    not RELEASE_DIR, reason="set KANDINSKY_LITE_RELEASE_DIR to a folder with the released vae/"
)
def test_released_vae_at_profile_size(device):
    """The released video VAE in BF16 at the Lite size; the other parts are random."""
    if device == "cpu":
        pytest.skip("the released VAE is run on CUDA")
    diffusers = pytest.importorskip("diffusers")
    component = load_lite_manifest().components["vae"]
    verify_config(component, RELEASE_DIR)
    for name, pinned in component.files.items():
        verify_file(Path(RELEASE_DIR, name), pinned)
    vae = diffusers.AutoencoderKLHunyuanVideo.from_pretrained(
        Path(RELEASE_DIR, "vae"), torch_dtype=BF16, local_files_only=True
    )
    case = CASES["tail"]
    ref = _pinned(case, device, PROFILE, vae)
    assert ref.passes[0]["hidden_states"].shape == (1, 32, 60, 108, 33)
    for _ in range(2):
        run = _native(ref, case, device, PROFILE)
        assert _differences(run, ref) == []
        assert all(_same_bits(x, y) for x, y in zip(run.after, ref.after, strict=True))
        for name in ("noise_rng_state", "final_rng_state", "frames", "audio"):
            assert _same_bits(getattr(run, name), getattr(ref, name)), name
    run = _native(ref, case, device, PROFILE, draw=_with_clean(_posterior_mean))
    assert _differences(run, ref)[0] == (0, "hidden_states")
