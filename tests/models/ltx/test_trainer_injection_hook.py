# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the hook into the pinned LTX-2 trainer (RFC #1208 row 44).

Most tests run on a small stand-in and on the pinned trainer code with tiny synthetic models. The
second run needs ``LTX2_REF``, as for row 05's tests, and the packages of ltx-trainer. The oracle
is the release: its own draws, drawn again from the same seed and supplied, must give its step.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import pathlib
import traceback
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

from rl_engine.models.ltx.evidence import TensorRecord
from rl_engine.models.ltx.layout import pack_audio, pack_video
from rl_engine.models.ltx.reference_trainer import (
    TrainerDraws,
    TrainerHookError,
    inject_draws,
    keep_connectors_unprepared,
)
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits

STREAMS = ("video", "audio")
RANDOM = set("rand randn rand_like randn_like randint randperm normal normal_ uniform_".split())
FIRST_FRAME = {"type": "first_frame", "probability": 1.0}
SIGMA, NOISE = ".sigma", ".targets"


@pytest.fixture
def trainer_ref(ltx_ref, monkeypatch):  # noqa: F811
    source = pathlib.Path(os.environ["LTX2_REF"]) / "packages/ltx-trainer/src"
    monkeypatch.syspath_prepend(str(source))
    try:
        import ltx_trainer.trainer  # noqa: F401
    except ImportError as error:
        missing = error.__cause__ or error  # the trainer wraps the errors of its strategies
        if not isinstance(missing, ModuleNotFoundError) or missing.name.startswith("ltx_"):
            raise
        pytest.skip(f"the pinned trainer needs the package {missing.name}")


@pytest.fixture(params=["stand-in", "release"])
def build(request):
    if request.param == "stand-in":
        return StandIn
    request.getfixturevalue("trainer_ref")
    return _release


def _batch(seed=5, size=2, audio_frames=5, dtype=torch.bfloat16):
    generator = torch.Generator().manual_seed(seed)

    def entry(name, shape, **values):
        tensor = torch.randn(size, *shape, generator=generator).to(dtype)
        return {name: tensor, **{k: torch.tensor([v] * size) for k, v in values.items()}}

    video = entry("latents", (128, 3, 2, 2), num_frames=3, height=2, width=2, fps=24.0)
    audio = entry("latents", (8, audio_frames, 16), num_frames=audio_frames)
    mask = {"prompt_attention_mask": (torch.arange(128) >= 100).expand(size, -1)}
    prompts = entry("video_prompt_embeds", (128, 64)) | entry("audio_prompt_embeds", (128, 32))
    return dict(
        video_latents=video, audio_latents=audio, conditions=prompts | mask, idx=torch.arange(size)
    )


def _clean(batch):
    video, audio = (batch[f"{stream}_latents"]["latents"] for stream in STREAMS)
    return {"video": pack_video(video), "audio": pack_audio(audio)}


def _draws(batch, seed=50, streams=STREAMS):
    """Draws from a private generator. No sigma is a BF16 value, so a cast would change it."""
    generator, clean = torch.Generator().manual_seed(seed), _clean(batch)
    sigma = 0.05 + 0.9 * torch.rand(len(batch["idx"]), generator=generator)
    assert (sigma.bfloat16() != sigma).all()
    noise = {s: torch.randn(clean[s].shape, generator=generator).to(clean[s]) for s in streams}
    return TrainerDraws(sigma, noise)


class StandIn:
    """What the hooks touch of the pinned strategy, with the same draws in the same order.

    ``skip`` leaves out a draw that the config announces, and ``extra`` runs after the draws.
    """

    def __init__(self, skip="", extra=None, conditions=(), share_sigmas=True, **generated):
        generated = {s: generated.get(s, True) for s in STREAMS}
        parts = {
            s: g if g is None else SimpleNamespace(is_generated=g) for s, g in generated.items()
        }
        self.config = SimpleNamespace(share_sigmas=share_sigmas, **parts)
        self.skip, self.extra = skip, extra or (torch.rand_like if conditions else lambda x: x)
        self._timestep_sampler = SimpleNamespace(sample_for=self._sample)
        connectors = torch.nn.BatchNorm1d(4).bfloat16().requires_grad_(False)
        # The release lists the transformer first.
        models = {"embeddings_processor": connectors, "transformer": torch.nn.PReLU(128).double()}
        self.models = SimpleNamespace(models=models)

    def _sample(self, clean):
        normal, uniform, choice = torch.randn(len(clean)), *torch.rand(2, len(clean)).unbind()
        return torch.where(choice > 0.1, normal.sigmoid(), uniform)

    def _prepare_training_inputs(self, batch):
        inputs, sigma = SimpleNamespace(video=None, audio=None), None
        inputs.video_targets = inputs.audio_targets = None
        for stream, clean in _clean(batch).items():
            if (
                not getattr(getattr(self.config, stream), "is_generated", False)
                or stream == self.skip
            ):
                continue
            if self.skip == "sigma":
                sigma = torch.full((len(clean),), 0.3)
            elif sigma is None or not self.config.share_sigmas:
                sigma = self._timestep_sampler.sample_for(clean)
            noise, scale = torch.randn_like(clean), sigma.view(-1, 1, 1)
            latent = (1 - scale) * clean + scale * noise
            setattr(inputs, stream, SimpleNamespace(latent=latent, sigma=sigma))
            setattr(inputs, f"{stream}_targets", noise - clean)
        self.extra(clean)
        return inputs

    def _compute_loss(self, batch, models):
        return self._combine_modality_losses(None, None, self._prepare_training_inputs(batch)), {}

    def _combine_modality_losses(self, video, audio, inputs):
        model, loss = self.models.models["transformer"], 0
        for part, targets in (
            (inputs.video, inputs.video_targets),
            (inputs.audio, inputs.audio_targets),
        ):
            if part is not None:
                # Autocast would round the latent to BF16 and hide a small change of sigma.
                with torch.autocast("cpu", enabled=False):
                    prediction = model(part.latent.mT.double()).mT
                loss = loss + (prediction - targets).square().mean((1, 2))
        return loss


class StandInTrainer:
    """The two pinned methods through which the models reach ``accelerator.prepare``."""

    def _prepare_models_for_training(self):
        names = list(self._models.models)
        prepared = self._prepare_tuple([self._models.models[name] for name in names])
        self._models = SimpleNamespace(models=dict(zip(names, prepared, strict=True)))

    def _prepare_tuple(self, modules):
        prepared = self._accelerator.prepare(*modules)
        return (prepared,) if len(modules) == 1 else prepared


def _release_config(root="/", share_sigmas=True, conditions=(), **generated):
    generated = {s: generated.get(s, True) for s in STREAMS}
    folders = {"video": "latents", "audio": "audio_latents"}
    parts = {
        s: g if g is None else dict(is_generated=g, latents_dir=folders[s])
        for s, g in generated.items()
    }
    if conditions:
        parts["video"]["conditions"] = conditions
    return dict(
        name="flexible",
        model=dict(model_path=__file__, text_encoder_path=None),
        training_mode="lora",
        lora=dict(
            rank=4, alpha=4, dropout=0.0, target_modules=["to_k", "to_q", "to_v", "to_out.0"]
        ),
        data=dict(preprocessed_data_root=str(root), num_dataloader_workers=0),
        share_sigmas=share_sigmas,
        **parts,
    )


def _release(**config):
    """Return the pinned strategy with tiny models, prepared as its ``build_models`` does."""
    from ltx_core.model.transformer.model import LTXModel
    from ltx_core.text_encoders.gemma.embeddings_connector import Embeddings1DConnector
    from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessor
    from ltx_trainer.training_strategies.flexible.config import FlexibleStrategyConfig
    from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy
    from ltx_trainer.training_strategies.types import ModelBundle

    strategy = FlexibleStrategy(FlexibleStrategyConfig(**_release_config(**config)))
    torch.manual_seed(1)
    video = dict(num_attention_heads=2, attention_head_dim=32, cross_attention_dim=64)
    audio = dict(num_attention_heads=2, attention_head_dim=16, cross_attention_dim=32)
    audio = {f"audio_{name}": value for name, value in audio.items()}
    flags = dict(cross_attention_adaln=True, apply_gated_attention=True, ff_bias=False)
    transformer = LTXModel(num_layers=2, **video, **audio, **flags)
    with torch.no_grad():
        for parameter in transformer.parameters():
            parameter.normal_(0, 0.05)
    transformer = strategy._setup_lora(transformer.bfloat16().requires_grad_(False)).train()
    transformer.get_base_model().set_gradient_checkpointing(True)
    connectors = EmbeddingsProcessor(
        video_connector=Embeddings1DConnector(32, num_attention_heads=2, num_layers=2),
        audio_connector=Embeddings1DConnector(16, num_attention_heads=2, num_layers=2),
    )
    connectors = connectors.bfloat16().requires_grad_(False)
    models = {"transformer": transformer, "embeddings_processor": connectors}
    strategy.models = ModelBundle(models=models)
    return strategy


def _trainer(strategy, accelerator):
    if isinstance(strategy, StandIn):
        trainer = StandInTrainer()
    else:
        from ltx_trainer.trainer import LtxvTrainer

        trainer = object.__new__(LtxvTrainer)
    trainer._training_strategy, trainer._accelerator = strategy, accelerator
    trainer._models = strategy.models
    return trainer


def _fields(**modalities):
    """Return a copy of every tensor in the model inputs, by stream and name."""
    values = {f"{s}.{k}": v for s, m in modalities.items() if m for k, v in vars(m).items()}
    values = {k: v if torch.is_tensor(v) else getattr(v, "values", v) for k, v in values.items()}
    return {k: v.detach().clone() for k, v in values.items() if torch.is_tensor(v)}


def _step(strategy, batch, autocast=True):
    """Run loss and backward from seed 7. Return every loss input, the loss, the gradients and the
    final RNG state."""
    seen, combine = {}, strategy._combine_modality_losses

    def spy(video, audio, inputs):
        seen.update(_fields(video=inputs.video, audio=inputs.audio))
        targets = {s: getattr(inputs, f"{s}_targets") for s in STREAMS}
        seen.update({s + NOISE: x.clone() for s, x in targets.items() if x is not None})
        return combine(video, audio, inputs)

    strategy._combine_modality_losses = spy
    transformer = strategy.models.models["transformer"]
    transformer.zero_grad()
    torch.manual_seed(7)
    try:
        with torch.autocast("cpu", torch.bfloat16, enabled=autocast):
            loss, _ = strategy._compute_loss(batch, strategy.models)
        loss.mean().backward()
    finally:
        del strategy._combine_modality_losses
    grads = {
        f"grad.{k}": p.grad.clone() for k, p in transformer.named_parameters() if p.grad is not None
    }
    assert any(grad.any() for grad in grads.values())
    return {**seen, **grads, "loss": loss.detach(), "rng": torch.get_rng_state()}


def _differences(actual, expected):
    """Names whose bits differ, or that only one side has."""
    shared = actual.keys() & expected.keys()
    changed = {name for name in shared if not _same_bits(actual[name], expected[name])}
    return changed | (actual.keys() ^ expected.keys())


def _not_supplied(step, draws, batch):
    """Names of the loss inputs that are not exactly the supplied sigma and ``noise - clean``."""
    expected = {s + NOISE: noise - _clean(batch)[s] for s, noise in draws.noise.items()}
    expected.update({s + SIGMA: draws.sigma for s in draws.noise})
    return _differences({name: step[name] for name in expected}, expected)


def _rng_after(*draws):
    torch.manual_seed(7)
    for draw in draws:
        draw()
    return torch.get_rng_state()


def _records(draws):
    streams = [s for s in STREAMS if s in draws.noise]
    noise = [
        TensorRecord.capture(draws.noise[s], name="noise", layout="BTC", stream=s) for s in streams
    ]
    return (TensorRecord.capture(draws.sigma, name="sigma", layout="B"), *noise)


def test_the_releases_own_draws_give_the_releases_step(build):
    strategy, clean = build(), _clean(_batch())
    released = _step(strategy, _batch())
    torch.manual_seed(7)
    sigma = strategy._timestep_sampler.sample_for(clean["video"])
    draws = TrainerDraws(sigma, {s: torch.randn_like(clean[s]) for s in STREAMS})
    assert torch.equal(torch.get_rng_state(), released["rng"])  # nothing else was drawn
    with inject_draws(strategy, lambda batch: draws) as used:
        injected = _step(strategy, _batch())
    assert _differences(injected, released) == {"rng"} and used == [_records(draws)]
    assert torch.equal(injected["rng"], _rng_after())

    one_bit = draws.noise["audio"].clone(memory_format=torch.contiguous_format)
    one_bit.view(torch.int16).view(-1)[one_bit.float().abs().argmax()] ^= 1
    # One FP32 ULP is the smallest possible change of sigma, and the loss of both shows it.
    for wrong in (
        replace(draws, noise={**draws.noise, "audio": one_bit}),
        replace(draws, noise={**draws.noise, "video": draws.noise["video"] / 2}),
        replace(draws, sigma=sigma.nextafter(torch.ones(()))),
    ):
        with inject_draws(strategy, lambda batch: wrong) as used:  # noqa: B023
            assert "loss" in _differences(_step(strategy, _batch()), released)
        assert used == [_records(wrong)] != [_records(draws)]
        assert used[0][0].same_tensor(_records(draws)[0]) == (wrong.sigma is sigma)


CONFIGS = [
    {},
    {"audio": False},
    {"audio": None, "share_sigmas": False},
    {"video": False, "share_sigmas": False},
    {"video": None},
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("config", CONFIGS, ids=str)
def test_supplied_tensors_reach_the_loss_unchanged(build, config, dtype):
    strategy, batch = build(**config), functools.partial(_batch, dtype=dtype)
    streams = [s for s in STREAMS if config.get(s, True)]
    draws = _draws(batch(), streams=streams)
    # Another memory layout, with audio listed first.
    turned = {s: draws.noise[s].mT.contiguous().mT for s in reversed(streams)}
    bounds = replace(draws, sigma=torch.tensor([0.0, 1.0]))
    steps = []
    for supplied in (draws, replace(draws, noise=turned), bounds):
        before = _records(supplied)
        with inject_draws(strategy, lambda batch: supplied) as used:  # noqa: B023
            steps.append(_step(strategy, batch()))
        assert _not_supplied(steps[-1], supplied, batch()) == set()
        assert torch.equal(steps[-1]["rng"], _rng_after())
        assert used == [before] == [_records(supplied)]
    assert _differences(steps[0], steps[1]) == set()


def test_changed_or_swapped_noise_is_seen_at_the_loss(build):
    """The hook accepts both, because it cannot know what the caller meant."""
    strategy, batch = build(), functools.partial(_batch, audio_frames=12)
    draws = _draws(batch())
    video, audio = draws.noise["video"], draws.noise["audio"]
    scaled = {"video": video, "audio": (audio.float() * 1.01).to(audio.dtype)}
    swapped = {"video": audio, "audio": video}
    for noise, changed in ((scaled, ["audio"]), (swapped, STREAMS)):
        with inject_draws(strategy, lambda batch: replace(draws, noise=noise)):  # noqa: B023
            step = _step(strategy, batch())
        assert _not_supplied(step, draws, batch()) == {s + NOISE for s in changed}


class Trace(TorchFunctionMode):
    """List the random draws. ``noise`` answers ``randn_like`` instead of a draw."""

    def __init__(self, noise=()):
        super().__init__()
        self.calls, self.noise = [], list(noise)

    def __torch_function__(self, function, types, args=(), kwargs=None):
        name = getattr(function, "__name__", "")
        if name == "randn_like" and self.noise:
            return self.noise.pop(0)
        result = function(*args, **(kwargs or {}))
        if name in RANDOM:
            self.calls.append((name, tuple(result.shape)))
        return result


def test_which_draws_of_the_release_remain(trainer_ref):
    strategy, batch = _release(), _batch()
    draws, clean, sampler = _draws(batch), _clean(batch), strategy._timestep_sampler
    fixed = SimpleNamespace(sample_for=lambda clean: draws.sigma)
    sigma = [("randn", (2,)), ("rand", (2,)), ("rand", (2,))]
    noise = [("randn_like", (2, 12, 128)), ("randn_like", (2, 5, 128))]
    draw_sigma = functools.partial(sampler.sample_for, clean["video"])
    draw_noise = [functools.partial(torch.randn_like, clean[s]) for s in STREAMS]
    supplied, hook = draws.noise.values(), lambda: inject_draws(strategy, lambda batch: draws)
    for used, answers, context, calls, replay in (
        (sampler, (), contextlib.nullcontext, sigma + noise, [draw_sigma, *draw_noise]),
        (fixed, (), contextlib.nullcontext, noise, draw_noise),
        (sampler, supplied, contextlib.nullcontext, sigma, [draw_sigma]),
        (sampler, (), hook, [], []),
    ):
        strategy._timestep_sampler, expected = used, _rng_after(*replay)
        torch.manual_seed(7)
        with context(), Trace(answers) as trace:
            strategy._prepare_training_inputs(batch)
        assert trace.calls == calls and torch.equal(torch.get_rng_state(), expected)
    # The trace also sees a global draw inside the hook.
    leak = lambda batch: torch.rand(3) is None or draws  # noqa: E731
    with (
        pytest.raises(TrainerHookError, match="RNG"),
        inject_draws(strategy, leak),
        Trace() as trace,
    ):
        strategy._prepare_training_inputs(batch)
    assert trace.calls == [("rand", (3,))]


def test_release_is_unchanged_after_the_hook(build):
    strategy = build()
    released, attributes = _step(strategy, _batch()), dict(vars(strategy))
    error = ValueError("from the caller")

    def fail(batch):
        raise error

    with inject_draws(strategy, _draws):
        assert _differences(_step(strategy, _batch()), released) >= {"loss", "rng"}
    assert _differences(_step(strategy, _batch()), released) == set()
    for source in (_draws, fail):
        with pytest.raises(ValueError) as caught, inject_draws(strategy, source):
            _step(strategy, _batch())
            raise error
        assert caught.value is error
        assert _differences(_step(strategy, _batch()), released) == set()
    assert vars(strategy) == attributes
    # A hook that leaves its sampler behind.
    strategy._timestep_sampler = SimpleNamespace(sample_for=lambda x: _draws(_batch()).sigma)
    assert _differences(_step(strategy, _batch()), released) >= {"loss", "rng"}


def _put(tensor, index, value):
    tensor = tensor.clone(memory_format=torch.contiguous_format)
    tensor.view(-1)[index] = value
    return tensor


WRONG_DRAWS = {
    "only sigma": lambda draws: replace(draws, noise={}),
    "only the noise": lambda draws: replace(draws, sigma=None),
    "no audio noise": lambda draws: replace(draws, noise={"video": draws.noise["video"]}),
    "no video noise": lambda draws: replace(draws, noise={"audio": draws.noise["audio"]}),
    "unknown stream": lambda draws: replace(draws, noise={**draws.noise, "text": draws.sigma}),
    "audio is None": lambda draws: replace(draws, noise={**draws.noise, "audio": None}),
    "nothing": lambda draws: None,
}
WRONG_TENSOR = {
    "one sample": lambda x: x[:1],
    "meta device": lambda x: x.to("meta"),
    "first is NaN": lambda x: _put(x, 0, math.nan),
    "last is NaN": lambda x: _put(x, -1, math.nan),
    "infinite": lambda x: _put(x, 1, -math.inf),
    "FP64": lambda x: x.double(),
}
WRONG_SIGMA = WRONG_TENSOR | {
    "[B, 1]": lambda x: x[:, None],
    "BF16": lambda x: x.bfloat16(),
    "timestep": lambda x: x * 1000,
    "negative": lambda x: _put(x, 1, -1e-7),
    "above one": lambda x: _put(x, 0, 1 + 2e-7),
}
WRONG_NOISE = WRONG_TENSOR | {
    "FP32": lambda x: x.float(),
    "unpacked": lambda x: x.mT.unflatten(2, (-1, 1, 1)),
    "one token short": lambda x: x[:, 1:],
}
WRONG = {"draws": WRONG_DRAWS, "sigma": WRONG_SIGMA, "video": WRONG_NOISE, "audio": WRONG_NOISE}


def _check_rejected(strategy, source, match, calls, monkeypatch):
    """The source must raise after ``calls`` calls of the pinned method, and leave no trace."""
    released, seen, method = _step(strategy, _batch()), [], type(strategy)._prepare_training_inputs
    with monkeypatch.context() as patch, pytest.raises(TrainerHookError, match=match):
        count = lambda self, batch: seen.append(batch) or method(self, batch)  # noqa: E731
        patch.setattr(type(strategy), "_prepare_training_inputs", count)
        with inject_draws(strategy, source):
            _step(strategy, _batch())
    assert len(seen) == calls
    unmoved = torch.equal(torch.get_rng_state(), _rng_after())
    assert _differences(_step(strategy, _batch()), released) == set()
    return unmoved


@pytest.mark.parametrize("part, name", [(part, name) for part in WRONG for name in WRONG[part]])
def test_wrong_draws_are_rejected(build, monkeypatch, part, name):
    """An incomplete set is rejected before the pinned method runs."""
    draws, change = _draws(_batch()), WRONG[part][name]
    if part == "draws":
        wrong = change(draws)
    elif part == "sigma":
        wrong = replace(draws, sigma=change(draws.sigma))
    else:
        wrong = replace(draws, noise={**draws.noise, part: change(draws.noise[part])})
    match, calls = ("source returned|supply sigma", 0) if part == "draws" else (part, 1)
    assert _check_rejected(build(), lambda batch: wrong, match, calls, monkeypatch)


def test_draws_that_do_not_fit_the_config_are_rejected(build, monkeypatch):
    for config, match, calls in (
        ({"video": False}, "video", 0),
        ({"audio": False}, "audio", 0),
        ({"share_sigmas": False}, "sigma", 1),
    ):
        assert _check_rejected(build(**config), _draws, match, calls, monkeypatch)


def test_draws_from_the_un_injected_stream_are_rejected(build, monkeypatch):
    strategy, clean = build(), _clean(_batch())

    def sample_and_drop(batch):
        strategy._timestep_sampler.sample_for(clean["video"])
        return _draws(batch)

    def global_noise(batch):
        return replace(_draws(batch), noise={s: torch.randn_like(clean[s]) for s in STREAMS})

    condition = build(conditions=[FIRST_FRAME])
    for strategy, source in (
        (strategy, sample_and_drop),
        (strategy, global_noise),
        (condition, _draws),
    ):
        assert not _check_rejected(strategy, source, "(?i)rng|random", 1, monkeypatch)


FAULTS = [
    ({"extra": torch.randn_like}, "more noise"),
    ({"extra": lambda x: torch.randn_like(x, dtype=torch.float32)}, "other arguments"),
    ({"skip": "audio"}, "unused"),
    ({"skip": "sigma"}, "unused"),
]


@pytest.mark.parametrize("fault, match", FAULTS, ids=str)
def test_every_tensor_must_be_used_exactly_once(fault, match):
    strategy = StandIn(**fault)
    with pytest.raises(TrainerHookError, match=match), inject_draws(strategy, _draws):
        strategy._prepare_training_inputs(_batch())


def test_hook_needs_a_step_and_cannot_be_nested(build):
    strategy, draws = build(), _draws(_batch())
    with pytest.raises(TrainerHookError, match="no step"), inject_draws(strategy, _draws):
        pass
    nothing = lambda batch: None  # noqa: E731
    moves_the_rng = lambda batch: torch.rand(3) is not None and draws  # noqa: E731
    for rejected in (nothing, moves_the_rng):
        with pytest.raises(TrainerHookError, match="no step"), inject_draws(strategy, rejected):
            with contextlib.suppress(TrainerHookError):
                _step(strategy, _batch())
    with inject_draws(strategy, lambda batch: draws) as used:
        with pytest.raises(TrainerHookError, match="already"), inject_draws(strategy, nothing):
            pytest.fail("the second hook was installed")
        assert _not_supplied(_step(strategy, _batch()), draws, _batch()) == set()
    assert used == [_records(draws)]


def test_source_that_initializes_cuda_is_rejected(monkeypatch):
    """Its state from before is unknown, so a draw there would go unnoticed."""
    ready = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: bool(ready))
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [torch.zeros(4)])
    strategy, source = StandIn(), lambda batch: ready.append(1) or _draws(batch)
    with pytest.raises(TrainerHookError, match="initialized CUDA"), inject_draws(strategy, source):
        strategy._prepare_training_inputs(_batch())
    with inject_draws(strategy, _draws) as used:  # already initialized
        strategy._prepare_training_inputs(_batch())
    assert len(used) == 1


class RecordingAccelerator:
    """Records what ``prepare`` gets and wraps it. The meta device shows a move without a GPU."""

    def __init__(self, distributed_type):
        self.distributed_type, self.device, self.prepared = (
            distributed_type,
            torch.device("meta"),
            [],
        )

    def prepare(self, *modules):
        self.prepared.append(modules)
        wrapped = tuple(SimpleNamespace(module=module) for module in modules)
        return wrapped if len(wrapped) > 1 else wrapped[0]


@pytest.mark.parametrize("kind", ["FSDP", "NO", "MULTI_GPU"])
@pytest.mark.parametrize("hook", [contextlib.nullcontext, keep_connectors_unprepared])
def test_connectors_stay_out_of_prepare_only_under_fsdp(build, hook, kind):
    trainer = _trainer(build(), RecordingAccelerator(kind))
    models, attributes = dict(trainer._models.models), set(vars(trainer))
    connectors, transformer = models["embeddings_processor"], models["transformer"]
    withheld = hook is keep_connectors_unprepared and kind == "FSDP"
    with hook(trainer):
        trainer._prepare_models_for_training()
        assert trainer._prepare_tuple(["optimizer"])[0].module == "optimizer"
    bundle, first = trainer._models.models, (transformer,) if withheld else tuple(models.values())
    assert trainer._accelerator.prepared == [first, ("optimizer",)]
    assert list(bundle) == list(models) and bundle["transformer"].module is transformer
    kept = bundle["embeddings_processor"]
    assert (kept if withheld else kept.module) is connectors
    tensors = [*connectors.parameters(), *connectors.buffers()]
    assert {x.device.type for x in tensors} == {"meta" if withheld else "cpu"}
    assert {x.dtype for x in connectors.parameters()} == {torch.bfloat16}
    assert set(vars(trainer)) == attributes


def test_connector_hook_rejects_wrong_use(build):
    trainer, error = _trainer(build(), RecordingAccelerator("FSDP")), ValueError("from the caller")
    with pytest.raises(TrainerHookError, match="not prepare"), keep_connectors_unprepared(trainer):
        trainer._prepare_tuple(["optimizer"])
    with pytest.raises(ValueError) as caught, keep_connectors_unprepared(trainer):
        raise error
    list(trainer._models.models["embeddings_processor"].parameters())[-1].requires_grad_()
    with pytest.raises(TrainerHookError, match="trainable"), keep_connectors_unprepared(trainer):
        trainer._prepare_models_for_training()
    assert caught.value is error and trainer._accelerator.prepared == [("optimizer",)]


def test_missing_private_name_raises_at_installation():
    for hook in (lambda x: inject_draws(x, _draws), keep_connectors_unprepared):
        with pytest.raises((AttributeError, TrainerHookError)), hook(SimpleNamespace()):
            pytest.fail("the hook was installed")


def _train(root, monkeypatch, hook):
    """Run ``LtxvTrainer.train()`` and return index, loss and RNG state of every step."""
    import ltx_trainer.trainer as module
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState
    from ltx_trainer.config import LtxTrainerConfig

    AcceleratorState._reset_state(reset_partial_state=True)
    monkeypatch.setattr(module, "Accelerator", functools.partial(Accelerator, cpu=True))
    config = LtxTrainerConfig(
        training_strategy=_release_config(root),
        optimization=dict(steps=6, batch_size=1, mixed_precision_mode="bf16"),
        validation=dict(interval=None),
        checkpoints=dict(interval=None),
        output_dir=str(root / "out"),
    )
    trainer, steps = module.LtxvTrainer(config), []
    strategy = trainer._training_strategy
    compute, strategy.models = strategy._compute_loss, _release().models

    def spy(batch, models):
        loss, metrics = compute(batch, models)
        steps.append((batch["idx"].item(), loss.item(), torch.get_rng_state().numpy().tobytes()))
        return loss, metrics

    strategy.build_models, strategy._compute_loss = lambda: strategy.models, spy
    strategy.preprocessing_fingerprint = lambda: None
    with hook(trainer):
        trainer.train(disable_progress_bars=True)
    return steps


def test_whole_training_run(trainer_ref, tmp_path, monkeypatch):
    sealed, records = {}, []
    folders = dict(video_latents="latents", audio_latents="audio_latents", conditions="conditions")
    for index in range(4):
        batch = _batch(seed=100 + index, size=1)
        sealed[index] = _draws(batch, seed=index)
        for source, folder in folders.items():
            (tmp_path / folder).mkdir(exist_ok=True)
            entry = {name: value[0].clone() for name, value in batch[source].items()}
            torch.save(entry, tmp_path / folder / f"{index}.pt")

    @contextlib.contextmanager
    def inject(trainer):
        strategy, source = trainer._training_strategy, lambda batch: sealed[batch["idx"].item()]
        with keep_connectors_unprepared(trainer), inject_draws(strategy, source) as used:
            yield
        records.extend(used)

    released = _train(tmp_path, monkeypatch, contextlib.nullcontext)
    injected = _train(tmp_path, monkeypatch, inject)
    assert len(released) == len({state for _, _, state in released}) == 6
    assert records == [_records(sealed[index]) for index, _, _ in injected]
    assert {loss for _, loss, _ in injected}.isdisjoint(loss for _, loss, _ in released)
    for hook in (contextlib.nullcontext, keep_connectors_unprepared):
        assert _train(tmp_path, monkeypatch, hook) == released


def _prepare_and_step(accelerator, hook, batch, draws):
    """Prepare the pinned models. Return a step, what the DiT received in it, and the records."""
    strategy, received = _release(), {}
    trainer = _trainer(strategy, accelerator)
    model = strategy.models.models["transformer"].get_base_model()
    receive = lambda model, args, inputs: received.update(  # noqa: E731
        _fields(video=inputs["video"], audio=inputs["audio"])
    )
    model.register_forward_pre_hook(receive, with_kwargs=True)
    with hook(trainer):
        trainer._prepare_models_for_training()
    strategy.models = trainer._models
    with inject_draws(strategy, lambda batch: draws) as used:
        step = _step(strategy, batch, autocast=False)
    return step, received, used[0]


def _check_dit_inputs(step, received, record, is_cast):
    """Under FSDP the DiT gets one BF16 cast of every FP32 input. The record is of the original."""
    handed = {name: step[name] for name in received}
    fp32 = {name for name, value in handed.items() if value.dtype == torch.float32}
    fields = ("latent", "sigma", "timesteps", "positions")
    assert fp32 >= {f"{stream}.{field}" for stream in STREAMS for field in fields}
    assert _differences(received, handed) == (fp32 if is_cast else set())
    if is_cast:
        once = {name: x.bfloat16() if name in fp32 else x for name, x in handed.items()}
        assert _differences(received, once) == set()
    for stream in STREAMS:
        at_dit = TensorRecord.capture(received[stream + SIGMA], name="sigma", layout="B")
        assert record.same_tensor(at_dit) != is_cast


def test_one_process_hands_the_dit_the_supplied_values(trainer_ref):
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(reset_partial_state=True)
    accelerator, draws = Accelerator(mixed_precision="bf16", cpu=True), _draws(_batch())
    result = _prepare_and_step(accelerator, keep_connectors_unprepared, _batch(), draws)
    assert _not_supplied(result[0], draws, _batch()) == set() and result[2] == _records(draws)
    _check_dit_inputs(*result[:2], result[2][0], is_cast=False)


def _fsdp_rank(rank, folder):
    """One of two gloo ranks: run a step as released, then with the hook."""
    import yaml
    from accelerate import Accelerator, DistributedType, FullyShardedDataParallelPlugin
    from accelerate.state import PartialState

    vendor = "packages/ltx-trainer/configs/accelerate/fsdp.yaml"
    config = yaml.safe_load((pathlib.Path(os.environ["LTX2_REF"]) / vendor).read_text())
    # Accelerate rejects these two on the CPU, and does not enter FSDP there by itself.
    off = dict(fsdp_sync_module_states=False, fsdp_cpu_ram_efficient_loading=False)
    for name, value in (config["fsdp_config"] | off).items():
        value = str(value).lower() if isinstance(value, bool) else str(value)
        os.environ[name.upper().replace("LAYER_CLS", "CLS")] = value
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1")
    torch.set_num_threads(4)
    store, limit = f"file://{folder}/store", timedelta(seconds=120)
    torch.distributed.init_process_group("gloo", store, limit, world_size=2, rank=rank)
    accelerator = Accelerator(mixed_precision=config["mixed_precision"], cpu=True)
    os.environ["ACCELERATE_USE_FSDP"] = "true"
    plugin = FullyShardedDataParallelPlugin()
    plugin.set_mixed_precision(config["mixed_precision"])
    state, cpu = accelerator.state, torch.device("cpu")
    state.fsdp_plugin, state.distributed_type, state.device = plugin, DistributedType.FSDP, cpu
    # The shared state too, so that the DiT runs inside autocast, as in the vendor's launch.
    PartialState._shared_state.update(distributed_type=DistributedType.FSDP, device=cpu)
    assert accelerator.native_amp

    batch = functools.partial(_batch, seed=5 + rank)
    draws = _draws(batch(), seed=50 + rank)
    with pytest.raises(RuntimeError, match="must match the size") as caught:
        _prepare_and_step(accelerator, contextlib.nullcontext, batch(), draws)
    assert "create_embeddings" in [frame.name for frame in traceback.extract_tb(caught.tb)]
    result = _prepare_and_step(accelerator, keep_connectors_unprepared, batch(), draws)
    assert result[0]["loss"].isfinite().all()
    assert _not_supplied(result[0], draws, batch()) == set() and result[2] == _records(draws)
    _check_dit_inputs(*result[:2], result[2][0], is_cast=True)
    pathlib.Path(folder, f"{rank}.done").touch()
    torch.distributed.destroy_process_group()


def test_two_fsdp_ranks(trainer_ref, tmp_path):
    """The release shards the connectors, which are not called through ``forward``, and fails."""
    torch.multiprocessing.spawn(_fsdp_rank, args=(str(tmp_path),), nprocs=2)
    assert len(list(tmp_path.glob("*.done"))) == 2
