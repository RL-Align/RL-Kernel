# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Checked taps on the pinned LTX-2 one-stage pipeline (RFC #1208 row 06). Reference-only code.

``capture_rollout`` and ``capture_prompts`` run the unmodified ``TI2VidOneStagePipeline`` and
``PromptEncoder`` of ``ltx-pipelines`` from Lightricks/LTX-2 at
c3a7efb18256cba2d76cc32f5b47811d7c9ad642. They use private names of that commit, and the caller
must check the commit. The taps supply nothing. A tap that did not fire, and a model call that
differs from the row 05 plan, end the run with an error that names the place.

A run that passes does not show that

- the loaded files are the released ones, or that the prompt is the intended one. The caller
  compares digests and token IDs.
- the manifest is right where ``_check_manifest`` does not compare it: the device name, the
  attention route, TF32 and determinism, the LoRA file, and labels such as the case, the profiles
  and the license.
- a recorded value is right. Only a replay can tell.
- the DiT got its inputs in a contiguous layout. The ledger holds contiguous copies, and the
  digests do not see the layout, although it can change the output bits.
- the keep-mask is right for blocks that the loaded model does not have.
- the DiT got the pinned table of timesteps, or its ``zero_index``. The check of a model call
  compares the timestep of each token.
- no callback drew from Python ``random`` or NumPy. The check covers the global PyTorch generators
  and the generator of the pipeline.
- the model drew no random numbers in the loop.

Offloaded and streamed models were not tested. During a capture one class of the sampler module is
replaced, so no second capture and no other thread may sample. Every tap copies to the host: do not
time a captured run.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import functools
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from rl_engine.models.ltx.evidence import (
    OPTIONAL_INPUTS,
    EvidenceTrace,
    Stream,
    TensorRecord,
    TrajectoryPlan,
)
from rl_engine.models.ltx.guidance import PASS_IDS, GuidanceParams, GuidancePlan
from rl_engine.models.ltx.ledger import LedgerWriter, ModelCall, Rows, model_calls
from rl_engine.models.ltx.reference_trainer import _rng_state
from rl_engine.models.ltx.schedule import STREAM_NAMES, StreamState

_LAYOUTS = {"positions": "BATE", "attention_mask": "BTS"}  # every other input is "BTC"


class CaptureError(RuntimeError):
    """Raised when a run cannot be captured, or when it is not the run that its records say."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CaptureError(message)


def _require_fired(tap: str, count: int, expected: int, step: int | None = None) -> None:
    where = "" if step is None else f"steps[{step}]: "
    _require(count == expected, f"{where}tap {tap!r} fired {count} times, expected {expected}")


@dataclass(frozen=True)
class ModuleTap:
    """Copy what a submodule of the transformer gets and returns, at some steps and passes.

    ``module`` is a name such as ``"transformer_blocks.28"``. The module must run once in every
    model call that holds one of the passes.
    """

    module: str
    steps: tuple[int, ...]
    pass_ids: tuple[str, ...]


@dataclass(frozen=True)
class ModuleCall:
    """One call of a tapped module. ``rows`` names the pass and the sample of each batch row.

    The tensors are CPU copies with the strides that the module got, and autograd can use them.
    """

    module: str
    step_index: int
    rows: Rows
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    output: Any


@dataclass(frozen=True)
class RunStart:
    """What a run starts from, observed before its first model call.

    ``inputs`` holds contiguous CPU copies by manifest key, such as ``"video.positions"``.
    """

    height: int
    width: int
    num_frames: int
    fps: float
    seed: int
    sigmas: torch.Tensor
    video_guidance: GuidanceParams
    audio_guidance: GuidanceParams
    force_uncond_pass: bool
    max_batch_size: int
    inputs: dict[str, torch.Tensor]

    @property
    def absent_inputs(self) -> tuple[str, ...]:
        keys = (f"{stream}.{name}" for stream in STREAM_NAMES for name in OPTIONAL_INPUTS)
        return tuple(key for key in keys if key not in self.inputs)

    def records(self) -> tuple[TensorRecord, ...]:
        records = []
        for key, tensor in self.inputs.items():
            stream, name = key.split(".")
            layout = _LAYOUTS.get(name, "BTC")
            records.append(
                TensorRecord.capture(tensor, name=name, layout=layout, stream=cast(Stream, stream))
            )
        return tuple(records)

    def trajectory_plan(self) -> TrajectoryPlan:
        return TrajectoryPlan(
            height=self.height,
            width=self.width,
            num_frames=self.num_frames,
            fps=self.fps,
            sigmas=tuple(self.sigmas.tolist()),
            video_guidance=self.video_guidance,
            audio_guidance=self.audio_guidance,
            force_uncond_pass=self.force_uncond_pass,
        )

    def ledger_inputs(self) -> dict[str, torch.Tensor]:
        """Return the inputs that ``write_ledger`` and ``replay`` take."""
        return {k: v for k, v in self.inputs.items() if not k.endswith(".initial_latent")}


@dataclass(frozen=True)
class RolloutCapture:
    """The result of ``capture_rollout``.

    ``latents`` holds the unpacked latents that the decoders get, by stream and with their strides.
    They are not compared with the last ``next_latent`` of the trace.
    ``decoder_generator_state`` is the state of the pipeline's generator at that point. ``output``
    is what the pipeline returned, or ``None`` after a latent-only run. ``start`` and ``trace``
    are ``None`` when there was no writer.
    """

    latents: dict[str, torch.Tensor]
    decoder_generator_state: torch.Tensor
    output: Any | None
    start: RunStart | None
    trace: EvidenceTrace | None
    modules: tuple[ModuleCall, ...]


@dataclass(frozen=True)
class PromptCapture:
    """Gemma's inputs, its hidden states in layer order, and the contexts of each prompt."""

    token_ids: torch.Tensor
    attention_mask: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...]
    contexts: tuple[Any, ...]


def _dense(tensor: torch.Tensor) -> torch.Tensor:
    """Copy to the CPU in the contiguous layout, which the reference's ``repeat`` gives the DiT.

    A replay from copies with other strides can give other bits.
    """
    return tensor.detach().to("cpu", memory_format=torch.contiguous_format, copy=True)


def _copied(value: Any) -> Any:
    """Copy every tensor in ``value`` to the CPU with exactly its strides."""
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return value.detach().to("cpu", copy=True)
        # ``clone`` would drop the strides of an expanded or a sliced tensor.
        extent = 1 + sum((n - 1) * step for n, step in zip(value.shape, value.stride()))
        memory = value.detach().as_strided((extent,), (1,)).to("cpu", copy=True)
        return memory.as_strided(value.shape, value.stride())
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*map(_copied, value))
    if isinstance(value, (tuple, list)):
        return type(value)([_copied(item) for item in value])
    if isinstance(value, Mapping):
        return {key: _copied(item) for key, item in value.items()}
    if hasattr(value, "__dict__") and not callable(value) and not isinstance(value, enum.Enum):
        new = copy.copy(value)
        vars(new).update({name: _copied(item) for name, item in vars(value).items()})
        return new
    return value


def _same_bits(actual: torch.Tensor | None, expected: torch.Tensor | None) -> bool:
    if actual is None or expected is None:
        return actual is expected
    if (actual.shape, actual.dtype) != (expected.shape, expected.dtype):
        return False
    raw = (_dense(tensor).view(-1).view(torch.uint8) for tensor in (actual, expected))
    return torch.equal(*raw)


@contextlib.contextmanager
def _replaced(owner: Any, name: str, replacement: Any) -> Iterator[None]:
    own, release = name in vars(owner), getattr(owner, name)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if own:
            setattr(owner, name, release)
        else:
            delattr(owner, name)


@contextlib.contextmanager
def _observing(generator: torch.Generator | None = None) -> Iterator[None]:
    """Run observer code outside of ``inference_mode``, and require that it draws nothing.

    Copies made under ``inference_mode`` could not be used in a later backward.
    """

    def state() -> list[torch.Tensor]:
        return _rng_state() + ([] if generator is None else [generator.get_state()])

    before = state()
    with torch.inference_mode(False):
        yield
    after = state()
    # A callback that initializes CUDA adds states.
    same = len(before) == len(after) and all(map(torch.equal, before, after))
    _require(same, "a callback drew random numbers, or it initialized CUDA")


class _Stop(Exception):
    """Leaves the pipeline between its stage and its decoders."""


class _ObservedStage:
    """Replaces ``pipeline.stage`` in the way of the reference's ``RecordingDiffusionStage``."""

    def __init__(self, stage: Any, run: _Run) -> None:
        self._stage, self._run = stage, run

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stage, name)

    def __call__(self, **kwargs: Any) -> Any:
        return self._run.run_stage(self._stage, **kwargs)


class _Run:
    """The taps of one pipeline call and what they saw."""

    def __init__(
        self,
        call: Mapping[str, Any],
        open_writer: Callable[[RunStart], LedgerWriter] | None,
        module_taps: Sequence[ModuleTap],
        latent_only: bool,
    ) -> None:
        self.call, self.open_writer, self.latent_only = call, open_writer, latent_only
        self.wanted: dict[str, set[tuple[int, str]]] = {}  # module -> (step, pass)
        for tap in module_taps:
            pairs = {(step, pass_id) for step in tap.steps for pass_id in tap.pass_ids}
            self.wanted.setdefault(tap.module, set()).update(pairs)

        self.latents: dict[str, torch.Tensor] = {}
        self.generator_state: torch.Tensor | None = None
        self.start: RunStart | None = None
        self.trace: EvidenceTrace | None = None
        self.modules: list[ModuleCall] = []

        self.generator: torch.Generator | None = None
        self.prompts: list[Any] = []  # what each call of the prompt encoder returned
        self.noise: list[tuple[torch.Tensor, torch.Tensor]] = []  # the draw, the noised latent
        self.index, self.steps_done = -1, 0  # a step is open while the two are equal

    def observing(self) -> contextlib.AbstractContextManager[None]:
        return _observing(self.generator)

    # The stage

    def run_stage(self, stage: Any, *, noiser: Any, **kwargs: Any) -> Any:
        _require(not self.latents, "the pipeline called its stage twice")
        self.generator = noiser.generator
        if self.open_writer is None:
            states = stage(noiser=noiser, **kwargs)
        else:
            states = self.observe_stage(stage, noiser, **kwargs)
        with self.observing():
            for stream, state in zip(STREAM_NAMES, states, strict=True):
                self.latents[stream] = _copied(state.latent)
            self.generator_state = noiser.generator.get_state()
        if self.latent_only:
            raise _Stop
        return states

    def observe_stage(self, stage: Any, noiser: Any, *, denoiser: Any, **kwargs: Any) -> Any:
        self.guidance = {
            "video": _guidance_params(denoiser.video_guider_factory),
            "audio": _guidance_params(denoiser.audio_guider_factory),
        }
        self.stage, self.max_batch_size = stage, kwargs["max_batch_size"]
        self.handles: list[Any] = []
        release, draws, seed = noiser._sample_noise, [], self.call["seed"]
        untouched = torch.Generator(noiser.generator.device).manual_seed(seed).get_state()

        def sample_noise(state: Any) -> torch.Tensor:
            nonlocal untouched
            _require(
                torch.equal(noiser.generator.get_state(), untouched),
                "something else drew from the pipeline's generator before the noise, or its seed "
                f"is not {seed}",
            )
            noise = release(state)
            untouched = noiser.generator.get_state()
            with self.observing():
                draws.append(_dense(noise))
            return noise

        def noised(state: Any, noise_scale: float = 1.0) -> Any:
            _require(noise_scale == 1, f"'initial_noise' has scale {noise_scale}, expected 1")
            result = noiser(state, noise_scale)
            self.noise.extend((draw, result.latent) for draw in draws)
            draws.clear()
            return result

        observed = stage.with_model_wrapper(self.attach)
        try:
            with _replaced(noiser, "_sample_noise", sample_noise):
                return observed(denoiser=denoiser, noiser=noised, loop=self.loop, **kwargs)
        finally:
            # The registry returns the same model object to the next run.
            for handle in self.handles:
                handle.remove()

    # The model

    def attach(self, built: Any, video_tools: Any) -> Any:
        model, self.num_blocks = built.velocity_model, built.num_blocks

        def add(register: Callable[..., Any], hook: Callable[..., None]) -> None:
            self.handles.append(register(hook, with_kwargs=True))

        add(model.register_forward_pre_hook, self.on_model_call)
        add(model.register_forward_hook, functools.partial(self.on_output, "velocity"))
        add(built.register_forward_hook, functools.partial(self.on_output, "clean"))
        for name in self.wanted:
            try:
                module = model.get_submodule(name)
            except AttributeError:
                raise CaptureError(f"the transformer has no module {name!r}") from None
            add(module.register_forward_pre_hook, functools.partial(self.on_module_input, name))
            add(module.register_forward_hook, functools.partial(self.on_module_output, name))
        return built

    def on_model_call(self, module: Any, args: tuple[Any, ...], kwargs: Any) -> None:
        """Compare a model call with the one that row 22 rebuilds from the records."""
        # The tap on the denoiser opens the step.
        _require_fired("latent", int(self.index == self.steps_done), 1, self.steps_done)
        self.model_call += 1
        where = f"steps[{self.index}].model_calls[{self.model_call}]"
        _require(self.model_call < len(self.expected), f"{where} is not planned")
        expected = self.expected[self.model_call]

        def compare(field: str, actual: Any, rebuilt: Any) -> None:
            reason = "differs from what the plan and the records give"
            _require(_same_bits(actual, rebuilt), f"{where}.{field} {reason}")

        with self.observing():
            *modalities, perturbations = args
            for stream, actual in zip(STREAM_NAMES, modalities, strict=True):
                rebuilt = getattr(expected, stream)
                _require(
                    actual.enabled == rebuilt.enabled,
                    f"{where}.{stream}.enabled is {actual.enabled}, expected {rebuilt.enabled}",
                )
                for name in ("latent", "sigma", "positions", "context", *OPTIONAL_INPUTS):
                    compare(f"{stream}.{name}", getattr(actual, name), getattr(rebuilt, name))
                timesteps = rebuilt.denoise_mask * rebuilt.sigma.view(-1, 1, 1)
                compare(f"{stream}.timesteps", actual.timesteps.per_token(), timesteps)
            keep_mask = expected.keep_mask[:, : self.num_blocks]
            # The blocks read the device mask, and their shortcuts read its host copy.
            compare("keep_mask", perturbations.block_masks, keep_mask)
            compare("keep_mask", perturbations.block_masks_cpu, keep_mask)

    def on_output(self, name: str, module: Any, args: Any, kwargs: Any, output: Any) -> None:
        with self.observing():
            self.outputs[name].append(tuple(None if x is None else _dense(x) for x in output))

    def wanted_rows(self, name: str) -> list[Rows]:
        """The model calls of this step in which a tapped module must run."""
        passes = {pass_id for step, pass_id in self.wanted[name] if step == self.index}
        return [c.rows for c in self.expected if passes.intersection(p for p, _ in c.rows)]

    def on_module_input(self, name: str, module: Any, args: Any, kwargs: Any) -> None:
        # Without a planned model call the step fails at its end.
        if 0 <= self.model_call < len(self.expected):
            rows = self.expected[self.model_call].rows
            if rows in self.wanted_rows(name):
                with self.observing():
                    self.module_inputs[name] = rows, _copied(args), _copied(kwargs)

    def on_module_output(self, name: str, module: Any, args: Any, kwargs: Any, output: Any) -> None:
        if name in self.module_inputs:
            rows, args, kwargs = self.module_inputs.pop(name)
            with self.observing():
                call = ModuleCall(name, self.index, rows, args, kwargs, _copied(output))
            self.modules.append(call)

    # The loop

    def loop(self, *, denoiser: Any, **kwargs: Any) -> Any:
        """Run the reference's default loop with a tapped denoiser and a tapped Euler step."""
        from ltx_pipelines.utils import samplers

        run = self
        with self.observing():
            self.open(denoiser, **kwargs)

        def denoise(
            transformer: Any, video: Any, audio: Any, sigmas: Any, index: int, *contexts: Any
        ) -> Any:
            with run.observing():
                run.begin_step({"video": video, "audio": audio}, index)
            result = denoiser(transformer, video, audio, sigmas, index, *contexts)
            with run.observing():
                run.record_passes()
                guided = {s: _dense(x.denoised) for s, x in zip(STREAM_NAMES, result, strict=True)}
                run.writer.record("guided", guided)
            return result

        class ObservedStep(samplers.EulerDiffusionStep):
            def step(
                self, sample: Any, denoised: Any, sigmas: Any, step_index: int, **kwargs: Any
            ) -> Any:
                latent = super().step(sample, denoised, sigmas, step_index, **kwargs)
                with run.observing():
                    run.on_euler_step(sample, denoised, sigmas, step_index, latent)
                return latent

        # The loop creates its stepper itself, so there is no argument to pass a tapped one.
        with _replaced(samplers, "EulerDiffusionStep", ObservedStep):
            result = samplers.euler_denoising_loop(denoiser=denoise, **kwargs)

        self.require_step_ended()
        for stream, state in zip(STREAM_NAMES, result, strict=True):
            _require(
                state.latent is self.next_latents[stream],
                f"the loop returned another {stream} latent than its last step",
            )
        with self.observing():
            self.trace = self.writer.close()
        return result

    def open(
        self,
        denoiser: Any,
        *,
        sigmas: torch.Tensor,
        video_state: Any,
        audio_state: Any,
        v_context: torch.Tensor,
        a_context: torch.Tensor,
        **unused: Any,
    ) -> None:
        """Check where the inputs come from and open the writer on them."""
        _require_fired("contexts", len(self.prompts), 1)
        _require_fired("initial_noise", len(self.noise), len(STREAM_NAMES))
        states = {"video": video_state, "audio": audio_state}
        contexts = {
            "video": (v_context, denoiser.video_guider_factory.negative_context),
            "audio": (a_context, denoiser.audio_guider_factory.negative_context),
        }
        inputs: dict[str, torch.Tensor] = {}
        for (stream, state), (noise, noised) in zip(states.items(), self.noise, strict=True):
            _require(
                state.latent is noised,
                f"'initial_noise': the {stream} latent of the loop was not made from its draw",
            )
            for used, prompt in zip(contexts[stream], self.prompts[0], strict=True):
                _require(
                    used is getattr(prompt, f"{stream}_encoding"),
                    f"'contexts': the DiT gets a {stream} context that is not the prompt encoder's",
                )
            tensors = {
                "initial_noise": noise,
                "initial_latent": state.latent,
                "clean_latent": state.clean_latent,
                "denoise_mask": state.denoise_mask.tensor,
                "positions": state.positions,
                "context_positive": contexts[stream][0],
                "context_negative": contexts[stream][1],
                "attention_mask": state.attention_mask,
                "keyframes_mask": state.keyframes_mask,
            }
            for name, tensor in tensors.items():
                if tensor is not None:
                    inputs[f"{stream}.{name}"] = _dense(tensor)
        self.start = RunStart(
            height=self.call["height"],
            width=self.call["width"],
            num_frames=self.call["num_frames"],
            fps=float(self.call["frame_rate"]),
            seed=self.call["seed"],
            sigmas=_dense(sigmas),
            video_guidance=self.guidance["video"],
            audio_guidance=self.guidance["audio"],
            force_uncond_pass=denoiser.force_uncond_pass,
            max_batch_size=self.max_batch_size,
            inputs=inputs,
        )
        self.plan = self.start.trajectory_plan()
        for module, pairs in self.wanted.items():
            for step, pass_id in sorted(pairs):
                runs = self.plan.guidance(step).pass_ids if step < self.plan.num_steps else ()
                _require(pass_id in runs, f"module tap {module!r}: step {step} has no {pass_id!r}")
        assert self.open_writer is not None
        records = self.start.records()  # before the caller can change a tensor
        self.writer = self.open_writer(self.start)
        _check_manifest(self.writer, self.start, records, self.stage)

    def begin_step(self, states: dict[str, Any], index: int) -> None:
        self.require_step_ended()
        assert self.start is not None
        inputs, sigma = self.start.inputs, self.start.sigmas[index]
        self.index, self.states = index, states
        self.step_plan: GuidancePlan = self.plan.guidance(index)
        latents = {stream: _dense(state.latent) for stream, state in states.items()}
        rebuilt = {
            s: StreamState(x, inputs[f"{s}.clean_latent"], inputs[f"{s}.denoise_mask"])
            for s, x in latents.items()
        }
        # Before the sink gets the latents, so that a sink which changes them cannot matter.
        self.expected: list[ModelCall] = list(
            model_calls(self.step_plan, rebuilt, inputs, sigma, self.max_batch_size)
        )
        self.model_call = -1
        self.outputs: dict[str, list[Any]] = {"velocity": [], "clean": []}
        self.module_inputs: dict[str, tuple[Rows, Any, Any]] = {}
        self.next_latents: dict[str, torch.Tensor] = {}
        self.writer.record("latent", latents)

    def record_passes(self) -> None:
        for name, outputs in self.outputs.items():
            _require_fired(name, len(outputs), len(self.expected), self.index)
        for name in self.wanted:
            ran = [m.rows for m in self.modules if (m.module, m.step_index) == (name, self.index)]
            for rows in self.wanted_rows(name):
                _require_fired(name, ran.count(rows), 1, self.index)
        batch_size = self.states["video"].latent.shape[0]
        for name, outputs in self.outputs.items():
            for i, stream in enumerate(STREAM_NAMES):
                if getattr(self.step_plan, f"{stream}_enabled"):
                    passes = torch.cat([output[i] for output in outputs]).split(batch_size)
                    for pass_id, tensor in zip(self.step_plan.pass_ids, passes, strict=True):
                        self.writer.record(name, {stream: tensor}, pass_id)

    def on_euler_step(
        self,
        sample: torch.Tensor,
        denoised: torch.Tensor,
        sigmas: torch.Tensor,
        step_index: int,
        latent: torch.Tensor,
    ) -> None:
        _require_fired("latent", int(self.index == self.steps_done), 1, self.steps_done)
        where = f"steps[{self.index}]"
        streams = [s for s in STREAM_NAMES if self.states[s].latent is sample]
        _require(
            self.index == step_index and len(streams) == 1,
            f"{where}: the Euler step {step_index} got a latent that the denoiser did not get",
        )
        stream = streams[0]
        self.writer.record("blended", {stream: _dense(denoised)})
        self.writer.record("next_latent", {stream: _dense(latent)})
        self.next_latents[stream] = latent
        if len(self.next_latents) == len(STREAM_NAMES):
            rows = [call.rows for call in self.expected]
            self.writer.end_step(self.step_plan, _dense(sigmas), rows)
            self.steps_done += 1

    def require_step_ended(self) -> None:
        if self.steps_done == self.index:
            count = len(self.next_latents)
            _require_fired("next_latent", count, len(STREAM_NAMES), self.index)


def _guidance_params(factory: Any) -> GuidanceParams:
    sets = factory._params_by_sigma
    _require(len(sets) == 1, f"a ledger holds one set of scales per stream, got {len(sets)}")
    ((_, params),) = sets
    return GuidanceParams(
        cfg_scale=float(params.cfg_scale),
        stg_scale=float(params.stg_scale),
        modality_scale=float(params.modality_scale),
        rescale_scale=float(params.rescale_scale),
        stg_blocks=None if params.stg_blocks is None else tuple(params.stg_blocks),
        skip_step=params.skip_step,
    )


def _loras(stage: Any) -> tuple[Any, ...]:
    builder = stage._transformer_builder
    return tuple(getattr(builder, "base", builder).loras)  # a streaming builder has a base


def _check_manifest(
    writer: Any, start: RunStart, records: Sequence[TensorRecord], stage: Any
) -> None:
    """Compare what the writer's manifest states about the run with what was observed."""
    _require(isinstance(writer, LedgerWriter), "open_writer must return a LedgerWriter")
    manifest = writer._manifest
    for record in records:
        key = f"{record.stream}.{record.name}"
        _require(record in manifest.inputs, f"manifest.inputs: {key} is not the one of this run")
    for key in start.absent_inputs:
        _require(key in manifest.absent_inputs, f"manifest.absent_inputs: {key} is not listed")
    adapter, runtime = manifest.adapter, manifest.runtime
    declared = {
        "producer": (manifest.producer, "official"),
        "entry_point": (manifest.entry_point, "rollout"),
        # The release always fuses.
        "adapter (merge mode, strength)": (
            [(adapter.merge_mode, adapter.strength)] if adapter else [],
            [("fused", lora.strength) for lora in _loras(stage)],
        ),
        "runtime.device_kind": (runtime["device_kind"], torch.device(stage._device).type),
        "runtime.compute_dtype": (runtime["compute_dtype"], str(stage._dtype)[len("torch.") :]),
        "runtime.torch_version": (runtime["torch_version"], str(torch.__version__)),
        "plan": (manifest.plan, start.trajectory_plan()),
        "seed": (manifest.seed, start.seed),
        "runtime.max_batch_size": (runtime["max_batch_size"], start.max_batch_size),
        "state_source": (manifest.state_source, "own"),
    }
    for name, (actual, expected) in declared.items():
        _require(actual == expected, f"manifest.{name} is {actual!r}, the run has {expected!r}")


def _check_call(
    pipeline: Any, call: Mapping[str, Any], module_taps: Sequence[ModuleTap], has_writer: bool
) -> None:
    """Reject, before anything runs, a call that the records could not describe."""
    frames = call.get("num_frames")
    # Without a number the release predicts one, and it rounds any other number down silently.
    _require(
        type(frames) is int and frames > 0 and frames % 8 == 1,
        f"num_frames must be an explicit int of the form 8k + 1, got {frames!r}",
    )
    for name in ("enhance_prompt", "generated_keyframes"):
        _require(not call.get(name), f"{name} is not supported in a capture")
    stage = pipeline.stage
    _require(stage._model_wrapper is None, "the stage already has a model wrapper")
    # The taps go into a copy of the stage. An object around the stage would be bypassed.
    own = type(stage.with_model_wrapper(None)) is type(stage)
    _require(own, f"the stage is wrapped in a {type(stage).__name__}")
    _require(stage._compilation_config is None, "the stage has a compilation config")
    _require(stage._quantization is None, "the stage has a quantization policy")
    _require(len(_loras(stage)) <= 1, "the stage has several LoRAs, and a manifest names one")
    _require(has_writer or not module_taps, "module_taps need an open_writer")
    for tap in module_taps:
        _require(
            bool(tap.steps)
            and bool(tap.pass_ids)
            and min(tap.steps) >= 0
            and set(tap.pass_ids) <= set(PASS_IDS),
            f"module tap {tap.module!r} needs steps from 0 and passes of {PASS_IDS}, got {tap}",
        )


def capture_rollout(
    pipeline: Any,
    open_writer: Callable[[RunStart], LedgerWriter] | None,
    *,
    module_taps: Sequence[ModuleTap] = (),
    latent_only: bool = True,
    **call: Any,
) -> RolloutCapture:
    """Call ``pipeline(**call)`` and record every step of its rollout.

    ``open_writer(start)`` builds the manifest once the inputs are known, and returns a
    ``LedgerWriter``. If it has a sink, that gets every tensor of the steps, as contiguous CPU
    copies. ``call`` needs an explicit ``num_frames``. With ``open_writer=None`` nothing is tapped,
    and only ``latents``, ``decoder_generator_state`` and ``output`` are filled: compare them with
    those of a captured run to see that the taps changed nothing.

    A latent-only run stops before the decoders are built. It also skips the automatic tiling,
    which can fail for lack of GPU memory, unless ``call`` has a ``tiling_config``. Otherwise the
    decoded video is a lazy iterator, which the caller must read under ``inference_mode``.

    The first problem raises: a ``CaptureError``, an ``EvidenceError`` of the writer, or the
    pipeline's own exception. The pipeline can be used again after it.
    """
    module_taps = tuple(module_taps)
    _check_call(pipeline, call, module_taps, open_writer is not None)
    if latent_only:
        call.setdefault("tiling_config", None)
    run = _Run(call, open_writer, module_taps, latent_only)
    encoder, output = pipeline.prompt_encoder, None

    def encode(*args: Any, **kwargs: Any) -> Any:
        prompts = encoder(*args, **kwargs)
        run.prompts.append(prompts)
        return prompts

    with (
        _replaced(pipeline, "stage", _ObservedStage(pipeline.stage, run)),
        _replaced(pipeline, "prompt_encoder", encode),
        torch.inference_mode(),
        contextlib.suppress(_Stop),
    ):
        output = pipeline(**call)
    if run.generator_state is None:
        raise CaptureError("the pipeline did not call its stage")
    return RolloutCapture(
        run.latents, run.generator_state, output, run.start, run.trace, tuple(run.modules)
    )


def capture_prompts(prompt_encoder: Any, prompts: Sequence[str]) -> PromptCapture:
    """Encode ``prompts`` and return the token IDs, masks, hidden states and contexts.

    Give the positive and the negative prompt in one call, as the pipeline does. Gemma runs all
    prompts of a call as one batch, and another batch size can give other bits.
    """
    _require(
        not isinstance(prompts, str) and len(prompts) > 0,
        f"prompts must be a nonempty list of strings, got {prompts!r}",
    )
    seen: list[Any] = []

    def on_gemma(module: Any, args: Any, kwargs: Any, output: Any) -> None:
        with _observing():
            tensors = kwargs["input_ids"], kwargs["attention_mask"], tuple(output.hidden_states)
            seen.append(_copied(tensors))

    release = prompt_encoder._text_encoder_ctx

    @contextlib.contextmanager
    def text_encoder_ctx() -> Iterator[Any]:
        with release() as text_encoder:
            hook = text_encoder.model.model.register_forward_hook(on_gemma, with_kwargs=True)
            try:
                yield text_encoder
            finally:
                hook.remove()

    with _replaced(prompt_encoder, "_text_encoder_ctx", text_encoder_ctx):
        with torch.inference_mode():
            contexts = prompt_encoder(prompts)
    _require_fired("hidden_states", len(seen), 1)
    token_ids, attention_mask, hidden_states = seen[0]
    with _observing():
        contexts = tuple(map(_copied, contexts))
    return PromptCapture(token_ids, attention_mask, hidden_states, contexts)
