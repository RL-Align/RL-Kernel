# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 trajectory ledger, its callbacks and an independent replay (RFC #1208 row 22).

The callback boundaries follow ``_guided_denoise``, ``BatchSplitAdapter`` and ``X0Model`` from
Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code).
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from rl_engine.models.ltx.evidence import (
    EvidenceError,
    EvidenceManifest,
    EvidenceTrace,
    PassRecord,
    StepRecord,
    Stream,
    StreamTensors,
    TensorRecord,
    _at,
    _check_provenance,
    _input_key,
    _require,
    _require_equal,
    check_step,
)
from rl_engine.models.ltx.guidance import GuidanceParams, GuidancePlan
from rl_engine.models.ltx.schedule import (
    STREAM_NAMES,
    NoiseDraw,
    StreamState,
    apply_denoise_mask,
    apply_initial_noise,
    euler_step,
)

PASS_BOUNDARIES = ("velocity", "clean")
STEP_BOUNDARIES = ("latent", "guided", "blended", "next_latent")
DIFFERS = "the recomputed tensor differs from the record"

Rows = tuple[tuple[str, int], ...]  # the (pass_id, sample) of each row of a model call


@dataclass(frozen=True)
class StreamInput:
    """One stream's input to one model call. The first axis of every tensor is the call's rows.

    ``sigma`` and ``denoise_mask`` are FP32, and a token's timestep is their product. The callback
    gets the mask because the timesteps have two forms, and the form is part of the execution. The
    reference rollout passes a table of the distinct mask values and an index per token; the
    trainer passes one value per token. The reference builds the table from the mask of the whole
    batch, before it splits the calls. With more than one sample a callback must therefore take
    the table from the run's mask, not from these rows.

    ``context_mask`` is the same for both contexts, because the manifest records only one.
    """

    latent: torch.Tensor  # [R, T, C], in the latent dtype
    sigma: torch.Tensor  # [R]
    denoise_mask: torch.Tensor  # [R, T, 1]
    positions: torch.Tensor
    context: torch.Tensor  # the positive or the negative one, as the pass of each row needs
    context_mask: torch.Tensor | None
    attention_mask: torch.Tensor | None
    keyframes_mask: torch.Tensor | None
    enabled: bool  # false when the stream skips this step


@dataclass(frozen=True)
class ModelCall:
    """One microbatch. ``keep_mask`` is row 05's ``[perturbation, block, row]``, on the CPU."""

    step_index: int
    rows: Rows
    video: StreamInput
    audio: StreamInput
    keep_mask: torch.Tensor


# Runs one microbatch and returns the raw (video, audio) velocities: not clean predictions, and in
# the dtype that the model returned, because a conversion would change the recorded bits. The
# output of a disabled stream is ignored. Each call returns new tensors: the replay keeps them
# until the last call of the step.
DenoiseFn = Callable[[ModelCall], tuple[torch.Tensor, torch.Tensor]]

# Guides one stream: (state, velocities by pass ID, params, sigma) -> (clean predictions by pass
# ID, guided prediction), both in the latent dtype. ``sigma`` is a 0-dim FP32 CPU tensor. It is
# not called when the stream skips the step.
ReduceFn = Callable[
    [StreamState, Mapping[str, torch.Tensor], GuidanceParams, torch.Tensor],
    tuple[Mapping[str, torch.Tensor], torch.Tensor],
]

Sink = Callable[[str, torch.Tensor], None]


def model_calls(
    plan: GuidancePlan,
    states: Mapping[str, StreamState],
    inputs: Mapping[str, torch.Tensor],
    sigma: torch.Tensor,
    max_batch_size: int,
) -> Iterator[ModelCall]:
    """Build the model calls of one step, in order.

    ``inputs`` holds the run's input tensors by manifest key, such as ``"video.positions"``.
    """
    batch_size = states["video"].latent.shape[0]
    keep_mask = plan.keep_mask(batch_size, dtype=states["video"].latent.dtype)
    negative = {p.pass_id: p.negative_context for p in plan.passes}

    def stream_input(stream: str, rows: Rows) -> StreamInput:
        state, samples = states[stream], [sample for _, sample in rows]

        def batch(name: str) -> torch.Tensor:
            key = f"{stream}.{name}"
            size = inputs[key].shape[0]
            # Indexing would silently ignore samples that only this input has.
            _require(size == batch_size, key, f"has batch size {size}, expected {batch_size}")
            return inputs[key]

        def optional(name: str) -> torch.Tensor | None:
            return batch(name)[samples] if f"{stream}.{name}" in inputs else None

        contexts = [
            batch("context_negative" if negative[pass_id] else "context_positive")[sample]
            for pass_id, sample in rows
        ]
        return StreamInput(
            latent=state.latent[samples],
            sigma=sigma.to(state.latent.device).repeat(len(rows)),
            denoise_mask=state.denoise_mask[samples],
            positions=batch("positions")[samples],
            context=torch.stack(contexts),
            context_mask=optional("context_mask"),
            attention_mask=optional("attention_mask"),
            keyframes_mask=optional("keyframes_mask"),
            enabled=getattr(plan, f"{stream}_enabled"),
        )

    start = 0
    for rows in plan.microbatches(batch_size, max_batch_size):
        stop = start + len(rows)
        video, audio = (stream_input(stream, rows) for stream in STREAM_NAMES)
        yield ModelCall(plan.step_index, rows, video, audio, keep_mask[:, :, start:stop])
        start = stop


class LedgerWriter:
    """Records a rollout one step at a time and refuses a step that contradicts the manifest.

    At each step the rollout records ``latent``, the ``velocity`` and ``clean`` prediction of each
    pass, ``guided``, ``blended`` and ``next_latent``, and then calls ``end_step``. A stream that
    skips the step has no velocity or clean record, and its ``guided`` is the previous one. Only
    the digests are kept, so a rollout may reuse its buffers.

    ``sink(path, tensor)`` gets each tensor right after it was digested, in recording order and
    under its path in ``EvidenceTrace.tensors()``. It must copy a tensor that it keeps. It does
    not get the inputs, which the ledger file already holds.
    """

    def __init__(self, manifest: EvidenceManifest, sink: Sink | None = None) -> None:
        self._manifest, self._sink = manifest, sink
        self._steps: list[StepRecord] = []
        self._pending: dict[str, TensorRecord] = {}  # this step's records by path
        self._pass_ids: list[str] = []  # in the order in which the rollout recorded them

    def record(
        self, name: str, tensors: Mapping[str, torch.Tensor], pass_id: str | None = None
    ) -> None:
        """Digest one boundary's tensors, given by stream. ``pass_id`` is for velocity and clean."""
        boundaries, root = STEP_BOUNDARIES if pass_id is None else PASS_BOUNDARIES, name
        if pass_id is not None:
            if pass_id not in self._pass_ids:
                self._pass_ids.append(pass_id)
            root = f"passes[{self._pass_ids.index(pass_id)}].{name}"
        for stream, tensor in tensors.items():
            path = f"{root}.{stream}"
            with _at(f"steps[{len(self._steps)}].{path}"):
                known = name in boundaries and stream in STREAM_NAMES
                _require(known, "", f"is not a boundary of a {'pass' if pass_id else 'step'}")
                _require(path not in self._pending, "", "is recorded twice")
                self._pending[path] = TensorRecord.capture(
                    tensor, name=name, layout="BTC", stream=cast(Stream, stream)
                )
            if self._sink is not None:
                self._sink(f"steps[{len(self._steps)}].{path}", tensor)

    def end_step(
        self, plan: GuidancePlan, sigmas: torch.Tensor, model_calls: Sequence[Rows]
    ) -> None:
        """Check the step against the manifest. Give what the step really used.

        ``sigmas`` is the grid that ``euler_step`` got and ``model_calls`` the rows of each call.
        """
        index, grid = len(self._steps), sigmas.tolist()
        with _at(f"steps[{index}]"):
            _require_equal("index", plan.step_index, index)
            _require(index + 1 < len(grid), "sigma_next", "is past the end of the sigma grid")
            planned = {p.pass_id: p for p in plan.passes}
            passes = []
            for i, pass_id in enumerate(self._pass_ids):
                with _at(f"passes[{i}]"):
                    p = planned.get(pass_id)
                    if p is None:
                        raise EvidenceError("pass_id", f"{pass_id!r} is not a pass of the plan")
                    velocity = self._streams(f"passes[{i}].velocity")
                    clean = self._streams(f"passes[{i}].clean")
                    declared = p.negative_context, p.perturbations
                    passes.append(PassRecord(pass_id, *declared, velocity, clean, captures=()))
            step = StepRecord(
                index=index,
                sigma=grid[index],
                sigma_next=grid[index + 1],
                profiles=self._manifest.profiles,
                video_enabled=plan.video_enabled,
                audio_enabled=plan.audio_enabled,
                model_calls=tuple(model_calls),
                passes=tuple(passes),
                **{name: self._streams(name) for name in STEP_BOUNDARIES},
            )
        check_step(
            step, self._manifest, self._steps[-1] if index else None, index, f"steps[{index}]"
        )
        self._steps.append(step)
        self._pending, self._pass_ids = {}, []

    def _streams(self, path: str) -> StreamTensors:
        return StreamTensors(*(self._pending.get(f"{path}.{stream}") for stream in STREAM_NAMES))

    def close(self) -> EvidenceTrace:
        """Return the sealed trace. Every planned step must have ended."""
        _require(not self._pending, f"steps[{len(self._steps)}]", "was not ended")
        return EvidenceTrace.seal(self._manifest, tuple(self._steps))


def _check_tensor(path: str, tensor: torch.Tensor, record: TensorRecord, reason: str) -> None:
    name, layout, stream = record.name, record.layout, record.stream
    with _at(path):
        actual = TensorRecord.capture(tensor, name=name, layout=layout, stream=stream)
        _require(actual == record, "", reason)


def _check_inputs(manifest: EvidenceManifest, inputs: Mapping[str, torch.Tensor]) -> None:
    """Compare the input tensors with their digests.

    ``initial_latent`` must be left out: it follows from the noise, and it is a saved state.
    """
    keys = set()
    for i, record in enumerate(manifest.inputs):
        if record.name != "initial_latent":
            path, key = f"manifest.inputs[{i}]", _input_key(record.name, record.stream)
            _require(isinstance(inputs.get(key), torch.Tensor), path, f"{key} is missing")
            _check_tensor(path, inputs[key], record, "its bytes do not match the recorded digest")
            keys.add(key)
    for key in inputs:
        _require(key in keys, str(key), "is not an input that a ledger stores")


def write_ledger(
    directory: str | pathlib.Path, trace: EvidenceTrace, inputs: Mapping[str, torch.Tensor]
) -> None:
    """Write ``ledger.json`` and the input tensors, by key such as ``"video.positions"``.

    The tensors of the steps are not stored, only their digests.
    """
    _check_inputs(trace.manifest, inputs)
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # A view would be saved with its whole storage.
    stored = {key: tensor.detach().cpu().clone() for key, tensor in inputs.items()}
    torch.save(stored, directory / "inputs.pt")
    (directory / "ledger.json").write_text(trace.to_json(), encoding="utf-8")


def read_ledger(directory: str | pathlib.Path) -> tuple[EvidenceTrace, dict[str, torch.Tensor]]:
    """Read and check a ledger, with its input tensors on the CPU.

    This finds a damaged file and any step that contradicts the manifest or its neighbours. Such
    a step is reported even when an earlier one has a wrong value, which only a replay can find.
    ``initial_latent`` is not among the tensors, because a replay derives it from the noise.
    """

    def load(name: str, reader: Callable[[pathlib.Path], Any]) -> Any:
        try:
            return reader(pathlib.Path(directory, name))
        except Exception as error:  # torch.load raises many types, depending on the damage
            raise EvidenceError(name, f"cannot be read: {error}") from error

    trace = EvidenceTrace.from_json(load("ledger.json", lambda path: path.read_text("utf-8")))
    inputs = load("inputs.pt", lambda p: torch.load(p, map_location="cpu", weights_only=True))
    _require(type(inputs) is dict, "inputs.pt", "does not hold a dict of tensors")
    _check_inputs(trace.manifest, inputs)
    return trace, inputs


def _check_manifests(ledger: EvidenceManifest, manifest: EvidenceManifest) -> None:
    with _at("ledger.manifest"):
        _require_equal("state_source", ledger.state_source, "own")
    with _at("manifest"):
        _require_equal("state_source", manifest.state_source, "own")
        replays = manifest.entry_point in ("replay", "training")
        _require(replays, "entry_point", f"{manifest.entry_point!r} is not a replay")
        _require(manifest.run_id != ledger.run_id, "run_id", "is the ledger's own")
        _check_provenance("bitwise", manifest, ledger)


def _starting_states(
    manifest: EvidenceManifest, inputs: Mapping[str, torch.Tensor]
) -> dict[str, StreamState]:
    """Build both starting states from the recorded noise, and compare them with the manifest."""
    # At noise scale 1, the one-stage value, the latent before the noise has no effect.
    clean = [inputs[f"{stream}.clean_latent"] for stream in STREAM_NAMES]
    masks = [inputs[f"{stream}.denoise_mask"] for stream in STREAM_NAMES]
    video, audio = (StreamState(x, x, mask) for x, mask in zip(clean, masks, strict=True))
    noise = tuple(NoiseDraw(s, inputs[f"{s}.initial_noise"]) for s in STREAM_NAMES)
    states = dict(zip(STREAM_NAMES, apply_initial_noise(video, audio, noise), strict=True))
    for stream, state in states.items():
        record = manifest.input("initial_latent", stream)
        path = f"manifest.inputs[{manifest.inputs.index(record)}]"
        _check_tensor(path, state.latent, record, DIFFERS)
    return states


def _compare_step(recomputed: Mapping[str, TensorRecord], recorded: StepRecord) -> None:
    """Raise at the first tensor, in execution order, that differs from the recomputed one."""
    for path, record in recorded.tensors():
        _require(path in recomputed, path, "was not recomputed")
        _require(recomputed[path] == record, path, DIFFERS)


@torch.no_grad()  # not inference_mode, which would keep a training callback from using autograd
def replay(
    ledger: EvidenceTrace,
    inputs: Mapping[str, torch.Tensor],
    manifest: EvidenceManifest,
    denoise: DenoiseFn,
    reduce: ReduceFn,
) -> EvidenceTrace:
    """Recompute a whole run from its initial noise and return the replay's own trace.

    ``manifest`` states what the caller has loaded and which plan it expects. It must equal the
    ledger's in case, weights, inputs, plan, profiles and runtime, so a stale adapter is rejected
    before the first model call. The trajectory is computed from ``manifest``, ``inputs`` and the
    callbacks only: the ledger's steps are read just to compare their digests.

    An ``EvidenceError`` names the first tensor that differs, at the end of its step. A callback
    that raises, or returns something that the replay cannot go on with, such as a velocity of
    another shape, ends it with that error instead. The callbacks must not change the tensors
    that they get.
    """
    _check_manifests(ledger.manifest, manifest)
    _require(not ledger.captures, "captures[0]", "was not recomputed")
    _check_inputs(manifest, inputs)
    plan = manifest.plan
    if plan is None:
        raise EvidenceError("manifest.plan", "is missing, so there is nothing to replay")

    states, guided = _starting_states(manifest, inputs), {}
    params = {"video": plan.video_guidance, "audio": plan.audio_guidance}
    sigmas = torch.tensor(plan.sigmas, dtype=torch.float32)
    batch_size, limit = states["video"].latent.shape[0], int(manifest.runtime["max_batch_size"])
    writer = LedgerWriter(manifest)
    for index in range(plan.num_steps):
        step = plan.guidance(index)
        active = [s for s in STREAM_NAMES if getattr(step, f"{s}_enabled")]
        writer.record("latent", {s: states[s].latent for s in STREAM_NAMES})
        rows: list[Rows] = []
        outputs: dict[str, list[torch.Tensor]] = {stream: [] for stream in active}
        for call in model_calls(step, states, inputs, sigmas[index], limit):
            for stream, velocity in zip(STREAM_NAMES, denoise(call), strict=True):
                if stream in active:
                    path = f"steps[{index}].model_calls[{len(rows)}].{stream}.velocity.shape"
                    shape = getattr(call, stream).latent.shape
                    _require_equal(path, tuple(velocity.shape), tuple(shape))
                    outputs[stream].append(velocity)
            rows.append(call.rows)
        joined = {s: torch.cat(outputs[s]).split(batch_size) for s in active}
        for i, pass_id in enumerate(step.pass_ids):
            writer.record("velocity", {s: joined[s][i] for s in active}, pass_id)
        for stream in active:
            velocities = dict(zip(step.pass_ids, joined[stream], strict=True))
            own = states[stream], velocities, params[stream], sigmas[index]
            clean, guided[stream] = reduce(*own)
            for pass_id, tensor in clean.items():
                writer.record("clean", {stream: tensor}, pass_id)
        writer.record("guided", guided)  # a stream that skips the step keeps its previous one
        blended = {s: apply_denoise_mask(states[s], guided[s]) for s in STREAM_NAMES}
        writer.record("blended", blended)
        states = {s: euler_step(states[s], guided[s], sigmas, index) for s in STREAM_NAMES}
        writer.record("next_latent", {s: states[s].latent for s in STREAM_NAMES})
        # Compare first, so that a value which breaks the record cannot hide an earlier fault.
        with _at(f"steps[{index}]"):
            _compare_step(writer._pending, ledger.steps[index])
        writer.end_step(step, sigmas, rows)
    return writer.close()
