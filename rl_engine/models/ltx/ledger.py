# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 trajectory ledger, its callbacks and an independent replay (RFC #1208 row 22).

The callback boundaries follow ``_guided_denoise``, ``BatchSplitAdapter`` and ``X0Model`` from
Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

from rl_engine.models.ltx.evidence import (
    EvidenceManifest,
    EvidenceTrace,
    PassRecord,
    StepRecord,
    StreamTensors,
    TensorRecord,
    _at,
    _require,
    _require_equal,
    check_step,
)
from rl_engine.models.ltx.guidance import GuidanceParams, GuidancePlan
from rl_engine.models.ltx.schedule import STREAM_NAMES, StreamState

PASS_BOUNDARIES = frozenset({"velocity", "clean"})
STEP_BOUNDARIES = frozenset({"latent", "guided", "blended", "next_latent"})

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
# output of a disabled stream is ignored.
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
        samples = [sample for _, sample in rows]

        def tensor(name: str) -> torch.Tensor:
            value, key = inputs[f"{stream}.{name}"], f"{stream}.{name}"
            # Indexing would silently ignore samples that only this input has.
            reason = f"has batch size {value.shape[0]}, expected {batch_size}"
            _require(value.shape[0] == batch_size, key, reason)
            return value

        def optional(name: str) -> torch.Tensor | None:
            return tensor(name)[samples] if f"{stream}.{name}" in inputs else None

        contexts = [
            tensor("context_negative" if negative[pass_id] else "context_positive")[sample]
            for pass_id, sample in rows
        ]
        state = states[stream]
        return StreamInput(
            latent=state.latent[samples],
            sigma=sigma.to(state.latent.device).expand(len(rows)),
            denoise_mask=state.denoise_mask[samples],
            positions=tensor("positions")[samples],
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
            with _at(f"steps[{len(self._steps)}]"):
                known = name in boundaries and stream in STREAM_NAMES
                _require(known, path, f"is not a boundary of a {'pass' if pass_id else 'step'}")
                _require(path not in self._pending, path, "is recorded twice")
                with _at(path):
                    self._pending[path] = TensorRecord.capture(
                        tensor,
                        name=name,
                        layout="BTC",
                        stream="video" if stream == "video" else "audio",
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
        previous = self._steps[-1] if self._steps else None
        with _at(f"steps[{index}]"):
            _require_equal("index", plan.step_index, index)
            _require(index + 1 < len(grid), "sigma_next", "is past the end of the sigma grid")
            planned = {p.pass_id: p for p in plan.passes}
            passes = []
            for i, pass_id in enumerate(self._pass_ids):
                with _at(f"passes[{i}]"):
                    known = pass_id in planned
                    _require(known, "pass_id", f"{pass_id!r} is not a pass of the plan")
                    passes.append(
                        PassRecord(
                            pass_id,
                            planned[pass_id].negative_context,
                            planned[pass_id].perturbations,
                            velocity=self._streams(f"passes[{i}].velocity"),
                            clean=self._streams(f"passes[{i}].clean"),
                            captures=(),
                        )
                    )
            step = StepRecord(
                index=index,
                sigma=grid[index],
                sigma_next=grid[index + 1],
                profiles=self._manifest.profiles,
                video_enabled=plan.video_enabled,
                audio_enabled=plan.audio_enabled,
                model_calls=tuple(model_calls),
                latent=self._streams("latent"),
                passes=tuple(passes),
                guided=self._streams("guided"),
                blended=self._streams("blended"),
                next_latent=self._streams("next_latent"),
            )
        check_step(step, self._manifest, previous, index, f"steps[{index}]")
        self._steps.append(step)
        self._pending, self._pass_ids = {}, []

    def _streams(self, path: str) -> StreamTensors:
        return StreamTensors(*(self._pending.get(f"{path}.{stream}") for stream in STREAM_NAMES))

    def close(self) -> EvidenceTrace:
        """Return the sealed trace. Every planned step must have ended."""
        _require(not self._pending, f"steps[{len(self._steps)}]", "was not ended")
        return EvidenceTrace.seal(self._manifest, tuple(self._steps))
