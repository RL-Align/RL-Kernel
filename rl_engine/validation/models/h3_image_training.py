# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MiniMax-H3-Image training provider (RFC #738 ``h3_image_training_adapter``).

A rollout is the six-step loop: :func:`full_chain.run_chain` with the strict transformer, or
:func:`h3_image_trajectory.run_loop` for a batch of requests of one layout. Training replays
single steps of it. :class:`ImageTrainingProvider` turns one rollout (one request) into what the
trainer needs at each denoising step ``k``, as a :class:`TrainingStep`:

* ``inputs``: the fixed-step :class:`h3_image_step.StepInputs` of step ``k``. These are the image
  rows that entered step ``k`` (the conditioned reference rows, then the generated rows after
  step ``k - 1``), the prompt embeddings, the packed layout object, the per-row timestep table and
  the step itself. :class:`h3_image_step.StrictImageTransformer`,
  :func:`h3_image_step.training_step` and the TP / CP ``ParallelImageTransformer`` all take this
  type as is.
* ``head``: the PDD head the rollout ran at step ``k``. It records the head index (``k``), its
  interval, its timestep and the sha256 of its weight and bias at rollout time.
* ``sigma``: the FP32 pair ``(sigma_k, sigma_{k+1})`` the rollout's update used.
* ``conditioning_sha256``: the digest of the conditioned reference rows (edit; ``""`` for T2I).
  Every step's reference prefix must hash to it (I-C6).
* ``record``: the rollout's step record (velocity, generated velocity, reference rows, latent).

**Same artifacts, with provenance.** The provider does not rebuild what the rollout already
built. It takes the rollout's own layout object and tensors, and checks every one against the
rollout's sealed digests when it is built. The chain artifact must verify, the layout must be
the one the artifact sealed, and the prompt embeddings and start rows must be the ones the stages
recorded. Step ``k + 1``'s generated rows must be step ``k``'s ``latent_sha256``, the reference
prefix must stay the conditioned value, and the timestep table must equal the record's. The
provenance block names the rollout: label, artifact seal, denoiser, sampler, schedule and head
bank digests.

**Refusals.** :meth:`ImageTrainingProvider.check` compares what a trainer brings with the
rollout and raises :class:`RolloutMismatch` naming the field. The trainer may bring its own step
inputs, its head bank and its sigma schedule. The fields, in check order:

* ``step``: the step index;
* ``layout``: the order-sensitive layout digest;
* ``timestep_table``: the distinct values and the per-row indices;
* ``conditioning``: the reference prefix;
* ``prompt_embeds``;
* ``image_rows``: the generated rows;
* ``head``: the index and the interval; with ``same_weights`` also the weight and bias digests;
* ``sigma``: the bank's or the schedule's ``(sigma_k, sigma_{k+1})`` and timestep, bit for bit.

:meth:`forward` and :meth:`training_step` run the check first, so a mismatched artifact never
reaches the model. A head is never chosen by sigma. Training after an optimizer step passes
``same_weights=False``: the head index, interval and every input are still checked, but the
weights are allowed to differ.

**What equals what.** With the rollout's weights, the provider's step inputs reproduce the
rollout velocity bit for bit at every step (:meth:`replay`). The same holds in the forward of a
checkpointed :func:`h3_image_step.training_step`, which this row checks against the record. A
TP / CP grid's canonical run is not the WS1 transformer byte for byte (``ws2_image_pdd_cp``).
To replay a grid run, compare with a rollout run on the same grid.

**For a grid run.** :meth:`state_dict` is plain tensors plus JSON-able metadata (``torch.save``
it on one rank, load it on every rank). :meth:`from_state_dict` re-verifies every digest before
it hands anything out.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields
from typing import Any, Iterator, Mapping, Sequence

import torch

from rl_engine.models.minimax_h3_image import fingerprint as fp
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.reference.minimax_h3.sigma_schedule import H3SigmaSchedule
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_trajectory as ht

CONTRACT_ID = "h3-image-training-provider-v1"
RFC_ROW = "h3_image_training_adapter"
FIELDS = (
    "step",
    "layout",
    "timestep_table",
    "conditioning",
    "prompt_embeds",
    "image_rows",
    "head",
    "sigma",
)
_HEAD_KEYS = ("step", "head", "sigma", "sigma_next", "timestep")
_LAYOUT_META = ("num_reference_rows", "reference_grids", "target_grid", "patch_size")
_LAYOUT_TENSORS = tuple(f.name for f in fields(pl.PackedLayout) if f.name not in _LAYOUT_META)


class RolloutMismatch(ValueError):
    """A training artifact is not the one the rollout used; ``field`` names which."""

    def __init__(self, field_name: str, step: int | None, message: str) -> None:
        self.field = field_name
        self.step = step
        where = f"step {step}: " if step is not None else ""
        super().__init__(f"{where}{field_name}: {message}")


def _digest(tensor: torch.Tensor) -> str:
    return tj.tensor_digest(tensor)


def _sha(body: Any) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _hex_pair(schedule: H3SigmaSchedule, step: int) -> tuple[str, str, str]:
    sigmas = schedule.sigmas.detach().cpu()
    return (
        tj.f32_hex(float(sigmas[step])),
        tj.f32_hex(float(sigmas[step + 1])),
        tj.f32_hex(float(schedule.timesteps.detach().cpu()[step])),
    )


def _table(unique: torch.Tensor, indices: torch.Tensor) -> dict[str, Any]:
    return {
        "values": [tj.f32_hex(float(v)) for v in unique.reshape(-1).tolist()],
        "indices_sha256": _digest(indices.cpu()),
    }


def _bank(transformer: Any) -> ph.PDDHeads | None:
    """The head bank of a strict transformer, or of the one a grid transformer wraps."""

    heads = getattr(transformer, "heads", None)
    if heads is None:
        heads = getattr(getattr(transformer, "strict", None), "heads", None)
    return heads


@dataclass(frozen=True, eq=False)
class TrainingStep:
    """What the trainer gets for one denoising step of one rollout (see the module doc)."""

    inputs: hs.StepInputs  # batch 1
    head: dict[str, Any]  # the rollout's HeadSelection.artifact()
    sigma: torch.Tensor  # FP32 (2,): sigma_k, sigma_{k+1}
    conditioning_sha256: str  # conditioned reference rows, "" for T2I
    record: dict[str, Any]  # the rollout's step record
    digests: dict[str, str] = field(default_factory=dict)  # the inputs' sha256, at hand-out

    @property
    def step(self) -> int:
        return self.inputs.step

    @property
    def num_reference_rows(self) -> int:
        return int(self.inputs.layout.num_reference_rows)

    def artifact(self) -> dict[str, Any]:
        """JSON record: input digests, head, sigma pair, conditioning and the rollout record."""

        body = {
            "step": self.step,
            "inputs": self.inputs.digest(),
            "head": dict(self.head),
            "sigma": [tj.f32_hex(float(s)) for s in self.sigma],
            "conditioning_sha256": self.conditioning_sha256,
            "record": dict(self.record),
        }
        body["sha256"] = _sha(body)
        return body


def _input_digests(inputs: hs.StepInputs) -> dict[str, str]:
    r = inputs.layout.num_reference_rows
    rows = inputs.image_rows
    return {
        "layout": pl.layout_digest(inputs.layout),
        "timestep_table": _sha(_table(inputs.unique_timesteps, inputs.timestep_indices)),
        "conditioning": _digest(rows[:, :r]) if r else "",
        "prompt_embeds": _digest(inputs.prompt_embeds),
        "image_rows": _digest(rows[:, r:]),
    }


class ImageTrainingProvider:
    """The six :class:`TrainingStep` of one rollout request (see the module doc)."""

    def __init__(self, steps: Sequence[TrainingStep], provenance: Mapping[str, Any]) -> None:
        steps = list(steps)
        if [s.step for s in steps] != list(range(fp.NUM_PDD_HEADS)):
            raise RolloutMismatch(
                "step", None, f"need steps 0..{fp.NUM_PDD_HEADS - 1}, got {[s.step for s in steps]}"
            )
        first = steps[0]
        self.layout = first.inputs.layout
        self.layout_sha256 = pl.layout_digest(self.layout)
        self.conditioning_sha256 = first.conditioning_sha256
        self.prompt_embeds_sha256 = _digest(first.inputs.prompt_embeds)
        self.provenance = dict(provenance)
        self.steps = steps
        self._verify()

    # --- building -----------------------------------------------------------------------

    def _verify(self) -> None:
        """Every step's tensors against the rollout's digests, and the steps against each other."""

        r = self.layout.num_reference_rows
        for s in self.steps:
            k, rec, got = s.step, s.record, _input_digests(s.inputs)
            changed = [name for name in got if s.digests and s.digests.get(name) != got[name]]
            if changed:
                raise RolloutMismatch(changed[0], k, "a step tensor changed since it was recorded")
            if s.inputs.batch != 1:
                raise RolloutMismatch("image_rows", k, "a training step holds one request")
            if got["layout"] != self.layout_sha256 or s.inputs.layout is not self.layout:
                raise RolloutMismatch("layout", k, "every step must hold the rollout's layout")
            if got["prompt_embeds"] != self.prompt_embeds_sha256:
                raise RolloutMismatch("prompt_embeds", k, "the prompt embeddings changed")
            table = _table(s.inputs.unique_timesteps, s.inputs.timestep_indices)
            if table != rec["timestep_table"]:
                raise RolloutMismatch("timestep_table", k, "not the rollout's timestep table")
            if s.conditioning_sha256 != self.conditioning_sha256:
                raise RolloutMismatch("conditioning", k, "the steps hold different conditioning")
            if got["conditioning"] != s.conditioning_sha256:
                raise RolloutMismatch("conditioning", k, "reference rows are not the conditioned")
            if r and got["conditioning"] != rec["reference_rows_sha256"]:
                raise RolloutMismatch("conditioning", k, "reference rows differ from the record")
            if k and got["image_rows"] != self.steps[k - 1].record["latent_sha256"]:
                raise RolloutMismatch("image_rows", k, "not the rows step k - 1 left")
            if rec["pdd_head"] != k or s.head["head"] != k or s.head["step"] != k:
                raise RolloutMismatch("head", k, f"step {k} must run PDD head {k}")
            sigma = [tj.f32_hex(float(v)) for v in s.sigma]
            if sigma != [rec["sigma"], rec["sigma_next"]]:
                raise RolloutMismatch("sigma", k, f"{sigma} is not the record's sigma pair")
            if [s.head["sigma"], s.head["sigma_next"]] != sigma:
                raise RolloutMismatch("sigma", k, "the head's interval is not the sigma pair")

    @staticmethod
    def _step(
        k: int,
        rows: torch.Tensor,
        embeds: torch.Tensor,
        layout: pl.PackedLayout,
        plan: list[tuple[torch.Tensor, torch.Tensor]],
        heads: ph.PDDHeads,
        record: Mapping[str, Any],
        conditioning: str,
    ) -> TrainingStep:
        unique, indices = plan[k]
        inputs = hs.StepInputs(rows, embeds, layout, unique, indices, k)
        sigma = torch.tensor(
            [tj.f32_from_hex(record["sigma"]), tj.f32_from_hex(record["sigma_next"])],
            dtype=torch.float32,
        )
        try:
            head = heads.select(k, sigmas=(sigma[0], sigma[1])).artifact()
        except ph.HeadDrift as exc:
            raise RolloutMismatch("sigma", k, str(exc)) from exc
        return TrainingStep(inputs, head, sigma, conditioning, dict(record), _input_digests(inputs))

    @staticmethod
    def _bank_provenance(heads: ph.PDDHeads, schedule: H3SigmaSchedule) -> dict[str, Any]:
        return {
            "heads_sha256": heads.artifact()["sha256"],
            "heads_sealed": heads.sealed,
            "schedule_sha256": ps.artifact(schedule)["sha256"],
        }

    @classmethod
    def from_chain(
        cls, run: Any, text: Any, heads: ph.PDDHeads, *, schedule: H3SigmaSchedule | None = None
    ) -> ImageTrainingProvider:
        """From a ``full_chain.run_chain`` run kept with tensors and its text conditions.

        ``heads`` is the bank the rollout's transformer ran; a sealed bank must hold the heads
        the artifact's schedule names.
        """

        from rl_engine.models.minimax_h3_image import full_chain as fc

        artifact = run.artifact
        fc.verify(artifact)
        if "trajectory.0.latent" not in run.tensors:
            raise ht.TrajectoryError("run the chain with keep_tensors=True")
        stages = {s["stage"]: s for s in artifact["stages"]}
        traj = artifact["trajectory"]
        schedule = schedule if schedule is not None else heads.schedule
        layout = ht.chain_layout(artifact, text.text_token_tags)
        embeds = text.prompt_embeds.detach().cpu()
        if _digest(embeds) != stages["text_conditions"]["tensors"]["prompt_embeds"]:
            raise RolloutMismatch("prompt_embeds", None, "not the chain's prompt embeddings")
        start = run.tensors["reference_conditioning.image_rows"]
        if _digest(start) != stages["reference_conditioning"]["tensors"]["image_rows"]:
            raise RolloutMismatch("image_rows", 0, "not the chain's conditioned start rows")
        if heads.sealed:
            released = traj["inputs"]["schedule"]["pdd_head_sha256"]
            if [w for w, _ in heads.digests] != released:
                raise RolloutMismatch("head", None, "the sealed bank is not the artifact's heads")
        r = layout.num_reference_rows
        conditioning = traj["inputs"]["layout"].get("conditioned_reference_rows_sha256", "")
        plan = ps.row_timestep_plan(layout, schedule)
        records = traj["step_records"]
        steps = []
        for k in range(fp.NUM_PDD_HEADS):
            if k == 0:
                rows = start[None].float()
            else:
                rows = torch.cat(
                    [
                        run.tensors[f"trajectory.{k - 1}.reference_rows"],
                        run.tensors[f"trajectory.{k - 1}.latent"],
                    ],
                    dim=1,
                ).float()
            steps.append(
                cls._step(
                    k, rows, embeds, layout, plan, heads, records[k], conditioning if r else ""
                )
            )
        conditioning_stage = stages["reference_conditioning"]["provenance"].get("conditioning")
        provenance = {
            "contract_id": CONTRACT_ID,
            "rfc_row": RFC_ROW,
            "source": "full_chain.run_chain",
            "label": artifact["label"],
            "task": artifact["task"],
            "artifact_sha256": artifact["artifact_sha256"],
            "inputs_sha256": traj["inputs_sha256"],
            "denoiser": traj["provenance"].get("denoiser"),
            "sampler": stages["denoise"]["provenance"].get("sampler"),
            "layout": layout.artifact(),
            "conditioning_artifact_sha256": (
                conditioning_stage["artifact_sha256"] if conditioning_stage else None
            ),
            "final_latent_sha256": traj["final_latent_sha256"],
            **cls._bank_provenance(heads, schedule),
        }
        return cls(steps, provenance)

    @classmethod
    def from_loop(
        cls,
        start: ht.TrajectoryStart,
        loop: ht.LoopRun,
        heads: ph.PDDHeads,
        *,
        request: int = 0,
        schedule: H3SigmaSchedule | None = None,
        label: str = "run_loop",
    ) -> ImageTrainingProvider:
        """Batch row ``request`` of a ``run_loop`` run with ``keep_inputs=True``."""

        if len(loop.step_inputs) != fp.NUM_PDD_HEADS:
            raise ht.TrajectoryError("run the loop with keep_inputs=True")
        if not 0 <= request < start.batch:
            raise ht.TrajectoryError(f"request {request} is not in a batch of {start.batch}")
        schedule = schedule if schedule is not None else heads.schedule
        layout = start.layout
        r = layout.num_reference_rows
        rows0 = start.image_rows[request : request + 1].cpu()
        if not torch.equal(loop.step_inputs[0][request : request + 1], rows0):
            raise RolloutMismatch("image_rows", 0, "not the loop's start rows")
        conditioning = _digest(rows0[:, :r]) if r else ""
        embeds = start.prompt_embeds[request : request + 1].detach().cpu()
        plan = ps.row_timestep_plan(layout, schedule)
        records = loop.records[request]
        steps = [
            cls._step(
                k,
                loop.step_inputs[k][request : request + 1].float(),
                embeds,
                layout,
                plan,
                heads,
                records[k],
                conditioning,
            )
            for k in range(fp.NUM_PDD_HEADS)
        ]
        provenance = {
            "contract_id": CONTRACT_ID,
            "rfc_row": RFC_ROW,
            "source": "h3_image_trajectory.run_loop",
            "label": label,
            "task": "edit" if r else "t2i",
            "request": request,
            "calls": list(loop.calls),
            "layout": layout.artifact(),
            "final_latent_sha256": records[-1]["latent_sha256"],
            **cls._bank_provenance(heads, schedule),
        }
        return cls(steps, provenance)

    # --- access -------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self) -> Iterator[TrainingStep]:
        return iter(self.steps)

    def __getitem__(self, step: int) -> TrainingStep:
        return self.steps[ps.head_for_step(step)]

    @property
    def task(self) -> str:
        return "edit" if self.layout.num_reference_rows else "t2i"

    def artifact(self) -> dict[str, Any]:
        """Provenance and every step's artifact, sealed."""

        body = {
            "contract_id": CONTRACT_ID,
            "provenance": self.provenance,
            "layout_sha256": self.layout_sha256,
            "conditioning_sha256": self.conditioning_sha256,
            "prompt_embeds_sha256": self.prompt_embeds_sha256,
            "steps": [s.artifact() for s in self.steps],
        }
        body["sha256"] = _sha(body)
        return body

    # --- refusals -----------------------------------------------------------------------

    def check(
        self,
        step: int,
        *,
        inputs: hs.StepInputs | None = None,
        heads: ph.PDDHeads | None = None,
        schedule: H3SigmaSchedule | None = None,
        same_weights: bool = True,
    ) -> TrainingStep:
        """Refuse what differs from the rollout at ``step`` (:class:`RolloutMismatch`)."""

        ctx = self[step]
        k = ctx.step
        if inputs is not None:
            if inputs.step != k:
                raise RolloutMismatch("step", k, f"inputs are for step {inputs.step}")
            got = _input_digests(inputs)
            for name in FIELDS[1:6]:
                if got[name] != ctx.digests[name]:
                    raise RolloutMismatch(
                        name, k, f"{got[name][:12]} is not {ctx.digests[name][:12]}"
                    )
        if heads is not None:
            chosen = heads.select(k).artifact()
            for key in _HEAD_KEYS:
                if chosen[key] != ctx.head[key]:
                    name = "head" if key in ("step", "head") else "sigma"
                    raise RolloutMismatch(name, k, f"head {key} {chosen[key]} != {ctx.head[key]}")
            if same_weights:
                for part in ("weight_sha256", "bias_sha256"):
                    if chosen[part] != ctx.head[part]:
                        other = [
                            i
                            for i, (w, b) in enumerate(heads.digests)
                            if (w, b) == (ctx.head["weight_sha256"], ctx.head["bias_sha256"])
                        ]
                        hint = (
                            f" (the rollout head is the trainer's head {other[0]})" if other else ""
                        )
                        raise RolloutMismatch(
                            "head", k, f"head {k} {part.split('_')[0]} is not the rollout's{hint}"
                        )
        if schedule is not None:
            got_pair = list(_hex_pair(schedule, k))
            want = [ctx.head["sigma"], ctx.head["sigma_next"], ctx.head["timestep"]]
            if got_pair != want:
                raise RolloutMismatch("sigma", k, f"schedule gives {got_pair}, rollout {want}")
        return ctx

    def _inputs(self, step: int, inputs: hs.StepInputs | None, transformer: Any, same: bool):
        ctx = self.check(step, inputs=inputs, heads=_bank(transformer), same_weights=same)
        return ctx, (inputs if inputs is not None else ctx.inputs)

    # --- running ------------------------------------------------------------------------

    def forward(
        self,
        transformer: Any,
        step: int,
        *,
        inputs: hs.StepInputs | None = None,
        trace: hs.StepTrace | None = None,
        same_weights: bool = True,
    ) -> torch.Tensor:
        """Velocity of ``step`` without autograd, after :meth:`check` (the transformer's bank)."""

        _, used = self._inputs(step, inputs, transformer, same_weights)
        with torch.no_grad():
            if trace is None:
                return transformer(used)
            return transformer(used, trace=trace)

    def replay(self, transformer: Any, steps: Sequence[int] | None = None) -> list[dict[str, Any]]:
        """Per step: the velocity digest against the rollout record (bitwise or not)."""

        out = []
        for k in steps if steps is not None else range(len(self)):
            velocity = self.forward(transformer, k)
            rec = self[k].record
            r = self.layout.num_reference_rows
            got = _digest(velocity)
            out.append(
                {
                    "step": k,
                    "head": self[k].head["head"],
                    "velocity_sha256": got,
                    "rollout_velocity_sha256": rec["velocity_sha256"],
                    "bitwise": got == rec["velocity_sha256"],
                    "generated_bitwise": _digest(velocity[:, r:])
                    == rec["generated_velocity_sha256"],
                }
            )
        return out

    def training_step(
        self,
        transformer: hs.StrictImageTransformer,
        step: int,
        trainable: Sequence[str],
        upstream: torch.Tensor,
        *,
        checkpoint_blocks: bool,
        inputs: hs.StepInputs | None = None,
        trace: hs.StepTrace | None = None,
        same_weights: bool = True,
    ) -> dict[str, Any]:
        """:func:`h3_image_step.training_step` on this step's inputs, after :meth:`check`.

        Adds ``context`` (the step's artifact) and ``forward_matches_rollout`` (the training
        forward's velocity digest equals the rollout record's).
        """

        ctx, used = self._inputs(step, inputs, transformer, same_weights)
        out = hs.training_step(
            transformer, used, trainable, upstream, checkpoint_blocks=checkpoint_blocks, trace=trace
        )
        if out["head"]["head"] != ctx.head["head"]:
            raise RolloutMismatch("head", ctx.step, "the training step ran another head")
        out["context"] = ctx.artifact()
        out["forward_matches_rollout"] = _digest(out["velocity"]) == ctx.record["velocity_sha256"]
        return out

    # --- a grid run's data --------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Tensors and metadata of every step (``torch.save``-able, no objects of this module)."""

        layout = self.layout
        tensors: dict[str, torch.Tensor] = {
            f"layout.{name}": getattr(layout, name).cpu() for name in _LAYOUT_TENSORS
        }
        tensors["prompt_embeds"] = self.steps[0].inputs.prompt_embeds.cpu()
        for s in self.steps:
            tensors[f"{s.step}.image_rows"] = s.inputs.image_rows.cpu()
            tensors[f"{s.step}.unique_timesteps"] = s.inputs.unique_timesteps.cpu()
            tensors[f"{s.step}.timestep_indices"] = s.inputs.timestep_indices.cpu()
            tensors[f"{s.step}.sigma"] = s.sigma.cpu()
        meta = {
            "contract_id": CONTRACT_ID,
            "layout": {
                "num_reference_rows": layout.num_reference_rows,
                "reference_grids": [list(g) for g in layout.reference_grids],
                "target_grid": list(layout.target_grid),
                "patch_size": list(layout.patch_size),
            },
            "steps": [
                {
                    "head": s.head,
                    "record": s.record,
                    "conditioning_sha256": s.conditioning_sha256,
                    "digests": s.digests,
                }
                for s in self.steps
            ],
            "provenance": self.provenance,
            "artifact_sha256": self.artifact()["sha256"],
        }
        return {"tensors": tensors, "meta": meta}

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> ImageTrainingProvider:
        """Rebuild from :meth:`state_dict`; every digest is checked again (a changed byte fails)."""

        tensors, meta = state["tensors"], state["meta"]
        if meta.get("contract_id") != CONTRACT_ID:
            raise RolloutMismatch("step", None, f"not a {CONTRACT_ID} state")
        lm = meta["layout"]
        layout = pl.PackedLayout(
            **{name: tensors[f"layout.{name}"] for name in _LAYOUT_TENSORS},
            num_reference_rows=int(lm["num_reference_rows"]),
            reference_grids=tuple((int(h), int(w)) for h, w in lm["reference_grids"]),
            target_grid=(int(lm["target_grid"][0]), int(lm["target_grid"][1])),
            patch_size=(
                int(lm["patch_size"][0]),
                int(lm["patch_size"][1]),
                int(lm["patch_size"][2]),
            ),
        )
        pl.validate(layout)
        steps = []
        for k, sm in enumerate(meta["steps"]):
            inputs = hs.StepInputs(
                tensors[f"{k}.image_rows"],
                tensors["prompt_embeds"],
                layout,
                tensors[f"{k}.unique_timesteps"],
                tensors[f"{k}.timestep_indices"],
                k,
            )
            steps.append(
                TrainingStep(
                    inputs,
                    dict(sm["head"]),
                    tensors[f"{k}.sigma"],
                    sm["conditioning_sha256"],
                    dict(sm["record"]),
                    dict(sm["digests"]),
                )
            )
        out = cls(steps, meta["provenance"])
        if out.artifact()["sha256"] != meta["artifact_sha256"]:
            raise RolloutMismatch("step", None, "the state does not reproduce its sealed artifact")
        return out


__all__ = [
    "CONTRACT_ID",
    "FIELDS",
    "RFC_ROW",
    "ImageTrainingProvider",
    "RolloutMismatch",
    "TrainingStep",
]
