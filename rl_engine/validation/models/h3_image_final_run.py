# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sealed multi-rank MiniMax-H3-Image runs against a single-rank reference (RFC #738
``final_distributed_h3_image_run``).

The row's acceptance line: the multi-rank six-step trajectory equals the single-rank reference.
Both sides are runs of their own, each sealed as one artifact, and a second process checks the
seals and compares them.

**The run artifact** (``SCHEMA``) is one JSON envelope per run:

* ``run``: role (``reference`` or ``grid``), topology (TP, CP, CP mode, SP, world size), the
  denoiser's backend id, every rank's grid readback (rank order, groups, collectives, kernels),
  the strict bindings, the environment and the source commit;
* ``fixtures``: per request, the ``h3_image_evidence_schema`` trajectory artifact
  (``trajectory.py``: the inputs block, the six hash-chained step records with PDD head, sigma
  pair, per-row timestep table, velocity, generated velocity, reference rows and latent, and the
  decoded bytes), the ``ws2_image_arbitrary_geometry`` plan, every rank's last chain hash and
  check flags, and timings. A reference fixture also carries the full ``phase_b_image_full_chain``
  artifact (prompt, token ids, vision inputs, reference bytes, VAE encode, conditioning, layout,
  schedule, decode, resize), whose trajectory is the fixture's trajectory;
* ``seal_sha256`` over everything else.

**A grid run starts where the reference's chain entered step 0.** :func:`check_start` ties the
start tensors (image rows: conditioned references then target noise; prompt embeddings; text
tags; target noise) to the reference chain's digests before any step, and rebuilds the packed
layout from them. :func:`run_trajectory` then runs the six steps as ``full_chain.run_chain``
does (same denoiser call, same sampler call, same recorder), so the two trajectory artifacts
are comparable field by field.

**Checks.** :func:`verify` fails closed unless an envelope is self-consistent: seal, every
trajectory (hash chain, released schedule, head ``i`` at step ``i``, fixed reference rows),
every rank on the same last chain hash with every flag true, the geometry plan's digest and its
topology equal to the run's. :func:`compare` then names the first difference against another
envelope: fixtures, environment, and per fixture ``trajectory.first_drift`` (inputs, then every
step record in order, then the decoded bytes); against a run of the same topology (a repeat) the
trajectory artifacts must be identical. :func:`check_tensors` recomputes every step digest from
saved step tensors.

Nothing here opens a process group or needs a GPU: the tool
(``tools/validation/models/h3_image_final_distributed.py``) runs the ranks and calls these.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Any, Callable, Mapping, Sequence

import torch

from rl_engine.models.minimax_h3_image import canvas as cv
from rl_engine.models.minimax_h3_image import fingerprint as fp
from rl_engine.models.minimax_h3_image import full_chain as fc
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import patch_pack as pp
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.models.minimax_h3_image import velocity_step as vs

SCHEMA = "rlkernel.h3_image.distributed_run.v1"
CONTRACT = "h3-image-final-distributed-v1"
RFC_ROW = "final_distributed_h3_image_run"
ROLES = ("reference", "grid")
START_KEYS = ("image_rows", "prompt_embeds", "text_token_tags", "target_noise")
TOPOLOGY_KEYS = ("tp", "cp", "cp_mode", "sp")
# Environment fields two compared runs must share (the hardware topology is compared apart).
MATCHED_ENVIRONMENT = (
    "gpu",
    "compute_capability",
    "torch",
    "cuda",
    "diffusers",
    "triton",
    "python",
    "source_commit",
)
STEP_TENSOR_KINDS = ("velocity", "generated_velocity", "reference_rows", "latent", "timestep_table")


class SealError(ValueError):
    """An envelope, a start or a step tensor file does not verify."""


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _geometry_digest(plan: Mapping[str, Any]) -> str:
    """``h3_image_geometry.GeometryPlan.artifact`` digest (body without ``sha256``)."""

    body = {k: v for k, v in plan.items() if k != "sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


# --- denoiser --------------------------------------------------------------------------------


class GridDenoiser:
    """A strict or parallel image transformer behind ``full_chain.ImageDenoiser``.

    The same adapter runs the single-rank reference (``Grid(1, 1)`` inside ``run_chain``) and
    every grid (inside :func:`run_trajectory`), so both call the transformer the same way.
    """

    def __init__(self, transformer: Any, backend_id: str) -> None:
        self.transformer = transformer
        self.backend_id = backend_id

    def __call__(self, image_rows, prompt_embeds, layout, unique_timesteps, timestep_indices, step):
        from rl_engine.validation.models import h3_image_step as hs

        inputs = hs.StepInputs(
            image_rows[None], prompt_embeds, layout, unique_timesteps, timestep_indices, step
        )
        with torch.no_grad():
            return self.transformer(inputs)


def backend_id(tp: int, cp: int, cp_mode: str, sp: bool) -> str:
    if tp * cp == 1:
        return "rl-kernel:ParallelImageTransformer(Grid(1, 1))"
    return f"rl-kernel:ParallelImageTransformer(tp={tp}, cp={cp}, {cp_mode}{', sp' if sp else ''})"


class StageTimer:
    """Wall time per named stage (CUDA-synchronized when the device is CUDA)."""

    def __init__(self, device: torch.device | str) -> None:
        self.cuda = torch.device(device).type == "cuda"
        self.seconds: dict[str, list[float]] = {}

    def __call__(self, name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self.cuda:
            torch.cuda.synchronize()
        began = time.perf_counter()
        out = fn(*args, **kwargs)
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds.setdefault(name, []).append(time.perf_counter() - began)
        return out

    def summary(self) -> dict[str, Any]:
        return {
            name: {"total": round(sum(v), 3), "calls": len(v), "each": [round(x, 3) for x in v]}
            for name, v in self.seconds.items()
        }


class TimedDenoiser:
    """Times every model call of a denoiser (``transformer``)."""

    def __init__(self, inner: Any, timer: StageTimer) -> None:
        self.inner, self.timer = inner, timer
        self.backend_id = getattr(inner, "backend_id", type(inner).__name__)

    def __call__(self, *args: Any) -> Any:
        return self.timer("transformer", lambda: self.inner(*args))


class TimedSampler:
    """Times every scheduler update (``scheduler``); otherwise the wrapped sampler."""

    def __init__(self, inner: vs.ImageVelocitySampler, timer: StageTimer) -> None:
        self.inner, self.timer = inner, timer

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.timer("scheduler", lambda: self.inner.step(*args, **kwargs))


class TimedVAE:
    """Times reference encode (``vae_encode``) and decode (``vae_decode``) of a VAE contract."""

    def __init__(self, inner: Any, timer: StageTimer) -> None:
        self.inner, self.timer = inner, timer

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def encode_references(self, *args: Any, **kwargs: Any) -> Any:
        return self.timer("vae_encode", lambda: self.inner.encode_references(*args, **kwargs))

    def decode(self, *args: Any, **kwargs: Any) -> Any:
        return self.timer("vae_decode", lambda: self.inner.decode(*args, **kwargs))


# --- start ---------------------------------------------------------------------------------


def start_tensors(run: fc.ChainRun, text: fc.TextConditions) -> dict[str, torch.Tensor]:
    """What entered step 0 of a ``run_chain`` run kept with tensors (``START_KEYS``)."""

    rows = run.tensors.get("reference_conditioning.image_rows")
    if rows is None:
        raise SealError("run the chain with keep_tensors=True")
    return {
        "image_rows": rows.contiguous(),
        "prompt_embeds": text.prompt_embeds.detach().cpu().contiguous(),
        "text_token_tags": text.text_token_tags.detach().cpu().long().contiguous(),
        "target_noise": run.tensors["reference_conditioning.target_noise"].contiguous(),
    }


def _stage(chain: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return next(s for s in chain["stages"] if s["stage"] == name)


def check_start(chain: Mapping[str, Any], start: Mapping[str, torch.Tensor]) -> pl.PackedLayout:
    """The packed layout of ``chain``, after checking that ``start`` is what entered its step 0.

    Checked against the chain's own digests: the image rows, the target noise (and that the
    generated rows are its packing), the conditioned reference rows, the prompt embeddings and the
    text tags; the layout rebuilt from the tags and the latent grids must equal the sealed one.
    """

    from rl_engine.validation.models import h3_image_trajectory as ht

    missing = [k for k in START_KEYS if k not in start]
    if missing:
        raise SealError(f"start tensors lack {missing}")
    fc.verify(chain)
    inputs = chain["trajectory"]["inputs"]
    cond = _stage(chain, "reference_conditioning")["tensors"]
    text = _stage(chain, "text_conditions")["tensors"]
    rows, noise = start["image_rows"], start["target_noise"]
    wrong = []
    if tj.tensor_digest(rows) != cond["image_rows"]:
        wrong.append("image_rows")
    if tj.tensor_digest(noise) != inputs["noise"]["target_sha256"]:
        wrong.append("target_noise")
    if tj.tensor_digest(start["prompt_embeds"]) != text["prompt_embeds"]:
        wrong.append("prompt_embeds")
    if tj.tensor_digest(start["text_token_tags"]) != text["text_token_tags"]:
        wrong.append("text_token_tags")
    if "text_token_tags" in wrong:  # the layout cannot be rebuilt from other tags
        raise SealError(f"the start is not what entered the reference's step 0: {wrong}")
    try:
        layout = ht.chain_layout(chain, start["text_token_tags"])
    except ht.TrajectoryError as exc:
        raise SealError(str(exc)) from exc
    r = layout.num_reference_rows
    if rows.ndim != 2 or rows.shape[0] != layout.image_indices.numel():
        wrong.append("image_rows.shape")
    else:
        packed = pp.ImagePatchPacker().pack_image(noise)[0]
        if not torch.equal(rows[r:], packed.to(rows)):
            wrong.append("generated_rows_are_not_the_noise")
        if r and tj.tensor_digest(rows[:r][None]) != inputs["layout"].get(
            "conditioned_reference_rows_sha256"
        ):
            wrong.append("conditioned_reference_rows")
    if wrong:
        raise SealError(f"the start is not what entered the reference's step 0: {wrong}")
    return layout


# --- the six steps -------------------------------------------------------------------------


def run_trajectory(
    denoiser: Any,
    chain: Mapping[str, Any],
    start: Mapping[str, torch.Tensor],
    *,
    sampler: Any,
    device: torch.device | str,
    label: str,
    keep_tensors: bool = False,
    on_step: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[tj.ImageTrajectoryRecorder, torch.Tensor, pl.PackedLayout]:
    """The six steps of ``full_chain.run_chain`` from the reference's start, on ``denoiser``.

    Returns the recorder (six steps recorded, decode not yet), the final image rows and the
    layout. The recorder gets the reference's inputs block: this run is given the same request,
    which :func:`check_start` has tied to the start tensors. ``on_step`` may replace the image
    rows after a step (drift injection in tests).
    """

    layout = check_start(chain, start)
    device = torch.device(device)
    if sampler.step_index != 0:
        raise ValueError("the sampler has already been stepped; use a new one per request")
    schedule = sampler.schedule
    row_plan = ps.row_timestep_plan(layout, schedule)
    recorder = tj.ImageTrajectoryRecorder(
        label=label,
        inputs=chain["trajectory"]["inputs"],
        provenance={"denoiser": getattr(denoiser, "backend_id", type(denoiser).__name__)},
        keep_tensors=keep_tensors,
    )
    r = layout.num_reference_rows
    image_rows = start["image_rows"].to(device).clone()
    conditioned = image_rows[:r].clone()
    embeds = start["prompt_embeds"].to(device)
    for i in range(schedule.num_model_evals):
        unique, indices = row_plan[i]
        velocity = denoiser(image_rows, embeds, layout, unique, indices, i)
        image_rows = sampler.step(i, velocity, image_rows, r, pdd_head=i)
        if on_step is not None:
            image_rows = on_step(i, image_rows)
        if r and not vs._same_bits(image_rows[:r], conditioned):
            raise vs.GeneratedRowsOnly(f"step {i} changed a reference row")
        recorder.record_step(
            i,
            pdd_head=i,
            timestep_values=unique,
            timestep_indices=indices,
            velocity=velocity,
            image_latents=image_rows[None],
        )
    return recorder, image_rows, layout


def decode(
    recorder: tj.ImageTrajectoryRecorder,
    image_rows: torch.Tensor,
    vae_contract: Any,
) -> torch.Tensor:
    """Unpack, decode and resize the final rows as ``run_chain`` does; record the bytes."""

    canvas = recorder.inputs["canvas"]
    height, width = (int(v) for v in canvas["requested"])
    plan = cv.resolve_canvas(height, width, int(canvas["min_generation_area"]))
    if list(plan.latent) != list(canvas["latent"]):
        raise SealError("the canvas rule does not give the sealed latent grid")
    latents = pp.ImagePatchPacker().unpack_target(
        image_rows[None], recorder.num_reference_rows, plan.latent
    )
    pixels = vae_contract.decode(latents.float()).pixels
    output = cv.resize_output(pixels, plan)
    recorder.record_decoded(output, output_size=list(plan.requested))
    return output


def steps_sha256(trajectory: Mapping[str, Any]) -> str:
    """The last step's chain hash: it covers all six records."""

    return str(trajectory["step_records"][-1]["chain_sha256"])


# --- envelope ------------------------------------------------------------------------------


def fixture_entry(
    trajectory: Mapping[str, Any],
    *,
    geometry: Mapping[str, Any],
    per_rank: Sequence[Mapping[str, Any]],
    timing: Mapping[str, Any] | None = None,
    chain: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One fixture of an envelope; ``per_rank``: ``{"steps_sha256": ..., "flags": {...}}``."""

    entry: dict[str, Any] = {
        "trajectory": dict(trajectory),
        "geometry": dict(geometry),
        "per_rank": [{"rank": i, **dict(p)} for i, p in enumerate(per_rank)],
        "timing": dict(timing or {}),
    }
    if chain is not None:
        entry["chain"] = dict(chain)
    if extra:
        entry.update(extra)
    return entry


def seal(role: str, run: Mapping[str, Any], fixtures: Mapping[str, Any]) -> dict[str, Any]:
    """The sealed envelope of one run. It is sealed as recorded, so a run whose ranks disagree
    or whose checks failed is still written; :func:`verify` then names what failed."""

    if role not in ROLES:
        raise SealError(f"role must be one of {ROLES}")
    envelope = {
        "schema": SCHEMA,
        "contract": CONTRACT,
        "rfc_row": RFC_ROW,
        "role": role,
        "architecture_fingerprint_sha256": fp.build_fingerprint()["fingerprint_sha256"],
        "run": dict(run),
        "fixtures": {name: dict(fixtures[name]) for name in fixtures},
    }
    envelope["seal_sha256"] = _sha(envelope)
    return envelope


def verify(envelope: Mapping[str, Any]) -> None:
    """Fail closed unless the envelope is sealed and every fixture is self-consistent."""

    if envelope.get("schema") != SCHEMA:
        raise SealError(f"unsupported run schema {envelope.get('schema')!r}")
    body = {k: v for k, v in envelope.items() if k != "seal_sha256"}
    if envelope.get("seal_sha256") != _sha(body):
        raise SealError("seal_sha256 does not match the content")
    if envelope["role"] not in ROLES:
        raise SealError(f"role {envelope['role']!r}")
    if envelope["architecture_fingerprint_sha256"] != fp.build_fingerprint()["fingerprint_sha256"]:
        raise SealError("recorded against a different H3-Image architecture fingerprint")
    run = envelope["run"]
    topo = run["topology"]
    world = int(topo["world_size"])
    if world != int(topo["tp"]) * int(topo["cp"]):
        raise SealError("world_size is not tp x cp")
    if envelope["role"] == "reference" and world != 1:
        raise SealError("a reference run is single-rank")
    if len(run.get("readback") or []) != world:
        raise SealError("one readback per rank is required")
    if not envelope["fixtures"]:
        raise SealError("no fixture")
    for name, entry in envelope["fixtures"].items():
        _verify_fixture(name, entry, envelope["role"], topo, world)


def _verify_fixture(
    name: str, entry: Mapping[str, Any], role: str, topo: Mapping[str, Any], world: int
) -> None:
    trajectory = entry["trajectory"]
    try:
        tj.verify(trajectory)
    except ValueError as exc:
        raise SealError(f"{name}: {exc}") from exc
    if trajectory["label"] != name:
        raise SealError(f"{name}: trajectory label {trajectory['label']!r}")
    geometry = entry["geometry"]
    if geometry.get("sha256") != _geometry_digest(geometry):
        raise SealError(f"{name}: geometry plan digest does not verify")
    plan_topo = geometry["topology"]
    if any(plan_topo[k] != topo[k] for k in TOPOLOGY_KEYS):
        raise SealError(f"{name}: geometry plan topology differs from the run's")
    if not geometry["accepted"] or len(geometry["ranks"]) != world:
        raise SealError(f"{name}: geometry plan is not an accepted plan of {world} ranks")
    if geometry["sequence_length"] != trajectory["inputs"]["layout"]["sequence_length"]:
        raise SealError(f"{name}: geometry plan is for another sequence length")
    want = steps_sha256(trajectory)
    ranks = entry["per_rank"]
    if [p["rank"] for p in ranks] != list(range(world)):
        raise SealError(f"{name}: one per-rank entry per rank, in rank order")
    for p in ranks:
        if p["steps_sha256"] != want:
            raise SealError(f"{name}: rank {p['rank']} ended on another trajectory")
        failed = sorted(k for k, v in p.get("flags", {}).items() if v is not True)
        if failed:
            raise SealError(f"{name}: rank {p['rank']} failed {failed}")
    chain = entry.get("chain")
    if role == "reference":
        if chain is None:
            raise SealError(f"{name}: a reference fixture carries its full chain")
        try:
            fc.verify(chain)
        except ValueError as exc:
            raise SealError(f"{name}: chain: {exc}") from exc
        if chain["trajectory"] != trajectory:
            raise SealError(f"{name}: the chain's trajectory is not the fixture's")
    if trajectory["decoded"] is None and role == "reference":
        raise SealError(f"{name}: a reference fixture records its decoded bytes")


def environment_mismatches(lhs: Mapping[str, Any], rhs: Mapping[str, Any]) -> list[str]:
    a, b = lhs["run"]["environment"], rhs["run"]["environment"]
    out = [k for k in MATCHED_ENVIRONMENT if a.get(k) != b.get(k)]
    for side, env in (("lhs", a), ("rhs", b)):
        if env.get("extension_in_checkout") is not True:
            out.append(f"{side}.extension_in_checkout")
        if env.get("source_dirty") is not False:
            out.append(f"{side}.source_dirty")
    return out


def compare(envelope: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    """Every difference of ``envelope`` from ``other`` (a reference or a repeat), first drift
    per fixture. ``ok`` only when there is none."""

    verify(envelope)
    verify(other)
    same_topology = all(
        envelope["run"]["topology"][k] == other["run"]["topology"][k]
        for k in (*TOPOLOGY_KEYS, "world_size")
    )
    report: dict[str, Any] = {
        "lhs": {"role": envelope["role"], "topology": envelope["run"]["topology"]},
        "rhs": {"role": other["role"], "topology": other["run"]["topology"]},
        "lhs_seal_sha256": envelope["seal_sha256"],
        "rhs_seal_sha256": other["seal_sha256"],
        "mode": "repeat" if same_topology else "against_reference",
        "environment_mismatches": environment_mismatches(envelope, other),
        "missing_fixtures": sorted(set(envelope["fixtures"]) - set(other["fixtures"])),
        "fixtures": {},
    }
    ok = not report["environment_mismatches"] and not report["missing_fixtures"]
    for name, entry in envelope["fixtures"].items():
        if name not in other["fixtures"]:
            continue
        a, b = entry["trajectory"], other["fixtures"][name]["trajectory"]
        drift = tj.first_drift(a, b)
        row: dict[str, Any] = {
            "first_drift": drift,
            "steps": len(a["step_records"]),
            "final_latent_sha256": a["final_latent_sha256"],
            "decoded_sha256": (a["decoded"] or {}).get("sha256"),
        }
        if same_topology:
            row["identical_artifact"] = a["artifact_sha256"] == b["artifact_sha256"]
        row["ok"] = drift is None and row.get("identical_artifact", True)
        ok &= row["ok"]
        report["fixtures"][name] = row
    report["ok"] = ok
    return report


# --- step tensors --------------------------------------------------------------------------


def check_tensors(trajectory: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> None:
    """Recompute every step digest from the step tensors (keys ``<step>.<kind>``)."""

    r = int(trajectory["inputs"]["layout"]["num_reference_rows"])
    for record in trajectory["step_records"]:
        i = record["index"]
        got = {kind: tensors[tj.tensor_key(i, kind)] for kind in STEP_TENSOR_KINDS}
        if not torch.equal(got["generated_velocity"], got["velocity"][:, r:]):
            raise SealError(f"step {i}: generated velocity is not the velocity's generated rows")
        checks = {
            "velocity_sha256": tj.tensor_digest(got["velocity"]),
            "generated_velocity_sha256": tj.tensor_digest(got["generated_velocity"]),
            "reference_rows_sha256": tj.tensor_digest(got["reference_rows"]) if r else "",
            "latent_sha256": tj.tensor_digest(got["latent"]),
        }
        wrong = [k for k, v in checks.items() if record[k] != v]
        if record["timestep_table"]["indices_sha256"] != tj.tensor_digest(got["timestep_table"]):
            wrong.append("timestep_table")
        if wrong:
            raise SealError(f"step {i}: step tensors do not hash to the record: {wrong}")


def chain_step_tensors(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The step tensors of a ``ChainRun`` (``trajectory.<step>.<kind>`` -> ``<step>.<kind>``)."""

    prefix = "trajectory."
    return {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}


def strip_chain(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """A copy without the full chains (for a short report); not a sealed envelope."""

    out = copy.deepcopy(dict(envelope))
    for entry in out["fixtures"].values():
        entry.pop("chain", None)
    return out
