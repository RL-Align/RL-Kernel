# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #738 ``final_e2e_h3_image_cuda``: pinned runtimes against RL-Kernel, four arms each.

The workload is ``examples/models/minimax_h3_image/e2e-contract.json`` (sealed by
``contract_sha256``). Three pinned runtimes serve MiniMax-H3-Image: Diffusers ``875373ac``,
vLLM-Omni ``6039984e`` and SGLang ``7716b0de``. Each runs the four arms of RFC #738 7.4:

* ``P/P``: the runtime's own preprocessing, transformer and update;
* ``R/P``: the RL-Kernel preprocessing (the sealed :class:`RBundle`), the runtime's
  transformer and update;
* ``P/R``: the runtime's own preprocessing, the RL-Kernel strict transformer and update (the
  runtime adapter of the row: ``h3_image_runtime_adapter_{diffusers,vllm,sglang}``);
* ``R/R``: the R bundle, the strict transformer and update.

**The R bundle.** The stack's chain (``full_chain.run_chain``, strict) runs once per fixture.
What entered its step 0 is handed out through the training provider
(``h3_image_training.ImageTrainingProvider.from_chain``, which checks every tensor against the
chain's sealed digests) and saved with its digests (:func:`bundle_from_provider`). An engine's R
arm replaces the engine's text states and start rows with the bundle's, at the point where its
loop receives them, after its own preprocessing ran. The replacement is refused unless the
engine's text tags, reference grids and target grid are the bundle's.

**Arm records** (schema ``rlkernel.h3_image.e2e_arm.v1``, :func:`arm_record`) are one format
for all runtimes: the inputs' digests, the six step records in ``h3_image_trajectory``'s form
(head, sigma pair, row-timestep table, velocity / generated-velocity / reference-row / latent
digests), the model calls, the heads, the final rows, the decoded bytes, the timing split and
the provenance. The step tensors sit next to them (``trajectory.<i>.velocity`` /
``trajectory.<i>.latent`` and ``output_uint8``), so distances and re-hashing need no runtime.

**Timing** (:class:`BucketTimer`) separates text encoding, VAE encoding, transformer,
communication, scheduler updates, VAE decode and output resize, CUDA-synchronized around each
call. Communication is the collective kernel time inside the transformer calls, from the
profiler (:func:`collective_seconds`), and 0 on one GPU, where no collective runs. Each runtime
fills the buckets from its own callables. Where a bucket has no callable of its own, it is
derived and says so (``notes``).

**Gate** (:func:`gate`), from RFC #738 8 (final experiment gate):

1. matched inputs: ``P/P`` and ``P/R`` of a runtime start from the same digests; every R arm
   starts from the bundle's digests;
2. six transformer evaluations, heads 0..5 in order, on the released schedule;
3. no required metric missing or non-finite; a failed arm stays in the run with its error;
4. per-step provenance, PDD head, sigma / timestep, velocity / latent / reference-row hashes and
   decoded-byte hashes in every arm;
5. strict arms exact: ``R/R`` equal across runtimes and to the stack's chain at every step,
   each ``P/R`` equal to a ``run_loop`` replay from its own start rows, repeats bitwise, edit
   reference rows fixed;
6. the timing split complete in every arm.

The strict arms and replays of one run also declare one attention (:func:`attention_gate`):
``h3_full``, the strict transformer on its own, or ``fa4``, its blocks on ``Grid(1, 1)`` with
FlashAttention 4 (``h3_image_parallel.strict_transformer_for``). The two differ in bytes, so a
run that mixes them compares nothing.

Distances between arms, first drift, decoded PSNR and the times are reported, not gated. One
seed per fixture: the claims are exact replay, not image quality.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.minimax_h3_image import fingerprint as fp
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_image_trajectory as ht

ROW = "final_e2e_h3_image_cuda"
CONTRACT = "examples/models/minimax_h3_image/e2e-contract.json"
SCHEMA = "rlkernel.h3_image.final_e2e.v1"
ARM_SCHEMA = "rlkernel.h3_image.e2e_arm.v1"
BUNDLE_SCHEMA = "rlkernel.h3_image.r_bundle.v1"
RUNTIMES = ("diffusers", "vllm_omni", "sglang")
ARMS = ("P/P", "R/P", "P/R", "R/R")
STRICT_ARMS = ("P/R", "R/R")
R_ARMS = ("R/P", "R/R")
# The gate's topology profiles. ``one-gpu``: every runtime runs its four arms on one GPU (the
# matched comparison); a TP arm (``vllm_omni_tp4``) adds communication time and is gated against
# its ``Grid(1, 1)`` replay. ``vllm-omni-tp4``: for cards that cannot hold vLLM-Omni's engine and
# the strict transformer on one GPU (93.6 GiB H100: about 123 GiB are needed), vLLM-Omni runs all
# four arms only at DiT TP 4 / text-encoder TP 4 and is gated as a full topology arm (every arm,
# matched inputs, strict repeats, strict arms = their ``Grid(1, 1)`` replay); the matched
# comparison is Diffusers and SGLang, and the stack runtime's strict arms are replayed in the
# other torch build (vLLM-Omni's), so R/R is still checked across builds.
PROFILES: dict[str, dict[str, Any]] = {
    "one-gpu": {
        "runtimes": RUNTIMES,
        "full_topology": (),
        "stack_replay": False,
    },
    "vllm-omni-tp4": {
        "runtimes": ("diffusers", "sglang"),
        "full_topology": ("vllm_omni_tp4",),
        "stack_replay": True,
    },
}
DEFAULT_PROFILE = "one-gpu"
# The attentions a run's strict transformer can declare (``h3_image_parallel``): ``h3_full``, the
# strict transformer on its own, and ``fa4``, its blocks on ``Grid(1, 1)`` with FlashAttention 4.
# The default is also what a strict arm or a replay recorded before the ``attention`` field ran.
ATTENTIONS = ("h3_full", "fa4")
DEFAULT_ATTENTION = ATTENTIONS[0]
BUCKETS = (
    "text_encode",
    "vae_encode",
    "transformer",
    "communication",
    "scheduler",
    "vae_decode",
    "output_resize",
)
START_KEYS = ("start_rows", "prompt_embeds", "text_token_tags")
# A kernel whose name holds one of these is a collective (NCCL, the stack's and vLLM's own).
COLLECTIVE_MARKERS = (
    "nccl",
    "allreduce",
    "all_reduce",
    "allgather",
    "all_gather",
    "reducescatter",
    "reduce_scatter",
    "alltoall",
    "all_to_all",
    "cross_device_reduce",
)


class E2EError(ValueError):
    """A run, a bundle or an arm record that cannot be what it claims."""


def _sha(body: Any) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def arm_tag(arm: str) -> str:
    """``P/R`` -> ``P-R`` (file names)."""

    if arm not in ARMS:
        raise E2EError(f"unknown arm {arm!r}")
    return arm.replace("/", "-")


# --- contract --------------------------------------------------------------------------------


def contract_sha256(contract: Mapping[str, Any]) -> str:
    """The seal of a contract: its canonical JSON without the seal itself."""

    return _sha({k: v for k, v in contract.items() if k != "contract_sha256"})


def load_contract(path: Path | str) -> dict[str, Any]:
    contract = json.loads(Path(path).read_text())
    if contract.get("row") != ROW:
        raise E2EError(f"{path} is not the {ROW} contract")
    if contract.get("contract_sha256") != contract_sha256(contract):
        raise E2EError("the contract changed since it was sealed (contract_sha256)")
    return contract


def contract_fixtures(contract: Mapping[str, Any]) -> list[str]:
    return [f["name"] for f in contract["fixtures"]]


# --- timing ----------------------------------------------------------------------------------


class BucketTimer:
    """Wall seconds per bucket, CUDA-synchronized around each timed call.

    ``__call__`` times a call; :meth:`add` books seconds measured elsewhere (a derived bucket
    or the profiler's collective time); :meth:`note` says how a bucket was obtained.
    """

    def __init__(self, cuda: bool | None = None) -> None:
        self.cuda = torch.cuda.is_available() if cuda is None else bool(cuda)
        self.seconds: dict[str, list[float]] = {}
        self.notes: dict[str, str] = {}

    def _sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()

    def __call__(self, bucket: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        self._sync()
        began = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self._sync()
            self.seconds.setdefault(bucket, []).append(time.perf_counter() - began)

    @contextlib.contextmanager
    def span(self, bucket: str) -> Iterator[None]:
        self._sync()
        began = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.seconds.setdefault(bucket, []).append(time.perf_counter() - began)

    def add(self, bucket: str, seconds: float) -> None:
        self.seconds.setdefault(bucket, []).append(float(seconds))

    def note(self, bucket: str, how: str) -> None:
        self.notes[bucket] = how

    def total(self, bucket: str) -> float | None:
        v = self.seconds.get(bucket)
        return None if v is None else sum(v)

    def summary(self) -> dict[str, Any]:
        return {
            name: {"total": round(sum(v), 4), "calls": len(v), "each": [round(x, 4) for x in v]}
            for name, v in sorted(self.seconds.items())
        }


def timing_split(
    timer: BucketTimer,
    *,
    request_total: float | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The seven buckets (``None`` if a bucket was never booked), detail and notes.

    ``transformer_steady`` is the mean of calls 2..6 (the first call carries one-time setup);
    ``transformer_net`` is the transformer minus its collective time.
    """

    detail = timer.summary()
    buckets = {b: (round(detail[b]["total"], 4) if b in detail else None) for b in BUCKETS}
    calls = detail.get("transformer", {}).get("each", [])
    steady = calls[1:]
    out: dict[str, Any] = {
        "buckets": buckets,
        "transformer_calls": len(calls),
        "transformer_steady": round(sum(steady) / len(steady), 4) if steady else None,
        "transformer_net": (
            round(buckets["transformer"] - (buckets["communication"] or 0.0), 4)
            if buckets["transformer"] is not None
            else None
        ),
        "request_total": None if request_total is None else round(float(request_total), 4),
        "detail": detail,
        "notes": dict(sorted(timer.notes.items())),
    }
    if extra:
        out["extra"] = dict(extra)
    return out


def missing_buckets(timing: Mapping[str, Any]) -> list[str]:
    buckets = timing.get("buckets", {})
    return [b for b in BUCKETS if not isinstance(buckets.get(b), (int, float))]


def collective_seconds(profiler: Any) -> tuple[float, dict[str, float]]:
    """Device seconds of collective kernels in a finished ``torch.profiler.profile``.

    Returns the total and the per-kernel-name seconds (the names are the evidence that the
    kernels counted are collectives).
    """

    found: dict[str, float] = {}
    for event in profiler.key_averages():
        name = str(event.key)
        if not any(m in name.lower() for m in COLLECTIVE_MARKERS):
            continue
        us = getattr(event, "self_device_time_total", None)
        if us is None:
            us = getattr(event, "self_cuda_time_total", 0.0)
        if us:
            found[name[:160]] = found.get(name[:160], 0.0) + float(us) / 1e6
    return sum(found.values()), dict(sorted(found.items()))


@contextlib.contextmanager
def patched(obj: Any, name: str, wrapper: Callable[[Any], Any]) -> Iterator[None]:
    """Set ``obj.name = wrapper(current)`` and restore exactly what was there (instance
    attribute or none) on exit."""

    absent = object()
    holder = obj.__dict__ if hasattr(obj, "__dict__") else {}
    previous = holder.get(name, absent)
    current = getattr(obj, name)
    setattr(obj, name, wrapper(current))
    try:
        yield
    finally:
        if previous is absent:
            try:
                delattr(obj, name)
            except AttributeError:
                setattr(obj, name, current)
        else:
            setattr(obj, name, previous)


def timed(timer: BucketTimer, bucket: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """``patched(obj, name, timed(timer, bucket))``: time every call of ``obj.name``."""

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            return timer(bucket, fn, *args, **kwargs)

        return call

    return wrap


class TimedCallable:
    """A callable object timed into ``bucket``; attribute access goes to the wrapped one."""

    def __init__(self, inner: Any, timer: Callable[[], BucketTimer | None], bucket: str):
        self.__dict__["_inner"] = inner
        self.__dict__["_timer"] = timer
        self.__dict__["_bucket"] = bucket

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        timer = self._timer()
        if timer is None:
            return self._inner(*args, **kwargs)
        return timer(self._bucket, self._inner, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_inner"], name)


# --- the R bundle ----------------------------------------------------------------------------


@dataclass
class RBundle:
    """What entered step 0 of the stack's chain on one fixture, with its digests."""

    tensors: dict[str, torch.Tensor]  # START_KEYS
    meta: dict[str, Any]

    @property
    def fixture(self) -> str:
        return str(self.meta["fixture"])

    @property
    def num_reference_rows(self) -> int:
        return int(self.meta["num_reference_rows"])

    @property
    def start_rows(self) -> torch.Tensor:
        return self.tensors["start_rows"]

    @property
    def prompt_embeds(self) -> torch.Tensor:
        return self.tensors["prompt_embeds"]

    @property
    def text_token_tags(self) -> torch.Tensor:
        return self.tensors["text_token_tags"]

    def digests(self) -> dict[str, str]:
        return dict(self.meta["digests"])

    def check(self) -> None:
        """Every tensor against its digest, and the seal."""

        got = {k: tj.tensor_digest(self.tensors[k]) for k in START_KEYS}
        if got != self.meta["digests"]:
            bad = [k for k in START_KEYS if got[k] != self.meta["digests"].get(k)]
            raise E2EError(f"bundle {self.fixture}: tensors {bad} are not the sealed ones")
        body = {k: v for k, v in self.meta.items() if k != "bundle_sha256"}
        if _sha(body) != self.meta.get("bundle_sha256"):
            raise E2EError(f"bundle {self.fixture}: the seal does not match")


def chain_identity(run: Any) -> dict[str, str]:
    """What a bundle records of the ``full_chain.run_chain`` run it was cut from."""

    traj = run.artifact["trajectory"]
    return {
        "task": run.artifact["task"],
        "artifact_sha256": run.artifact["artifact_sha256"],
        "inputs_sha256": traj["inputs_sha256"],
        "final_latent_sha256": traj["final_latent_sha256"],
    }


def bundle_from_provider(
    provider: Any, text_token_tags: torch.Tensor, *, fixture: str, chain: Mapping[str, str]
) -> RBundle:
    """The step-0 inputs of an ``ImageTrainingProvider`` rollout as an R bundle.

    ``chain`` is :func:`chain_identity` of the rollout (its task, seal and final latent).
    """

    step = provider[0]
    inputs = step.inputs
    if inputs.step != 0 or int(inputs.image_rows.shape[0]) != 1:
        raise E2EError("the bundle is the step-0 inputs of one request")
    layout = inputs.layout
    tensors = {
        "start_rows": inputs.image_rows[0].detach().float().cpu().contiguous(),
        "prompt_embeds": inputs.prompt_embeds[0].detach().cpu().contiguous(),
        "text_token_tags": text_token_tags.detach().cpu().long().reshape(-1).contiguous(),
    }
    meta: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "fixture": fixture,
        "task": chain["task"],
        "num_reference_rows": int(layout.num_reference_rows),
        "reference_grids": [list(g) for g in layout.reference_grids],
        "target_grid": list(layout.target_grid),
        "layout_sha256": provider.layout_sha256,
        "digests": {k: tj.tensor_digest(v) for k, v in tensors.items()},
        "conditioned_reference_rows_sha256": provider.conditioning_sha256,
        "provider_sha256": provider.artifact()["sha256"],
        "chain_artifact_sha256": chain["artifact_sha256"],
        "chain_inputs_sha256": chain["inputs_sha256"],
        "chain_final_latent_sha256": chain["final_latent_sha256"],
    }
    meta["bundle_sha256"] = _sha(meta)
    bundle = RBundle(tensors, meta)
    bundle.check()
    return bundle


def save_bundle(bundle: RBundle, directory: Path) -> None:
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    save_file(bundle.tensors, str(directory / f"{bundle.fixture}.safetensors"))
    path = directory / f"{bundle.fixture}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(bundle.meta, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)  # the JSON appears last: a reader that sees it sees the tensors


def load_bundle(directory: Path, fixture: str) -> RBundle:
    from safetensors.torch import load_file

    meta = json.loads((directory / f"{fixture}.json").read_text())
    if meta.get("schema") != BUNDLE_SCHEMA or meta.get("fixture") != fixture:
        raise E2EError(f"{fixture}.json is not an R bundle of {fixture}")
    tensors = load_file(str(directory / f"{fixture}.safetensors"))
    bundle = RBundle({k: tensors[k] for k in START_KEYS}, meta)
    bundle.check()
    return bundle


def wait_for_bundle(directory: Path, fixture: str, timeout: float = 7200.0) -> RBundle:
    """Poll for a bundle the stack's process is still writing (engines start in parallel)."""

    deadline = time.monotonic() + timeout
    while not (directory / f"{fixture}.json").exists():
        if time.monotonic() > deadline:
            raise E2EError(f"no R bundle for {fixture} after {timeout:.0f} s")
        time.sleep(10)
    return load_bundle(directory, fixture)


def exact_cast(tensor: torch.Tensor, like: torch.Tensor, what: str) -> torch.Tensor:
    """``tensor`` in ``like``'s dtype and device, refused unless the cast loses nothing."""

    if tuple(tensor.shape) != tuple(like.shape):
        raise E2EError(f"{what}: bundle {list(tensor.shape)} vs engine {list(like.shape)}")
    out = tensor.to(dtype=like.dtype)
    if not torch.equal(out.to(tensor.dtype), tensor):
        raise E2EError(f"{what}: the bundle's {tensor.dtype} does not cast to {like.dtype} exactly")
    return out.to(like.device)


def check_injection(
    bundle: RBundle,
    *,
    text_tags: torch.Tensor,
    reference_grids: Sequence[Sequence[int]],
    target_grid: Sequence[int],
) -> None:
    """The engine request must be the bundle's request: same text tags and geometry."""

    problems = []
    if not torch.equal(text_tags.detach().cpu().long().reshape(-1), bundle.text_token_tags):
        problems.append("text token tags")
    if [list(map(int, g)) for g in reference_grids] != bundle.meta["reference_grids"]:
        problems.append(f"reference grids {list(reference_grids)}")
    if list(map(int, target_grid)) != bundle.meta["target_grid"]:
        problems.append(f"target grid {list(target_grid)}")
    if problems:
        raise E2EError(f"the engine request is not the bundle's ({bundle.fixture}): {problems}")


def injection_record(
    bundle: RBundle, engine: Mapping[str, torch.Tensor], injected: Mapping[str, torch.Tensor]
) -> dict[str, Any]:
    """Digests of what the engine computed and of what was handed to its loop instead."""

    return {
        "bundle_sha256": bundle.meta["bundle_sha256"],
        "engine": {k: tj.tensor_digest(v.detach().cpu()) for k, v in engine.items()},
        "injected": {k: tj.tensor_digest(v.detach().cpu()) for k, v in injected.items()},
        "engine_equal": {
            k: bool(torch.equal(engine[k].detach().cpu(), injected[k].detach().cpu()))
            for k in engine
            if k in injected and engine[k].shape == injected[k].shape
        },
    }


# --- the pinned scheduler as a sampler -------------------------------------------------------


class PinnedSchedulerOp:
    """``image_velocity_step``'s op signature on the pinned ``MiniMaxH3Scheduler.step``.

    Set up as ``MiniMaxH3ImageSetTimestepsStep`` does: ``t = 1 - sigma`` from the released
    ``sample_sigmas``, then ``sigmas = 1 - t`` (FP32 round trip) and ``set_timesteps(sigmas)``.
    Each call is the denoise loop's ``scheduler.step(v, t_i, rows)`` with ``t_i`` its timestep.
    """

    def __init__(self, scheduler: Any, sample_sigmas: Sequence[float], device: Any) -> None:
        timesteps = torch.tensor([1.0 - s for s in sample_sigmas[:-1]], dtype=torch.float32)
        sigmas = torch.cat([1.0 - timesteps, torch.zeros(1)])
        scheduler.set_timesteps(sigmas=sigmas, device=device)
        self.scheduler = scheduler
        self.calls = 0
        self.backend_id = (
            f"diffusers:{type(scheduler).__name__}"
            f"(euler_update_form={getattr(scheduler.config, 'euler_update_form', '?')})"
        )

    def __call__(
        self, rows: torch.Tensor, v: torch.Tensor, sigma: torch.Tensor, sigma_next: torch.Tensor
    ) -> torch.Tensor:
        t = self.scheduler.timesteps[self.calls]
        self.calls += 1
        return self.scheduler.step(v, t, rows, return_dict=False)[0]


def pinned_sampler(scheduler: Any, sample_sigmas: Sequence[float], device: Any):
    """An ``ImageVelocitySampler`` whose update is the pinned scheduler's step.

    The sampler keeps the stack's grid for its step / head readback; :func:`pinned_grid_equal`
    says whether the scheduler's grid is the same bits.
    """

    op = PinnedSchedulerOp(scheduler, sample_sigmas, device)
    return vs.ImageVelocitySampler(op=op, device=device)


def pinned_grid_equal(sampler: vs.ImageVelocitySampler) -> bool:
    ours = sampler.schedule.sigmas.detach().cpu().float()
    op: Any = sampler.op
    theirs = op.scheduler.sigmas.detach().cpu().float()
    return bool(ours.shape == theirs.shape and vs._same_bits(ours, theirs))


# --- arm records -----------------------------------------------------------------------------


def start_digests(
    start_rows: torch.Tensor,
    prompt_embeds: torch.Tensor,
    text_token_tags: torch.Tensor,
    *,
    embeds_dtype: torch.dtype | None = None,
) -> dict[str, str]:
    """Digests in the bundle's form: ``(N, 96)`` FP32 rows, ``(T, 5120)`` states, ``(T,)`` tags.

    ``embeds_dtype`` (the bundle's) digests the states in that dtype when the engine holds them
    in another one and the cast is exact; a lossy cast keeps the engine's dtype (the digest then
    differs, as it should).
    """

    rows = start_rows.detach().cpu()
    embeds = prompt_embeds.detach().cpu()
    rows = rows[0] if rows.ndim == 3 else rows
    embeds = embeds[0] if embeds.ndim == 3 else embeds
    if embeds_dtype is not None and embeds.dtype != embeds_dtype:
        cast = embeds.to(embeds_dtype)
        if torch.equal(cast.to(embeds.dtype), embeds):
            embeds = cast
    return {
        "start_rows": tj.tensor_digest(rows.float().contiguous()),
        "prompt_embeds": tj.tensor_digest(embeds.contiguous()),
        "text_token_tags": tj.tensor_digest(text_token_tags.detach().cpu().long().reshape(-1)),
    }


def step_tensors_from_rows(
    velocities: Sequence[torch.Tensor], rows_after: Sequence[torch.Tensor], r: int
) -> dict[str, torch.Tensor]:
    """Per-step tensors in ``ChainRun.tensors``' keys from an engine's kept steps.

    ``velocities[i]`` is the velocity of every image row at step ``i``, ``rows_after[i]`` the
    image rows after update ``i``, both ``(N, 96)`` or ``(1, N, 96)``.
    """

    out: dict[str, torch.Tensor] = {}
    for i, (v, rows) in enumerate(zip(velocities, rows_after)):
        v = (v[None] if v.ndim == 2 else v).detach().float().cpu().contiguous()
        rows = (rows[None] if rows.ndim == 2 else rows).detach().float().cpu()
        out[f"trajectory.{i}.velocity"] = v
        out[f"trajectory.{i}.latent"] = rows[:, r:].contiguous()
        out[f"trajectory.{i}.reference_rows"] = rows[:, :r].contiguous()
    return out


def chain_step_tensors(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    keep = ("velocity", "latent", "reference_rows")
    return {
        k: v.detach().cpu().contiguous()
        for k, v in tensors.items()
        if k.startswith("trajectory.") and k.split(".")[-1] in keep
    }


def rehash_records(
    records: Sequence[Mapping[str, Any]], tensors: Mapping[str, torch.Tensor]
) -> list[str]:
    """Fields whose step tensors do not hash to the record (``[]``: all agree)."""

    bad = []
    for rec in records:
        i = int(rec["index"])
        v = tensors.get(f"trajectory.{i}.velocity")
        lat = tensors.get(f"trajectory.{i}.latent")
        if v is None or lat is None:
            bad.append(f"step {i}: tensors missing")
            continue
        if tj.tensor_digest(v) != rec["velocity_sha256"]:
            bad.append(f"step {i}: velocity")
        if tj.tensor_digest(lat) != rec["latent_sha256"]:
            bad.append(f"step {i}: latent")
    return bad


def arm_record(
    *,
    runtime: str,
    arm: str,
    fixture: str,
    repeat: int,
    inputs: Mapping[str, Any],
    step_records: Sequence[Mapping[str, Any]],
    calls: Sequence[int],
    heads: Sequence[Mapping[str, Any]] | None,
    final_rows_sha256: str | None,
    decoded: Mapping[str, Any] | None,
    timing: Mapping[str, Any],
    provenance: Mapping[str, Any],
    readback: Mapping[str, Any] | None = None,
    error: str | None = None,
    attention: str | None = None,
    attention_readback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One arm of one fixture in one runtime, in the common form.

    A strict arm names the ``attention`` its transformer ran and, for ``fa4``, the FA4 build
    (``h3_image_parallel.attention_record``); an observe arm has neither field.
    """

    if runtime not in RUNTIMES:
        raise E2EError(f"unknown runtime {runtime!r}")
    arm_tag(arm)
    records = [
        {"index": int(s["index"]), **{k: s[k] for k in ht.RECORD_KEYS}} for s in step_records
    ]
    declared: dict[str, Any] = {}
    if attention is not None:
        declared["attention"] = attention
    if attention_readback is not None:
        declared["attention_readback"] = dict(attention_readback)
    return {
        "schema": ARM_SCHEMA,
        "runtime": runtime,
        "arm": arm,
        "fixture": fixture,
        "repeat": int(repeat),
        "inputs": dict(inputs),
        "step_records": records,
        "calls": [int(c) for c in calls],
        "heads": [dict(h) for h in heads] if heads is not None else None,
        "final_rows_sha256": final_rows_sha256,
        "decoded": dict(decoded) if decoded is not None else None,
        "timing": dict(timing),
        "provenance": dict(provenance),
        "readback": dict(readback) if readback is not None else {},
        "error": error,
        **declared,
    }


def failed_arm(
    *, runtime: str, arm: str, fixture: str, repeat: int, error: str, timing: Any = None
) -> dict[str, Any]:
    """The record of an arm that raised: kept in the run with its error (gate 3)."""

    return arm_record(
        runtime=runtime,
        arm=arm,
        fixture=fixture,
        repeat=repeat,
        inputs={},
        step_records=[],
        calls=[],
        heads=None,
        final_rows_sha256=None,
        decoded=None,
        timing=timing or {"buckets": {b: None for b in BUCKETS}},
        provenance={},
        error=error,
    )


def head_entry(head: Mapping[str, Any]) -> dict[str, Any]:
    """``{head, weight_sha256, bias_sha256}`` from a ``HeadSelection.artifact()`` (or a dict)."""

    return {
        "head": int(head["head"]),
        "weight_sha256": head.get("weight_sha256"),
        "bias_sha256": head.get("bias_sha256"),
    }


def heads_released(heads: Sequence[Mapping[str, Any]] | None) -> bool:
    if not heads or len(heads) != fp.NUM_PDD_HEADS:
        return False
    released = ph.released_digests()
    return all(
        h["head"] == i and (h["weight_sha256"], h["bias_sha256"]) == released[i]
        for i, h in enumerate(heads)
    )


def decoded_entry(image_uint8: torch.Tensor, source: str) -> dict[str, Any]:
    """Digest of a decoded ``(1, 3, H, W)`` uint8 image as the chain records it."""

    image = image_uint8.detach().cpu()
    if image.ndim == 3:
        image = image[None]
    if image.dtype != torch.uint8 or image.ndim != 4 or image.shape[1] != 3:
        raise E2EError(
            f"decoded output must be uint8 (1, 3, H, W), got {image.dtype} {image.shape}"
        )
    return {
        "sha256": tj.tensor_digest(image.contiguous()),
        "size": [int(image.shape[-2]), int(image.shape[-1])],
        "source": source,
    }


def pil_uint8(image: Any) -> torch.Tensor:
    import numpy as np

    array = np.array(image.convert("RGB"))
    return torch.from_numpy(array).permute(2, 0, 1)[None].contiguous()


# --- checks and gate -------------------------------------------------------------------------


def non_finite(obj: Any, path: str = "") -> list[str]:
    """Paths of NaN / inf floats anywhere in ``obj``."""

    if isinstance(obj, float):
        return [] if math.isfinite(obj) else [path or "."]
    if isinstance(obj, Mapping):
        return [p for k, v in obj.items() for p in non_finite(v, f"{path}.{k}")]
    if isinstance(obj, (list, tuple)):
        return [p for i, v in enumerate(obj) for p in non_finite(v, f"{path}[{i}]")]
    return []


def released_schedule_records() -> list[dict[str, Any]]:
    """Head and sigma pair of each released step (the timestep table depends on the layout)."""

    sched = tj.released_schedule()
    return [
        {
            "pdd_head": i,
            "sigma": sched["step_sigmas"][i],
            "sigma_next": sched["step_sigmas"][i + 1],
        }
        for i in range(fp.NUM_PDD_HEADS)
    ]


def check_arm(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Gates 2, 3, 4 and 6 of one arm (and its fixed reference rows)."""

    steps = rec["step_records"]
    six = list(range(fp.NUM_PDD_HEADS))
    sched = [{k: s[k] for k in ("pdd_head", "sigma", "sigma_next")} for s in steps]
    inputs = rec["inputs"]
    r = int(inputs.get("num_reference_rows", 0) or 0)
    conditioned = inputs.get("conditioned_reference_rows_sha256", "")
    provenance_fields = all(
        all(s.get(k) not in (None, "") for k in ht.RECORD_KEYS if k != "reference_rows_sha256")
        for s in steps
    )
    checks: dict[str, Any] = {
        "no_error": rec.get("error") is None,
        "six_calls": rec["calls"] == six,
        "six_records": [int(s["index"]) for s in steps] == six,
        "released_schedule": sched == released_schedule_records(),
        "heads_released": heads_released(rec.get("heads")),
        "per_step_provenance": bool(steps) and provenance_fields,
        "final_rows": bool(rec.get("final_rows_sha256")),
        "decoded": bool((rec.get("decoded") or {}).get("sha256")),
        "inputs_digests": all(inputs.get(k) for k in START_KEYS),
        "timing_complete": not missing_buckets(rec.get("timing", {})),
        "finite": not non_finite(rec),
        "runtime_provenance": bool(rec.get("provenance")),
    }
    if r:
        checks["reference_rows_fixed"] = bool(steps) and all(
            s["reference_rows_sha256"] == conditioned for s in steps
        )
    checks["ok"] = all(v for k, v in checks.items())
    return checks


def records_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    drift = ht.first_record_drift(a["step_records"], b["step_records"])
    final = a.get("final_rows_sha256") == b.get("final_rows_sha256")
    return {"first_drift": drift, "final_rows_equal": bool(final), "equal": drift is None and final}


def _key(rec: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (rec["runtime"], rec["fixture"], rec["arm"], int(rec["repeat"]))


def _repeat_pair(first: Mapping[str, Any], again: Mapping[str, Any] | None) -> dict[str, Any]:
    if again is None:
        return {"equal": False, "missing": True}
    res = records_equal(first, again)
    res["decoded_equal"] = (first.get("decoded") or {}).get("sha256") == (
        again.get("decoded") or {}
    ).get("sha256")
    res["equal"] = res["equal"] and res["decoded_equal"]
    return res


def _replay(replays: Mapping[str, Mapping[str, Any]], key: str) -> dict[str, Any]:
    rep = replays.get(key)
    return dict(rep) if rep is not None else {"equal": False, "missing": True}


def record_attention(rec: Mapping[str, Any]) -> str | None:
    """The attention a strict arm or a replay declares.

    A record without the field predates it and ran :data:`DEFAULT_ATTENTION`; a field that names
    no attention of :data:`ATTENTIONS` (empty, ``None``, an unknown name) is ``None``, which
    :func:`attention_gate` reports as undeclared.
    """

    value = rec.get("attention", DEFAULT_ATTENTION)
    return value if value in ATTENTIONS else None


def attention_gate(
    arms: Sequence[Mapping[str, Any]], replays: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """One attention for every strict transformer of a run.

    ``arms`` are the arms of every directory (matched and topology); the strict ones that ran
    and every replay that ran are counted, under :func:`record_attention`. ``records`` lists
    them by attention; ``ok`` is false when they name more than one, or when one names none
    (``undeclared``).
    """

    declared: dict[str, str | None] = {}
    for a in arms:
        if a["arm"] in STRICT_ARMS and a.get("error") is None:
            where = a.get("topology_arm") or a["runtime"]
            key = f"{where}/{a['fixture']}/{a['arm']}/r{int(a['repeat'])}"
            declared[key] = record_attention(a)
    for key, rep in replays.items():
        if not rep.get("error"):
            declared[f"replay {key}"] = record_attention(rep)
    records: dict[str, list[str]] = {}
    for key, value in declared.items():
        if value is not None:
            records.setdefault(value, []).append(key)
    undeclared = sorted(k for k, v in declared.items() if v is None)
    ok = len(records) <= 1 and not undeclared
    return {
        "ok": ok,
        "attention": next(iter(records)) if ok and records else None,
        "records": {k: sorted(v) for k, v in sorted(records.items())},
        "undeclared": undeclared,
    }


def gate(
    arms: Sequence[Mapping[str, Any]],
    bundles: Mapping[str, Mapping[str, Any]],
    *,
    fixtures: Sequence[str],
    replays: Mapping[str, Mapping[str, Any]] | None = None,
    runtimes: Sequence[str] | None = None,
    stack_runtime: str = "diffusers",
    topology_arms: Sequence[Mapping[str, Any]] = (),
    builds: Mapping[str, str] | None = None,
    profile: str = DEFAULT_PROFILE,
) -> dict[str, Any]:
    """The final experiment gate over every arm of the matched topology.

    ``bundles`` maps a fixture to its bundle's ``meta``. ``replays`` maps
    ``"<runtime dir>/<fixture>/<arm>"`` to the second-process ``run_loop`` replay of that strict
    arm from its own start rows, run in the runtime's own torch build (``{"equal": bool, ...}``).
    ``builds`` maps a runtime (and a topology arm's directory) to its torch build.

    * Matched inputs: ``P/P`` and ``P/R`` share the runtime's start; every ``R`` arm's start is
      the bundle's.
    * Strict arms exact: each engine's ``P/R`` equals its replay. ``R/R`` equals the stack
      runtime's ``R/R`` bit for bit in every runtime, whatever its torch build, and its replay in
      its own build when one was run.
      Every strict arm's repeat is bitwise.
    * ``topology_arms`` (the communication arm): :func:`check_arm`, and every strict arm equals
      its ``Grid(1, 1)`` replay.
    * One attention: every strict arm and replay declares the same one (``report["attention"]``,
      :func:`attention_gate`); a record from before the field is ``h3_full``.

    Repeats of the observe arms (``P/P``, ``R/P``) are reported, not gated.

    ``profile`` (:data:`PROFILES`) names the matched runtimes, the topology directories gated as
    full runtimes, and whether the stack runtime's strict arms must also equal their replay in
    another torch build. ``one-gpu`` (the default) adds nothing to the report.
    """

    if profile not in PROFILES:
        raise E2EError(f"unknown gate profile {profile!r}; one of {sorted(PROFILES)}")
    prof = PROFILES[profile]
    if runtimes is None:
        runtimes = prof["runtimes"]
    by = {_key(a): a for a in arms}
    replays = replays or {}
    builds = builds or {}
    report: dict[str, Any] = {"arms": {}, "fixtures": {}, "builds": dict(builds)}
    ok = True
    for a in arms:
        checks = check_arm(a)
        report["arms"]["/".join(map(str, _key(a)))] = checks
        ok &= checks["ok"]
    for name in fixtures:
        meta = bundles.get(name)
        f: dict[str, Any] = {}
        present = {(rt, arm): by.get((rt, name, arm, 0)) for rt in runtimes for arm in ARMS}
        f["missing_arms"] = [f"{rt} {arm}" for (rt, arm), rec in present.items() if rec is None]
        # 1. matched inputs
        matched: dict[str, Any] = {}
        for rt in runtimes:
            pp, pr = present[(rt, "P/P")], present[(rt, "P/R")]
            if pp is not None and pr is not None:
                matched[f"{rt} P/P = P/R"] = all(
                    pp["inputs"].get(k) == pr["inputs"].get(k) and pp["inputs"].get(k)
                    for k in START_KEYS
                )
            for arm in R_ARMS:
                rec = present[(rt, arm)]
                if rec is not None and meta is not None:
                    matched[f"{rt} {arm} = bundle"] = all(
                        rec["inputs"].get(k) == meta["digests"][k] for k in START_KEYS
                    )
        f["matched_inputs"] = matched
        # 5a. R/R across runtimes (every torch build) and to the stack's chain
        stack = present.get((stack_runtime, "R/R"))
        cross: dict[str, Any] = {}
        for rt in runtimes:
            rec = present[(rt, "R/R")]
            if rec is None or stack is None or rt == stack_runtime:
                continue
            cross[f"{rt} R/R = {stack_runtime} R/R"] = {
                **records_equal(rec, stack),
                "builds": [builds.get(rt), builds.get(stack_runtime)],
            }
            key = f"{rt}/{name}/R/R"
            if key in replays:  # the stack's loop in the runtime's own build, when replayed
                cross[f"{rt} R/R = stack loop in {builds.get(rt)}"] = _replay(replays, key)
        if prof["stack_replay"]:
            # the stack runtime's strict arms, replayed in the other torch build
            for arm in STRICT_ARMS:
                rep = _replay(replays, f"{stack_runtime}/{name}/{arm}")
                own = builds.get(stack_runtime)
                rep["builds"] = [rep.get("torch"), own]
                rep["other_build"] = rep.get("torch") not in (None, own)
                rep["equal"] = bool(rep["equal"]) and rep["other_build"]
                cross[f"{stack_runtime} {arm} = stack loop in the other torch build"] = rep
        if stack is not None and meta is not None:
            cross["stack R/R final = bundle chain"] = {
                "equal": stack["final_rows_sha256"] is not None
                and stack["step_records"][-1]["latent_sha256"] == meta["chain_final_latent_sha256"]
            }
        f["rr_across_runtimes"] = cross
        # 5b. P/R against its own replay (the stack runtime: against its R/R, same inputs)
        pr_replay: dict[str, Any] = {}
        for rt in runtimes:
            rec = present[(rt, "P/R")]
            if rec is None:
                continue
            if rt == stack_runtime and stack is not None:
                pr_replay[rt] = records_equal(rec, stack)
            else:
                pr_replay[rt] = _replay(replays, f"{rt}/{name}/P/R")
        f["pr_replay"] = pr_replay
        # 5c. repeats: the strict arms gated, the observe arms reported
        repeats: dict[str, Any] = {}
        observe_repeats: dict[str, Any] = {}
        for rt in runtimes:
            for arm in ARMS:
                first = present[(rt, arm)]
                if first is None:
                    continue
                res = _repeat_pair(first, by.get((rt, name, arm, 1)))
                (repeats if arm in STRICT_ARMS else observe_repeats)[f"{rt} {arm}"] = res
        f["strict_repeats"] = repeats
        f["observe_repeats"] = observe_repeats
        f_ok = (
            not f["missing_arms"]
            and all(matched.values())
            and all(v["equal"] for v in cross.values())
            and all(v["equal"] for v in pr_replay.values())
            and all(v["equal"] for v in repeats.values())
        )
        f["ok"] = bool(f_ok)
        ok &= f_ok
        report["fixtures"][name] = f
    report["topology_arms"] = {}
    report["topology_replays"] = {}
    if prof["full_topology"]:
        report["profile"] = profile
        report["topology_fixtures"] = {}
        tby = {(a.get("topology_arm"), *_key(a)[1:]): a for a in topology_arms}
        for sub in prof["full_topology"]:
            for name in fixtures:
                t = _full_topology_fixture(tby, sub, name, bundles.get(name))
                report["topology_fixtures"][f"{sub}/{name}"] = t
                ok &= t["ok"]
    for a in topology_arms:
        checks = check_arm(a)
        report["topology_arms"]["/".join(map(str, (a.get("topology_arm"), *_key(a))))] = checks
        ok &= checks["ok"]
        if a["arm"] in STRICT_ARMS and int(a["repeat"]) == 0:
            key = f"{a.get('topology_arm')}/{a['fixture']}/{a['arm']}"
            rep = _replay(replays, key)
            report["topology_replays"][key] = rep
            ok &= bool(rep["equal"])
    report["attention"] = attention_gate([*arms, *topology_arms], replays)
    ok &= report["attention"]["ok"]
    report["ok"] = bool(ok)
    return report


def _full_topology_fixture(
    tby: Mapping[tuple[Any, ...], Mapping[str, Any]],
    sub: str,
    name: str,
    meta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """A topology directory gated as a full runtime on one fixture: every arm present, matched
    inputs, strict repeats bitwise (observe repeats reported). Each strict arm's ``Grid(1, 1)``
    replay is gated with the other topology arms."""

    present = {arm: tby.get((sub, name, arm, 0)) for arm in ARMS}
    t: dict[str, Any] = {"missing_arms": [arm for arm, rec in present.items() if rec is None]}
    matched: dict[str, Any] = {}
    pp, pr = present["P/P"], present["P/R"]
    if pp is not None and pr is not None:
        matched[f"{sub} P/P = P/R"] = all(
            pp["inputs"].get(k) == pr["inputs"].get(k) and pp["inputs"].get(k) for k in START_KEYS
        )
    for arm in R_ARMS:
        rec = present[arm]
        if rec is not None and meta is not None:
            matched[f"{sub} {arm} = bundle"] = all(
                rec["inputs"].get(k) == meta["digests"][k] for k in START_KEYS
            )
    t["matched_inputs"] = matched
    repeats: dict[str, Any] = {}
    observe: dict[str, Any] = {}
    for arm in ARMS:
        first = present[arm]
        if first is None:
            continue
        res = _repeat_pair(first, tby.get((sub, name, arm, 1)))
        (repeats if arm in STRICT_ARMS else observe)[f"{sub} {arm}"] = res
    t["strict_repeats"] = repeats
    t["observe_repeats"] = observe
    t["ok"] = bool(
        not t["missing_arms"]
        and meta is not None
        and all(matched.values())
        and all(v["equal"] for v in repeats.values())
    )
    return t


# --- distances (reported) --------------------------------------------------------------------


def distances(
    lhs: Mapping[str, torch.Tensor],
    rhs: Mapping[str, torch.Tensor],
    r: int,
) -> dict[str, Any]:
    """Per-step velocity / latent distance of ``lhs`` to ``rhs`` and the decoded-image gap."""

    out: dict[str, Any] = {"per_step": ht.trajectory_distance(lhs, rhs, r)}
    a, b = lhs.get("output_uint8"), rhs.get("output_uint8")
    if a is not None and b is not None and a.shape == b.shape:
        mse = float((a.double() - b.double()).pow(2).mean())
        out["output_mse"] = mse
        out["output_psnr_db"] = 10 * math.log10(255.0**2 / mse) if mse else "bitwise"
    return out


# --- run seal --------------------------------------------------------------------------------


def seal(run: Mapping[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in run.items() if k != "seal_sha256"}
    if body.get("schema") != SCHEMA:
        raise E2EError(f"a run is schema {SCHEMA}")
    return {**body, "seal_sha256": _sha(body)}


def verify_seal(run: Mapping[str, Any]) -> None:
    body = {k: v for k, v in run.items() if k != "seal_sha256"}
    if run.get("seal_sha256") != _sha(body):
        raise E2EError("the run's seal does not match its contents")


__all__ = [
    "ARMS",
    "ARM_SCHEMA",
    "ATTENTIONS",
    "BUCKETS",
    "BUNDLE_SCHEMA",
    "CONTRACT",
    "DEFAULT_ATTENTION",
    "DEFAULT_PROFILE",
    "E2EError",
    "PROFILES",
    "R_ARMS",
    "RBundle",
    "ROW",
    "RUNTIMES",
    "SCHEMA",
    "START_KEYS",
    "STRICT_ARMS",
    "BucketTimer",
    "PinnedSchedulerOp",
    "TimedCallable",
    "arm_record",
    "arm_tag",
    "attention_gate",
    "bundle_from_provider",
    "chain_identity",
    "chain_step_tensors",
    "check_arm",
    "check_injection",
    "collective_seconds",
    "contract_sha256",
    "decoded_entry",
    "distances",
    "exact_cast",
    "failed_arm",
    "gate",
    "head_entry",
    "heads_released",
    "injection_record",
    "load_bundle",
    "load_contract",
    "missing_buckets",
    "non_finite",
    "patched",
    "pinned_grid_equal",
    "pinned_sampler",
    "record_attention",
    "rehash_records",
    "released_schedule_records",
    "save_bundle",
    "seal",
    "start_digests",
    "step_tensors_from_rows",
    "timed",
    "timing_split",
    "verify_seal",
    "wait_for_bundle",
]
