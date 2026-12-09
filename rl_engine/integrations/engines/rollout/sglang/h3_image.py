# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #738 ``h3_image_runtime_adapter_sglang``: the strict H3-Image path inside SGLang.

SGLang serves MiniMax-H3-Image from ``main`` (``sglang.multimodal_gen``, validated at commit
``7716b0de``; no release has it yet). Its image stage (``MiniMaxH3DenoisingStage._run_image_loop``)
packs one branch with ``_image_branch_inputs`` (the ref2va block layout, text first, then the
references, then the target, padded to a multiple of 16 plus 16 rows) and runs
``minimax_h3_image_denoise_loop``: six positive-branch DiT calls, the PDD head of each call taken
from the loop step, and the FP32 Euler update ``x + (sigma_k - sigma_{k+1}) * v`` of the target
rows, with the reference rows pinned to their noised anchors.

:func:`install_h3_image_sglang` binds two module attributes of that stage and nothing else; the
request path, the text encoder, the VAE, the canvas, the request generator, the anchors, the
sigma grid and the loop itself stay SGLang's:

* ``denoising._image_branch_inputs`` is wrapped (not replaced): it records the request geometry
  (text rows, reference latent grids, target latent grid) the branch was packed for;
* ``denoise_loop.minimax_h3_image_denoise_loop`` is wrapped. In ``strict`` mode the wrapper hands
  the loop the stack's transformer as ``model_forward`` (``StrictImageTransformer``, the
  ``ws1_one_h3_image_step`` graph, on the Diffusers tensors of the release) and a stand-in model
  without AdaLN plans, and drops ``prepare_branch`` (SGLang's refined-prompt and RoPE caches are
  computed with SGLang's DiT, which no longer runs). Before every call it checks that SGLang's
  packed rows are the stack's layout row for row (text and image positions, token tags, float
  positions, the reference prefix, the padding segment), that the per-row timestep table equals
  ``pdd_schedule.row_timestep_plan`` bit for bit, that the sigma grid is the sealed one, and that
  the loop step is the call count. ``observe`` mode keeps SGLang's own DiT and records the same
  fields (the ``P/P`` arm).

Readback. SGLang's update still runs; the adapter recomputes every update with the stack's
``ImageVelocitySampler`` (``h3_image_velocity_step``) from the rows and velocity of that step and
checks SGLang's rows equal it bit for bit when they reach the next call (or leave the loop). Each
step is recorded in ``h3_image_trajectory.run_loop``'s step-record form (PDD head, sigma pair,
row-timestep table, velocity / generated-velocity / reference-row / latent digests), so a replay
of ``run_loop`` from the request's start rows compares field by field
(``h3_image_trajectory.first_record_drift``). The request record also reads back the call
count, the head index of every call and SGLang's own fused head bank against the stack's
(``pdd_head.from_fused``).

What would change the result instead of being bound is refused before any change: an SGLang
commit other than ``TESTED_SGLANG_COMMITS`` (also in ``observe`` mode), a world larger than one
GPU (TP, Ulysses, ring: the strict denoiser here is the single-GPU WS1 graph), torch.compile,
breakable CUDA graphs, cache-dit, quantization, an unmerged LoRA, the pixel (DWD) head, Spectrum
and TeaCache, a warmup that runs a schedule prefix, a step count other than six, a stochastic
rollout transition (the ``rollout=`` loop argument of sgl-project/sglang#51113, not on ``main``
at the pinned commit), and a DiT without the fused PDD heads. ``handle.remove()`` restores both
attributes.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_trajectory as ht

CONTRACT = "h3-image-sglang-rollout-v1"
ENGINE = "sglang"
# SGLang ``main`` commits the bound wrappers were validated on (the evidence tool, every field).
TESTED_SGLANG_COMMITS = ("7716b0dece680e29eb0470ae6794b7203f495a3b",)
_STAGES = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3"
LOOP_MODULE = f"{_STAGES}.denoise_loop"
STAGE_MODULE = f"{_STAGES}.stages.denoising"
LOOP = "minimax_h3_image_denoise_loop"
BRANCH = "_image_branch_inputs"
MODES = ("strict", "observe")
COND_TIMESTEP = 0.999
PAD_ALIGN = 16
TEXT_WIDTH = 5120  # layer-50 Qwen3-VL states: the raw text input, before the token refiner
# SGLang components a bound request still runs (reported, not bound).
EXTERNAL = [
    "text_encoder",
    "vae_encode",
    "vae_decode",
    "canvas",
    "reference_preprocessing",
    "request_noise",
    "reference_anchors",
]
_GIT = re.compile(r"\+g([0-9a-f]{7,40})")


class BindingRefused(RuntimeError):
    """SGLang ran the image loop in a way the strict path does not accept."""


def digest(tensor: torch.Tensor) -> str:
    return tj.tensor_digest(tensor.detach().cpu().contiguous())


# --- version -----------------------------------------------------------------------------------


def sglang_commit() -> str | None:
    """The git commit of the installed SGLang: ``direct_url.json``, else ``+g<hash>`` in the
    version; ``None`` when SGLang is not installed or its commit is unknown."""

    try:
        dist = importlib.metadata.distribution("sglang")
    except importlib.metadata.PackageNotFoundError:
        return None
    raw = dist.read_text("direct_url.json")
    if raw:
        commit = json.loads(raw).get("vcs_info", {}).get("commit_id")
        if commit:
            return str(commit)
    found = _GIT.search(dist.version or "")
    return found.group(1) if found else None


def version_refusal() -> str | None:
    commit = sglang_commit()
    if commit is not None and any(t.startswith(commit) for t in TESTED_SGLANG_COMMITS):
        return None
    found = "SGLang is not installed or has no git commit" if commit is None else commit
    return (
        f"SGLang {found}: the image wrappers are validated only on SGLang main "
        f"{', '.join(c[:12] for c in TESTED_SGLANG_COMMITS)}; they wrap its image loop and "
        "branch packing with the signatures of that commit"
    )


# --- server and request settings ---------------------------------------------------------------


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def server_args_refusals(server_args: Any) -> list[str]:
    """Server settings that change what the image loop computes or the world it runs on."""

    out = []
    world = int(_get(server_args, "num_gpus", 1) or 1)
    for name in ("tp_size", "sp_degree", "ulysses_degree", "ring_degree"):
        world = max(world, int(_get(server_args, name, 1) or 1))
    if world != 1:
        out.append(
            f"{world} GPUs: the strict SGLang image path runs on one GPU (the WS1 graph); "
            "TP / Ulysses / ring are not bound"
        )
    for name in ("enable_torch_compile", "regional_compile", "enable_breakable_cuda_graph"):
        if _get(server_args, name):
            out.append(f"{name} replays or compiles a forward the adapter does not see")
    if _get(server_args, "cache_dit_config"):
        out.append("cache_dit_config skips or caches DiT blocks")
    for name in ("quantization", "transformer_quantization", "text_encoder_quantization"):
        if _get(server_args, name):
            out.append(f"{name} changes the weights")
    if _get(server_args, "lora_path") and not _get(server_args, "lora_merged", False):
        out.append("an unmerged LoRA adds its output inside SGLang's DiT")
    if str(_get(server_args, "warmup_mode", "off") or "off") != "off":
        out.append("warmup runs a prefix of the PDD schedule; set warmup_mode=off")
    return out


def sampling_refusals(batch: Any) -> list[str]:
    """Per-request settings that skip steps or change the schedule."""

    out = []
    params = _get(batch, "sampling_params")
    for source in (batch, params):
        if source is None:
            continue
        for name in ("enable_spectrum", "enable_teacache"):
            if _get(source, name):
                out.append(f"{name} skips DiT steps")
    if _get(batch, "is_warmup", False):
        out.append("a warmup request runs a schedule prefix")
    if getattr(batch, "dwd_output", False) or getattr(params, "dwd_output", False):
        out.append("the DWD pixel head replaces the latent output")
    return out


# --- the request record ------------------------------------------------------------------------


@dataclass
class Geometry:
    """What ``_image_branch_inputs`` packed: text rows, reference and target latent grids."""

    text_len: int
    reference_grids: tuple[tuple[int, int], ...]
    target_grid: tuple[int, int]


@dataclass
class RequestRecord:
    """One image loop: the stack's layout and plan, what each step did, what was checked."""

    mode: str
    layout: pl.PackedLayout
    plan: list[tuple[torch.Tensor, torch.Tensor]]
    sampler: vs.ImageVelocitySampler
    geometry: Geometry
    records: list[dict[str, Any]] = field(default_factory=list)
    calls: list[int] = field(default_factory=list)
    scheduler_equal: list[bool] = field(default_factory=list)
    engine: dict[str, Any] = field(default_factory=dict)
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    token_tags: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    pending: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    done: bool = False

    @property
    def num_reference_rows(self) -> int:
        return self.layout.num_reference_rows

    def readback(self) -> dict[str, Any]:
        """The request's machine-readable record (no tensors, no paths)."""

        r = self.num_reference_rows
        conditioned = self.engine.get("conditioned_reference_rows_sha256", "")
        return {
            "contract_id": CONTRACT,
            "mode": self.mode,
            "case_id": "P/R" if self.mode == "strict" else "P/P",
            "calls": list(self.calls),
            "heads": [rec["pdd_head"] for rec in self.records],
            "six_calls_in_order": self.calls == list(range(ph.NUM_HEADS)),
            "scheduler_equal_to_stack": list(self.scheduler_equal),
            "reference_rows_fixed": (
                None
                if not r
                else all(rec["reference_rows_sha256"] == conditioned for rec in self.records)
            ),
            "layout": self.layout.artifact(),
            "sampler": self.sampler.provenance(),
            "engine": dict(self.engine),
            "step_records": [dict(rec) for rec in self.records],
            "complete": self.done,
        }


def request_layout(geometry: Geometry, text_tags: torch.Tensor) -> pl.PackedLayout:
    """The stack's ``[text | references | target]`` layout for SGLang's request geometry."""

    if int(text_tags.numel()) != geometry.text_len:
        raise BindingRefused(
            f"{int(text_tags.numel())} text tags for {geometry.text_len} text rows"
        )
    return pl.build_layout(
        text_tags.cpu().long(), list(geometry.reference_grids), geometry.target_grid
    )


def _first_row(a: torch.Tensor, b: torch.Tensor) -> int | None:
    if a.shape != b.shape:
        return 0
    bad = (a != b).reshape(a.shape[0], -1).any(dim=1).nonzero()
    return None if bad.numel() == 0 else int(bad[0])


def _pos(info: Any) -> torch.Tensor:
    value = info["position_ids"] if isinstance(info, Mapping) else info
    return value.reshape(-1).long().cpu()


def packed_mismatches(
    layout: pl.PackedLayout, token_tags: torch.Tensor, kwargs: Mapping[str, Any]
) -> list[str]:
    """Where SGLang's packed rows are not the stack's layout (empty when they are)."""

    out = []
    seq = layout.sequence_length
    text_pos = _pos(kwargs["text_pos_info"])
    img_pos = _pos(kwargs["img_pos_info"])
    if not torch.equal(text_pos, layout.text_indices):
        out.append("text_pos is not rows [0, text_len)")
    if not torch.equal(img_pos, layout.image_indices):
        out.append("img_pos is not rows [text_len, used) with the references first")
    if int(_pos(kwargs.get("audio_pos_info", {"position_ids": torch.empty(0)})).numel()):
        out.append("audio rows are packed")
    update = kwargs["update_mask"].reshape(-1).bool().cpu()
    expect = torch.ones(layout.image_indices.numel(), dtype=torch.bool)
    expect[: layout.num_reference_rows] = False
    if not torch.equal(update, expect):
        out.append("update_mask is not the generated suffix after the reference prefix")
    tags = token_tags.reshape(-1).long().cpu()
    if tags.numel() < seq or not torch.equal(tags[:seq], layout.token_tags):
        out.append("token tags differ from the layout's")
    psp = kwargs["packed_seq_params"]
    bounds = tuple(int(b) for b in _get(psp, "cu_seqlens_q_host", ()))
    padded = int(kwargs["x"].shape[1])
    want = padded - ((seq + PAD_ALIGN - 1) // PAD_ALIGN * PAD_ALIGN + PAD_ALIGN)
    if bounds[:2] != (0, seq) or bounds[-1] != padded or want != 0:
        out.append(f"cu_seqlens {list(bounds)} is not [0, {seq}, padded] with SGLang's padding")
    grid = kwargs["img_position_ids"].reshape(-1, 3).float().cpu()
    if grid.shape[0] < seq:
        out.append(f"img_position_ids has {grid.shape[0]} rows for {seq} used rows")
    else:
        row = _first_row(grid[:seq], layout.position_ids.to(torch.float32))
        if row is not None:
            out.append(f"positions differ from the layout's float64 grid (FP32) at row {row}")
    return out


def plan_mismatches(
    plan_step: tuple[torch.Tensor, torch.Tensor], kwargs: Mapping[str, Any], seq: int
) -> list[str]:
    """Where SGLang's per-row timestep table is not ``row_timestep_plan`` (bit for bit)."""

    unique, indices = plan_step
    theirs = kwargs["unique_timesteps"].reshape(-1).float().cpu()
    out = []
    if not vs._same_bits(theirs, unique.reshape(-1).float()):
        out.append(f"unique timesteps {theirs.tolist()} != {unique.tolist()}")
    inverse = kwargs["inverse_indices"].reshape(-1).long().cpu()
    if inverse.numel() < seq or not torch.equal(inverse[:seq], indices.long()):
        out.append("per-row timestep indices differ on the used rows")
    return out


def sigma_mismatches(sigmas: Sequence[float], schedule: Any) -> list[str]:
    grid = torch.tensor([float(s) for s in sigmas], dtype=torch.float32)
    sealed = schedule.sigmas.detach().float().cpu()
    if grid.shape != sealed.shape or not vs._same_bits(grid, sealed):
        return [f"sigma grid {grid.tolist()} is not the sealed one {sealed.tolist()}"]
    return []


class _NoPlans:
    """The model the bound loop sees: no AdaLN cache, no plans (SGLang's DiT does not run)."""

    adaln_cache = None

    def prepare_adaln_plans(self, _timesteps: Any) -> None:
        return None


# --- the binding -------------------------------------------------------------------------------


@dataclass
class H3ImageSGLangBinding:
    """The image loop of one SGLang worker on the stack's transformer (or observed).

    ``denoiser`` maps ``h3_image_step.StepInputs`` to the ``(1, N, 96)`` FP32 velocity
    (``StrictImageTransformer``); ``None`` in ``observe`` mode. ``sampler`` returns a fresh
    ``ImageVelocitySampler`` per request (the stack's update the readback compares with).
    ``keep_tensors`` keeps each request's start rows, text states and final rows;
    ``keep_steps`` also the rows entering and the velocity of every step. ``probe_steps``
    (``observe`` mode) keeps SGLang's own refiner, block and final-layer outputs on the used rows
    at those steps, for the first-drift probe.
    """

    denoiser: Callable[[hs.StepInputs], torch.Tensor] | None
    sampler: Callable[[], vs.ImageVelocitySampler]
    mode: str = "strict"
    heads: ph.PDDHeads | None = None
    denoiser_factory: Callable[[], Any] | None = None
    engine_heads_sha256: str | None = None
    model: Any = None  # SGLang's DiT: its heads are checked at the first loop
    prepared: dict[str, Any] = field(default_factory=dict)
    keep_tensors: bool = False
    keep_steps: bool = False
    probe_steps: tuple[int, ...] = ()
    probe_blocks: tuple[int, ...] | None = None
    on_request: Callable[[RequestRecord], None] | None = None
    requests: list[RequestRecord] = field(default_factory=list)
    _geometry: Geometry | None = None
    _current: RequestRecord | None = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.mode == "strict" and self.denoiser is None and self.denoiser_factory is None:
            raise ValueError("strict mode needs the stack's denoiser (or its factory)")

    def ensure_denoiser(self) -> None:
        """At the first loop: check SGLang's DiT (its fused PDD heads are attached by the
        pipeline after the model loads), then build the denoiser and check its heads are
        SGLang's (strict mode)."""

        if self.model is not None and self.engine_heads_sha256 is None:
            reasons = model_refusals(self.model)
            if reasons:
                raise BindingRefused("; ".join(reasons))
            theirs = engine_heads(self.model)
            self.engine_heads_sha256 = None if theirs is None else heads_sha256(theirs)
        if self.mode != "strict":
            return
        if self.denoiser is None:
            assert self.denoiser_factory is not None
            import time

            t0 = time.perf_counter()
            # SGLang runs the stage under inference mode; the stack's tensors must be ordinary
            with torch.inference_mode(False):
                self.denoiser = self.denoiser_factory()
            self.prepared["denoiser_seconds"] = round(time.perf_counter() - t0, 1)
        if self.heads is None:
            self.heads = getattr(self.denoiser, "heads", None)
        if self.heads is not None and self.engine_heads_sha256 is not None:
            ours = heads_sha256(self.heads)
            if ours != self.engine_heads_sha256:
                raise BindingRefused("SGLang's fused PDD heads are not the stack's heads")

    # -- denoising._image_branch_inputs --------------------------------------------------------

    def branch_inputs(
        self, original: Callable[..., Any], embedding: Any, ref_blocks: Any, latent_h, latent_w
    ) -> Any:
        grids = []
        for block in ref_blocks:
            if str(block.get("kind")) != "image":
                raise BindingRefused(f"reference block of kind {block.get('kind')!r}")
            grids.append((int(block["latent_h"]), int(block["latent_w"])))
        self._geometry = Geometry(
            int(embedding["text_len"]), tuple(grids), (int(latent_h), int(latent_w))
        )
        return original(embedding, ref_blocks, latent_h, latent_w)

    # -- denoise_loop.minimax_h3_image_denoise_loop --------------------------------------------

    def loop(self, original: Callable[..., torch.Tensor], **kw: Any) -> torch.Tensor:
        if self._current is not None:
            raise BindingRefused("nested image loops")
        self.ensure_denoiser()
        geometry, self._geometry = self._geometry, None
        if geometry is None:
            raise BindingRefused("the image loop ran without _image_branch_inputs")
        positive = kw["positive"]
        tags = positive.token_tags.reshape(-1).long().cpu()
        text_pos = _pos(positive.packed["text_pos"])
        layout = request_layout(geometry, tags[text_pos])
        sampler = self.sampler()
        refusals = sigma_mismatches(kw["sigmas"], sampler.schedule)
        cond = float(kw.get("imgvid_cond_noise_aug_for_inference", COND_TIMESTEP))
        if not vs._same_bits(
            torch.tensor([cond], dtype=torch.float32),
            torch.tensor([ps.REFERENCE_TIMESTEP], dtype=torch.float32),
        ):
            refusals.append(f"reference conditioning timestep {cond} is not {COND_TIMESTEP}")
        if kw.get("rollout") is not None:
            # sgl-project/sglang#51113 (sglang-miles): noisy SDE steps, not the released loop
            refusals.append("a rollout transition draws noise; the strict loop is deterministic")
        if kw.get("adaln_sigmas") is not None or kw.get("prewarm_both_tasks"):
            refusals.append("an AdaLN prewarm loop (warmup) is not a request")
        if refusals and self.mode == "strict":
            raise BindingRefused("; ".join(refusals))
        rows = kw["initial_video_rows"].detach().float()
        r = layout.num_reference_rows
        anchors = kw.get("keyframe_cond_rows")
        start = rows.clone()
        if anchors is not None and r:
            start[:r] = anchors.detach().float().to(start.device)
        req = RequestRecord(
            mode=self.mode,
            layout=layout,
            plan=ps.row_timestep_plan(layout, sampler.schedule),
            sampler=sampler,
            geometry=geometry,
            token_tags=tags,
        )
        req.engine = {
            "sglang_commit": sglang_commit(),
            "loop": f"{LOOP_MODULE}.{LOOP}",
            "refusals": refusals,
            "padded_sequence_length": int(positive.packed["seq_len"]),
            "start_rows_sha256": digest(start),
            "prompt_embeds_sha256": digest(positive.text_embeddings),
            "conditioned_reference_rows_sha256": digest(start[None, :r]) if r else "",
            "external": list(EXTERNAL),
        }
        if self.keep_tensors:
            req.tensors["start_rows"] = start.cpu()
            req.tensors["prompt_embeds"] = positive.text_embeddings.detach().cpu()
            req.tensors["text_token_tags"] = tags[text_pos].clone()
        engine_forward = kw.get("model_forward")
        model = kw["model"]

        def forward(model_arg: Any, kwargs: dict[str, Any], step: int):
            return self._forward(req, engine_forward, model_arg, kwargs, step)

        bound = dict(kw)
        bound["model_forward"] = forward
        if self.mode == "strict":
            bound["model"] = _NoPlans()
            bound["prepare_branch"] = None
        handles = self._probe(req, model) if self.mode == "observe" and self.probe_steps else []
        self._current = req
        try:
            out = original(**bound)
            self._close(req, out)
        finally:
            self._current = None
            for h in handles:
                h.remove()
        self.requests.append(req)
        if self.on_request is not None:
            self.on_request(req)
        return out

    def _forward(
        self,
        req: RequestRecord,
        engine_forward: Callable[..., Any] | None,
        model: Any,
        kwargs: dict[str, Any],
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            get_forward_context_or_none,
        )

        expected = len(req.calls)
        context = get_forward_context_or_none()
        live = None if context is None else context.current_timestep
        problems = []
        if int(step) != expected or (live is not None and int(live) != expected):
            problems.append(f"loop step {step} (context {live}) is not call {expected}")
        if expected >= ph.NUM_HEADS:
            problems.append(f"a call beyond the {ph.NUM_HEADS} PDD heads")
        batch = None if context is None else getattr(context, "forward_batch", None)
        if batch is not None:
            problems += sampling_refusals(batch)
        layout = req.layout
        seq = layout.sequence_length
        if expected == 0 or req.mode == "strict":
            problems += packed_mismatches(layout, req.token_tags, kwargs)
            width = int(kwargs["prompt_embeds"].shape[-1])
            if req.mode == "strict" and width != TEXT_WIDTH:
                problems.append(f"prompt_embeds are {width} wide, not the encoder's {TEXT_WIDTH}")
        if expected < ph.NUM_HEADS:
            problems += plan_mismatches(req.plan[expected], kwargs, seq)
        if problems:
            req.engine.setdefault("problems", []).append({"step": expected, "what": problems})
            if req.mode == "strict":
                raise BindingRefused(f"step {expected}: " + "; ".join(problems))
        img_pos = layout.image_indices.to(kwargs["x"].device)
        rows = kwargs["x"][0].index_select(0, img_pos).float()
        self._settle(req, rows)
        if req.mode == "strict":
            unique, indices = req.plan[expected]
            assert self.denoiser is not None
            # outside SGLang's inference mode (the stack's ops and head readback track tensor
            # versions); the inputs are copied out of SGLang's inference tensors
            with torch.inference_mode(False), torch.no_grad():
                rows_in = rows.clone()
                embeds = kwargs["prompt_embeds"].clone()
                inputs = hs.StepInputs(
                    rows_in[None], embeds[None], layout, unique, indices, expected
                )
                velocity = self.denoiser(inputs)[0].float()
            video, audio = velocity, rows.new_empty((0, 32))
        else:
            assert engine_forward is not None
            video, audio = engine_forward(model, kwargs, step)
            velocity = video.float()
        req.calls.append(expected)
        after = rows.clone()
        req.sampler.step(expected, velocity, after, layout.num_reference_rows, pdd_head=expected)
        if self.keep_steps:
            req.tensors[f"step{expected}.rows"] = rows.cpu()
            req.tensors[f"step{expected}.velocity"] = velocity.cpu()
        req.pending = (expected, rows, velocity, after)
        return video, audio

    def _settle(self, req: RequestRecord, rows: torch.Tensor) -> None:
        """Compare SGLang's update of the previous step (now in ``rows``) with the stack's."""

        if req.pending is None:
            return
        step, _before, velocity, expected = req.pending
        equal = vs._same_bits(rows, expected)
        req.scheduler_equal.append(equal)
        unique, indices = req.plan[step]
        r = req.num_reference_rows
        req.records.append(
            ht._step_record(
                step,
                req.sampler.sigma_pair(step, rows.device),
                unique,
                indices,
                velocity[None],
                rows[None],
                r,
            )
        )
        req.pending = None
        if not equal:
            row = _first_row(rows, expected)
            req.engine.setdefault("problems", []).append(
                {"step": step, "what": [f"SGLang's update differs from the stack's at row {row}"]}
            )
            if req.mode == "strict":
                raise BindingRefused(f"step {step}: SGLang's update is not the stack's (row {row})")

    def _close(self, req: RequestRecord, out: torch.Tensor) -> None:
        self._settle(req, out.detach().float())
        if self.keep_tensors:
            req.tensors["final_rows"] = out.detach().float().cpu()
        req.done = len(req.calls) == ph.NUM_HEADS and len(req.records) == ph.NUM_HEADS
        if req.mode == "strict" and not req.done:
            raise BindingRefused(f"{len(req.calls)} DiT calls, not {ph.NUM_HEADS}")

    def _probe(self, req: RequestRecord, model: Any) -> list[Any]:
        """Hooks on SGLang's refiner, blocks and final layer at ``probe_steps`` (used rows)."""

        seq = req.layout.sequence_length
        handles = []

        def keep(name: str, rows: int | None):
            def hook(_module, args, output):
                step = len(req.calls)
                if step not in self.probe_steps:
                    return
                value = output[0] if isinstance(output, tuple) else output
                value = value.detach()
                if value.ndim == 3:
                    value = value[0]
                req.tensors[f"probe.step{step}.{name}"] = (value[:rows] if rows else value).cpu()

            return hook

        def keep_input(name: str):
            def hook(_module, args, kwargs):
                step = len(req.calls)
                if step not in self.probe_steps:
                    return
                value = args[0] if args else kwargs.get("x")
                if value is not None:
                    value = value.detach()
                    req.tensors[f"probe.step{step}.{name}"] = (
                        value[0] if value.ndim == 3 else value
                    )[:seq].cpu()

            return hook

        blocks = list(getattr(model, "blocks", []))
        chosen = range(len(blocks)) if self.probe_blocks is None else self.probe_blocks
        if getattr(model, "token_refiner", None) is not None:
            handles.append(model.token_refiner.register_forward_hook(keep("token_refiner", None)))
        if blocks:
            handles.append(
                blocks[0].register_forward_pre_hook(keep_input("packed"), with_kwargs=True)
            )
        for i in chosen:
            handles.append(blocks[i].register_forward_hook(keep(f"block.{i}", seq)))
        if getattr(model, "final_layer", None) is not None:
            handles.append(model.final_layer.register_forward_hook(keep("final_layer", None)))
        return handles


# --- install -----------------------------------------------------------------------------------


_ABSENT = object()


@dataclass
class H3ImageSGLangHandle:
    """What was bound in one worker, and how to undo it."""

    binding: H3ImageSGLangBinding
    engine_heads_sha256: str | None = None
    stack_heads_sha256: str | None = None
    released_bytes: int = 0
    _restore: list[tuple[Any, str, Any]] = field(default_factory=list)

    def remove(self) -> None:
        for obj, name, previous in reversed(self._restore):
            setattr(obj, name, previous)
        self._restore.clear()

    def report(self) -> dict[str, Any]:
        b = self.binding
        if b.heads is not None:
            self.stack_heads_sha256 = heads_sha256(b.heads)
        if b.engine_heads_sha256 is not None:
            self.engine_heads_sha256 = b.engine_heads_sha256
        return {
            "contract_id": CONTRACT,
            "engine": ENGINE,
            "sglang_commit": sglang_commit(),
            "mode": b.mode,
            "bound": [f"{STAGE_MODULE}.{BRANCH}", f"{LOOP_MODULE}.{LOOP}"]
            + (["model_forward: StrictImageTransformer"] if b.mode == "strict" else []),
            "engine_heads_sha256": self.engine_heads_sha256,
            "stack_heads_sha256": self.stack_heads_sha256,
            "released_heads_sha256": released_heads_sha256(),
            "heads_equal": (
                None
                if self.engine_heads_sha256 is None or self.stack_heads_sha256 is None
                else self.engine_heads_sha256 == self.stack_heads_sha256
            ),
            "released_engine_dit_bytes": self.released_bytes,
            "prepared": dict(b.prepared),
            "external": list(EXTERNAL),
            "requests": [req.readback() for req in b.requests],
        }


def head_digests(heads: Any) -> list[list[str]]:
    """``[weight sha256, bias sha256]`` of each head's FP32 bytes, in step order."""

    rows = heads.artifact()["heads"]
    return [[row["weight_sha256"], row["bias_sha256"]] for row in rows]


def heads_sha256(heads: Any) -> str:
    """One digest of the six heads' bytes (not of the bank's ``sealed`` flag or schedule)."""

    import hashlib

    return hashlib.sha256(json.dumps(head_digests(heads)).encode()).hexdigest()


def released_heads_sha256() -> str:
    import hashlib

    rows = [list(pair) for pair in ph.released_digests()]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def engine_heads(model: torch.nn.Module) -> ph.PDDHeads | None:
    """SGLang's fused PDD head bank as the stack's ``PDDHeads`` (unsealed: compared by digest)."""

    heads = getattr(getattr(model, "final_layer", None), "_pdd_heads", None)
    if heads is None:
        return None
    return ph.from_fused({k: v.detach().cpu().float() for k, v in heads.items()}, sealed=False)


def model_refusals(model: torch.nn.Module) -> list[str]:
    out = []
    if type(model).__name__ != "MiniMaxH3DiTModel":
        out.append(f"{type(model).__name__} is not SGLang's MiniMaxH3DiTModel")
    heads = getattr(getattr(model, "final_layer", None), "_pdd_heads", None)
    if heads is None:
        out.append("the DiT has no fused PDD heads (not the H3-Image release)")
    elif tuple(heads["video_out.weight"].shape) != ph.WEIGHT_SHAPE:
        out.append("the PDD heads are sharded or not the released shape")
    if getattr(model, "dwd_norm_out", None) is not None:
        out.append("the DWD pixel head is loaded")
    return out


def release_engine_dit(model: torch.nn.Module) -> int:
    """Replace every parameter and buffer of SGLang's DiT by an empty tensor on its device and
    of its dtype (SGLang's component residency still moves the module); returns the bytes."""

    freed = 0
    with torch.inference_mode(False):
        for module in model.modules():
            for key, param in list(module._parameters.items()):
                if param is None or param.numel() == 0:
                    continue
                freed += param.numel() * param.element_size()
                empty = torch.empty(0, dtype=param.dtype, device=param.device)
                module._parameters[key] = torch.nn.Parameter(empty, requires_grad=False)
            for key, buffer in list(module._buffers.items()):
                if buffer is None or buffer.numel() == 0:
                    continue
                freed += buffer.numel() * buffer.element_size()
                module._buffers[key] = torch.empty(0, dtype=buffer.dtype, device=buffer.device)
    return freed


def install_h3_image_sglang(
    binding: H3ImageSGLangBinding,
    *,
    model: torch.nn.Module | None = None,
    server_args: Any = None,
    release_weights: bool = False,
    check_heads: bool = True,
) -> H3ImageSGLangHandle:
    """Bind SGLang's image stage to ``binding``. Every refusal is raised before any change.

    ``check_heads=False`` (in a worker, right after the DiT loads) defers the model check to the
    first image loop: SGLang's pipeline attaches the fused PDD heads after loading the DiT.
    """

    reasons = []
    version = version_refusal()
    if version:
        reasons.append(version)
    if server_args is not None:
        reasons += server_args_refusals(server_args)
    if model is not None and check_heads:
        reasons += model_refusals(model)
    if reasons:
        raise BindingRefused("cannot bind the SGLang H3-Image rollout: " + "; ".join(reasons))
    loop_module = importlib.import_module(LOOP_MODULE)
    stage_module = importlib.import_module(STAGE_MODULE)
    handle = H3ImageSGLangHandle(binding)
    if model is not None and check_heads:
        theirs = engine_heads(model)
        handle.engine_heads_sha256 = None if theirs is None else heads_sha256(theirs)
        binding.engine_heads_sha256 = handle.engine_heads_sha256
    elif model is not None:
        binding.model = model
    if binding.heads is not None:
        handle.stack_heads_sha256 = heads_sha256(binding.heads)
    if (
        binding.mode == "strict"
        and handle.engine_heads_sha256 is not None
        and handle.stack_heads_sha256 is not None
        and handle.engine_heads_sha256 != handle.stack_heads_sha256
    ):
        raise BindingRefused("SGLang's fused PDD heads are not the stack's heads")
    original_loop = getattr(loop_module, LOOP)
    original_branch = getattr(stage_module, BRANCH)
    handle._restore += [(loop_module, LOOP, original_loop), (stage_module, BRANCH, original_branch)]

    def loop(**kw: Any) -> torch.Tensor:
        return binding.loop(original_loop, **kw)

    def branch(embedding, ref_blocks, latent_h, latent_w):
        return binding.branch_inputs(original_branch, embedding, ref_blocks, latent_h, latent_w)

    setattr(loop_module, LOOP, loop)
    setattr(stage_module, BRANCH, branch)
    if release_weights and binding.mode == "strict" and model is not None:
        handle.released_bytes = release_engine_dit(model)
    return handle


# --- the stack's denoiser on the release -------------------------------------------------------


def velocity_sampler() -> vs.ImageVelocitySampler:
    """The stack's update on CUDA: the ``h3_image_velocity_step`` Triton kernel."""

    from rl_engine.backends.shared.triton.flow.velocity_step import H3ImageVelocityStepTritonOp

    return vs.ImageVelocitySampler(op=H3ImageVelocityStepTritonOp(), device="cuda")


def strict_denoiser(root: str, device: torch.device | str = "cuda") -> hs.StrictImageTransformer:
    """``StrictImageTransformer`` on the release's ``transformer_diffusers`` tensors."""

    from pathlib import Path

    from diffusers import MiniMaxH3ImageTransformer2DModel

    model = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        str(Path(root) / "transformer_diffusers"), torch_dtype=torch.bfloat16
    )
    model = model.to(device).eval().requires_grad_(False)
    heads = ph.from_diffusers(model)
    return hs.StrictImageTransformer(
        dict(model.named_parameters()), heads, require_attention_row=True
    )
