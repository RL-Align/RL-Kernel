# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #738 ``h3_image_runtime_adapter_vllm``: the strict H3-Image path inside vLLM-Omni.

vLLM-Omni (validated: 6039984e) serves MiniMax-H3-Image with ``MiniMaxH3ImagePipeline``: its own
Qwen3-VL encoder and image VAE, the packed ref2va layout, and a six-step loop that calls
``transformer(pdd_step=step, **kwargs)`` (``MiniMaxH3DiTModel`` with the fused PDD heads) and
then ``_euler_target_step``. :func:`install_h3_image_omni` binds three points of that pipeline
(contract ``h3-image-omni-rollout-v1``) and leaves everything else to the engine:

* ``pipeline._denoise`` is wrapped (not replaced): it opens a request record with the request's
  geometry (text rows, reference grids, target grid) and builds the stack's packed layout and
  row-timestep plan from it (``packed_layout.build_layout``, ``pdd_schedule.row_timestep_plan``);
* ``transformer.forward`` runs the stack's transformer (``StrictImageTransformer``, or
  ``ParallelImageTransformer`` on a TP / CP grid) on the engine's DiT inputs. The image rows,
  in the engine's order (references first), and the text states are taken from the packed
  ``x`` / ``prompt_embeds`` as they are; the engine's row metadata (row counts, token tags,
  float64 positions, reference prefix, per-row timesteps) must equal the stack's layout and plan
  row for row, and ``pdd_step`` must be the loop position, or the call is refused;
* ``_euler_target_step`` runs the stack's ``ImageVelocitySampler`` (generated rows only, the
  sealed grid). The engine's sigma interval must be the stack's, bit for bit.

Each step is recorded in ``h3_image_trajectory.run_loop``'s step-record form (PDD head, sigma
pair, row-timestep table, velocity / generated-velocity / reference-row / latent digests), so a
replay of ``run_loop`` from the same start rows compares field by field
(``h3_image_trajectory.first_record_drift``). ``mode="observe"`` keeps the engine's DiT and
update and records the same fields (the P/P arm).

Readback per request: the head each call selected (index, sigma interval, sha256), the engine's
own head bank against the stack's (``pdd_head.from_fused``), the transformer bindings and grid
(output gather contract, sequence-wide image gather, CP / TP ranks), the engine's text encoder
and its VAE calls (tile plan, tile-parallel group size, CUDA-graph decode). The text encoder and
VAE stay the engine's: they are reported as ``external``.

What would change the result instead of being bound is refused: a DiT call outside the image
loop, a batch of requests, reference-KV state, control rows, audio rows, a ``pdd_step`` other
than the loop position, quantization, cache backends, an engine LoRA, a world that is not the
grid, and a DiT forward already replaced on the instance. ``handle.remove()`` restores all three
points.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.integrations.engines.rollout.vllm import h3_omni_model as om
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_trajectory as ht

CONTRACT = "h3-image-omni-rollout-v1"
RFC_ROW = "h3_image_runtime_adapter_vllm"
VALIDATED_ENGINE = "vllm-omni 6039984e"
PIPELINE_CLASS = "MiniMaxH3ImagePipeline"
TRANSFORMER_CLASS = "MiniMaxH3DiTModel"
MODES = ("strict", "observe")
# What stays the engine's in both modes.
EXTERNAL = ("text_encoder", "image_vae", "reference_conditioning", "canvas")
KNOWN_KWARGS = om.KNOWN_KWARGS
PAD_TAG = om.PAD_TAG


class BindingRefused(RuntimeError):
    """The engine call would not run the stack's model on the stack's artifacts."""


def digest(tensor: torch.Tensor) -> str:
    """``trajectory.tensor_digest``: sha256 over dtype, shape and bytes."""

    return tj.tensor_digest(tensor.detach().cpu())


# --- the engine's DiT call ----------------------------------------------------------------------


def check_call(kwargs: Mapping[str, Any], pdd_step: Any, expected_step: int) -> None:
    """Refuse a DiT call that is not step ``expected_step`` of one image request."""

    unknown = sorted(set(kwargs) - KNOWN_KWARGS)
    if unknown:
        raise TypeError(f"unknown MiniMax-H3 DiT kwargs {unknown} (validated: {VALIDATED_ENGINE})")
    if isinstance(pdd_step, bool) or not isinstance(pdd_step, int):
        raise BindingRefused(f"pdd_step must be the loop position (an int), got {pdd_step!r}")
    ps.head_for_step(pdd_step)
    if pdd_step != expected_step:
        raise BindingRefused(f"call {expected_step} of the loop asked for PDD head {pdd_step}")
    if kwargs.get("reference_kv_state") is not None:
        raise BindingRefused("the reference-KV cache replaces DiT rows; not supported")
    if (
        kwargs.get("control_rows") is not None
        and float(kwargs.get("control_context_scale", 1.0)) != 0
    ):
        raise BindingRefused("control hints add a ControlNet branch the stack does not have")
    psp = kwargs["packed_seq_params"]
    if int(om._field(psp, "num_requests", 1)) != 1:
        raise BindingRefused("one image request per DiT call (the image pipeline runs one)")
    audio = om._positions(kwargs["audio_pos_info"], "audio_pos_info")
    if audio.numel():
        raise BindingRefused("MiniMax-H3-Image has no audio rows")


@dataclass(frozen=True)
class EngineRows:
    """The engine's packed metadata of one call, by logical row (text rows, then image rows)."""

    used: int
    text_pos: torch.Tensor
    image_pos: torch.Tensor
    token_tags: torch.Tensor  # (used,) by physical row
    positions: torch.Tensor  # (used, 3) by physical row
    row_timesteps: torch.Tensor  # FP32 (used,) by physical row
    update_mask: torch.Tensor  # bool (N_image,)


def engine_rows(kwargs: Mapping[str, Any]) -> EngineRows:
    """Read the engine's row metadata of a single-request call (the padding tail dropped)."""

    psp = kwargs["packed_seq_params"]
    bounds = [int(b) for b in om._field(psp, "cu_seqlens_q").view(-1).tolist()]
    x = kwargs["x"]
    if x.dim() != 3 or x.shape[0] != 1:
        raise BindingRefused(f"x must be [1, S, C], got {list(x.shape)}")
    seq = int(x.shape[1])
    if bounds[0] != 0 or bounds[-1] != seq or len(bounds) not in (2, 3):
        raise BindingRefused(f"cu_seqlens {bounds} is not one request of {seq} rows")
    used = bounds[1]
    text_pos = om._positions(kwargs["text_pos_info"], "text_pos_info").cpu()
    image_pos = om._positions(kwargs["img_pos_info"], "img_pos_info").cpu()
    out_pos = om._positions(
        kwargs["img_pos_for_infer_output_info"], "img_pos_for_infer_output_info"
    ).cpu()
    if not torch.equal(out_pos, image_pos):
        raise BindingRefused("the output rows are not the image rows")
    rows = torch.cat([text_pos, image_pos])
    if rows.numel() != used or not torch.equal(rows.sort().values, torch.arange(used)):
        raise BindingRefused(
            f"text ({text_pos.numel()}) and image ({image_pos.numel()}) rows must cover the "
            f"{used} used rows exactly once"
        )
    inverse = kwargs["inverse_indices"].view(-1).to(torch.long).cpu()
    unique = kwargs["unique_timesteps"].view(-1).cpu()
    if unique.dtype != torch.float32:
        raise BindingRefused(f"row timesteps must be FP32, got {unique.dtype}")
    positions = kwargs["img_position_ids"]
    if positions.dim() != 3 or positions.shape[0] != 1 or positions.shape[-1] != 3:
        raise BindingRefused(f"img_position_ids must be [1, S, 3], got {list(positions.shape)}")
    return EngineRows(
        used=used,
        text_pos=text_pos,
        image_pos=image_pos,
        token_tags=kwargs["token_tags"].view(-1)[:used].to(torch.long).cpu(),
        positions=positions[0, :used].cpu(),
        row_timesteps=unique.index_select(0, inverse[:used]),
        update_mask=kwargs["update_mask"].view(-1).to(torch.bool).cpu(),
    )


def _first_row(a: torch.Tensor, b: torch.Tensor) -> int | None:
    """First logical row where ``a`` and ``b`` differ bit for bit (``None``: equal)."""

    if a.shape != b.shape:
        return -1
    if a.is_floating_point():
        view = {8: torch.int64, 4: torch.int32, 2: torch.int16}[a.element_size()]
        a, b = a.contiguous().view(view), b.contiguous().view(view)
    diff = (a != b).reshape(a.shape[0], -1).any(dim=1).nonzero()
    return int(diff[0]) if diff.numel() else None


def layout_mismatches(
    rows: EngineRows,
    layout: pl.PackedLayout,
    plan_step: tuple[torch.Tensor, torch.Tensor],
) -> list[dict[str, Any]]:
    """Every field where the engine's rows are not the stack's layout and timestep plan.

    Rows are compared by logical identity: text token ``i`` with the stack's text row ``i``,
    image row ``j`` (references first, the engine's ``video_rows`` order) with the stack's
    selection row ``j``. Positions are compared in float64, timesteps in FP32, bit for bit.
    """

    out: list[dict[str, Any]] = []

    def note(name: str, row: int | None, kind: str) -> None:
        if row is not None:
            out.append({"field": name, "row": row, "rows": kind})

    if rows.used != layout.sequence_length:
        note("sequence_length", -1, f"{rows.used} != {layout.sequence_length}")
        return out
    if rows.text_pos.numel() != layout.text_indices.numel():
        note("text_rows", -1, f"{rows.text_pos.numel()} != {layout.text_indices.numel()}")
        return out
    if rows.image_pos.numel() != layout.image_indices.numel():
        note("image_rows", -1, f"{rows.image_pos.numel()} != {layout.image_indices.numel()}")
        return out
    unique, indices = plan_step
    stack_t = unique.cpu().index_select(0, indices.cpu().long())
    positions = rows.positions.to(torch.float64)
    for kind, mine, theirs in (
        ("text", rows.text_pos, layout.text_indices.cpu()),
        ("image", rows.image_pos, layout.image_indices.cpu()),
    ):
        note("token_tags", _first_row(rows.token_tags[mine], layout.token_tags[theirs]), kind)
        note(
            "position_ids",
            _first_row(positions[mine], layout.position_ids.to(torch.float64)[theirs]),
            kind,
        )
        note("row_timesteps", _first_row(rows.row_timesteps[mine], stack_t[theirs]), kind)
    expected = torch.arange(layout.image_indices.numel()) >= layout.num_reference_rows
    note("update_mask", _first_row(rows.update_mask, expected), "image")
    return out


def step_inputs(
    kwargs: Mapping[str, Any],
    rows: EngineRows,
    layout: pl.PackedLayout,
    plan_step: tuple[torch.Tensor, torch.Tensor],
    step: int,
) -> hs.StepInputs:
    """The stack's inputs of this call: the engine's image rows and text states, unchanged."""

    x = kwargs["x"]
    if x.dtype != torch.float32 or x.shape[-1] != ph.HEAD_WIDTH:
        raise BindingRefused(f"x must be FP32 [1, S, {ph.HEAD_WIDTH}], got {x.dtype}")
    image = x[0].index_select(0, rows.image_pos.to(x.device))
    text = kwargs["prompt_embeds"]
    if text.dim() != 2 or text.shape[0] != rows.text_pos.numel():
        raise BindingRefused(f"prompt_embeds {list(text.shape)} is not one row per text token")
    unique, indices = plan_step
    return hs.StepInputs(image[None], text[None], layout, unique, indices, step)


# --- one request ---------------------------------------------------------------------------------


@dataclass
class RequestRecord:
    """One request of the loop: its layout, the calls, the step records and the readback."""

    layout: pl.PackedLayout
    plan: list[tuple[torch.Tensor, torch.Tensor]]
    sampler: vs.ImageVelocitySampler
    num_steps: int
    text_tags: torch.Tensor
    calls: list[int] = field(default_factory=list)  # pdd_step of each DiT call
    heads: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    velocity: torch.Tensor | None = None  # FP32 (1, N, 96) of the current call
    conditioned: torch.Tensor | None = None  # reference rows entering step 0
    start_rows: torch.Tensor | None = None  # FP32 (N, 96) entering step 0
    prompt_embeds: torch.Tensor | None = None
    step_tensors: list[dict[str, torch.Tensor]] = field(default_factory=list)
    reference_rows_fixed: bool | None = None
    final_rows: torch.Tensor | None = None

    @property
    def num_reference_rows(self) -> int:
        return self.layout.num_reference_rows


def request_layout(
    text_tags: torch.Tensor, grids: list[tuple[int, int]], latent_h: int, latent_w: int
) -> pl.PackedLayout:
    """The stack's layout of the engine's request geometry (``[text | refs | target]``)."""

    return pl.build_layout(
        text_tags.cpu().long(),
        [(int(h), int(w)) for h, w in grids],
        (int(latent_h), int(latent_w)),
    )


# --- the binding ---------------------------------------------------------------------------------


@dataclass
class H3ImageOmniBinding:
    """The image loop of one vLLM-Omni worker on the stack's transformer and sampler.

    ``denoiser`` is the stack's transformer (``StepInputs -> (1, N, 96)`` FP32 velocity:
    ``StrictImageTransformer`` on one GPU, ``ParallelImageTransformer`` on a grid), ``heads`` its
    PDD head bank and ``sampler`` a factory of fresh ``ImageVelocitySampler`` (one per request).
    ``keep_tensors`` keeps each request's start rows and text states (for the replay) and, with
    ``keep_steps``, each step's velocity and rows.
    """

    denoiser: Any
    heads: ph.PDDHeads
    sampler: Callable[[], vs.ImageVelocitySampler]
    mode: str = "strict"
    keep_tensors: bool = False
    keep_steps: bool = False
    requests: list[RequestRecord] = field(default_factory=list)
    engine_forward: Callable[..., Any] | None = None
    engine_step: Callable[..., Any] | None = None
    _current: RequestRecord | None = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")

    # -- pipeline._denoise ------------------------------------------------------------------

    def denoise(self, original: Callable[..., torch.Tensor], **kw: Any) -> torch.Tensor:
        """Open the request record, run the engine's loop, close and check the record."""

        if self._current is not None:
            raise BindingRefused("nested image loops")
        layout = request_layout(kw["text_tags"], kw["grids"], kw["latent_h"], kw["latent_w"])
        plan = ps.row_timestep_plan(layout)
        num_steps = int(kw["num_steps"])
        if self.mode == "strict" and num_steps != ph.NUM_HEADS:
            raise BindingRefused(
                f"the strict loop runs all {ph.NUM_HEADS} PDD steps, not {num_steps}"
            )
        anchors = kw["anchors"]
        if int(anchors.shape[0]) != layout.num_reference_rows:
            raise BindingRefused(
                f"{int(anchors.shape[0])} anchor rows for "
                f"{layout.num_reference_rows} reference rows"
            )
        record = RequestRecord(
            layout=layout,
            plan=plan,
            sampler=self.sampler(),
            num_steps=num_steps,
            text_tags=kw["text_tags"].cpu().long(),
        )
        self._current = record
        try:
            target = original(**kw)
        finally:
            self._current = None
        if record.calls != list(range(num_steps)) or len(record.records) != num_steps:
            raise BindingRefused(
                f"the loop made calls {record.calls} and {len(record.records)} updates for "
                f"{num_steps} steps"
            )
        self.requests.append(record)
        return target

    def _request(self) -> RequestRecord:
        if self._current is None:
            raise BindingRefused("a DiT call or update outside the image loop")
        return self._current

    # -- transformer.forward ----------------------------------------------------------------

    def forward(self, *, pdd_step: Any = None, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        req = self._request()
        step = len(req.calls)
        check_call(kwargs, pdd_step, step)
        rows = engine_rows(kwargs)
        found = layout_mismatches(rows, req.layout, req.plan[step])
        for item in found:
            req.mismatches.append({"step": step, **item})
        if found and self.mode == "strict":
            raise BindingRefused(f"the engine's rows are not the stack's layout: {found}")
        inputs = step_inputs(kwargs, rows, req.layout, req.plan[step], step)
        if step == 0:
            r = req.num_reference_rows
            req.conditioned = inputs.image_rows[0, :r].clone()
            if self.keep_tensors:
                req.start_rows = inputs.image_rows[0].detach().cpu().clone()
                req.prompt_embeds = inputs.prompt_embeds[0].detach().cpu().clone()
        req.heads.append(self.heads.select(step).artifact())
        if self.mode == "strict":
            with torch.no_grad(), om.torch_default_sdpa():
                velocity = self.denoiser(inputs)
            if velocity.shape != inputs.image_rows.shape or velocity.dtype != torch.float32:
                raise BindingRefused(f"the transformer returned {velocity.dtype} {velocity.shape}")
            video = velocity[0]
            if not bool(kwargs.get("skip_mask_out_condition", False)):
                video = video * rows.update_mask.to(video.device).unsqueeze(-1)
            audio = video.new_zeros((0, kwargs["audio_x"].shape[-1]))
        else:
            assert self.engine_forward is not None
            video, audio = self.engine_forward(pdd_step=pdd_step, **kwargs)
            velocity = video.float()[None]
        req.velocity = velocity.detach()
        req.calls.append(step)
        return video, audio

    # -- _euler_target_step -----------------------------------------------------------------

    def euler_step(
        self, rows: torch.Tensor, velocity: torch.Tensor, n_cond: int, delta: torch.Tensor
    ) -> None:
        req = self._request()
        step = len(req.records)
        if req.calls != list(range(step + 1)) or req.velocity is None:
            raise BindingRefused(f"update {step} without its DiT call (calls {req.calls})")
        r = req.num_reference_rows
        if int(n_cond) != r:
            raise BindingRefused(f"the engine updates from row {n_cond}, the layout has {r} refs")
        sigma, sigma_next = req.sampler.sigma_pair(step, rows.device)
        stack_delta = (sigma - sigma_next).float()
        same = vs._same_bits(delta.float().reshape(1).cpu(), stack_delta.reshape(1).cpu())
        if not same:
            req.mismatches.append({"step": step, "field": "sigma_delta", "row": -1, "rows": "-"})
            if self.mode == "strict":
                raise BindingRefused(f"step {step}: the engine's sigma interval is not the grid's")
        if self.mode == "strict":
            req.sampler.step(step, velocity, rows, r, pdd_head=step)
        else:
            assert self.engine_step is not None
            self.engine_step(rows, velocity, n_cond, delta)
        if r:
            assert req.conditioned is not None  # set by the step-0 DiT call
            fixed = vs._same_bits(rows[:r], req.conditioned)
            req.reference_rows_fixed = (
                fixed if req.reference_rows_fixed is None else (req.reference_rows_fixed and fixed)
            )
            if not fixed and self.mode == "strict":
                raise vs.GeneratedRowsOnly(f"step {step} changed a reference row")
        unique, indices = req.plan[step]
        req.records.append(
            ht._step_record(
                step,
                (sigma, sigma_next),
                unique,
                indices,
                req.velocity,
                rows[None],
                r,
            )
        )
        if self.keep_steps:
            req.step_tensors.append(
                {"velocity": req.velocity[0].cpu().clone(), "rows": rows.detach().cpu().clone()}
            )
        if step == req.num_steps - 1 and self.keep_tensors:
            req.final_rows = rows.detach().cpu().clone()
        req.velocity = None

    # -- readback ---------------------------------------------------------------------------

    def readback(self) -> dict[str, Any]:
        """Contract, mode, transformer bindings and grid, sampler and every request's record."""

        bindings = getattr(self.denoiser, "bindings", {})
        counts: dict[str, int] = {}
        for b in bindings.values():
            counts[b.get("status", "?")] = counts.get(b.get("status", "?"), 0) + 1
        grid = (
            self.denoiser.readback()
            if hasattr(self.denoiser, "readback")
            else {
                "grid": "single GPU",
                "contract": hs.CONTRACT_ID,
            }
        )
        return {
            "contract": CONTRACT,
            "rfc_row": RFC_ROW,
            "mode": self.mode,
            "validated_engine": VALIDATED_ENGINE,
            "transformer": type(self.denoiser).__name__ if self.mode == "strict" else "engine",
            "binding_counts": counts if self.mode == "strict" else {},
            "velocity_binding": bindings.get("velocity") if self.mode == "strict" else None,
            "head_projection": bindings.get("pdd_proj_out") if self.mode == "strict" else None,
            "grid": grid if self.mode == "strict" else None,
            "sampler": self.sampler().provenance() if self.mode == "strict" else "engine",
            "heads": self.heads.artifact()["sha256"],
            "heads_released": self.heads.digests == ph.released_digests(),
            "external": list(EXTERNAL),
            "requests": [request_readback(r) for r in self.requests],
        }


def request_readback(req: RequestRecord) -> dict[str, Any]:
    layout = req.layout
    return {
        "layout": {
            "sequence_length": layout.sequence_length,
            "num_text_tokens": layout.num_text_tokens,
            "num_reference_rows": layout.num_reference_rows,
            "reference_grids": [list(g) for g in layout.reference_grids],
            "target_grid": list(layout.target_grid),
            "position_sha256_fp64": digest(layout.position_ids.to(torch.float64)),
            "position_sha256_fp32": digest(layout.position_ids.to(torch.float32)),
            "image_indices_sha256": digest(layout.image_indices),
            "text_indices_sha256": digest(layout.text_indices),
            "token_tags_sha256": digest(req.text_tags),
            "layout_sha256": pl.layout_digest(layout),
        },
        "calls": list(req.calls),
        "six_in_order": req.calls == list(range(ph.NUM_HEADS)),
        "heads": list(req.heads),
        "engine_rows_mismatches": list(req.mismatches),
        "reference_rows_fixed": req.reference_rows_fixed,
        "step_records": list(req.records),
        "start_rows_sha256": digest(req.start_rows) if req.start_rows is not None else None,
        "prompt_embeds_sha256": (
            digest(req.prompt_embeds) if req.prompt_embeds is not None else None
        ),
        "final_rows_sha256": digest(req.final_rows) if req.final_rows is not None else None,
    }


# --- engine checks and install -------------------------------------------------------------------


def _fused_heads(transformer: torch.nn.Module) -> dict[str, torch.Tensor]:
    """A CPU FP32 copy of the engine DiT's fused PDD heads."""

    fused = getattr(getattr(transformer, "final_layer", None), "fused_pdd_heads", None)
    if not fused:
        raise BindingRefused("the engine DiT has no fused PDD heads")
    if any(v.is_meta for v in fused.values()):
        raise BindingRefused("the engine DiT's fused PDD heads were released")
    return {k: v.detach().float().cpu() for k, v in fused.items()}


def engine_heads(transformer: torch.nn.Module, *, sealed: bool = True) -> ph.PDDHeads:
    """The engine's fused PDD head bank as the stack reads it (sealed: the released bytes)."""

    return ph.from_fused(_fused_heads(transformer), sealed=sealed)


def check_engine_pipeline(pipeline: Any) -> list[str]:
    """Why vLLM-Omni's image pipeline cannot be bound (empty: it can)."""

    reasons = []
    if type(pipeline).__name__ != PIPELINE_CLASS:
        reasons.append(f"{type(pipeline).__name__} is not vLLM-Omni's {PIPELINE_CLASS}")
        return reasons
    transformer = getattr(pipeline, "transformer", None)
    if type(transformer).__name__ != TRANSFORMER_CLASS:
        reasons.append(f"{type(transformer).__name__} is not {TRANSFORMER_CLASS}")
    elif "forward" in transformer.__dict__:
        reasons.append("the DiT forward is already replaced on the instance")
    if "_denoise" in pipeline.__dict__:
        reasons.append("the pipeline's _denoise is already replaced on the instance")
    module = sys.modules.get(type(pipeline).__module__)
    if module is None or not callable(getattr(module, "_euler_target_step", None)):
        reasons.append("the pipeline module has no _euler_target_step (not the validated engine)")
    if int(getattr(pipeline, "num_steps", -1)) != ph.NUM_HEADS:
        reasons.append(f"the release lists {getattr(pipeline, 'num_steps', None)} PDD steps")
    return reasons


def check_engine_config(od_config: Any, *, world: int) -> list[str]:
    """Why the engine's diffusion config cannot run the bound loop on ``world`` ranks."""

    reasons = []
    par = getattr(od_config, "parallel_config", None)
    if par is not None:
        tp = int(getattr(par, "tensor_parallel_size", 1) or 1)
        sp = int(getattr(par, "ulysses_degree", 1) or 1) * int(getattr(par, "ring_degree", 1) or 1)
        if tp * sp != world:
            reasons.append(f"tensor_parallel {tp} x sequence_parallel {sp} != grid world {world}")
        for name in ("pipeline_parallel_size", "data_parallel_size", "cfg_parallel_size"):
            if int(getattr(par, name, 1) or 1) != 1:
                reasons.append(f"{name} {getattr(par, name)} != 1")
        if getattr(par, "use_hsdp", False):
            reasons.append("HSDP shards the DiT weights")
    cache = getattr(od_config, "cache_backend", None)
    if cache not in (None, "none"):
        reasons.append(f"cache backend {cache!r} skips or reuses DiT calls")
    if getattr(od_config, "quantization_config", None) is not None:
        reasons.append("quantization changes the DiT weights")
    if getattr(od_config, "lora_path", None):
        reasons.append("an engine LoRA is added by vLLM's LoRA layers, not the bound model")
    return reasons


@dataclass
class H3ImageOmniHandle:
    pipeline: Any
    binding: H3ImageOmniBinding
    module: Any
    engine_heads_sha256: str
    released: int = 0
    vae_calls: list[dict[str, Any]] = field(default_factory=list)
    _restore: list[tuple[Any, str, Any]] = field(default_factory=list)

    def remove(self) -> None:
        """Give the engine its own three points back; refused once its DiT was released."""

        if self.released:
            raise RuntimeError(
                f"vLLM-Omni's DiT weights were released ({self.released} bytes); restart the engine"
            )
        for owner, name, previous in reversed(self._restore):
            if previous is om._ABSENT:
                if isinstance(owner, torch.nn.Module) or hasattr(owner, "__dict__"):
                    owner.__dict__.pop(name, None)
            else:
                setattr(owner, name, previous)
        self._restore.clear()

    def report(self) -> dict[str, Any]:
        pipeline = self.pipeline
        encoder = getattr(pipeline, "text_encoder", None)
        out = self.binding.readback()
        out.update(
            {
                "engine_heads_sha256": self.engine_heads_sha256,
                "engine_heads_equal": self.engine_heads_sha256 == out["heads"],
                "engine_parameter_bytes_released": self.released,
                "sdpa_backends_outside_the_call": om.sdpa_backends_enabled(),
                "text_encoder": {
                    "class": type(encoder).__name__,
                    "tp_size": int(getattr(pipeline, "text_encoder_tp_size", 1)),
                    "cudnn_sdp": getattr(encoder, "cudnn_sdp", None),
                    "binding": "external (engine)",
                },
                "vae": {
                    "class": type(getattr(pipeline, "vae", None)).__name__,
                    "tile_size": getattr(getattr(pipeline, "vae", None), "tile_size", None),
                    "tile_overlap_min": getattr(
                        getattr(pipeline, "vae", None), "tile_overlap_min", None
                    ),
                    "cuda_graph_decode": bool(getattr(pipeline, "_vae_cuda_graph", False)),
                    "tile_parallel_ranks": _group_size(getattr(pipeline, "_vae_group", None)),
                    "binding": "external (engine)",
                    "calls": list(self.vae_calls),
                },
            }
        )
        return out


def _group_size(group: Any) -> int:
    if group is None:
        return 1
    import torch.distributed as dist

    return int(dist.get_world_size(group))


def _tile_plan(vae: Any, height: int, width: int) -> dict[str, Any]:
    """The engine VAE's tile grid of a ``height x width`` pixel input (its own split rule)."""

    split = getattr(sys.modules.get(type(vae).__module__), "_split_tiles", None)
    if split is None or getattr(vae, "tile_size", None) is None:
        return {"tiles": None}
    y, _, y_over = split(height, vae.tile_size, vae.tile_overlap_min)
    x, _, x_over = split(width, vae.tile_size, vae.tile_overlap_min)
    body: dict[str, Any] = {"y_starts": list(y), "x_starts": list(x), "y_overlaps": list(y_over)}
    body["x_overlaps"] = list(x_over)
    body["tiles"] = len(y) * len(x)
    body["sha256"] = hashlib.sha256(repr(sorted(body.items())).encode()).hexdigest()
    return body


def _watch_vae(handle: H3ImageOmniHandle, vae: Any) -> None:
    """Record every engine VAE encode / decode (shapes, tile plan, group, CUDA graphs)."""

    for name in ("encode_image_latent", "decode_latent"):
        original = getattr(vae, name, None)
        if original is None:
            continue
        previous = vae.__dict__.get(name, om._ABSENT)

        def watched(*args: Any, _name: str = name, _original: Any = original, **kwargs: Any):
            out = _original(*args, **kwargs)
            entry: dict[str, Any] = {"call": _name, "group_ranks": _group_size(kwargs.get("group"))}
            if _name == "decode_latent":
                latent = args[0]
                entry["latent_shape"] = list(latent.shape)
                entry["cuda_graph"] = bool(kwargs.get("use_cuda_graph", False))
                h, w = int(latent.shape[-2]) * 16, int(latent.shape[-1]) * 16
            else:
                image = args[0]
                size = getattr(image, "size", None)
                w, h = (int(size[0]), int(size[1])) if size is not None else (0, 0)
                entry["image_size"] = [h, w]
            if h and w:
                entry["tile_plan"] = _tile_plan(vae, h, w)
            entry["output_sha256"] = digest(out) if isinstance(out, torch.Tensor) else None
            handle.vae_calls.append(entry)
            return out

        setattr(vae, name, watched)
        handle._restore.append((vae, name, previous))


def install_h3_image_omni(
    pipeline: Any,
    binding: H3ImageOmniBinding,
    *,
    od_config: Any = None,
    world: int = 1,
    release_weights: bool = False,
    released: ReleasedDiT | None = None,
    watch_vae: bool = True,
) -> H3ImageOmniHandle:
    """Bind the image loop of ``pipeline``. Every refusal is raised before any change.

    ``release_weights`` frees the engine DiT after binding. ``released`` is the record of
    ``release_engine_dit_first``, when the DiT was freed before the strict transformer loaded; the
    engine's heads are then read from the copy it took.
    """

    reasons = check_engine_pipeline(pipeline)
    if od_config is not None:
        reasons += check_engine_config(od_config, world=world)
    if not reasons and binding.mode == "strict":
        reasons += om.check_process_world(world)
    if released is not None:
        if binding.mode != "strict":
            reasons.append("the engine DiT was released: only the strict loop can serve")
        if release_weights:
            reasons.append("the engine DiT was already released (release_engine_dit_first)")
        if released.transformer is not pipeline.transformer:
            reasons.append("the released DiT is not this pipeline's transformer")
    if reasons:
        raise RuntimeError("cannot bind the H3-Image rollout: " + "; ".join(reasons))
    transformer = pipeline.transformer
    module = sys.modules[type(pipeline).__module__]
    if released is None:
        heads = engine_heads(transformer, sealed=binding.heads.sealed)
    else:
        heads = ph.from_fused(released.fused_heads, sealed=binding.heads.sealed)
    handle = H3ImageOmniHandle(
        pipeline, binding, module, engine_heads_sha256=heads.artifact()["sha256"]
    )
    if released is not None:
        handle.released = released.nbytes
    original_denoise = pipeline._denoise
    binding.engine_forward = transformer.forward
    binding.engine_step = module._euler_target_step
    handle._restore += [
        (pipeline, "_denoise", pipeline.__dict__.get("_denoise", om._ABSENT)),
        (transformer, "forward", transformer.__dict__.get("forward", om._ABSENT)),
        (module, "_euler_target_step", module._euler_target_step),
    ]

    def denoise(**kw: Any) -> torch.Tensor:
        return binding.denoise(original_denoise, **kw)

    pipeline._denoise = denoise
    transformer.forward = binding.forward
    setattr(module, "_euler_target_step", binding.euler_step)
    if watch_vae and getattr(pipeline, "vae", None) is not None:
        _watch_vae(handle, pipeline.vae)
    if release_weights and binding.mode == "strict":
        handle.released = release_engine_dit(transformer)
    return handle


# The engine module the image loop still calls when bound: ``_denoise`` builds the branch's RoPE
# table with ``transformer.prepare_rope_table`` (``transformer.rope``) before the first DiT call.
KEEP_ON_RELEASE = ("rope",)


def release_engine_dit(
    transformer: torch.nn.Module, keep: tuple[str, ...] = KEEP_ON_RELEASE
) -> int:
    """``h3_omni_model.release_engine_weights`` for every submodule except ``keep`` (by name)."""

    freed = 0
    for name, module in transformer.named_modules():
        if any(name == k or name.startswith(k + ".") for k in keep):
            continue
        for store in (module._parameters, module._buffers):
            for key, tensor in list(store.items()):
                if tensor is None or tensor.is_meta:
                    continue
                freed += tensor.numel() * tensor.element_size()
                empty = torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
                store[key] = (
                    torch.nn.Parameter(empty, requires_grad=False)
                    if isinstance(tensor, torch.nn.Parameter)
                    else empty
                )
    return freed


@dataclass(frozen=True)
class ReleasedDiT:
    """The engine DiT freed before the strict transformer loads (``release_engine_dit_first``)."""

    transformer: torch.nn.Module
    fused_heads: dict[str, torch.Tensor]  # CPU FP32 copy, read before the release
    nbytes: int


def release_engine_dit_first(
    pipeline: Any, *, keep: tuple[str, ...] = KEEP_ON_RELEASE
) -> ReleasedDiT:
    """Copy the engine's fused PDD heads to the CPU, then free its DiT (``release_engine_dit``).

    Run before the strict transformer loads, so that the strict weights take the engine DiT's
    memory instead of sitting next to it during the install. The engine cannot run its own DiT
    afterwards: bind the strict loop with ``install_h3_image_omni(..., released=...)``, or restart
    the engine. Refused, with nothing freed, if the pipeline is not the validated engine.
    """

    reasons = check_engine_pipeline(pipeline)
    if reasons:
        raise RuntimeError("cannot release the engine DiT: " + "; ".join(reasons))
    transformer = pipeline.transformer
    fused = _fused_heads(transformer)
    nbytes = release_engine_dit(transformer, keep)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ReleasedDiT(transformer, fused, nbytes)
