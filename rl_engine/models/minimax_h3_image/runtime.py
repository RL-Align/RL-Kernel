# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict MiniMax-H3-Image path inside the pinned Diffusers pipeline (RFC #738
``h3_image_runtime_adapter_diffusers``).

:class:`H3ImageDiffusersAdapter` binds the RL-Kernel strict image path into the released
``MiniMaxH3ImageTransformer2DModel``, ``MiniMaxH3Scheduler`` and
``AutoencoderKLMiniMaxH3Image`` of a modular pipeline (or into a bare transformer) for the
duration of a ``with adapter.active():`` block, and reads back what ran. The pipeline's own code
(canvas, layout, reference conditioning, timestep table, denoising loop, decode) runs unmodified;
only the three components are bound:

* **transformer.** ``forward`` is replaced, signature kept (the loop picks its inputs from the
  signature), by the strict transformer of ``ws1_one_h3_image_step``
  (:class:`~rl_engine.validation.models.h3_image_step.StrictImageTransformer`) on the module's
  own tensors. The released forward and its submodules never run: forward pre-hooks on every
  submodule count calls, and a strict run reports zero. Each call reads back the step, the PDD
  head that ran (index and tensor digests), the reference-row count, the node sequence and, with
  ``node_digests=True``, the digest of every node.
* **scheduler.** ``step`` runs ``h3_image_velocity_step`` (the Triton kernel) on the sealed grid
  of ``image_sigma_pdd_schedule``. The step index is the loop position (calls since
  ``set_timesteps``), never a timestep lookup; the timestep the loop passes must be the grid's
  own value bit for bit, the transformer call before it must have run head ``i``, and the
  grid the pipeline set must equal the sealed one. Each update is read back.
* **VAE.** ``encode`` / ``decode`` run under the pinned backend flags of the image VAE contract
  with autocast off, after the contract's state check (FP32 parameters, no slicing, the
  declared tiling mode, and the released config with ``release=True``). Each call reads back
  its tile plan identity and the flags.

Modes are the RFC #420 ones (:func:`rl_engine.models.minimax_h3.runtime.h3_runtime_policy`,
``RL_KERNEL_MODE``): ``strict`` binds and raises if any part cannot be bound; ``audit`` binds,
and if a part cannot be bound (no CUDA device, a strict row without its CUDA op, no Triton) it
binds nothing, runs the pinned pipeline and reports the reason in ``fell_back``; ``auto`` and
``off`` bind nothing. A configuration that is not the released one (another scheduler form,
another sigma grid, a VAE in an undeclared mode, unsealed heads with ``release=True``) is never a
fallback: it raises in every binding mode.

A bound run is the 7.4 ``P/R`` arm (pinned preprocessing, strict transformer and scheduler). Its
case id stays the RFC #420 one (``R/R`` bound, ``P/P`` not). The adapter is inference-only: a
call with an input that requires a gradient is refused (training is ``h3_image_training_adapter``).
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import inspect
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import torch

from rl_engine.models.minimax_h3.runtime import H3RuntimePolicy, h3_runtime_policy
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.runtime.policy import RLKernelMode

CONTRACT = "h3-image-runtime-v1"
MODEL = "minimax_h3_image"
TRANSFORMER_PARAMETERS = (
    "hidden_states",
    "encoder_hidden_states",
    "timestep",
    "timestep_indices",
    "token_tags",
    "position_ids",
    "image_indices",
    "text_indices",
    "pdd_step_index",
    "return_dict",
)


class AdapterError(RuntimeError):
    """A bound component was called in a way the strict path does not accept."""


class ScheduleMismatch(ValueError):
    """The pipeline's scheduler is not the sealed released schedule."""


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().contiguous()
    views = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}
    return t.view(views[t.element_size()])


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit equality, ``-0.0`` and NaN payloads included."""

    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(torch.equal(_bits(a).cpu(), _bits(b).cpu()))


def reference_rows_from_table(timestep_indices: torch.Tensor, image_indices: torch.Tensor) -> int:
    """Leading image rows whose timestep-table index is not the generated rows' index.

    The loop writes the reference noise level into the reference rows of the per-row table and
    the step's timestep into every other row, so the references are the image-row prefix with
    another table index. A layout that is not ``[references | generated]`` in this sense fails.
    """

    rows = timestep_indices.cpu()[image_indices.cpu()]
    if rows.numel() == 0:
        raise AdapterError("a transformer call needs at least one image row")
    generated = rows[-1]
    r = int((rows != generated).sum())
    if r and not (bool((rows[:r] == rows[0]).all()) and bool((rows[r:] == generated).all())):
        raise AdapterError("image rows are not [references | generated] in the timestep table")
    if r and rows[0] == generated:
        raise AdapterError("reference rows share the generated rows' timestep")
    return r


def _layout(
    position_ids: torch.Tensor,
    token_tags: torch.Tensor,
    image_indices: torch.Tensor,
    text_indices: torch.Tensor,
    num_reference_rows: int,
) -> pl.PackedLayout:
    """The packed layout of one transformer call, from what the loop passes."""

    empty = torch.zeros(0, dtype=torch.long)
    return pl.PackedLayout(
        position_ids=position_ids.cpu(),
        token_tags=token_tags.cpu(),
        image_indices=image_indices.cpu(),
        text_indices=text_indices.cpu(),
        source_kind=empty,
        reference_index=empty,
        patch_coord=torch.zeros(0, 2, dtype=torch.long),
        num_reference_rows=int(num_reference_rows),
        reference_grids=(),
        target_grid=(0, 0),
    )


def _grid_layout(
    position_ids: torch.Tensor,
    token_tags: torch.Tensor,
    image_indices: torch.Tensor,
    text_indices: torch.Tensor,
    num_reference_rows: int,
) -> pl.PackedLayout:
    """The complete packed layout of one transformer call, for a transformer on a grid.

    A grid plans its geometry from each row's source (text, which reference, target), which the
    loop does not pass. The released pipeline packs ``[text | references | target]`` and gives
    each image its own rotary time, so the images and their grids are read back from the
    position table; the canonical layout of those grids (``packed_layout.build_layout``) must
    then reproduce the call's positions, tags, selections and reference rows exactly, or the
    call is refused. The call's own position table is kept.
    """

    positions, tags = position_ids.cpu(), token_tags.cpu()
    if positions.dtype != torch.float64:  # the table is kept, and the grid validates it as FP64
        raise AdapterError(f"a grid needs FP64 position_ids, the call passes {positions.dtype}")
    images, text = image_indices.cpu(), text_indices.cpu()
    num_text, seq = int(text.numel()), int(positions.shape[0])
    if not torch.equal(text, torch.arange(num_text)) or not torch.equal(
        images, torch.arange(num_text, seq)
    ):
        raise AdapterError("a grid needs the rows packed as [text | image], in order")
    _, patch_h, patch_w = pl.pg.DEFAULT_PATCH
    grids: list[tuple[int, int]] = []
    start = num_text
    while start < seq:
        same = (positions[start:, 0] == positions[start, 0]).to(torch.int64)
        stop = start + int(same.cumprod(0).sum())
        rows = int(torch.unique(positions[start:stop, 1]).numel())
        cols = int(torch.unique(positions[start:stop, 2]).numel())
        if rows * cols != stop - start:
            raise AdapterError(f"rows {start}..{stop} are not one image's row-major patch grid")
        grids.append((rows * patch_h, cols * patch_w))
        start = stop
    if not grids:
        raise AdapterError("a transformer call needs at least one image row")
    try:
        layout = pl.build_layout(tags[:num_text], grids[:-1], grids[-1])
    except ValueError as exc:
        raise AdapterError(f"the call's rows are not a released layout: {exc}") from exc
    if (
        layout.sequence_length != seq
        or not torch.equal(layout.position_ids, positions)
        or not torch.equal(layout.token_tags, tags)
        or layout.num_reference_rows != int(num_reference_rows)
    ):
        raise AdapterError(
            "the call's positions, tags or reference rows are not the released layout of grids "
            f"{grids}"
        )
    return dataclasses.replace(layout, position_ids=positions)


def _readback_trace(digest_nodes: bool):
    """A ``StepTrace`` that records the node sequence, and node digests on request."""

    from rl_engine.validation.models import h3_image_step as hs

    class ReadbackTrace(hs.StepTrace):
        def add(self, name: str, value: Any) -> None:
            if digest_nodes or name == "velocity":
                super().add(name, value)
                return
            if name in self.order:
                raise RuntimeError(f"node {name} ran twice in one step")
            self.order.append(name)

    return ReadbackTrace()


def _components(target: Any) -> tuple[Any, Any, Any]:
    """``(transformer, scheduler, vae)`` of a pipeline, or ``(target, None, None)``."""

    if isinstance(target, torch.nn.Module) and hasattr(target, "pdd_proj_out"):
        return target, None, None
    transformer = getattr(target, "transformer", None)
    if transformer is None:
        raise TypeError("target must be a MiniMax-H3-Image pipeline or its transformer")
    return transformer, getattr(target, "scheduler", None), getattr(target, "vae", None)


@dataclass
class _Readback:
    calls: list[dict[str, Any]] = field(default_factory=list)
    updates: list[dict[str, Any]] = field(default_factory=list)
    vae_calls: list[dict[str, Any]] = field(default_factory=list)
    schedules: list[dict[str, Any]] = field(default_factory=list)
    provider_module_calls: int = 0


class _Patch:
    """Set ``obj.name`` for the duration of a scope; restore the instance attribute after."""

    def __init__(self, obj: Any, name: str, value: Any) -> None:
        self.obj, self.name, self.value = obj, name, value

    def __enter__(self) -> None:
        self.had = self.name in vars(self.obj)
        self.saved = vars(self.obj).get(self.name)
        setattr(self.obj, self.name, self.value)

    def __exit__(self, *exc: Any) -> None:
        if self.had:
            setattr(self.obj, self.name, self.saved)
        else:
            delattr(self.obj, self.name)


class H3ImageDiffusersAdapter:
    """Bind the strict image path into a pinned pipeline (or transformer) under a mode.

    ``release=True`` requires the released PDD heads and VAE config; tests with small or
    synthetic models pass ``False``. ``strict_transformer`` / ``velocity_op`` replace the default
    strict components (tests; their backend ids are read back). ``require_attention_row`` is the
    ``StrictImageTransformer`` switch (the interim attention holds an ``O(S^2)`` workspace).
    """

    def __init__(
        self,
        target: Any,
        mode: str | RLKernelMode | None = None,
        *,
        release: bool = True,
        node_digests: bool = False,
        require_attention_row: bool = True,
        ops: Any = None,
        strict_transformer: Any = None,
        velocity_op: Any = None,
    ) -> None:
        self.transformer, self.scheduler, self.vae = _components(target)
        self.policy: H3RuntimePolicy = h3_runtime_policy(mode)
        self.release = release
        self.node_digests = node_digests
        self.require_attention_row = require_attention_row
        self.ops = ops
        self._strict_transformer = strict_transformer
        self._velocity_op = velocity_op
        self.strict: Any = None
        self.op: Any = None
        self.fell_back: str | None = None
        self.readback = _Readback()
        self._bound = False
        self._step: int | None = None
        self._last_call: int | None = None
        self._reference_rows: torch.Tensor | None = None

    # -- building the strict components --------------------------------------------------------

    def _device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    def _build(self) -> None:
        """Resolve the strict transformer and velocity op; raise ``CandidateBindingError``."""

        from rl_engine.validation.models import h3_full_model as hfm
        from rl_engine.validation.models import h3_image_step as hs

        cuda = torch.cuda.is_available() and self._device().type == "cuda"
        needs_op = self.scheduler is not None and self._velocity_op is None
        if self._strict_transformer is None or needs_op:
            if not cuda:
                raise hfm.CandidateBindingError("strict H3-Image needs CUDA parameters")
        if self._strict_transformer is not None:
            self.strict = self._strict_transformer
        else:
            heads = ph.from_diffusers(self.transformer, sealed=self.release)
            weights = {n: p.detach() for n, p in self.transformer.named_parameters()}
            config = self.transformer.config
            self.strict = hs.StrictImageTransformer(
                weights,
                heads,
                num_layers=int(config.num_layers),
                num_refiner_layers=int(config.num_refiner_layers),
                ops=self.ops,
                require_attention_row=self.require_attention_row,
            )
        if self.scheduler is None:
            return
        if self._velocity_op is not None:
            self.op = self._velocity_op
            return
        try:
            from rl_engine.backends.shared.triton.flow.velocity_step import (
                H3ImageVelocityStepTritonOp,
            )
        except ImportError as exc:  # no Triton in this environment
            raise hfm.CandidateBindingError(f"h3_image_velocity_step: {exc}") from exc
        self.op = H3ImageVelocityStepTritonOp()

    def _check_scheduler_config(self) -> None:
        config = self.scheduler.config
        if getattr(config, "euler_update_form", None) != "velocity":
            raise ScheduleMismatch("the strict scheduler is the velocity-form Euler update")
        if getattr(config, "stochastic_sampling", False):
            raise ScheduleMismatch("stochastic sampling is not the released sampler")

    def _vae_contract(self) -> Any:
        from rl_engine.models.minimax_h3_image import image_vae as iv

        return iv.ImageVAEContract(
            self.vae,
            tiled=bool(getattr(self.vae, "use_tiling", False)),
            require_release=self.release,
        )

    # -- transformer ----------------------------------------------------------------------------

    def _transformer_forward(self, original: Callable[..., Any]) -> Callable[..., Any]:
        from rl_engine.validation.models import h3_image_step as hs

        signature = inspect.signature(original)
        missing = [p for p in TRANSFORMER_PARAMETERS if p not in signature.parameters]
        if missing:
            raise TypeError(f"transformer.forward has no {missing}: not the pinned model")

        @functools.wraps(original)
        def forward(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            a = bound.arguments
            hidden, embeds = a["hidden_states"], a["encoder_hidden_states"]
            if torch.is_grad_enabled() and (hidden.requires_grad or embeds.requires_grad):
                raise AdapterError("the Diffusers adapter is inference-only")
            step = a["pdd_step_index"]
            if (
                isinstance(step, torch.Tensor)
                or isinstance(step, bool)
                or not isinstance(step, int)
            ):
                raise AdapterError(f"pdd_step_index must be a Python int, got {type(step)}")
            r = reference_rows_from_table(a["timestep_indices"], a["image_indices"])
            # a transformer on a grid (strict_transformer=) plans from the complete layout
            make_layout = _layout if getattr(self.strict, "grid", None) is None else _grid_layout
            layout = make_layout(
                a["position_ids"], a["token_tags"], a["image_indices"], a["text_indices"], r
            )
            inputs = hs.StepInputs(
                hidden.float() if hidden.dtype != torch.float32 else hidden,
                embeds,
                layout,
                a["timestep"].float().cpu(),
                a["timestep_indices"].cpu(),
                step,
            )
            self._check_reference_rows(step, hidden, r)
            trace = _readback_trace(self.node_digests)
            with torch.no_grad():
                velocity = self.strict(inputs, trace=trace)
            self._last_call = step
            self.readback.calls.append(
                {
                    "step": step,
                    "head": dict(trace.head),
                    "num_reference_rows": r,
                    "num_image_rows": int(layout.image_indices.numel()),
                    "sequence_length": layout.sequence_length,
                    "batch": inputs.batch,
                    "nodes": list(trace.order),
                    "velocity_sha256": trace.digests["velocity"],
                    **({"node_sha256": dict(trace.digests)} if self.node_digests else {}),
                }
            )
            if not a["return_dict"]:
                return (velocity,)
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=velocity)

        return forward

    def _check_reference_rows(self, step: int, hidden: torch.Tensor, r: int) -> None:
        """Every edit reference row is the same bits at every call of one loop."""

        rows = hidden[:, :r].detach()
        if step == 0 or self._reference_rows is None:
            self._reference_rows = rows.clone()
            return
        if not same_bits(rows, self._reference_rows):
            raise AdapterError(f"reference rows changed before step {step}")

    def _count_provider(self, stack: ExitStack) -> None:
        def count(_module: Any, _args: Any) -> None:
            self.readback.provider_module_calls += 1

        for name, module in self.transformer.named_modules():
            if name:
                stack.callback(module.register_forward_pre_hook(count).remove)

    # -- scheduler ------------------------------------------------------------------------------

    def _set_timesteps(self, original: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(original)
        def set_timesteps(*args: Any, **kwargs: Any) -> Any:
            out = original(*args, **kwargs)
            sealed = ps.released_schedule()
            sigmas = self.scheduler.sigmas.detach().float().cpu()
            timesteps = self.scheduler.timesteps.detach().float().cpu()
            if not (
                same_bits(sigmas, sealed.sigmas.cpu())
                and same_bits(timesteps, sealed.timesteps.cpu())
            ):
                raise ScheduleMismatch("the pipeline set a sigma grid that is not the sealed one")
            self._step = 0
            self.readback.schedules.append(ps.artifact(sealed))
            return out

        return set_timesteps

    def _scheduler_step(self, original: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(original)
        module = importlib.import_module(type(self.scheduler).__module__)
        output_type = getattr(module, "MiniMaxH3SchedulerOutput", None)

        @functools.wraps(original)
        def step(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            a = bound.arguments
            if self._step is None:
                raise AdapterError("the strict scheduler steps only after set_timesteps")
            i = self._step
            schedule = ps.released_schedule()
            if i >= schedule.num_model_evals:
                raise ps.OffGridTimestep("the schedule has no further model step")
            sample, velocity = a["sample"], a["model_output"]
            t = torch.as_tensor(a["timestep"]).detach().float().cpu().reshape(())
            if not same_bits(t, schedule.timesteps[i].cpu().reshape(())):
                raise ScheduleMismatch(f"step {i}: the loop's timestep is not the grid's")
            if self._last_call is not None and self._last_call != i:
                raise AdapterError(
                    f"step {i} follows the transformer call of head {self._last_call}"
                )
            sigmas = schedule.sigmas
            sigma = sigmas[i].to(device=sample.device, dtype=torch.float32)
            sigma_next = sigmas[i + 1].to(device=sample.device, dtype=torch.float32)
            prev = self.op(sample, velocity.float(), sigma, sigma_next)
            self._step = i + 1
            if hasattr(self.scheduler, "_step_index"):
                self.scheduler._step_index = i + 1
            self.readback.updates.append(
                {
                    "step": i,
                    "sigma": float(sigma).hex(),
                    "sigma_next": float(sigma_next).hex(),
                    "generated_rows": int(sample.shape[0]),
                    "backend": str(getattr(self.op, "backend_id", type(self.op).__name__)),
                }
            )
            calls = self.readback.calls
            if calls and calls[-1]["step"] == i:
                # the loop's reference-row count (it slices them off) is the one the table gave
                last = calls[-1]
                if int(sample.shape[0]) != last["num_image_rows"] - last["num_reference_rows"]:
                    raise AdapterError(
                        f"step {i}: the loop updates {int(sample.shape[0])} rows, the transformer "
                        f"call had {last['num_image_rows'] - last['num_reference_rows']} generated"
                    )
            if not a["return_dict"]:
                return (prev,)
            return output_type(prev_sample=prev) if output_type is not None else (prev,)

        return step

    # -- VAE ------------------------------------------------------------------------------------

    def _vae_call(self, kind: str, original: Callable[..., Any], contract: Any) -> Callable:
        from rl_engine.models.minimax_h3_image import image_vae as iv

        @functools.wraps(original)
        def call(x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            contract.check_state()
            h, w = int(x.shape[-2]), int(x.shape[-1])
            if kind == "decode":
                h, w = h * contract.spatial_factor, w * contract.spatial_factor
            plan = contract.tile_plan(h, w)
            device = x.device
            with iv.pinned_runtime(contract.policy) as runtime:
                with torch.autocast(device_type=device.type, enabled=False):
                    out = original(x, *args, **kwargs)
            self.readback.vae_calls.append(
                {
                    "kind": kind,
                    "input_shape": list(x.shape),
                    "pixels": [h, w],
                    "tiling": iv.tiling_identity(plan, contract.tile_geometry()),
                    "autocast": "disabled",
                    "runtime": {
                        k: v for k, v in runtime.items() if k.startswith(("cudnn_", "matmul_"))
                    },
                }
            )
            return out

        return call

    # -- activation -----------------------------------------------------------------------------

    @contextmanager
    def active(self) -> Iterator[H3ImageDiffusersAdapter]:
        """The strict path bound until the block exits (one or more pipeline runs)."""

        from rl_engine.validation.models.h3_full_model import CandidateBindingError

        self.fell_back = None
        self.readback = _Readback()
        self._bound = False
        self._step, self._last_call, self._reference_rows = None, None, None
        with ExitStack() as stack:
            if self.policy.bind:
                try:
                    self._build()
                except CandidateBindingError as exc:
                    if self.policy.fail_on_fallback:
                        raise
                    self.fell_back = f"{type(exc).__name__}: {exc}"
                    self.strict = self.op = None
            if self.policy.bind and self.fell_back is None:
                self._bind(stack)
                self._bound = True
            yield self

    def _bind(self, stack: ExitStack) -> None:
        t = self.transformer
        stack.enter_context(_Patch(t, "forward", self._transformer_forward(t.forward)))
        self._count_provider(stack)
        if self.scheduler is not None:
            self._check_scheduler_config()
            s = self.scheduler
            stack.enter_context(_Patch(s, "set_timesteps", self._set_timesteps(s.set_timesteps)))
            stack.enter_context(_Patch(s, "step", self._scheduler_step(s.step)))
        if self.vae is not None:
            contract = self._vae_contract()
            for kind in ("encode", "decode"):
                wrapped = self._vae_call(kind, getattr(self.vae, kind), contract)
                stack.enter_context(_Patch(self.vae, kind, wrapped))

    # -- readback -------------------------------------------------------------------------------

    def report(self) -> dict[str, Any]:
        """What was requested, what was bound and what ran."""

        bound = self._bound
        strict = self.strict if bound else None
        bindings = dict(getattr(strict, "bindings", {}) or {})
        counts: dict[str, int] = {}
        for b in bindings.values():
            counts[b["status"]] = counts.get(b["status"], 0) + 1
        rb = self.readback
        return {
            "contract": CONTRACT,
            "model": MODEL,
            "mode": self.policy.mode.value,
            "case_id": "R/R" if bound else "P/P",
            "arm": "P/R" if bound else "P/P",
            "bound": bound,
            "fell_back": self.fell_back,
            "transformer": {
                "backend": (
                    str(getattr(strict, "backend_id", "rl-kernel:StrictImageTransformer"))
                    if bound
                    else f"diffusers:{type(self.transformer).__name__}"
                ),
                "bindings": bindings,
                "binding_counts": counts,
                "provider_module_calls": rb.provider_module_calls if bound else None,
                "calls": rb.calls,
            },
            "scheduler": (
                None
                if self.scheduler is None
                else {
                    "backend": (
                        str(getattr(self.op, "backend_id", type(self.op).__name__))
                        if bound
                        else f"diffusers:{type(self.scheduler).__name__}"
                    ),
                    "semantic_op": "h3_image_velocity_step" if bound else None,
                    "schedules": rb.schedules,
                    "updates": rb.updates,
                }
            ),
            "vae": None if self.vae is None else {"bound": bound, "calls": rb.vae_calls},
        }


def readback_ok(report: dict[str, Any], *, steps: int = ph.NUM_HEADS) -> bool:
    """A bound run: no provider submodule ran, heads and updates ``0..steps-1`` in order."""

    if not report["bound"]:
        return False
    t, s = report["transformer"], report["scheduler"]
    calls = [c["step"] for c in t["calls"]]
    heads = [c["head"].get("head") for c in t["calls"]]
    order = list(range(steps)) * (len(calls) // steps if steps else 0)
    ok = t["provider_module_calls"] == 0 and calls == order and heads == order
    if s is not None:
        ok &= [u["step"] for u in s["updates"]] == order
    return bool(ok)


__all__ = [
    "AdapterError",
    "CONTRACT",
    "H3ImageDiffusersAdapter",
    "MODEL",
    "ScheduleMismatch",
    "readback_ok",
    "reference_rows_from_table",
    "same_bits",
]
