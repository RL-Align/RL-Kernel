# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SGLang diffusion plugin: the strict H3 rollout adapter inside SGLang's own workers.

SGLang (``sglang.multimodal_gen``) loads its plugins in every worker before it loads a model
(``worker_bootstrap``: ``load_plugins()`` then ``apply_plugin_hooks()``). RL-Kernel registers
``register_sglang_plugin`` under the entry-point group ``sglang.multimodal_gen.plugins``
(``pyproject.toml``). It does nothing unless ``RL_KERNEL_SGLANG_H3_STRICT=1``; then it hooks
``TransformerLoader.load_customized``, and every ``MiniMaxH3DiTModel`` a worker loads gets:

* ``check_sglang_server_args`` on the worker's server settings;
* ``install_h3_sglang_rollout`` in strict mode at SGLang's TP size, with a
  ``DeterministicCollective`` over SGLang's TP group;
* a forward guard. Before each DiT forward it refuses the request's step-skipping settings
  (``check_sglang_sampling_params``); after it, it asserts the readback: every bound forward ran
  exactly once per DiT forward so far (``handle.assert_ran``). A bypassed or skipped bound
  forward stops the worker instead of serving a non-strict result.

With ``RL_KERNEL_SGLANG_H3_READBACK_DIR`` each worker writes its report (``report``, with the call
counts and the kernels) to ``<dir>/rank<global rank>.json`` at install and after every forward.
``RL_KERNEL_SGLANG_H3_COLLECTIVE_BYTES`` sizes the collective's staging buffer (default 512 MiB;
a row-parallel reduction exchanges FP32 partials of ``rows x 5376``). The handle is
``model.rl_kernel_h3_handle``; ``handle.remove()`` restores SGLang's forwards and removes it.
A forward that raises is not counted: neither the model forward nor the bound forwards it ran.

MiniMax-H3-Image (RFC #738, ``h3_image.py``): with ``RL_KERNEL_SGLANG_H3_IMAGE=strict`` (or
``observe``) a worker that loads a ``MiniMaxH3DiTModel`` gets ``install_h3_image_sglang``
instead (its fused PDD heads, attached by the pipeline after the load, are checked at the first
image loop). In ``strict`` mode, at the first image loop, it releases
SGLang's own DiT weights (its forward no longer runs) and loads ``StrictImageTransformer`` on the
release's ``transformer_diffusers`` tensors (``RL_KERNEL_H3_IMAGE_ROOT``, default: SGLang's model
path) in their place. ``RL_KERNEL_SGLANG_H3_IMAGE_ATTENTION`` names that transformer's attention:
``h3_full`` (the default: the transformer on its own) or ``fa4`` (its blocks on ``Grid(1, 1)`` with
FlashAttention 4, ``h3_image_parallel.strict_transformer_for``; FA4 is resolved before the
release). The worker's report says which one ran (``attention``, ``attention_readback``).
With ``RL_KERNEL_SGLANG_H3_IMAGE_CAPTURE_DIR`` each finished request is written as
``request<k>.json`` (its readback) and ``request<k>.pt`` (start rows, text states, final rows and,
with ``RL_KERNEL_SGLANG_H3_IMAGE_KEEP_STEPS=1``, every step's rows and velocity), with the
worker's report in ``image-rank<rank>.json``. ``RL_KERNEL_SGLANG_H3_IMAGE_PROBE_STEPS=0,..`` keeps,
in ``observe`` mode, SGLang's refiner, block and final-layer outputs at those steps
(``RL_KERNEL_SGLANG_H3_IMAGE_PROBE_BLOCKS``: ``all`` or a list of block indices).
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from rl_engine.integrations.engines.rollout.sglang import h3 as adapter

ENABLE = "RL_KERNEL_SGLANG_H3_STRICT"
READBACK_DIR = "RL_KERNEL_SGLANG_H3_READBACK_DIR"
COLLECTIVE_BYTES = "RL_KERNEL_SGLANG_H3_COLLECTIVE_BYTES"
DEFAULT_COLLECTIVE_BYTES = 512 << 20
TARGET = (
    "sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader."
    "TransformerLoader.load_customized"
)
HANDLE = "rl_kernel_h3_handle"
IMAGE = "RL_KERNEL_SGLANG_H3_IMAGE"
IMAGE_ROOT = "RL_KERNEL_H3_IMAGE_ROOT"
IMAGE_ATTENTION = "RL_KERNEL_SGLANG_H3_IMAGE_ATTENTION"
IMAGE_ATTENTIONS = ("h3_full", "fa4")
IMAGE_CAPTURE_DIR = "RL_KERNEL_SGLANG_H3_IMAGE_CAPTURE_DIR"
IMAGE_KEEP_STEPS = "RL_KERNEL_SGLANG_H3_IMAGE_KEEP_STEPS"
IMAGE_PROBE_STEPS = "RL_KERNEL_SGLANG_H3_IMAGE_PROBE_STEPS"
IMAGE_PROBE_BLOCKS = "RL_KERNEL_SGLANG_H3_IMAGE_PROBE_BLOCKS"
IMAGE_HANDLE = "rl_kernel_h3_image_handle"


def enabled() -> bool:
    return os.getenv(ENABLE, "").strip() in {"1", "true", "True"}


def image_mode() -> str | None:
    """``strict`` / ``observe`` from ``RL_KERNEL_SGLANG_H3_IMAGE``; ``None`` when unset."""

    from rl_engine.integrations.engines.rollout.sglang import h3_image

    value = os.getenv(IMAGE, "").strip().lower()
    if not value:
        return None
    if value not in h3_image.MODES:
        raise ValueError(f"{IMAGE} must be one of {h3_image.MODES}, got {value!r}")
    return value


def image_attention() -> str:
    """The strict image transformer's attention from ``RL_KERNEL_SGLANG_H3_IMAGE_ATTENTION``;
    ``h3_full`` when unset."""

    value = os.getenv(IMAGE_ATTENTION, "").strip().lower() or IMAGE_ATTENTIONS[0]
    if value not in IMAGE_ATTENTIONS:
        raise ValueError(f"{IMAGE_ATTENTION} must be one of {IMAGE_ATTENTIONS}, got {value!r}")
    return value


def register_sglang_plugin() -> None:
    """SGLang diffusion-plugin entry point; inactive unless ``RL_KERNEL_SGLANG_H3_STRICT=1`` or
    ``RL_KERNEL_SGLANG_H3_IMAGE`` is set."""

    if not enabled() and image_mode() is None:
        return
    from sglang.multimodal_gen.runtime.platforms.plugins import HookType, plugin_hook

    plugin_hook(TARGET, HookType.AFTER)(after_transformer_load)


def after_transformer_load(model, *args, **kwargs):
    """AFTER hook of ``TransformerLoader.load_customized(self, path, server_args, name, ...)``."""

    if type(model).__name__ != "MiniMaxH3DiTModel":
        return model
    from sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader import (
        TransformerLoader,
    )

    bound = inspect.signature(TransformerLoader.load_customized).bind(*args, **kwargs)
    server_args = bound.arguments["server_args"]
    if image_mode() is not None:
        # the fused PDD heads are attached by the pipeline after this hook: checked at the
        # first image loop
        install_image_in_worker(model, server_args)
    elif enabled():
        install_in_worker(model, server_args)
    return model


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def install_image_in_worker(
    model: torch.nn.Module,
    server_args: Any,
    *,
    mode: str | None = None,
    capture_dir: str | None = None,
):
    """Install the H3-Image binding in a worker (``h3_image.install_h3_image_sglang``)."""

    from rl_engine.integrations.engines.rollout.sglang import h3_image

    mode = mode or image_mode() or "strict"
    attention = image_attention()
    directory = capture_dir if capture_dir is not None else os.getenv(IMAGE_CAPTURE_DIR)
    out = Path(directory) if directory else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    probe = tuple(int(s) for s in os.getenv(IMAGE_PROBE_STEPS, "").split(",") if s.strip())
    chosen = os.getenv(IMAGE_PROBE_BLOCKS, "all").strip()
    blocks = None if chosen in ("", "all") else tuple(int(s) for s in chosen.split(","))
    # Refuse before loading anything (the version, the world, the settings, the model).
    reasons = [h3_image.version_refusal()] + h3_image.server_args_refusals(server_args)
    if type(model).__name__ != "MiniMaxH3DiTModel":
        reasons.append(f"{type(model).__name__} is not SGLang's MiniMaxH3DiTModel")
    if any(reasons):
        raise h3_image.BindingRefused("; ".join(r for r in reasons if r))
    root = os.getenv(IMAGE_ROOT) or str(getattr(server_args, "model_path", ""))
    rank = _rank()
    handle_box: list[Any] = []
    ran: dict[str, Any] = {}  # the attention of the strict transformer, once it is loaded

    def factory():
        # At the first image loop, after SGLang placed its components: free SGLang's DiT (its
        # forward no longer runs), then load the stack's transformer in its place.
        if attention == "fa4":
            from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention

            fa4_attention.core()  # raises when FA4 is unavailable, before the release
        handle_box[0].released_bytes = h3_image.release_engine_dit(model)
        torch.cuda.empty_cache()
        denoiser = h3_image.strict_denoiser(root)
        if attention == IMAGE_ATTENTIONS[0]:  # h3_full: the strict transformer, as before
            ran["attention"] = attention
            return denoiser
        from rl_engine.validation.models import h3_image_parallel as hp

        denoiser = hp.strict_transformer_for(denoiser, attention)
        ran.update(hp.attention_record(denoiser))
        return denoiser

    def on_request(req) -> None:
        if out is None:
            return
        k = len(binding.requests) - 1
        (out / f"request{k}.json").write_text(json.dumps(req.readback(), indent=2) + "\n")
        if req.tensors:
            torch.save(req.tensors, out / f"request{k}.pt")
        write()

    def write() -> None:
        if out is not None and handle_box:
            report = {**handle_box[0].report(), **ran}
            (out / f"image-rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")

    binding = h3_image.H3ImageSGLangBinding(
        denoiser=None,
        denoiser_factory=factory if mode == "strict" else None,
        sampler=h3_image.velocity_sampler,
        mode=mode,
        keep_tensors=out is not None,
        keep_steps=os.getenv(IMAGE_KEEP_STEPS, "").strip() in {"1", "true", "True"},
        probe_steps=probe if mode == "observe" else (),
        probe_blocks=blocks,
        on_request=on_request,
    )
    handle = h3_image.install_h3_image_sglang(
        binding, model=model, server_args=server_args, check_heads=False
    )
    handle_box.append(handle)
    logging.getLogger(__name__).warning(
        "RL-Kernel: SGLang H3-Image adapter installed (mode %s, contract %s)",
        mode,
        h3_image.CONTRACT,
    )
    setattr(model, IMAGE_HANDLE, handle)
    write()
    return handle


def _collective(tp: int):
    if tp == 1:
        return None
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_group

    from rl_engine.distributed.algorithms.collectives import DeterministicCollective

    size = int(os.getenv(COLLECTIVE_BYTES, DEFAULT_COLLECTIVE_BYTES))
    return DeterministicCollective(group=get_tp_group().device_group, max_size_bytes=size)


def _forward_batch():
    """The request of the current forward, or ``None`` for a direct call outside a request."""

    from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context_or_none

    context = get_forward_context_or_none()
    return None if context is None else context.forward_batch


def install_in_worker(
    model: torch.nn.Module, server_args: Any, *, readback_dir: str | None = None
) -> adapter.H3SGLangRolloutHandle:
    """Install the strict adapter on a worker's ``MiniMaxH3DiTModel`` and guard its forward."""

    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_world_size

    adapter.check_sglang_server_args(server_args)
    tp = get_tp_world_size()
    handle = adapter.install_h3_sglang_rollout(model, collective=_collective(tp), tp=tp)
    directory = readback_dir if readback_dir is not None else os.getenv(READBACK_DIR)
    path = None
    if directory:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        path = Path(directory) / f"rank{rank}.json"
        path.parent.mkdir(parents=True, exist_ok=True)

    def write() -> None:
        if path is not None:
            path.write_text(json.dumps(adapter.report(model, handle), indent=2) + "\n")

    original = model.forward

    def forward(*args, **kwargs):
        batch = _forward_batch()
        if batch is not None:
            adapter.check_sglang_sampling_params(batch)
        before = Counter(handle.calls)
        try:
            out = original(*args, **kwargs)
        except BaseException:
            # A failed forward serves nothing, and SGLang's worker goes on to the next request:
            # uncount the bound forwards it ran, or every later forward would fail the readback.
            handle.calls.clear()
            handle.calls.update(before)
            raise
        handle.forwards += 1
        write()
        handle.assert_ran(handle.forwards)
        return out

    handle._restore.append((model, model.__dict__.get("forward", adapter._ABSENT)))
    model.forward = forward
    handle.overrides.append("forward: guarded (sampling settings, readback after every forward)")
    handle._attributes.append((model, HANDLE, model.__dict__.get(HANDLE, adapter._ABSENT)))
    setattr(model, HANDLE, handle)
    write()
    return handle
