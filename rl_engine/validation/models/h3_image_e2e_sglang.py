# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SGLang side of RFC #738 ``final_e2e_h3_image_cuda``: timing and R-bundle injection.

A second SGLang diffusion plugin, next to the ``h3_image_runtime_adapter_sglang`` one (which it
does not change). :func:`register` is its entry point (group ``sglang.multimodal_gen.plugins``,
name ``rl_kernel_h3_image_e2e``); the evidence tool declares it with a metadata-only dist-info
on the job's ``PYTHONPATH``. It is inactive unless ``RL_KERNEL_H3_IMAGE_E2E_DIR`` is set, and
registers AROUND hooks on SGLang 7716b0de's MiniMax-H3 stages:

* ``MiniMaxH3TextEncodingStage.forward`` -> ``text_encode`` (opens the request);
* ``MiniMaxH3VisualEncodingStage.forward`` -> ``vae_encode`` (reference VAE encode);
* ``MiniMaxH3DenoisingStage._run_image_loop`` -> the loop. While it runs, the module's
  ``minimax_h3_image_denoise_loop`` is wrapped outside the adapter's own wrapper: with an R arm
  armed, the loop gets the R bundle's text states, start rows and reference rows instead of
  SGLang's (after checking text tags and geometry, and that every cast is exact). Each model
  call is timed as ``transformer``: the adapter's strict denoiser (strict mode) or SGLang's
  ``model_forward`` (observe mode). SGLang's update has no callable of its own (it is inline in
  the loop), so ``scheduler`` is the loop's time minus its model calls, and says so; it also
  holds the adapter's per-step readback;
* ``MiniMaxH3DecodingStage._decode_image`` -> ``vae_decode``, with
  ``image_canvas.minimax_h3_resize_image_output`` (quantize and resize) -> ``output_resize``
  (closes the request and writes ``e2e-request<k>.json``).

The driver arms each request by writing ``next.json`` (fixture, inject, label) in the e2e
directory before it calls ``generate``. One GPU: ``communication`` is 0.
"""

from __future__ import annotations

import importlib
import json
import os
import time
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any

import torch

from rl_engine.validation.models import h3_image_e2e as e2e

ENV_DIR = "RL_KERNEL_H3_IMAGE_E2E_DIR"
ENV_BUNDLES = "RL_KERNEL_H3_IMAGE_E2E_BUNDLES"
ENTRY_POINT = "rl_kernel_h3_image_e2e = rl_engine.validation.models.h3_image_e2e_sglang:register"
_MH3 = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3"
TEXT = f"{_MH3}.stages.text_encoding.MiniMaxH3TextEncodingStage.forward"
VISUAL = f"{_MH3}.stages.visual_encoding.MiniMaxH3VisualEncodingStage.forward"
LOOP_STAGE = f"{_MH3}.stages.denoising.MiniMaxH3DenoisingStage._run_image_loop"
DECODE = f"{_MH3}.stages.decoding.MiniMaxH3DecodingStage._decode_image"
LOOP_MODULE = f"{_MH3}.denoise_loop"
LOOP = "minimax_h3_image_denoise_loop"
CANVAS_MODULE = f"{_MH3}.image_canvas"
RESIZE = "minimax_h3_resize_image_output"
HANDLE = "rl_kernel_h3_image_handle"  # the adapter plugin's handle on SGLang's DiT


class E2ESGLangState:
    """Per-worker: the armed request, its timer and the requests written so far."""

    def __init__(self, directory: Path, bundles: Path | None) -> None:
        self.dir = directory
        self.bundles = bundles
        self.timer: e2e.BucketTimer | None = None
        self.current: dict[str, Any] | None = None
        self.count = 0
        self.began = 0.0
        self.hooks_fired: set[str] = set()

    def arm(self) -> dict[str, Any]:
        path = self.dir / "next.json"
        armed = json.loads(path.read_text()) if path.exists() else {}
        return {
            "fixture": armed.get("fixture"),
            "inject": bool(armed.get("inject", False)),
            "label": armed.get("label"),
        }

    def begin(self) -> None:
        if self.current is not None:
            return
        self.timer = e2e.BucketTimer(cuda=True)
        self.current = {**self.arm(), "injection": None}
        self.began = time.perf_counter()

    def end(self) -> None:
        if self.current is None or self.timer is None:
            return
        torch.cuda.synchronize()
        total = time.perf_counter() - self.began
        self.timer.add("communication", 0.0)
        self.timer.note("communication", "world 1: no collective in the transformer (one GPU)")
        self.timer.note(
            "scheduler",
            "derived: the image loop's time minus its model calls (SGLang's update is inline in "
            "the loop; this also holds the adapter's per-step readback)",
        )
        self.timer.note("output_resize", "image_canvas.minimax_h3_resize_image_output")
        self.timer.note("vae_decode", "_decode_image minus output_resize")
        self.current["timing"] = e2e.timing_split(self.timer, request_total=total)
        self.current["hooks_fired"] = sorted(self.hooks_fired)
        path = self.dir / f"e2e-request{self.count}.json"
        path.write_text(json.dumps(self.current, indent=1, sort_keys=True) + "\n")
        self.count += 1
        self.current, self.timer = None, None
        self.hooks_fired = set()

    def bundle(self, fixture: str) -> e2e.RBundle:
        if self.bundles is None:
            raise e2e.E2EError(f"{ENV_BUNDLES} is not set")
        return e2e.load_bundle(self.bundles, fixture)


_STATE: E2ESGLangState | None = None


def state() -> E2ESGLangState:
    global _STATE
    if _STATE is None:
        directory = Path(os.environ[ENV_DIR])
        directory.mkdir(parents=True, exist_ok=True)
        bundles = os.getenv(ENV_BUNDLES)
        _STATE = E2ESGLangState(directory, Path(bundles) if bundles else None)
    return _STATE


def _timed_stage(bucket: str, opens: bool = False):
    def hook(original, *args, **kwargs):
        s = state()
        if opens:
            s.begin()
        s.hooks_fired.add(bucket)
        if s.timer is None:
            return original(*args, **kwargs)
        return s.timer(bucket, original, *args, **kwargs)

    return hook


def inject_loop_kwargs(
    s: E2ESGLangState, kw: dict[str, Any], geometry: Any = None
) -> dict[str, Any]:
    """The loop's kwargs with the R bundle's text states, start rows and reference rows.

    ``geometry`` is what SGLang's ``_image_branch_inputs`` packed (the adapter records it); the
    request must have the bundle's text tags, reference grids and target grid.
    """

    from rl_engine.integrations.engines.rollout.sglang.h3_image import _pos

    assert s.current is not None
    bundle = s.bundle(str(s.current["fixture"]))
    positive = kw["positive"]
    tags = positive.token_tags.reshape(-1).long().cpu()
    text_tags = tags[_pos(positive.packed["text_pos"])]
    if geometry is None:
        raise e2e.E2EError("the R arm needs the request geometry of _image_branch_inputs")
    e2e.check_injection(
        bundle,
        text_tags=text_tags,
        reference_grids=geometry.reference_grids,
        target_grid=geometry.target_grid,
    )
    r = bundle.num_reference_rows
    rows = kw["initial_video_rows"]
    embeds = e2e.exact_cast(bundle.prompt_embeds, positive.text_embeddings, "text states")
    start = e2e.exact_cast(bundle.start_rows, rows, "start rows")
    anchors = kw.get("keyframe_cond_rows")
    engine = {"text_embeddings": positive.text_embeddings, "initial_video_rows": rows}
    injected: dict[str, torch.Tensor] = {"text_embeddings": embeds, "initial_video_rows": start}
    out = dict(kw)
    if anchors is not None and int(anchors.shape[0]):
        new_anchors = e2e.exact_cast(bundle.start_rows[:r], anchors, "reference rows")
        engine["keyframe_cond_rows"] = anchors
        injected["keyframe_cond_rows"] = new_anchors
        out["keyframe_cond_rows"] = new_anchors
    if is_dataclass(positive) and not isinstance(positive, type):
        out["positive"] = replace(positive, text_embeddings=embeds)
    else:
        import copy

        clone = copy.copy(positive)
        clone.text_embeddings = embeds
        out["positive"] = clone
    out["initial_video_rows"] = start
    s.current["injection"] = e2e.injection_record(bundle, engine, injected)
    return out


def _binding(stage: Any, loop: Any) -> Any:
    """The adapter's binding: the handle the adapter plugin put on SGLang's DiT, else the one
    its loop wrapper closes over (``install_h3_image_sglang``'s ``loop``)."""

    handle = getattr(getattr(stage, "transformer", None), HANDLE, None)
    if handle is not None:
        return handle.binding
    for cell in getattr(loop, "__closure__", None) or ():
        value = cell.cell_contents
        if type(value).__name__ == "H3ImageSGLangBinding":
            return value
    return None


def _loop_stage(original, stage, *args, **kwargs):
    s = state()
    s.hooks_fired.add("loop")
    if s.timer is None:
        return original(stage, *args, **kwargs)
    timer = s.timer
    module = importlib.import_module(LOOP_MODULE)
    inner = getattr(module, LOOP)  # the adapter's wrapper, when it is installed
    binding = _binding(stage, inner)
    if binding is not None and binding.mode == "strict":
        binding.ensure_denoiser()  # idempotent: the adapter's own first-loop setup
        if not isinstance(binding.denoiser, e2e.TimedCallable):
            binding.denoiser = e2e.TimedCallable(
                binding.denoiser, lambda: state().timer, "transformer"
            )

    def loop(**kw: Any) -> torch.Tensor:
        if s.current is not None and s.current.get("inject"):
            kw = inject_loop_kwargs(s, kw, getattr(binding, "_geometry", None))
        if binding is None or binding.mode != "strict":
            forward = kw.get("model_forward")
            if forward is not None:

                def timed_forward(*a: Any, **k: Any) -> Any:
                    return timer("transformer", forward, *a, **k)

                kw = {**kw, "model_forward": timed_forward}
        return inner(**kw)

    setattr(module, LOOP, loop)
    try:
        before = timer.total("transformer") or 0.0
        with timer.span("_loop"):
            out = original(stage, *args, **kwargs)
        loop_seconds = timer.seconds["_loop"][-1]
        model = (timer.total("transformer") or 0.0) - before
        timer.add("scheduler", loop_seconds - model)
    finally:
        setattr(module, LOOP, inner)
    return out


def _decode_stage(original, stage, *args, **kwargs):
    s = state()
    s.hooks_fired.add("decode")
    if s.timer is None:
        return original(stage, *args, **kwargs)
    timer = s.timer
    module = importlib.import_module(CANVAS_MODULE)
    resize = getattr(module, RESIZE)

    def timed_resize(*a: Any, **k: Any) -> Any:
        return timer("output_resize", resize, *a, **k)

    setattr(module, RESIZE, timed_resize)
    try:
        before = timer.total("output_resize") or 0.0
        with timer.span("_decode_image"):
            out = original(stage, *args, **kwargs)
        spent = (timer.total("output_resize") or 0.0) - before
        timer.add("vae_decode", timer.seconds["_decode_image"][-1] - spent)
        if spent == 0.0:
            timer.add("output_resize", 0.0)  # canvas = request: nothing to resize
    finally:
        setattr(module, RESIZE, resize)
    s.end()
    return out


def register() -> None:
    """SGLang diffusion-plugin entry point; inactive unless ``RL_KERNEL_H3_IMAGE_E2E_DIR``."""

    if not os.getenv(ENV_DIR):
        return
    from sglang.multimodal_gen.runtime.platforms.plugins import HookType, plugin_hook

    plugin_hook(TEXT, HookType.AROUND)(_timed_stage("text_encode", opens=True))
    plugin_hook(VISUAL, HookType.AROUND)(_timed_stage("vae_encode", opens=True))
    plugin_hook(LOOP_STAGE, HookType.AROUND)(_loop_stage)
    plugin_hook(DECODE, HookType.AROUND)(_decode_stage)


def write_dist_info(directory: Path) -> Path:
    """A metadata-only dist-info declaring :func:`register` (put ``directory`` on PYTHONPATH)."""

    info = directory / "rl_kernel_h3_image_e2e-0.0.0.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: rl-kernel-h3-image-e2e\nVersion: 0.0.0\n"
    )
    (info / "entry_points.txt").write_text(f"[sglang.multimodal_gen.plugins]\n{ENTRY_POINT}\n")
    (info / "RECORD").write_text("")
    return info


__all__ = [
    "ENTRY_POINT",
    "ENV_BUNDLES",
    "ENV_DIR",
    "E2ESGLangState",
    "inject_loop_kwargs",
    "register",
    "state",
    "write_dist_info",
]
