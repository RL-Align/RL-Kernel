# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM-Omni side of RFC #738 ``final_e2e_h3_image_cuda``: timing and R-bundle injection.

:class:`H3ImageE2EOmniWorkerExtension` is the ``h3_image_runtime_adapter_vllm`` worker
extension (``H3ImageOmniWorkerExtension``) with three more methods; the adapter's binding is
used as it is. After ``rlk_h3_image_install``, ``rlk_e2e_install`` wraps, outside the adapter's
three points, the callables of vLLM-Omni 6039984e's ``MiniMaxH3ImagePipeline``:

* ``forward`` (one request): opens and closes the request's timer;
* ``_encode_text`` -> ``text_encode``; ``_encode_references`` (reference VAE encode and the
  latent normalization) -> ``vae_encode``;
* ``_denoise``: with an R arm armed (``rlk_e2e_next(fixture, inject=True)``) it replaces the
  engine's text states (``hidden``), reference rows (``anchors``) and target noise with the R
  bundle's, after checking that the request is the bundle's (text tags, reference grids,
  target grid) and that every cast is exact;
* ``transformer.forward`` (the adapter's binding, or the engine DiT in ``observe`` mode) ->
  ``transformer``; with ``profile_comm`` each call runs under ``torch.profiler`` and its
  collective kernel time is booked as ``communication``;
* the module's ``_euler_target_step`` (the update the loop calls: the adapter's sampler in
  strict mode, the engine's in observe mode) -> ``scheduler``;
* ``vae.decode_latent`` -> ``vae_decode``; ``minimax_h3_quantize_image`` and
  ``minimax_h3_resize_image_output`` -> ``output_resize``.

It also sets the engine text encoder's ``cudnn_sdp`` to ``False`` (vLLM-Omni's own switch,
``text_encoder_cudnn_sdp``). With cuDNN SDPA on, the encoder's attention runs a plan that cuDNN
picks per process: on H100, with the text encoder on TP 4, two processes encoded the same prompt
to different states (the P/P and P/R arms run in different processes). PyTorch's other SDPA
backends give the same bytes in every process.

``rlk_e2e_report`` returns every request's timing split and injection record.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

from rl_engine.integrations.engines.rollout.vllm.h3_image_omni_worker import (
    H3ImageOmniWorkerExtension,
    _all_ranks,
    _world,
)
from rl_engine.validation.models import h3_image_e2e as e2e


class E2EOmniState:
    """Per-worker state: the bundles, the armed request and every request's record."""

    def __init__(self, bundles: str | None, profile_comm: bool, world: int) -> None:
        self.bundles = Path(bundles) if bundles else None
        self.profile_comm = bool(profile_comm)
        self.world = int(world)
        self.armed: dict[str, Any] = {"fixture": None, "inject": False, "label": None}
        self.timer: e2e.BucketTimer | None = None
        self.current: dict[str, Any] | None = None
        self.requests: list[dict[str, Any]] = []
        self._loaded: dict[str, e2e.RBundle] = {}

    def bundle(self, fixture: str) -> e2e.RBundle:
        if self.bundles is None:
            raise e2e.E2EError("no bundle directory was given to rlk_e2e_install")
        if fixture not in self._loaded:
            self._loaded[fixture] = e2e.load_bundle(self.bundles, fixture)
        return self._loaded[fixture]

    def begin(self) -> None:
        if self.current is not None:
            raise e2e.E2EError("nested requests")
        self.timer = e2e.BucketTimer(cuda=True)
        self.current = {**self.armed, "injection": None, "collective_kernels": {}}

    def end(self, total: float) -> None:
        assert self.timer is not None and self.current is not None
        if not self.profile_comm:
            self.timer.add("communication", 0.0)
            self.timer.note(
                "communication",
                (
                    f"world {self.world}: no collective in the transformer (one GPU)"
                    if self.world == 1
                    else "not profiled"
                ),
            )
        else:
            self.timer.note(
                "communication",
                "collective kernel time inside the transformer calls (torch.profiler)",
            )
            self.timer.note("transformer", "includes the profiler's overhead")
        self.timer.note("vae_encode", "_encode_references: VAE encode and latent normalization")
        self.timer.note("output_resize", "minimax_h3_quantize_image + resize to the request")
        self.current["timing"] = e2e.timing_split(self.timer, request_total=total)
        self.requests.append(self.current)
        self.current, self.timer = None, None
        self.armed = {"fixture": None, "inject": False, "label": None}

    def time(self, bucket: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        if self.timer is None:
            return fn(*args, **kwargs)
        return self.timer(bucket, fn, *args, **kwargs)


def _inject(state: E2EOmniState, kw: dict[str, Any]) -> dict[str, Any]:
    assert state.current is not None
    bundle = state.bundle(str(state.current["fixture"]))
    e2e.check_injection(
        bundle,
        text_tags=kw["text_tags"],
        reference_grids=kw["grids"],
        target_grid=(kw["latent_h"], kw["latent_w"]),
    )
    r = bundle.num_reference_rows
    rows = bundle.start_rows
    hidden = e2e.exact_cast(bundle.prompt_embeds, kw["hidden"], "text states")
    anchors = e2e.exact_cast(rows[:r], kw["anchors"], "conditioned reference rows")
    target = e2e.exact_cast(rows[r:], kw["target_noise"], "target noise")
    engine = {"hidden": kw["hidden"], "anchors": kw["anchors"], "target_noise": kw["target_noise"]}
    injected = {"hidden": hidden, "anchors": anchors, "target_noise": target}
    state.current["injection"] = e2e.injection_record(bundle, engine, injected)
    return {**kw, **injected}


def text_encoder_cudnn_sdp(pipeline: Any) -> bool | None:
    """The engine text encoder's ``cudnn_sdp`` (``None``: no text encoder on the pipeline)."""

    encoder = getattr(pipeline, "text_encoder", None)
    return None if encoder is None else bool(getattr(encoder, "cudnn_sdp", True))


def install_e2e(pipeline: Any, state: E2EOmniState) -> list[tuple[Any, str, Any]]:
    """Wrap the pipeline's stage callables (see the module doc); returns the restore list."""

    module = sys.modules[type(pipeline).__module__]
    transformer = pipeline.transformer
    vae = pipeline.vae
    restore: list[tuple[Any, str, Any]] = []
    absent = object()

    def put(owner: Any, name: str, value: Any) -> None:
        restore.append((owner, name, owner.__dict__.get(name, absent)))
        setattr(owner, name, value)

    forward = pipeline.forward

    def request(*args: Any, **kwargs: Any) -> Any:
        import time

        state.begin()
        t0 = time.perf_counter()
        try:
            out = forward(*args, **kwargs)
        except BaseException:
            state.current, state.timer = None, None
            raise
        torch.cuda.synchronize()
        state.end(time.perf_counter() - t0)
        return out

    encode_text = pipeline._encode_text
    encode_refs = pipeline._encode_references
    denoise = pipeline._denoise
    dit = transformer.forward
    step = module._euler_target_step
    decode = vae.decode_latent
    quantize = module.minimax_h3_quantize_image
    resize = module.minimax_h3_resize_image_output

    def denoise_inj(**kw: Any) -> Any:
        if state.current is not None and state.current.get("inject"):
            kw = _inject(state, kw)
        return denoise(**kw)

    def dit_timed(*args: Any, **kwargs: Any) -> Any:
        if not state.profile_comm or state.timer is None:
            return state.time("transformer", dit, *args, **kwargs)
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            out = state.time("transformer", dit, *args, **kwargs)
        seconds, kernels = e2e.collective_seconds(prof)
        state.timer.add("communication", seconds)
        assert state.current is not None
        seen = state.current["collective_kernels"]
        for name, s in kernels.items():
            seen[name] = round(seen.get(name, 0.0) + s, 6)
        return out

    encoder = getattr(pipeline, "text_encoder", None)
    if encoder is not None:
        put(encoder, "cudnn_sdp", False)
    put(pipeline, "forward", request)
    put(pipeline, "_encode_text", lambda *a, **k: state.time("text_encode", encode_text, *a, **k))
    put(
        pipeline,
        "_encode_references",
        lambda *a, **k: state.time("vae_encode", encode_refs, *a, **k),
    )
    put(pipeline, "_denoise", denoise_inj)
    put(transformer, "forward", dit_timed)
    put(module, "_euler_target_step", lambda *a, **k: state.time("scheduler", step, *a, **k))
    put(vae, "decode_latent", lambda *a, **k: state.time("vae_decode", decode, *a, **k))
    put(
        module,
        "minimax_h3_quantize_image",
        lambda *a, **k: state.time("output_resize", quantize, *a, **k),
    )
    put(
        module,
        "minimax_h3_resize_image_output",
        lambda *a, **k: state.time("output_resize", resize, *a, **k),
    )
    return restore


class H3ImageE2EOmniWorkerExtension(H3ImageOmniWorkerExtension):
    """``H3ImageOmniWorkerExtension`` plus the e2e timing and R-bundle injection."""

    _rlk_e2e: E2EOmniState | None = None

    @_all_ranks
    def rlk_e2e_install(self, bundles: str | None = None, profile_comm: bool = False) -> dict:
        """After ``rlk_h3_image_install``: wrap the pipeline's stage callables on this rank."""

        if self._rlk_e2e is not None:
            raise RuntimeError("rlk_e2e_install already ran on this worker")
        self._handle()  # the adapter is bound first: its points stay inside ours
        _, rank, world = _world()
        state = E2EOmniState(bundles, profile_comm, world)
        pipeline = self._rlk_pipeline()
        install_e2e(pipeline, state)
        self._rlk_e2e = state
        return {
            "rank": rank,
            "world": world,
            "profile_comm": state.profile_comm,
            "text_encoder_cudnn_sdp": text_encoder_cudnn_sdp(pipeline),
        }

    def _e2e(self) -> E2EOmniState:
        if self._rlk_e2e is None:
            raise RuntimeError("rlk_e2e_install first")
        return self._rlk_e2e

    @_all_ranks
    def rlk_e2e_next(self, fixture: str, inject: bool, label: str) -> dict:
        """Arm the next request: its fixture, whether to inject the R bundle, its label."""

        state = self._e2e()
        if inject:
            state.bundle(fixture)  # load (and verify) before the request, on every rank
        state.armed = {"fixture": fixture, "inject": bool(inject), "label": label}
        return dict(state.armed)

    @_all_ranks
    def rlk_e2e_report(self) -> dict:
        state = self._e2e()
        _, rank, world = _world()
        return {"rank": rank, "world": world, "requests": list(state.requests)}


__all__ = [
    "E2EOmniState",
    "H3ImageE2EOmniWorkerExtension",
    "install_e2e",
    "text_encoder_cudnn_sdp",
]
