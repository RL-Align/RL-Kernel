# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM-Omni worker extension that binds the strict H3-Image loop (``h3_image_omni``).

Pass ``worker_extension_cls="rl_engine.integrations.engines.rollout.vllm.h3_image_omni_worker.
H3ImageOmniWorkerExtension"`` to the diffusion engine serving ``MiniMaxH3ImagePipeline``; its
methods then run on every DiT rank through ``collective_rpc``:

* ``rlk_h3_image_install(transformer_dir, ...)`` loads the release's Diffusers-layout
  transformer (``transformer_diffusers``) as the stack's ``StrictImageTransformer`` (and, on more
  than one rank, ``ParallelImageTransformer`` on an ``h3_tp`` grid of the DiT world), checks the
  engine's fused PDD heads against the stack's, and binds the loop (``install_h3_image_omni``);
* ``rlk_h3_image_report()`` returns the readback of every request since the install;
* ``rlk_h3_image_save(path)`` saves rank 0's start rows, text states and (``keep_steps``) step
  tensors of every request, for the replay.

Every method gathers every rank's result (or error) over vLLM's world CPU group before it
returns, so an error on any rank raises on every rank and no rank waits on one that failed.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import Any, TypeVar

import torch

_F = TypeVar("_F", bound=Callable[..., Any])
# the grid attentions the actor can run (``h3_tp.ATTENTIONS`` without the test-only interim)
ROLLOUT_ATTENTIONS = ("h3_full", "fa4")


def _run(fn: Callable[[], Any]) -> dict[str, Any]:
    try:
        return {"ok": True, "result": fn()}
    except Exception as e:  # reported by every rank through _gather
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _world() -> tuple[Any, int, int]:
    """vLLM's world group of this stage (its CPU group), this rank and the world size."""

    import torch.distributed as dist

    if not dist.is_initialized():
        return None, 0, 1
    from vllm.distributed.parallel_state import get_world_group

    group = get_world_group()
    return group.cpu_group, group.rank_in_group, group.world_size


def _gather(mine: dict[str, Any]) -> tuple[list[Any], dict[int, str]]:
    import torch.distributed as dist

    group, _, world = _world()
    replies: list[Any] = [mine]
    if world > 1:
        replies = [None] * world
        dist.all_gather_object(replies, mine, group=group)
    failed = {rank: r["error"] for rank, r in enumerate(replies) if not r["ok"]}
    return [r.get("result") for r in replies], failed


def _all_ranks(method: _F) -> _F:
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        results, failed = _gather(_run(lambda: method(self, *args, **kwargs)))
        if failed:
            raise RuntimeError(f"{method.__name__} failed on ranks {failed}")
        return results

    return wrapper  # type: ignore[return-value]


def load_strict(transformer_dir: str, device: torch.device) -> tuple[Any, Any]:
    """The stack's strict transformer and its PDD heads from a Diffusers-layout transformer."""

    import accelerate  # noqa: F401  # keeps the checkpoint's FP32 modules (low_cpu_mem_usage)
    from diffusers import MiniMaxH3ImageTransformer2DModel

    from rl_engine.models.minimax_h3_image import pdd_head as ph
    from rl_engine.validation.models import h3_image_step as hs

    model = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        transformer_dir, torch_dtype=torch.bfloat16
    )
    model = model.to(device).eval().requires_grad_(False)
    heads = ph.from_diffusers(model)
    strict = hs.StrictImageTransformer(
        dict(model.named_parameters()), heads, require_attention_row=True
    )
    return strict, heads


def weights_digest(strict: Any) -> str:
    """One sha256 over every tensor the strict transformer reads (name, dtype, shape, bytes)."""

    import hashlib

    from rl_engine.models.minimax_h3_image import trajectory as tj

    h = hashlib.sha256()
    for name in sorted(strict.weights):
        h.update(name.encode())
        h.update(tj.tensor_digest(strict.weights[name].detach().cpu()).encode())
    return h.hexdigest()


def triton_sampler() -> Any:
    """The six-step sampler of the WS1 runs (Triton velocity step, released schedule)."""

    from rl_engine.backends.shared.triton.flow.velocity_step import H3ImageVelocityStepTritonOp
    from rl_engine.models.minimax_h3_image import velocity_step as vs

    return vs.ImageVelocitySampler(op=H3ImageVelocityStepTritonOp(), device="cuda")


class H3ImageOmniWorkerExtension:
    """Mixed into vLLM-Omni's diffusion worker: ``self.model_runner.pipeline`` is the pipeline."""

    _rlk_h3_image: Any = None
    _rlk_h3_image_info: dict[str, Any] = {}

    def _rlk_pipeline(self):
        runner = getattr(self, "model_runner", None)
        pipeline = getattr(runner, "pipeline", None)
        if pipeline is None or getattr(pipeline, "transformer", None) is None:
            raise RuntimeError("no loaded diffusion pipeline with a transformer on this worker")
        return pipeline

    def rlk_h3_image_install(
        self,
        transformer_dir: str | None = None,
        *,
        mode: str = "strict",
        cp: int = 1,
        cp_mode: str = "ring",
        sp: bool = False,
        max_rows: int = 20000,
        release_weights: bool = False,
        keep_tensors: bool = True,
        keep_steps: bool = False,
        attention: str = "h3_full",
    ) -> list[dict[str, Any]]:
        """Bind the image loop on every rank, or on none.

        ``mode="strict"`` runs the stack's transformer (``transformer_dir``) and sampler;
        ``mode="observe"`` keeps the engine's and records the same fields. On ``W`` ranks the
        strict grid is ``h3_tp.make_grid(W // cp, cp)`` over the DiT world. With
        ``release_weights`` the engine DiT is freed after the checks and before the strict load
        (``release_engine_dit_first``), so the install peak is the serving footprint, not both.

        ``attention`` is the actor grid's (``h3_full`` or ``fa4``), so that each DiT call equals
        the training forward. With ``fa4`` one GPU also runs the grid block (``Grid(1, 1)``, as
        the actor) instead of the one-GPU strict transformer, CP needs ``cp_mode="ulysses"``, and
        FA4 is resolved in the checks, before any release.
        """

        from rl_engine.integrations.engines.rollout.vllm import h3_image_omni as io
        from rl_engine.models.minimax_h3_image import pdd_head as ph

        _, rank, world = _world()
        pipeline = self._rlk_pipeline()
        od_config = getattr(self, "od_config", None) or getattr(pipeline, "od_config", None)

        def check() -> None:
            if self._rlk_h3_image is not None:
                raise RuntimeError("the H3-Image loop is already bound on this worker")
            reasons = io.check_engine_pipeline(pipeline)
            if od_config is not None:
                reasons += io.check_engine_config(od_config, world=world)
            if mode == "strict" and transformer_dir is None:
                reasons.append("strict mode needs transformer_dir")
            elif mode == "strict" and not os.path.isdir(str(transformer_dir)):
                reasons.append(f"transformer_dir {transformer_dir} is not a directory")
            if world % cp:
                reasons.append(f"cp {cp} does not divide the DiT world {world}")
            if attention not in ROLLOUT_ATTENTIONS:
                reasons.append(f"attention {attention!r} is not one of {ROLLOUT_ATTENTIONS}")
            elif attention == "fa4" and cp > 1 and cp_mode != "ulysses":
                reasons.append("attention 'fa4' runs with cp_mode 'ulysses'")
            if reasons:
                raise RuntimeError("cannot bind the H3-Image rollout: " + "; ".join(reasons))
            if mode == "strict" and attention == "fa4":
                from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention

                fa4_attention.core()  # raises when FA4 is unavailable, before any release

        _, failed = _gather(_run(check))
        if failed:
            raise RuntimeError(f"rlk_h3_image_install refused on ranks {failed}; no rank changed")

        loaded: dict[str, Any] = {}
        # The engine DiT is freed before the strict transformer loads, so the strict weights take
        # its memory instead of sitting next to it (on TP4 that is its 15.4 GiB share per rank).
        # Past this point a failure leaves an engine without its DiT: restart it.
        first = mode == "strict" and release_weights

        def release() -> int:
            loaded["released"] = io.release_engine_dit_first(pipeline)
            return loaded["released"].nbytes

        if first:
            _, failed = _gather(_run(release))
            if failed:
                raise RuntimeError(
                    f"rlk_h3_image_install could not release the engine DiT on ranks {failed}; "
                    "restart the engine"
                )

        def load() -> None:
            device = torch.device("cuda", torch.cuda.current_device())
            if mode == "strict":
                strict, heads = load_strict(str(transformer_dir), device)
                loaded["weights_sha256"] = weights_digest(strict)
                denoiser: Any = strict
                if world > 1 or attention != "h3_full":
                    from rl_engine.validation.models import h3_image_parallel as hp
                    from rl_engine.validation.models import h3_tp

                    grid = (
                        h3_tp.make_grid(
                            world // cp,
                            cp,
                            attention=attention,
                            # one CP rank exchanges nothing; make_grid refuses fa4 with the ring
                            cp_mode="ulysses" if cp == 1 and attention == "fa4" else cp_mode,
                            max_size_bytes=hp.collective_bytes(cp, [max_rows]),
                        )
                        if world > 1
                        else hp.canonical_grid(attention)
                    )
                    denoiser = hp.ParallelImageTransformer(strict, grid, sp=sp)
            else:
                heads = io.engine_heads(pipeline.transformer)
                denoiser = None
            loaded["binding"] = io.H3ImageOmniBinding(
                denoiser,
                heads,
                triton_sampler,
                mode=mode,
                keep_tensors=keep_tensors and rank == 0,
                keep_steps=keep_steps and rank == 0,
            )

        _, failed = _gather(_run(load))
        if failed:
            loaded.clear()
            torch.cuda.empty_cache()
            changed = (
                "the engine DiT is released; restart the engine" if first else "no rank changed"
            )
            raise RuntimeError(f"rlk_h3_image_install failed on ranks {failed}; {changed}")

        def bind() -> dict[str, Any]:
            handle = io.install_h3_image_omni(
                pipeline,
                loaded["binding"],
                od_config=od_config,
                world=world,
                release_weights=release_weights and not first,
                released=loaded.get("released"),
            )
            self._rlk_h3_image = handle
            self._rlk_h3_image_info = {
                "rank": rank,
                "world": world,
                "weights_sha256": loaded.get("weights_sha256"),
                "heads_released": loaded["binding"].heads.digests == ph.released_digests(),
            }
            torch.cuda.empty_cache()
            return {**self._rlk_h3_image_info, "engine_heads_sha256": handle.engine_heads_sha256}

        results, failed = _gather(_run(bind))
        if failed:
            handle, self._rlk_h3_image = self._rlk_h3_image, None
            if handle is not None and not handle.released:
                handle.remove()
            raise RuntimeError(f"rlk_h3_image_install failed to bind on ranks {failed}")
        return results

    def _handle(self) -> Any:
        if self._rlk_h3_image is None:
            raise RuntimeError("rlk_h3_image_install first")
        return self._rlk_h3_image

    @_all_ranks
    def rlk_h3_image_report(self) -> dict[str, Any]:
        return {**self._rlk_h3_image_info, **self._handle().report()}

    @_all_ranks
    def rlk_h3_image_save(self, path: str) -> int:
        """Rank 0: every request's start rows, text states, text tags and step tensors."""

        handle = self._handle()
        if self._rlk_h3_image_info.get("rank", 0) != 0:
            return 0
        blob = []
        for req in handle.binding.requests:
            blob.append(
                {
                    "start_rows": req.start_rows,
                    "prompt_embeds": req.prompt_embeds,
                    "text_tags": req.text_tags,
                    "reference_grids": [list(g) for g in req.layout.reference_grids],
                    "target_grid": list(req.layout.target_grid),
                    "final_rows": req.final_rows,
                    "steps": req.step_tensors,
                }
            )
        torch.save(blob, path)
        return len(blob)
